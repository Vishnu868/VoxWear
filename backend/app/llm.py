"""Language model provider.

ClaudeProvider calls the Claude Messages API. FakeProvider is used in tests.
"""
from __future__ import annotations

import logging
from typing import Protocol

import anthropic

log = logging.getLogger(__name__)


class Refused(Exception):
    """The model declined the request (e.g. unsafe content in an image)."""


class LLMUnavailable(Exception):
    """Temporary failure talking to the model provider."""


class LLM(Protocol):
    def complete(self, system: str, content: list[dict], *, effort: str, max_tokens: int) -> str: ...


class ClaudeProvider:
    def __init__(self, model: str, client: anthropic.Anthropic | None = None):
        self.model = model
        # Credentials come from the environment (ANTHROPIC_API_KEY or an `ant auth login` profile).
        self.client = client or anthropic.Anthropic(timeout=30.0, max_retries=2)

    def complete(self, system: str, content: list[dict], *, effort: str, max_tokens: int) -> str:
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": content}],
                output_config={"effort": effort},
                # If the main model declines, the API retries on a fallback model in the same call.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.BadRequestError as e:
            log.error("bad request to model provider: %s", e.message)
            raise
        except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError) as e:
            log.warning("model provider unavailable: %s", type(e).__name__)
            raise LLMUnavailable() from e
        except anthropic.APIStatusError as e:
            log.error("model provider error %s (request %s)", e.status_code, getattr(e, "request_id", None))
            raise LLMUnavailable() from e

        if response.stop_reason == "refusal":
            category = response.stop_details.category if response.stop_details else None
            log.info("model refused (category=%s, request=%s)", category, response._request_id)
            raise Refused()
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        if not text:
            raise LLMUnavailable("empty response")
        return text


class FakeProvider:
    """Deterministic stand-in for tests and offline development."""

    def __init__(self, reply: str = "OK", refuse: bool = False):
        self.reply, self.refuse = reply, refuse
        self.calls: list[dict] = []

    def complete(self, system: str, content: list[dict], *, effort: str, max_tokens: int) -> str:
        self.calls.append({"system": system, "content": content, "effort": effort, "max_tokens": max_tokens})
        if self.refuse:
            raise Refused()
        return self.reply
