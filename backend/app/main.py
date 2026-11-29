"""VisionBeat cloud API.

Run locally:
    export ANTHROPIC_API_KEY=...            # or `ant auth login`
    export VISIONBEAT_DEVICE_KEYS=dev-key-1
    uvicorn app.main:app --port 8080

Privacy: request bodies (sign text, speech, images) are never logged or stored.
"""
from __future__ import annotations

import base64
import binascii
import logging
import time
from collections import defaultdict, deque
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from . import prompts
from .config import Settings
from .llm import LLM, ClaudeProvider, LLMUnavailable, Refused

log = logging.getLogger("visionbeat")
Language = Literal["en", "te", "hi"]


class Turn(BaseModel):
    speaker: Literal["wearer", "other"]
    text: str = Field(max_length=500)


class ComposeRequest(BaseModel):
    glosses: list[str] = Field(min_length=1, max_length=30)
    language: Language = "en"
    recent: list[Turn] = Field(default_factory=list, max_length=10)


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    target: Language


class DescribeRequest(BaseModel):
    image_base64: str
    media_type: Literal["image/jpeg", "image/png", "image/webp"] = "image/jpeg"
    language: Language = "en"
    mode: Literal["scene", "read_text"] = "scene"


class TextResponse(BaseModel):
    text: str


class RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: dict[str, deque] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = time.monotonic()
        q = self.hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.per_minute:
            raise HTTPException(429, "rate limit exceeded")
        q.append(now)


def create_app(settings: Settings | None = None, llm: LLM | None = None) -> FastAPI:
    settings = settings or Settings()
    app = FastAPI(title="VisionBeat API", version="0.1.0")
    limiter = RateLimiter(settings.rate_limit_per_minute)
    provider: dict[str, LLM] = {}

    def get_llm() -> LLM:
        if llm is not None:
            return llm
        if "p" not in provider:
            provider["p"] = ClaudeProvider(settings.model)
        return provider["p"]

    def device(x_device_key: str | None = Header(default=None)) -> str:
        if x_device_key and x_device_key in settings.device_keys:
            limiter.check(x_device_key)
            return x_device_key
        if settings.allow_no_auth:
            return "anonymous"
        raise HTTPException(401, "missing or invalid X-Device-Key")

    def run(system: str, content: list[dict], effort: str, max_tokens: int) -> TextResponse:
        try:
            return TextResponse(text=get_llm().complete(system, content, effort=effort, max_tokens=max_tokens))
        except Refused:
            raise HTTPException(422, "the request could not be processed")
        except LLMUnavailable:
            raise HTTPException(503, "service temporarily unavailable, please retry")
        except Exception:
            log.exception("unexpected model error")
            raise HTTPException(502, "upstream error")

    @app.middleware("http")
    async def timing(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        log.info("%s %s %d %.0fms", request.method, request.url.path, response.status_code,
                 (time.perf_counter() - t0) * 1000)
        return response

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": settings.model}

    @app.post("/v1/compose", response_model=TextResponse)
    def compose(req: ComposeRequest, _: str = Depends(device)) -> TextResponse:
        """Sign glosses -> a sentence the glasses speak for the wearer."""
        lines = [f"{'Wearer' if t.speaker == 'wearer' else 'Other person'}: {t.text}" for t in req.recent]
        history = "\n".join(lines) if lines else "(none)"
        user = f"Recent conversation:\n{history}\n\nSigns: {' '.join(g.strip() for g in req.glosses)}"
        system = prompts.COMPOSE.format(language=prompts.LANGUAGE_NAMES[req.language])
        return run(system, [{"type": "text", "text": user}], effort="low", max_tokens=2048)

    @app.post("/v1/translate", response_model=TextResponse)
    def translate(req: TranslateRequest, _: str = Depends(device)) -> TextResponse:
        system = prompts.TRANSLATE.format(target=prompts.LANGUAGE_NAMES[req.target])
        return run(system, [{"type": "text", "text": req.text}], effort="low", max_tokens=2048)

    @app.post("/v1/describe", response_model=TextResponse)
    def describe(req: DescribeRequest, _: str = Depends(device)) -> TextResponse:
        """Camera photo -> spoken scene description or text reading, for blind users."""
        try:
            raw = base64.b64decode(req.image_base64, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(400, "image_base64 is not valid base64")
        if not raw or len(raw) > settings.max_image_bytes:
            raise HTTPException(413, "image too large or empty")
        template = prompts.DESCRIBE_SCENE if req.mode == "scene" else prompts.READ_TEXT
        system = template.format(language=prompts.LANGUAGE_NAMES[req.language])
        content = [{"type": "image", "source": {"type": "base64", "media_type": req.media_type,
                                                "data": req.image_base64}},
                   {"type": "text", "text": "Describe this." if req.mode == "scene" else "Read this."}]
        return run(system, content, effort="medium", max_tokens=4096)

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = create_app()
