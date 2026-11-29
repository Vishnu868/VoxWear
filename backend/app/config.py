"""Settings from environment variables (see .env.example). Never hard-code keys."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _keys(raw: str) -> frozenset[str]:
    return frozenset(k.strip() for k in raw.split(",") if k.strip())


@dataclass(frozen=True)
class Settings:
    # Claude model for all endpoints. Change via VISIONBEAT_MODEL (e.g. a faster, cheaper model
    # if latency or cost matters more than quality for your users).
    model: str = field(default_factory=lambda: os.getenv("VISIONBEAT_MODEL", "claude-opus-5-5"))
    # Device keys allowed to call the API (comma-separated). Each pair of glasses / app install
    # gets its own key so one can be revoked without affecting others.
    device_keys: frozenset[str] = field(default_factory=lambda: _keys(os.getenv("VISIONBEAT_DEVICE_KEYS", "")))
    # Local development only: accept requests without a device key.
    allow_no_auth: bool = field(default_factory=lambda: os.getenv("VISIONBEAT_ALLOW_NO_AUTH") == "1")
    # Requests per minute per device key.
    rate_limit_per_minute: int = field(default_factory=lambda: int(os.getenv("VISIONBEAT_RATE_LIMIT", "60")))
    max_image_bytes: int = 5 * 1024 * 1024
