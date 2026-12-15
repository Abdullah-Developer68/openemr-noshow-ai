"""Privacy helpers: allow-list for model payloads and masking for logs."""

from __future__ import annotations

import hashlib

from noshow.ai.interface import PredictionRequest

ALLOWED_MODEL_FIELDS = frozenset(PredictionRequest.field_names())


def scrub_payload(payload: dict[str, object]) -> tuple[dict[str, object], list[str]]:
    """Keep only allow-listed model fields. Returns (clean payload, removed field names)."""
    removed = sorted(k for k in payload if k not in ALLOWED_MODEL_FIELDS)
    clean = {k: v for k, v in payload.items() if k in ALLOWED_MODEL_FIELDS}
    return clean, removed


def text_fingerprint(text: str) -> str:
    """One-way hash so logs can link to a complaint without storing it."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
