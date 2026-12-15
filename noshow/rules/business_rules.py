"""Deterministic business rules. The AI can never override these."""

from __future__ import annotations

import re

# Red-flag phrases that bypass the AI and trigger the emergency protocol
# (Assignment 1, "Clinical Emergency Routing").
RED_FLAGS = (
    "chest pain",
    "chest tightness",
    "difficulty breathing",
    "shortness of breath",
    "unconscious",
    "fainted",
    "stroke",
    "face drooping",
    "slurred speech",
    "severe bleeding",
    "seizure",
    "anaphylaxis",
    "suicidal",
)
_RED_FLAG_PATTERN = re.compile("|".join(re.escape(p) for p in RED_FLAGS), re.IGNORECASE)


def find_red_flag(complaint: str) -> str | None:
    match = _RED_FLAG_PATTERN.search(complaint)
    return match.group(0).lower() if match else None


def can_overbook(existing_overbooks_in_session: int, max_overbooks: int) -> bool:
    """Hard cap on overbooked slots per provider per day."""
    return existing_overbooks_in_session < max_overbooks


def risk_tier(probability: float, review_low: float, review_high: float) -> str:
    if probability < review_low:
        return "LOW"
    if probability <= review_high:
        return "MEDIUM"
    return "HIGH"
