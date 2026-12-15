"""Turns an AI result (or its absence) into a decision. Pure logic, no I/O."""

from __future__ import annotations

from dataclasses import dataclass

from noshow.ai.interface import MalformedPredictionError, PredictionRequest, PredictionResult
from noshow.rules import business_rules, traditional

RULES_VERSION = "rules-1.0"
NOTICE_FALLBACK = "AI assistant unavailable - the standard method was used."
NOTICE_NO_DATA = "Not enough patient data for a prediction - the standard method was used."
NOTICE_COLD_START = "Cold-start profile: no attendance history, overbooking disabled."
# Fallback reasons that mean the model answered with something unusable:
# a human must look at these bookings (TC-23).
NEEDS_REVIEW = {MalformedPredictionError.reason}


@dataclass(frozen=True)
class Decision:
    risk_tier: str
    review_status: str
    source: str
    label: str
    model_version: str
    notice: str = ""
    overbook_suggested: bool = False
    blocked_rule: str | None = None


class DecisionPolicy:
    def __init__(self, review_low: float, review_high: float, max_overbooks: int) -> None:
        self.review_low = review_low
        self.review_high = review_high
        self.max_overbooks = max_overbooks

    def from_ai(self, result: PredictionResult, cold_start: bool, overbooks: int) -> Decision:
        tier = business_rules.risk_tier(result.probability, self.review_low, self.review_high)
        review = "PENDING_REVIEW" if tier == "MEDIUM" else "ACCEPTED"
        suggest, blocked = False, None
        if tier == "HIGH" and not cold_start:
            if business_rules.can_overbook(overbooks, self.max_overbooks):
                suggest = True
            else:
                blocked = "max_overbooks_per_session"
        return Decision(
            tier,
            review,
            "AI",
            f"AI ({result.model_version})",
            result.model_version,
            NOTICE_COLD_START if cold_start else "",
            suggest,
            blocked,
        )

    def from_rules(self, features: PredictionRequest | None, reason: str) -> Decision:
        if features is None:
            return Decision(
                "UNKNOWN",
                "ACCEPTED",
                "RULES",
                "Standard method (rules)",
                RULES_VERSION,
                NOTICE_NO_DATA,
            )
        review = "PENDING_REVIEW" if reason in NEEDS_REVIEW else "ACCEPTED"
        return Decision(
            traditional.traditional_tier(features),
            review,
            "RULES",
            "Standard method (rules)",
            RULES_VERSION,
            NOTICE_FALLBACK,
        )
