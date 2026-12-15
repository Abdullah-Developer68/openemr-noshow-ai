"""The traditional (non-AI) method used as baseline and as the fallback path.

It encodes what front-desk staff do by hand today: call patients who missed
an earlier appointment or who booked far in advance.
"""

from __future__ import annotations

from noshow.ai.interface import PredictionRequest

MAX_POINTS = 5


def risk_points(request: PredictionRequest) -> int:
    points = 0
    if request.prior_no_shows >= 1:
        points += 2
    if request.lead_days > 14:
        points += 2
    elif request.lead_days >= 3:
        points += 1
    if 13 <= request.age <= 35:
        points += 1
    return points


def traditional_score(request: PredictionRequest) -> float:
    """A 0-1 score used only to rank cases for evaluation (ROC-AUC)."""
    return risk_points(request) / MAX_POINTS


def traditional_tier(request: PredictionRequest) -> str:
    return "HIGH" if risk_points(request) >= 2 else "LOW"
