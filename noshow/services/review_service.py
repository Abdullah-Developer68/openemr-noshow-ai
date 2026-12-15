"""Human-in-the-loop review queue: accept, correct (edit), reject or regenerate."""

from __future__ import annotations

from noshow.ai.interface import NoShowPredictor, PredictionRequest, PredictorError
from noshow.data.repository import Repository
from noshow.logging_setup import EventLog

REVIEW_ROLES = {"reviewer", "admin"}
VALID_TIERS = {"LOW", "MEDIUM", "HIGH"}


class PermissionDeniedError(PermissionError):
    pass


class ReviewService:
    def __init__(self, repo: Repository, log: EventLog) -> None:
        self.repo = repo
        self.log = log

    def _require_reviewer(self, user_id: int, action: str) -> None:
        user = self.repo.user(user_id)
        if user is None or user["role"] not in REVIEW_ROLES:
            self.log.write("access_denied", user_id=user_id, action=action)
            raise PermissionDeniedError(f"user {user_id} may not {action}")

    def _pending(self, prediction_id: int):
        row = self.repo.prediction(prediction_id)
        if row is None:
            raise KeyError(f"no prediction {prediction_id}")
        return row

    def queue(self, user_id: int) -> list[dict]:
        self._require_reviewer(user_id, "view the review queue")
        return [dict(r) for r in self.repo.pending_reviews()]

    def accept(self, prediction_id: int, user_id: int) -> None:
        self._require_reviewer(user_id, "accept a result")
        self._pending(prediction_id)
        self.repo.update_prediction(prediction_id, status="ACCEPTED_BY_REVIEWER")
        self.repo.add_audit(prediction_id, "ACCEPT", reviewed_by_user=user_id)
        self.log.write("review_accept", prediction_id=prediction_id, reviewer_id=user_id)

    def correct(self, prediction_id: int, user_id: int, tier: str, reason: str) -> None:
        self._require_reviewer(user_id, "correct a result")
        if tier not in VALID_TIERS:
            raise ValueError(f"tier must be one of {sorted(VALID_TIERS)}")
        if not reason.strip():
            raise ValueError("a reason is required for a correction")
        self._pending(prediction_id)
        self.repo.update_prediction(prediction_id, status="CORRECTED", risk_tier=tier)
        self.repo.add_audit(
            prediction_id,
            "CORRECT",
            reviewed_by_user=user_id,
            corrected_tier=tier,
            override_reason=reason,
        )
        self.log.write(
            "review_correct", prediction_id=prediction_id, reviewer_id=user_id, corrected_tier=tier
        )

    def reject(self, prediction_id: int, user_id: int, reason: str) -> None:
        self._require_reviewer(user_id, "reject a result")
        self._pending(prediction_id)
        self.repo.update_prediction(prediction_id, status="REJECTED", overbook_suggested=0)
        self.repo.add_audit(
            prediction_id, "REJECT", reviewed_by_user=user_id, override_reason=reason
        )
        self.log.write("review_reject", prediction_id=prediction_id, reviewer_id=user_id)

    def regenerate(
        self,
        prediction_id: int,
        user_id: int,
        predictor: NoShowPredictor,
        features: PredictionRequest,
    ) -> float | None:
        self._require_reviewer(user_id, "regenerate a result")
        self._pending(prediction_id)
        try:
            result = predictor.predict(features)
        except PredictorError as exc:
            self.repo.add_audit(
                prediction_id,
                "REGENERATE_FAILED",
                reviewed_by_user=user_id,
                override_reason=exc.reason,
            )
            return None
        self.repo.update_prediction(
            prediction_id,
            no_show_probability=result.probability,
            confidence_score=result.confidence,
            model_version=result.model_version,
        )
        self.repo.add_audit(
            prediction_id, "REGENERATE", reviewed_by_user=user_id, latency_ms=result.latency_ms
        )
        return result.probability
