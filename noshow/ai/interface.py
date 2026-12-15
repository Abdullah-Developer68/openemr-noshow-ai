"""The contract between the booking workflow and any no-show model.

Business modules depend only on this file. A new provider (another model,
a remote service, a mock) implements NoShowPredictor; nothing else changes.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class PredictionRequest:
    """De-identified features. No name, phone, address or free text by design."""

    age: int
    is_female: int
    lead_days: int
    weekday: int
    scholarship: int
    hypertension: int
    diabetes: int
    alcoholism: int
    handicap: int
    sms_received: int
    prior_appointments: int
    prior_no_shows: int

    def as_features(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def field_names(cls) -> list[str]:
        return [f.name for f in fields(cls)]


@dataclass(frozen=True)
class PredictionResult:
    probability: float  # P(no-show)
    confidence: float  # max(p, 1 - p)
    model_version: str
    latency_ms: float
    provider: str

    @classmethod
    def from_raw(cls, raw: object, provider: str, latency_ms: float) -> PredictionResult:
        """Build a result from an untrusted provider response or raise MalformedPredictionError."""
        if not isinstance(raw, dict):
            raise MalformedPredictionError(f"expected an object, got {type(raw).__name__}")
        try:
            probability = float(raw["probability"])
            version = str(raw["model_version"])
        except (KeyError, TypeError, ValueError) as exc:
            raise MalformedPredictionError(f"missing or invalid field: {exc}") from exc
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise MalformedPredictionError(f"probability out of range: {probability!r}")
        if not version.strip():
            raise MalformedPredictionError("empty model_version")
        confidence = max(probability, 1.0 - probability)
        return cls(probability, confidence, version, latency_ms, provider)


class PredictorError(Exception):
    """Base class: any failure that must send the workflow to the fallback path."""

    reason = "AI_ERROR"


class PredictorUnavailableError(PredictorError):
    reason = "AI_UNAVAILABLE"


class PredictorTimeoutError(PredictorError):
    reason = "AI_TIMEOUT"


class MalformedPredictionError(PredictorError):
    reason = "AI_MALFORMED_OUTPUT"


class PredictorAuthError(PredictorError):
    reason = "AI_AUTH_FAILED"


class NoShowPredictor(ABC):
    """Port implemented by every provider (adapter pattern)."""

    provider_name: str = "abstract"

    @abstractmethod
    def predict(self, request: PredictionRequest) -> PredictionResult:
        """Return a validated result or raise a PredictorError subclass."""
