"""Provider used by tests and failure injection. Behaviour is fully scripted."""

from __future__ import annotations

import time

from noshow.ai.interface import (
    NoShowPredictor,
    PredictionRequest,
    PredictionResult,
    PredictorError,
)


class MockPredictor(NoShowPredictor):
    provider_name = "mock"

    def __init__(
        self,
        probability: float = 0.2,
        model_version: str = "mock-1.0",
        delay_s: float = 0.0,
        error: PredictorError | None = None,
        raw: object | None = None,
    ) -> None:
        self.probability = probability
        self.model_version = model_version
        self.delay_s = delay_s
        self.error = error
        self.raw = raw
        self.calls = 0
        self.last_request: PredictionRequest | None = None

    def predict(self, request: PredictionRequest) -> PredictionResult:
        self.calls += 1
        self.last_request = request
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        raw = (
            self.raw
            if self.raw is not None
            else {
                "probability": self.probability,
                "model_version": self.model_version,
            }
        )
        return PredictionResult.from_raw(raw, self.provider_name, self.delay_s * 1000)
