"""Provider A: the trained LightGBM model, loaded in-process."""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import pandas as pd

from noshow.ai.interface import (
    NoShowPredictor,
    PredictionRequest,
    PredictionResult,
    PredictorUnavailableError,
)


class LightGBMPredictor(NoShowPredictor):
    provider_name = "lightgbm"

    def __init__(self, model_path: str) -> None:
        path = Path(model_path)
        if not path.exists():
            raise PredictorUnavailableError(f"model file not found: {path.name}")
        bundle = joblib.load(path)
        self._model = bundle["model"]
        self._features: list[str] = bundle["features"]
        self.model_version: str = bundle["model_version"]

    def predict_raw(self, request: PredictionRequest) -> dict[str, object]:
        row = pd.DataFrame([request.as_features()], columns=self._features)
        probability = float(self._model.predict_proba(row)[0, 1])
        return {"probability": probability, "model_version": self.model_version}

    def predict(self, request: PredictionRequest) -> PredictionResult:
        start = time.perf_counter()
        raw = self.predict_raw(request)
        latency = (time.perf_counter() - start) * 1000
        return PredictionResult.from_raw(raw, self.provider_name, latency)
