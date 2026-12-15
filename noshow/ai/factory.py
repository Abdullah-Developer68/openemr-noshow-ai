"""Selects the provider from configuration. The only place that names concrete adapters."""

from __future__ import annotations

from config.settings import Settings
from noshow.ai.interface import NoShowPredictor


def build_predictor(settings: Settings) -> NoShowPredictor:
    if settings.ai_provider == "lightgbm":
        from noshow.ai.lightgbm_adapter import LightGBMPredictor

        return LightGBMPredictor(settings.model_path)
    if settings.ai_provider == "remote":
        from noshow.ai.remote_adapter import RemotePredictor

        return RemotePredictor(
            settings.remote_url, settings.remote_api_key, settings.timeout_ms / 1000
        )
    if settings.ai_provider == "mock":
        from noshow.ai.mock_adapter import MockPredictor

        return MockPredictor()
    raise ValueError(f"unknown AI provider: {settings.ai_provider!r}")
