"""Provider B: the same model served over HTTP (scripts/serve_model.py).

Shows that the model can move out of process with a configuration change
only. Only allow-listed, de-identified fields are ever sent.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from noshow.ai.interface import (
    MalformedPredictionError,
    NoShowPredictor,
    PredictionRequest,
    PredictionResult,
    PredictorAuthError,
    PredictorTimeoutError,
    PredictorUnavailableError,
)


class RemotePredictor(NoShowPredictor):
    provider_name = "remote"

    def __init__(self, url: str, api_key: str, timeout_s: float) -> None:
        self._url = url
        self._api_key = api_key
        self._timeout_s = timeout_s

    def predict(self, request: PredictionRequest) -> PredictionResult:
        body = json.dumps(request.as_features()).encode()
        http_request = urllib.request.Request(
            self._url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", "X-API-Key": self._api_key},
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(http_request, timeout=self._timeout_s) as response:
                payload = response.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                # Never include the key in the message.
                raise PredictorAuthError(
                    f"model service rejected credentials (HTTP {exc.code})"
                ) from None
            raise PredictorUnavailableError(f"model service returned HTTP {exc.code}") from None
        except TimeoutError:
            raise PredictorTimeoutError("model service did not answer in time") from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise PredictorTimeoutError("model service did not answer in time") from None
            raise PredictorUnavailableError(f"model service unreachable: {exc.reason}") from None
        latency = (time.perf_counter() - start) * 1000
        try:
            raw = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise MalformedPredictionError(f"invalid JSON from model service: {exc.msg}") from None
        return PredictionResult.from_raw(raw, self.provider_name, latency)
