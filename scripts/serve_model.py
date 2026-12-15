"""Minimal HTTP model service (provider 'remote'), standard library only.

NOSHOW_REMOTE_API_KEY=... python -m scripts.serve_model --port 8081
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from noshow.ai.interface import PredictionRequest
from noshow.ai.lightgbm_adapter import LightGBMPredictor


def make_handler(predictor: LightGBMPredictor, api_key: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the console quiet
            pass

        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):  # noqa: N802 - name required by http.server
            if not hmac.compare_digest(self.headers.get("X-API-Key", ""), api_key):
                return self._send(401, {"error": "unauthorised"})
            length = int(self.headers.get("Content-Length", 0))
            try:
                features = PredictionRequest(**json.loads(self.rfile.read(length)))
            except (TypeError, ValueError):
                return self._send(422, {"error": "invalid feature payload"})
            return self._send(200, predictor.predict_raw(features))

    return Handler


def serve(port: int, model_path: str, api_key: str) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(
        ("127.0.0.1", port), make_handler(LightGBMPredictor(model_path), api_key)
    )
    return server


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--model", default="models/noshow_lgbm.joblib")
    args = parser.parse_args()
    api_key = os.environ.get("NOSHOW_REMOTE_API_KEY", "")
    if not api_key:
        raise SystemExit("Set NOSHOW_REMOTE_API_KEY in the environment first.")
    print(f"Serving model on http://127.0.0.1:{args.port}/v1/predict")
    serve(args.port, args.model, api_key).serve_forever()


if __name__ == "__main__":
    main()
