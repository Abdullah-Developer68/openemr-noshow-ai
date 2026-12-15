"""Shared fixtures. The AI provider is mocked unless a test needs the real model."""

from __future__ import annotations

import json
import threading
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from config.settings import Settings
from noshow.ai.mock_adapter import MockPredictor
from noshow.data.repository import Repository
from noshow.logging_setup import EventLog
from noshow.services.booking_service import AppointmentService

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "noshow_lgbm.joblib"
TODAY = date(2027, 1, 4)  # fixed "today" (a Monday) for repeatable tests
BOOK_DAY = TODAY + timedelta(days=10)


def seed_small(repo: Repository) -> None:
    repo.add_user(1, "front.desk", "receptionist")
    repo.add_user(2, "nurse.review", "reviewer")
    repo.add_user(3, "admin", "admin")
    repo.add_user(7, "dr.provider", "provider")
    repo.add_patient(
        pid=1001,
        fname="Patient",
        lname="P-1001",
        DOB="1990-05-01",
        sex="F",
        phone_cell="0300-1234567",
        postal_code="44000",
        hypertension=1,
    )
    repo.add_patient(
        pid=1002,
        fname="Patient",
        lname="P-1002",
        DOB="2001-02-11",
        sex="M",
        phone_cell="0300-7654321",
        postal_code="44000",
    )
    repo.add_patient(
        pid=1003,
        fname="Patient",
        lname="P-1003",
        DOB=None,
        sex=None,
        phone_cell="0300-1111111",
        postal_code="44000",
    )  # incomplete record
    # history for 1001: 3 visits, 1 no-show; 1002 has no history (cold start)
    for k, outcome in enumerate(["Arrived", "No-Show", "Arrived"]):
        eid = repo.insert_appointment(
            1001,
            7,
            TODAY - timedelta(days=30 - k * 7),
            "09:00",
            "follow-up",
            True,
            status="Completed",
        )
        repo.add_feedback(eid, outcome)


def booking(**overrides) -> dict:
    raw = {
        "patient_id": 1001,
        "provider_id": 7,
        "date": BOOK_DAY.isoformat(),
        "start_time": "10:30",
        "complaint": "follow-up for blood pressure review",
    }
    raw.update(overrides)
    return raw


@pytest.fixture
def repo() -> Repository:
    r = Repository(":memory:")
    seed_small(r)
    return r


@pytest.fixture
def log(tmp_path) -> EventLog:
    return EventLog(str(tmp_path / "events.jsonl"))


@pytest.fixture
def settings() -> Settings:
    return Settings(ai_provider="mock", timeout_ms=300, db_path=":memory:", log_path="")


@pytest.fixture
def make_service(repo, log, settings):
    def factory(predictor=None, **setting_overrides):
        s = Settings(**{**settings.__dict__, **setting_overrides})
        p = predictor if predictor is not None else MockPredictor(0.2)
        return AppointmentService(repo, p, s, log)

    return factory


@pytest.fixture
def model_path() -> str:
    if not MODEL_PATH.exists():
        pytest.skip("trained model missing: run python -m scripts.train")
    return str(MODEL_PATH)


class FakeModelServer:
    """Local HTTP server standing in for the remote model service."""

    # pragma: allowlist nextline secret
    def __init__(self, api_key="correct-key", delay_s=0.0, body=None):
        self.api_key, self.delay_s, self.body = api_key, delay_s, body
        self.received: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):  # noqa: N802
                import time

                length = int(self.headers.get("Content-Length", 0))
                outer.received.append(json.loads(self.rfile.read(length)))
                if self.headers.get("X-API-Key") != outer.api_key:
                    self.send_response(401)
                    self.end_headers()
                    return
                time.sleep(outer.delay_s)
                data = (
                    outer.body
                    if outer.body is not None
                    else json.dumps(
                        {"probability": 0.42, "model_version": "remote-lgbm-1.0"}
                    ).encode()
                )
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/predict"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake_server():
    servers = []

    def start(**kw):
        s = FakeModelServer(**kw)
        servers.append(s)
        return s

    yield start
    for s in servers:
        s.close()
