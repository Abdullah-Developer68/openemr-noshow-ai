"""Group E - failure injection: each fault is caused on purpose."""

import json
import socket

from config.settings import Settings
from noshow.ai.factory import build_predictor
from noshow.ai.interface import PredictorUnavailableError
from noshow.ai.mock_adapter import MockPredictor
from noshow.ai.remote_adapter import RemotePredictor
from noshow.services.booking_service import AppointmentService
from noshow.services.privacy import scrub_payload
from tests.conftest import TODAY, booking


def closed_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_tc20_model_service_unavailable(repo, log):
    s = Settings(
        ai_provider="remote",
        remote_url=f"http://127.0.0.1:{closed_port()}/v1/predict",
        remote_api_key="k",
        log_path="",
    )
    service = AppointmentService(repo, build_predictor(s), s, log)
    first = service.book(booking(), TODAY)
    assert first.status == "BOOKED" and first.source == "RULES"
    assert "standard method" in first.notice
    assert log.events[-1]["fallback_reason"] == "AI_UNAVAILABLE"
    second = service.book(booking(start_time="11:00"), TODAY)  # system stays usable
    assert second.status == "BOOKED"


def test_tc20_missing_model_file_is_reported_as_unavailable(tmp_path):
    try:
        build_predictor(Settings(ai_provider="lightgbm", model_path=str(tmp_path / "x.joblib")))
    except PredictorUnavailableError as exc:
        assert "model file not found" in str(exc)
    else:
        raise AssertionError("expected PredictorUnavailableError")


def test_tc21_slow_remote_response_exceeds_latency_limit(repo, log, fake_server):
    server = fake_server(api_key="k", delay_s=1.0)
    s = Settings(
        ai_provider="remote", remote_url=server.url, remote_api_key="k", timeout_ms=250, log_path=""
    )
    outcome = AppointmentService(repo, build_predictor(s), s, log).book(booking(), TODAY)
    assert outcome.source == "RULES"
    assert log.events[-1]["fallback_reason"] == "AI_TIMEOUT"


def test_tc22_incomplete_input_sent_directly_to_service(make_service, log):
    mock = MockPredictor()
    outcome = make_service(mock).book({"patient_id": 1001, "provider_id": 7}, TODAY)
    assert outcome.status == "REJECTED" and mock.calls == 0
    assert log.events[-1]["event"] == "booking_rejected"


def test_tc23_output_with_impossible_value_is_blocked_and_flagged(make_service, log):
    outcome = make_service(MockPredictor(raw={"probability": 1.7, "model_version": "m"})).book(
        booking(), TODAY
    )
    assert outcome.source == "RULES"
    assert log.events[-1]["fallback_reason"] == "AI_MALFORMED_OUTPUT"
    assert outcome.review_status == "PENDING_REVIEW"  # flagged for a human


def test_tc24_sensitive_fields_never_reach_external_service(repo, log, fake_server):
    server = fake_server(api_key="k")
    s = Settings(ai_provider="remote", remote_url=server.url, remote_api_key="k", log_path="")
    AppointmentService(repo, build_predictor(s), s, log).book(booking(), TODAY)
    sent = server.received[-1]
    assert set(sent) == {
        "age",
        "is_female",
        "lead_days",
        "weekday",
        "scholarship",
        "hypertension",
        "diabetes",
        "alcoholism",
        "handicap",
        "sms_received",
        "prior_appointments",
        "prior_no_shows",
    }
    assert "P-1001" not in json.dumps(sent) and "0300" not in json.dumps(sent)
    clean, removed = scrub_payload({**sent, "fname": "Patient", "phone_cell": "0300-1234567"})
    assert removed == ["fname", "phone_cell"] and "fname" not in clean


def test_tc25_invalid_api_key_is_handled_and_not_leaked(repo, log, fake_server, tmp_path):
    from noshow.logging_setup import EventLog

    file_log = EventLog(str(tmp_path / "ev.jsonl"))
    server = fake_server(api_key="correct-key")
    # pragma: allowlist nextline secret
    secret = "sk-wrong-SECRET-9f8e7d"  # deliberately wrong dummy key
    s = Settings(ai_provider="remote", remote_url=server.url, remote_api_key=secret, log_path="")
    outcome = AppointmentService(repo, RemotePredictor(server.url, secret, 0.3), s, file_log).book(
        booking(), TODAY
    )
    assert outcome.source == "RULES"
    assert file_log.events[-1]["fallback_reason"] == "AI_AUTH_FAILED"
    assert secret not in (tmp_path / "ev.jsonl").read_text()
    assert secret not in repr(s)


def test_tc25b_provider_failed_to_load_is_reported_as_unavailable(repo, log, settings):
    """D-04 (found in the demo run): a missing model file was logged as AI_DISABLED."""
    service = AppointmentService(repo, None, settings, log)
    outcome = service.book(booking(), TODAY)
    assert outcome.status == "BOOKED"
    assert log.events[-1]["fallback_reason"] == "AI_UNAVAILABLE"


def test_tc25c_switched_off_ai_is_reported_as_disabled(repo, log, settings):
    off = Settings(**{**settings.__dict__, "ai_enabled": False})
    service = AppointmentService(repo, None, off, log)
    service.book(booking(), TODAY)
    assert log.events[-1]["fallback_reason"] == "AI_DISABLED"
