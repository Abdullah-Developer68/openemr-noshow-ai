"""Groups B (integration), C and D - workflow, adapter and data integration tests."""

import json

import pytest

from config.settings import Settings
from noshow.ai.factory import build_predictor
from noshow.ai.interface import MalformedPredictionError, PredictionResult
from noshow.ai.mock_adapter import MockPredictor
from noshow.services.review_service import ReviewService
from tests.conftest import TODAY, booking


def test_tc07_ai_suggestion_that_breaks_overbook_cap_is_blocked(make_service, repo, log):
    service = make_service(MockPredictor(0.9), max_overbooks_per_session=0)
    outcome = service.book(booking(), TODAY)
    assert outcome.source == "AI" and outcome.risk_tier == "HIGH"
    assert outcome.overbook_suggested is False
    assert any(e["event"] == "rule_blocked_ai_suggestion" for e in log.events)


def test_tc08_core_workflow_runs_with_ai_flag_off(make_service):
    mock = MockPredictor(0.9)
    outcome = make_service(mock, ai_enabled=False).book(booking(), TODAY)
    assert outcome.status == "BOOKED" and outcome.source == "RULES"
    assert outcome.risk_tier == "HIGH"  # rule: prior no-show + lead time > 3 days
    assert mock.calls == 0


def test_tc09_adapter_returns_standard_result_object():
    result = MockPredictor(0.3).predict(None)
    assert isinstance(result, PredictionResult)
    assert {"probability", "confidence", "model_version", "latency_ms", "provider"} <= set(
        result.__dict__
    )
    assert result.confidence == pytest.approx(0.7)


def test_tc10_provider_swapped_by_configuration_only(repo, log, model_path, fake_server):
    from noshow.services.booking_service import AppointmentService

    server = fake_server(api_key="k-123")
    configs = [
        Settings(ai_provider="lightgbm", model_path=model_path, log_path=""),
        # pragma: allowlist nextline secret
        Settings(ai_provider="remote", remote_url=server.url, remote_api_key="k-123", log_path=""),
        Settings(ai_provider="mock", log_path=""),
    ]
    versions = []
    for i, s in enumerate(configs):
        service = AppointmentService(repo, build_predictor(s), s, log)
        outcome = service.book(booking(start_time=f"1{i}:00"), TODAY)
        assert outcome.source == "AI"
        versions.append(log.events[-1]["model_version"])
    assert versions == ["lgbm-noshow-1.0", "remote-lgbm-1.0", "mock-1.0"]


@pytest.mark.parametrize(
    "raw",
    [
        {},
        "not-json",
        {"probability": 0.2},
        {"model_version": "x"},
        None,
        {"probability": "high", "model_version": "x"},
    ],
)
def test_tc11_malformed_model_response_is_handled(make_service, raw):
    if raw is None:
        with pytest.raises(MalformedPredictionError):
            PredictionResult.from_raw(raw, "mock", 1.0)
        return
    outcome = make_service(MockPredictor(raw=raw)).book(booking(), TODAY)
    assert outcome.status == "BOOKED" and outcome.source == "RULES"


def test_tc12_high_confidence_result_accepted_automatically(make_service):
    outcome = make_service(MockPredictor(0.30)).book(booking(), TODAY)  # confidence 0.70
    assert outcome.review_status == "ACCEPTED" and outcome.risk_tier == "LOW"


def test_tc13_low_confidence_result_goes_to_review_queue(make_service, repo, log):
    outcome = make_service(MockPredictor(0.40)).book(booking(), TODAY)  # confidence 0.60
    assert outcome.review_status == "PENDING_REVIEW"
    queue = ReviewService(repo, log).queue(user_id=2)
    assert [q["prediction_id"] for q in queue] == [outcome.prediction_id]


def test_tc14_timeout_triggers_fallback_and_is_logged(make_service, log):
    outcome = make_service(MockPredictor(0.9, delay_s=0.6), timeout_ms=200).book(booking(), TODAY)
    assert outcome.source == "RULES"
    assert log.events[-1]["fallback_reason"] == "AI_TIMEOUT"


def test_tc16_ai_result_stored_with_metadata(make_service, repo):
    outcome = make_service(MockPredictor(0.25)).book(booking(), TODAY)
    row = repo.prediction(outcome.prediction_id)
    assert row["no_show_probability"] == 0.25 and row["confidence_score"] == 0.75
    assert row["model_version"] == "mock-1.0" and row["created_at"]
    assert row["pc_eid"] == outcome.appointment_id


def test_tc17_logging_is_complete_and_safe(make_service, log):
    make_service(MockPredictor(0.25)).book(booking(), TODAY)
    text = log.path.read_text()
    event = json.loads(text.splitlines()[-1])
    for key in ("request_id", "probability", "confidence", "latency_ms", "model_version"):
        assert key in event
    for secret in ("P-1001", "0300-1234567", "blood pressure", "Patient"):
        assert secret not in text


def test_tc18_review_decisions_saved_as_feedback(make_service, repo, log):
    service = make_service(MockPredictor(0.5))
    a = service.book(booking(), TODAY)
    b = service.book(booking(start_time="11:00"), TODAY)
    reviews = ReviewService(repo, log)
    reviews.accept(a.prediction_id, user_id=2)
    reviews.correct(b.prediction_id, user_id=2, tier="HIGH", reason="patient said may travel")
    audits = repo.conn.execute(
        "SELECT prediction_id, review_action, reviewed_by_user, corrected_tier, "
        "execution_timestamp FROM ai_model_audit_logs WHERE reviewed_by_user IS NOT NULL"
    ).fetchall()
    assert [(r[0], r[1], r[2], r[3]) for r in audits] == [
        (a.prediction_id, "ACCEPT", 2, None),
        (b.prediction_id, "CORRECT", 2, "HIGH"),
    ]
    assert all(r[4] for r in audits)
    assert repo.prediction(b.prediction_id)["risk_tier"] == "HIGH"


def test_tc19_existing_records_unchanged_by_ai_processing(make_service, repo):
    before = {t: repo.table_snapshot(t) for t in ("patient_data", "users", "ai_patient_feedback")}
    events_before = repo.table_snapshot("openemr_postcalendar_events")
    make_service(MockPredictor(0.9)).book(booking(), TODAY)
    after = {t: repo.table_snapshot(t) for t in before}
    assert before == after
    assert repo.table_snapshot("openemr_postcalendar_events")[: len(events_before)] == events_before
