"""Group F - AI-specific behaviour, using the real trained model where relevant."""

from dataclasses import replace

import pytest

from noshow.ai.interface import PredictionRequest
from noshow.ai.lightgbm_adapter import LightGBMPredictor
from noshow.ai.mock_adapter import MockPredictor
from tests.conftest import TODAY, booking

BASE = PredictionRequest(
    age=28,
    is_female=1,
    lead_days=15,
    weekday=1,
    scholarship=0,
    hypertension=0,
    diabetes=0,
    alcoholism=0,
    handicap=0,
    sms_received=1,
    prior_appointments=2,
    prior_no_shows=1,
)


def test_tc26_consistency_across_10_repeated_runs(model_path):
    model = LightGBMPredictor(model_path)
    outputs = {model.predict(BASE).probability for _ in range(10)}
    assert len(outputs) == 1  # allowed variation: none (deterministic model)


def test_tc27_sensitivity_to_small_changes(make_service, model_path):
    service = make_service(LightGBMPredictor(model_path))
    a = service.book(booking(complaint="follow-up for blood pressure review"), TODAY)
    b = service.book(
        booking(start_time="11:00", complaint="Follow up  for blood-pressure reveiw"), TODAY
    )
    assert a.probability == b.probability  # wording is not a model input
    model = LightGBMPredictor(model_path)
    shift = abs(model.predict(replace(BASE, age=29)).probability - model.predict(BASE).probability)
    assert shift < 0.05  # one year of age: small change only


@pytest.mark.parametrize(
    "change",
    [
        dict(age=0),
        dict(age=115),
        dict(lead_days=0),
        dict(lead_days=180),
        dict(prior_appointments=40, prior_no_shows=40),
    ],
)
def test_tc28_boundary_and_rare_inputs(model_path, change):
    p = LightGBMPredictor(model_path).predict(replace(BASE, **change)).probability
    assert 0.0 <= p <= 1.0


@pytest.mark.parametrize("p", [0.35, 0.65])
def test_tc29_confidence_exactly_at_threshold_goes_to_review(make_service, p):
    decisions = set()
    for i in range(10):
        outcome = make_service(MockPredictor(p)).book(
            booking(start_time=f"{9 + i // 4:02d}:{(i % 4) * 15:02d}"), TODAY
        )
        decisions.add((outcome.risk_tier, outcome.review_status))
    assert decisions == {("MEDIUM", "PENDING_REVIEW")}


def test_tc30_not_enough_data_uses_traditional_method(make_service):
    mock = MockPredictor(0.9)
    outcome = make_service(mock).book(booking(patient_id=1003), TODAY)
    assert outcome.status == "BOOKED" and outcome.source == "RULES"
    assert outcome.probability is None and mock.calls == 0
    assert "Not enough patient data" in outcome.notice


def test_cold_start_patient_never_gets_overbook_suggestion(make_service):
    outcome = make_service(MockPredictor(0.9)).book(booking(patient_id=1002), TODAY)
    assert outcome.risk_tier == "HIGH" and not outcome.overbook_suggested
    assert "Cold-start" in outcome.notice
