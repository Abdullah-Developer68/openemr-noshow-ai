"""Group B (unit part) - deterministic business rules and traditional method."""

from noshow.ai.interface import PredictionRequest
from noshow.rules import business_rules, traditional
from noshow.services.circuit_breaker import CircuitBreaker


def features(**kw):
    base = dict(
        age=30,
        is_female=1,
        lead_days=20,
        weekday=2,
        scholarship=0,
        hypertension=0,
        diabetes=0,
        alcoholism=0,
        handicap=0,
        sms_received=1,
        prior_appointments=3,
        prior_no_shows=1,
    )
    base.update(kw)
    return PredictionRequest(**base)


def test_tc06_rules_give_same_output_for_same_input_10_times():
    outputs = {
        (
            traditional.traditional_tier(features()),
            traditional.risk_points(features()),
            business_rules.risk_tier(0.5, 0.35, 0.65),
            business_rules.find_red_flag("sudden chest pain at night"),
        )
        for _ in range(10)
    }
    assert outputs == {("HIGH", 5, "MEDIUM", "chest pain")}


def test_red_flags_detected_case_insensitively():
    assert business_rules.find_red_flag("Patient reports SLURRED SPEECH") == "slurred speech"
    assert business_rules.find_red_flag("mild knee pain for two weeks") is None


def test_traditional_rules_points():
    assert traditional.traditional_tier(features(prior_no_shows=0, lead_days=0, age=60)) == "LOW"
    assert traditional.risk_points(features(prior_no_shows=0, lead_days=5, age=20)) == 2


def test_overbook_cap():
    assert business_rules.can_overbook(1, 2) and not business_rules.can_overbook(2, 2)


def test_circuit_breaker_opens_half_opens_and_closes():
    now = [0.0]
    cb = CircuitBreaker(failure_threshold=3, reset_seconds=60, clock=lambda: now[0])
    for _ in range(3):
        cb.record_failure()
    assert cb.state == "OPEN" and not cb.allow_request()
    now[0] = 61
    assert cb.state == "HALF_OPEN" and cb.allow_request()
    cb.record_failure()
    assert cb.state == "OPEN"
    now[0] = 130
    cb.record_success()
    assert cb.state == "CLOSED"
