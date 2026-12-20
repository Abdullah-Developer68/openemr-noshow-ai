"""Assignment 4: per-age-band review thresholds (TC-40 onward).

Covers noshow/services/age_thresholds.py, DecisionPolicy.review_low_for / from_ai and the
wiring in AppointmentService. Thresholds under test (models/age_thresholds.json,
model_version lgbm-noshow-1.0): 0-12: 0.35, 13-35: 0.35, 36-64: 0.30, 65+: 0.24.
Global review_low is 0.35 and review_high is 0.65.
"""

from __future__ import annotations

import copy
import itertools
import json

import pytest

from noshow.ai.interface import (
    PredictorTimeoutError,
    PredictorUnavailableError,
)
from noshow.ai.mock_adapter import MockPredictor
from noshow.services.age_thresholds import (
    AgeThresholdError,
    age_band,
    load_age_thresholds,
    parse_age_thresholds,
)
from noshow.services.decision_policy import DecisionPolicy
from tests.conftest import BOOK_DAY, ROOT, TODAY, booking

CALIBRATED = "lgbm-noshow-1.0"
THRESHOLD_FILE = str(ROOT / "models" / "age_thresholds.json")
REVIEW_HIGH = 0.65

# On BOOK_DAY (2027-01-14) these patients are exactly 65, 64 and 80 years old.
AGE_65, AGE_64, AGE_80 = 2065, 2064, 2080


@pytest.fixture(autouse=True)
def elderly_patients(repo):
    for pid, dob in ((AGE_65, "1962-01-14"), (AGE_64, "1962-01-15"), (AGE_80, "1946-06-01")):
        repo.add_patient(
            pid=pid, fname="Patient", lname=f"P-{pid}", DOB=dob, sex="F", phone_cell="0300-0000000"
        )


def valid_doc() -> dict:
    with open(THRESHOLD_FILE, encoding="utf-8") as fh:
        return json.load(fh)


def write_doc(tmp_path, doc) -> str:
    path = tmp_path / "age_thresholds.json"
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
    return str(path)


_slot = itertools.count(8)


def book(make_service, pid, probability, model_version=CALIBRATED, **overrides):
    """Book one patient on a fresh time slot so several bookings in a test never collide."""
    predictor = MockPredictor(probability, model_version=model_version)
    service = make_service(predictor, age_thresholds_path=THRESHOLD_FILE, **overrides)
    request = booking(patient_id=pid, start_time=f"{next(_slot) % 9 + 8:02d}:00")
    return service.book(request, TODAY), predictor


def test_tc40_shipped_threshold_file_is_valid_and_has_expected_values():
    """TC-40: the shipped models/age_thresholds.json loads and holds the four calibrated values."""
    loaded = load_age_thresholds(THRESHOLD_FILE, REVIEW_HIGH)
    assert loaded is not None and loaded.model_version == CALIBRATED
    assert loaded.review_low == {"0-12": 0.35, "13-35": 0.35, "36-64": 0.30, "65+": 0.24}


@pytest.mark.parametrize(
    ("age", "band"),
    [(0, "0-12"), (12, "0-12"), (13, "13-35"), (35, "13-35"), (36, "36-64"),
     (64, "36-64"), (65, "65+"), (120, "65+"), (-1, None)],
)  # fmt: skip
def test_tc41_age_band_edges(age, band):
    """TC-41: age_band puts each band edge in the right band (64 -> 36-64, 65 -> 65+,
    -1 -> none)."""
    assert age_band(age) == band


def test_tc42_boundary_age_64_uses_036_64_band_and_age_65_uses_65_plus(make_service):
    """TC-42: boundary 64/65. P=0.27 is LOW for a 64-year-old (0.30) but MEDIUM for a
    65-year-old (0.24)."""
    old, _ = book(make_service, AGE_65, 0.27)
    younger, _ = book(make_service, AGE_64, 0.27)
    assert (old.risk_tier, old.review_status) == ("MEDIUM", "PENDING_REVIEW")
    assert (younger.risk_tier, younger.review_status) == ("LOW", "ACCEPTED")


def test_tc43_probability_exactly_at_65_plus_threshold_is_medium(make_service, repo, log):
    """TC-43: boundary value. P = 0.24 exactly for age 65 is MEDIUM (rule is p <
    review_low => LOW)."""
    outcome, _ = book(make_service, AGE_65, 0.24)
    assert outcome.risk_tier == "MEDIUM" and outcome.review_status == "PENDING_REVIEW"
    event = [e for e in log.events if e["event"] == "ai_decision"][-1]
    assert event["age_band"] == "65+" and event["review_low_used"] == 0.24
    assert repo.prediction(outcome.prediction_id)["risk_tier"] == "MEDIUM"


def test_tc44_probability_just_below_65_plus_threshold_is_low(make_service):
    """TC-44: boundary value. P = 0.2399 for age 65 is still LOW and auto-accepted."""
    outcome, _ = book(make_service, AGE_65, 0.2399)
    assert outcome.risk_tier == "LOW" and outcome.review_status == "ACCEPTED"


def test_tc45_probability_at_036_64_threshold_for_age_64(make_service):
    """TC-45: boundary value. P = 0.30 for age 64 is MEDIUM; P = 0.2999 is LOW."""
    at, _ = book(make_service, AGE_64, 0.30)
    below, _ = book(make_service, AGE_64, 0.2999)
    assert at.risk_tier == "MEDIUM" and below.risk_tier == "LOW"


def test_tc46_review_high_is_not_changed_by_age_band(make_service):
    """TC-46: age band only moves LOW/MEDIUM. P = 0.65 is MEDIUM and 0.66 is HIGH for age 65."""
    mid, _ = book(make_service, AGE_65, 0.65)
    high, _ = book(make_service, AGE_65, 0.66)
    assert mid.risk_tier == "MEDIUM" and mid.overbook_suggested is False
    assert high.risk_tier == "HIGH"


def test_tc47_band_threshold_is_never_higher_than_global_review_low():
    """TC-47: min(global, band) rule. A band value of 0.40 cannot raise review_low above 0.35."""
    doc = valid_doc()
    doc["thresholds"]["0-12"] = 0.40
    policy = DecisionPolicy(0.35, REVIEW_HIGH, 2, parse_age_thresholds(doc, REVIEW_HIGH))
    assert policy.review_low_for(5, CALIBRATED) == (0.35, "0-12")
    assert policy.review_low_for(70, CALIBRATED) == (0.24, "65+")


def test_tc48_other_model_version_falls_back_to_global_threshold(make_service):
    """TC-48: scores from a model other than lgbm-noshow-1.0 must not use the
    calibrated thresholds."""
    outcome, _ = book(make_service, AGE_65, 0.27, model_version="lgbm-noshow-2.0")
    assert outcome.risk_tier == "LOW"  # global 0.35 applies


def test_tc49_missing_age_uses_global_threshold():
    """TC-49: age None (no DOB) has no band, so the global review_low is used and no
    band is reported."""
    loaded = load_age_thresholds(THRESHOLD_FILE, REVIEW_HIGH)
    policy = DecisionPolicy(0.35, REVIEW_HIGH, 2, loaded)
    assert policy.review_low_for(None, CALIBRATED) == (0.35, None)
    assert policy.review_low_for(-3, CALIBRATED) == (0.35, None)


def test_tc50_feature_off_when_no_path_configured(make_service):
    """TC-50: an empty age_thresholds_path switches the feature off; age 65 at P=0.27 stays LOW."""
    service = make_service(MockPredictor(0.27, model_version=CALIBRATED), age_thresholds_path="")
    outcome = service.book(booking(patient_id=AGE_65), TODAY)
    assert service.policy.age_thresholds is None
    assert outcome.risk_tier == "LOW"


def test_tc51_missing_threshold_file_is_rejected_and_booking_continues(make_service, log, tmp_path):
    """TC-51: invalid input. A configured but missing file is logged and the global
    threshold is used."""
    missing = str(tmp_path / "nope.json")
    service = make_service(
        MockPredictor(0.27, model_version=CALIBRATED), age_thresholds_path=missing
    )
    outcome = service.book(booking(patient_id=AGE_65), TODAY)
    assert outcome.status == "BOOKED" and outcome.risk_tier == "LOW"
    rejected = [e for e in log.events if e["event"] == "age_thresholds_rejected"]
    assert len(rejected) == 1 and "file not found" in rejected[0]["reason"]


def _mut(path, value):
    def apply(doc):
        node = doc
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return apply


def _drop(path):
    def apply(doc):
        node = doc
        for key in path[:-1]:
            node = node[key]
        del node[path[-1]]

    return apply


INVALID_DOCS = {
    "not-json": "{this is not json",
    "json-array": "[1, 2, 3]",
    "wrong-split": _mut(["split"], "test"),
    "empty-model-version": _mut(["model_version"], "  "),
    "wrong-bands": _mut(["bands", "65+"], [60, None]),
    "missing-band": _drop(["thresholds", "65+"]),
    "unknown-band": _mut(["thresholds", "90+"], 0.2),
    "string-value": _mut(["thresholds", "65+"], "0.24"),
    "bool-value": _mut(["thresholds", "65+"], True),
    "negative-value": _mut(["thresholds", "65+"], -0.1),
    "above-one": _mut(["thresholds", "65+"], 1.5),
    "above-review-high": _mut(["thresholds", "65+"], 0.70),
    "nan-value": _mut(["thresholds", "65+"], float("nan")),
}


@pytest.mark.parametrize("name", list(INVALID_DOCS))
def test_tc52_invalid_threshold_file_is_rejected(name, tmp_path):
    """TC-52: invalid input. Each malformed or unsafe threshold file raises AgeThresholdError."""
    change = INVALID_DOCS[name]
    doc = change if isinstance(change, str) else copy.deepcopy(valid_doc())
    if not isinstance(change, str):
        change(doc)
    path = write_doc(tmp_path, doc)
    with pytest.raises(AgeThresholdError):
        load_age_thresholds(path, REVIEW_HIGH)


def test_tc53_invalid_threshold_file_does_not_stop_booking_and_uses_global(
    make_service, log, tmp_path
):
    """TC-53: invalid input. A bad 65+ value (0.70 > review_high) is logged and age 65
    uses the global 0.35."""
    doc = valid_doc()
    doc["thresholds"]["65+"] = 0.70
    service = make_service(
        MockPredictor(0.27, model_version=CALIBRATED), age_thresholds_path=write_doc(tmp_path, doc)
    )
    outcome = service.book(booking(patient_id=AGE_65), TODAY)
    assert service.policy.age_thresholds is None
    assert outcome.status == "BOOKED" and outcome.source == "AI" and outcome.risk_tier == "LOW"
    event = next(e for e in log.events if e["event"] == "age_thresholds_rejected")
    assert "above review_high" in event["reason"] and event["review_low"] == 0.35


@pytest.mark.parametrize(
    "raw",
    [
        {"probability": 1.7, "model_version": CALIBRATED},
        {"probability": -0.2, "model_version": CALIBRATED},
        {"probability": float("nan"), "model_version": CALIBRATED},
        {"probability": "high", "model_version": CALIBRATED},
        {"model_version": CALIBRATED},
        {"probability": 0.5, "model_version": ""},
        "not-json",
        [0.5],
    ],
)
def test_tc54_malformed_ai_output_for_age_65_uses_fallback_and_review(make_service, log, raw):
    """TC-54: wrong AI output for a 65+ patient. Rules decide, a human reviews, no
    band is applied."""
    service = make_service(MockPredictor(raw=raw), age_thresholds_path=THRESHOLD_FILE)
    outcome = service.book(booking(patient_id=AGE_65), TODAY)
    assert outcome.status == "BOOKED" and outcome.source == "RULES"
    assert outcome.review_status == "PENDING_REVIEW"
    assert outcome.probability is None and outcome.overbook_suggested is False
    event = log.events[-1]
    assert event["fallback_reason"] == "AI_MALFORMED_OUTPUT" and "age_band" not in event


def test_tc55_ai_timeout_for_age_65_uses_fallback(make_service, repo, log):
    """TC-55: AI failure. A slow model (0.6 s, limit 200 ms) for a 65+ patient gives
    the rules result."""
    mock = MockPredictor(0.9, model_version=CALIBRATED, delay_s=0.6)
    service = make_service(mock, age_thresholds_path=THRESHOLD_FILE, timeout_ms=200)
    outcome = service.book(booking(patient_id=AGE_65), TODAY)
    assert outcome.status == "BOOKED" and outcome.source == "RULES"
    assert outcome.probability is None and "standard method" in outcome.notice
    row = repo.prediction(outcome.prediction_id)
    assert row["source"] == "RULES" and row["fallback_reason"] == "AI_TIMEOUT"
    assert row["no_show_probability"] is None
    assert "age_band" not in log.events[-1]


@pytest.mark.parametrize(
    "error", [PredictorTimeoutError("timeout"), PredictorUnavailableError("down")]
)
def test_tc56_ai_error_for_age_65_uses_fallback_and_is_accepted(make_service, log, error):
    """TC-56: AI failure. A raised timeout/unavailable error for age 65 falls back to
    rules, ACCEPTED."""
    service = make_service(
        MockPredictor(error=error, model_version=CALIBRATED), age_thresholds_path=THRESHOLD_FILE
    )
    outcome = service.book(booking(patient_id=AGE_65), TODAY)
    assert outcome.source == "RULES" and outcome.review_status == "ACCEPTED"
    assert log.events[-1]["fallback_reason"] == error.reason


def test_tc57_ai_disabled_for_age_65_ignores_age_thresholds(make_service):
    """TC-57: with the AI flag off, a 65+ patient uses rules only and the predictor is
    not called."""
    outcome, mock = book(make_service, AGE_65, 0.27, ai_enabled=False)
    assert outcome.source == "RULES" and mock.calls == 0


def test_tc58_age_is_computed_on_appointment_date_and_sent_to_model(make_service):
    """TC-58: age comes from DOB on the booking date (65 on 2027-01-14, 64 the day
    before the birthday)."""
    _, mock65 = book(make_service, AGE_65, 0.27)
    _, mock64 = book(make_service, AGE_64, 0.27)
    assert BOOK_DAY.isoformat() == "2027-01-14"
    assert mock65.last_request.age == 65 and mock64.last_request.age == 64


def test_tc59_age_band_is_stored_in_audit_log_only_when_used(make_service, log):
    """TC-59: the ai_decision log carries age_band and review_low_used for a banded
    decision only."""
    book(make_service, AGE_80, 0.30)
    banded = log.events[-1]
    assert banded["age_band"] == "65+" and banded["review_low_used"] == 0.24
    book(make_service, AGE_80, 0.30, model_version="other-1.0")
    assert "age_band" not in log.events[-1]
