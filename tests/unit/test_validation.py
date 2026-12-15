"""Group A - input validation (deterministic)."""

import pytest

from noshow.ai.mock_adapter import MockPredictor
from noshow.rules.validation import ValidationError, validate_booking
from tests.conftest import TODAY, booking


def test_tc01_valid_input_is_accepted():
    req = validate_booking(booking(), TODAY)
    assert req.patient_id == 1001 and req.start_time.strftime("%H:%M") == "10:30"


@pytest.mark.parametrize("field", ["patient_id", "provider_id", "date", "start_time", "complaint"])
def test_tc02_missing_required_field_is_rejected_and_ai_not_called(make_service, field):
    mock = MockPredictor()
    raw = booking()
    del raw[field]
    outcome = make_service(mock).book(raw, TODAY)
    assert outcome.status == "REJECTED"
    assert field in outcome.notice and "required" in outcome.notice
    assert mock.calls == 0


@pytest.mark.parametrize(
    "field,value", [("patient_id", "abc"), ("provider_id", 7.5), ("patient_id", True)]
)
def test_tc03_wrong_data_type_is_rejected_with_message(field, value):
    with pytest.raises(ValidationError) as err:
        validate_booking(booking(**{field: value}), TODAY)
    assert err.value.field == field and "whole number" in str(err.value)


@pytest.mark.parametrize(
    "start,ok",
    [("07:45", False), ("08:00", True), ("16:45", True), ("17:00", False), ("10:10", False)],
)
def test_tc04_out_of_range_time_rejected_boundaries_accepted(start, ok):
    if ok:
        assert validate_booking(booking(start_time=start), TODAY)
    else:
        with pytest.raises(ValidationError):
            validate_booking(booking(start_time=start), TODAY)


@pytest.mark.parametrize("days,ok", [(-1, False), (0, True), (180, True), (181, False)])
def test_tc04_out_of_range_date_rejected_boundaries_accepted(days, ok):
    from datetime import timedelta

    raw = booking(date=(TODAY + timedelta(days=days)).isoformat())
    if ok:
        assert validate_booking(raw, TODAY)
    else:
        with pytest.raises(ValidationError):
            validate_booking(raw, TODAY)


def test_tc05_unsafe_or_oversized_input_is_rejected_or_cleaned(make_service):
    mock = MockPredictor()
    for bad in ["<script>alert(1)</script> headache", "x" * 501]:
        assert make_service(mock).book(booking(complaint=bad), TODAY).status == "REJECTED"
    assert mock.calls == 0
    cleaned = validate_booking(booking(complaint="knee\x00 pain\t\n since  monday"), TODAY)
    assert cleaned.complaint == "knee pain since monday"
