"""Layer 1: input validation, run before any rule or model is touched."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, time

MAX_COMPLAINT_LENGTH = 500
MAX_LEAD_DAYS = 180
CLINIC_OPEN = time(8, 0)
CLINIC_CLOSE = time(17, 0)
SLOT_MINUTES = 15
REQUIRED_FIELDS = ("patient_id", "provider_id", "date", "start_time", "complaint")

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MARKUP = re.compile(r"<\s*/?\s*(script|iframe|img|svg|object)\b", re.IGNORECASE)


class ValidationError(ValueError):
    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field


@dataclass(frozen=True)
class BookingRequest:
    patient_id: int
    provider_id: int
    date: date
    start_time: time
    complaint: str
    sms_reminder: bool = True
    overbook: bool = False


def sanitize_text(text: str) -> str:
    """Remove control characters and collapse whitespace."""
    return " ".join(_CONTROL_CHARS.sub(" ", text).split())


def _as_int(raw: dict, field: str) -> int:
    value = raw[field]
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValidationError(field, "must be a whole number")
    try:
        number = int(value)
    except ValueError:
        raise ValidationError(field, "must be a whole number") from None
    if number <= 0:
        raise ValidationError(field, "must be positive")
    return number


def _parse_date(raw: dict, today: date) -> date:
    try:
        day = date.fromisoformat(str(raw["date"]))
    except ValueError:
        raise ValidationError("date", "expected YYYY-MM-DD") from None
    if day < today:
        raise ValidationError("date", "cannot book in the past")
    if (day - today).days > MAX_LEAD_DAYS:
        raise ValidationError("date", f"cannot book more than {MAX_LEAD_DAYS} days ahead")
    return day


def _parse_time(raw: dict) -> time:
    try:
        start = time.fromisoformat(str(raw["start_time"]))
    except ValueError:
        raise ValidationError("start_time", "expected HH:MM") from None
    if not CLINIC_OPEN <= start < CLINIC_CLOSE:
        raise ValidationError("start_time", "outside clinic hours 08:00-17:00")
    if start.minute % SLOT_MINUTES or start.second:
        raise ValidationError("start_time", f"must start on a {SLOT_MINUTES}-minute slot")
    return start


def _parse_complaint(raw: dict) -> str:
    complaint = raw["complaint"]
    if not isinstance(complaint, str):
        raise ValidationError("complaint", "must be text")
    if len(complaint) > MAX_COMPLAINT_LENGTH:
        raise ValidationError("complaint", f"longer than {MAX_COMPLAINT_LENGTH} characters")
    if _MARKUP.search(complaint):
        raise ValidationError("complaint", "contains markup that is not allowed")
    cleaned = sanitize_text(complaint)
    if not cleaned:
        raise ValidationError("complaint", "must not be empty")
    return cleaned


def validate_booking(raw: dict, today: date | None = None) -> BookingRequest:
    """Turn an untrusted form/API payload into a BookingRequest or raise ValidationError."""
    today = today or datetime.now().date()
    for field in REQUIRED_FIELDS:
        if field not in raw or raw[field] in (None, ""):
            raise ValidationError(field, "is required")
    return BookingRequest(
        patient_id=_as_int(raw, "patient_id"),
        provider_id=_as_int(raw, "provider_id"),
        date=_parse_date(raw, today),
        start_time=_parse_time(raw),
        complaint=_parse_complaint(raw),
        sms_reminder=bool(raw.get("sms_reminder", True)),
        overbook=bool(raw.get("overbook", False)),
    )
