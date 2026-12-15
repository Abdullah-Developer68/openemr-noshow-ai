"""AppointmentService: the booking workflow with the AI step inserted."""
from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from datetime import date

from config.settings import Settings
from noshow.ai.interface import (
    NoShowPredictor,
    PredictionRequest,
    PredictorError,
    PredictorTimeout,
)
from noshow.logging_setup import EventLog
from noshow.data.repository import Repository
from noshow.rules import business_rules, traditional
from noshow.rules.validation import ValidationError, validate_booking
from noshow.services.circuit_breaker import CircuitBreaker
from noshow.services.privacy import text_fingerprint


@dataclass
class BookingOutcome:
    request_id: str
    status: str                 # BOOKED | REJECTED | EMERGENCY_REFERRAL
    appointment_id: int | None = None
    prediction_id: int | None = None
    risk_tier: str | None = None
    source: str | None = None   # AI | RULES
    label: str = ""
    review_status: str | None = None
    overbook_suggested: bool = False
    notice: str = ""
    probability: float | None = None


class AppointmentService:
    def __init__(self, repo: Repository, predictor: NoShowPredictor | None,
                 settings: Settings, log: EventLog,
                 breaker: CircuitBreaker | None = None) -> None:
        self.repo = repo
        self.predictor = predictor
        self.settings = settings
        self.log = log
        self.breaker = breaker or CircuitBreaker(settings.breaker_failures,
                                                 settings.breaker_reset_seconds)
        self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="ai")

    def book(self, raw: dict, today: date | None = None) -> BookingOutcome:
        request_id = uuid.uuid4().hex[:12]
        today = today or date.today()
        try:
            req = validate_booking(raw, today)
        except ValidationError as exc:
            self.log.write("booking_rejected", request_id=request_id, reason=str(exc))
            return BookingOutcome(request_id, "REJECTED", notice=str(exc))
        patient = self.repo.patient(req.patient_id)
        if patient is None:
            self.log.write("booking_rejected", request_id=request_id, reason="unknown patient")
            return BookingOutcome(request_id, "REJECTED", notice="patient_id: unknown patient")
        if self.repo.user(req.provider_id) is None:
            return BookingOutcome(request_id, "REJECTED", notice="provider_id: unknown provider")
        flag = business_rules.find_red_flag(req.complaint)
        if flag:
            self.log.write("emergency_bypass", request_id=request_id, red_flag=flag,
                           complaint_hash=text_fingerprint(req.complaint))
            return BookingOutcome(request_id, "EMERGENCY_REFERRAL", label="Deterministic rule",
                                  notice=f"Red-flag symptom '{flag}': follow emergency protocol. "
                                         "AI was not used.")
        start = req.start_time.strftime("%H:%M")
        overbooks = self.repo.overbooks_in_session(req.provider_id, req.date)
        if self.repo.slot_taken(req.provider_id, req.date, start):
            if not req.overbook:
                return BookingOutcome(request_id, "REJECTED", notice="slot already booked")
            if not business_rules.can_overbook(overbooks, self.settings.max_overbooks_per_session):
                return BookingOutcome(request_id, "REJECTED",
                                      notice="overbooking limit for this session reached")
        appointment_id = self.repo.insert_appointment(
            req.patient_id, req.provider_id, req.date, start, req.complaint,
            req.sms_reminder, overbook=req.overbook)
        # ---- build features ----
        lead_days = (req.date - today).days
        prior, prior_ns = self.repo.attendance_history(req.patient_id, today)
        features = None
        if patient["DOB"] and patient["sex"]:
            dob = date.fromisoformat(patient["DOB"])
            age = req.date.year - dob.year - ((req.date.month, req.date.day) < (dob.month, dob.day))
            features = PredictionRequest(
                age=age, is_female=int(patient["sex"] == "F"), lead_days=lead_days,
                weekday=req.date.weekday(), scholarship=patient["scholarship"],
                hypertension=patient["hypertension"], diabetes=patient["diabetes"],
                alcoholism=patient["alcoholism"], handicap=int(patient["handicap"] > 0),
                sms_received=int(req.sms_reminder and lead_days >= 3),
                prior_appointments=prior, prior_no_shows=prior_ns)
        cold_start = prior == 0
        # ---- AI or fallback ----
        fallback_reason = None
        result = None
        if features is None:
            fallback_reason = "INSUFFICIENT_DATA"
        elif not self.settings.ai_enabled or self.predictor is None:
            fallback_reason = "AI_DISABLED"
        elif not self.breaker.allow_request():
            fallback_reason = "CIRCUIT_OPEN"
        else:
            future = self._pool.submit(self.predictor.predict, features)
            try:
                result = future.result(timeout=self.settings.timeout_ms / 1000)
                self.breaker.record_success()
            except FutureTimeout:
                fallback_reason = PredictorTimeout.reason
                self.breaker.record_failure()
            except PredictorError as exc:
                fallback_reason = exc.reason
                self.breaker.record_failure()
        overbook_suggested = False
        if result is not None:
            tier = business_rules.risk_tier(result.probability, self.settings.review_low,
                                            self.settings.review_high)
            if tier == "MEDIUM":
                review_status = "PENDING_REVIEW"
            else:
                review_status = "ACCEPTED"
            if tier == "HIGH" and not cold_start:
                if business_rules.can_overbook(overbooks, self.settings.max_overbooks_per_session):
                    overbook_suggested = True
                else:
                    self.log.write("rule_blocked_ai_suggestion", request_id=request_id,
                                   rule="max_overbooks_per_session")
            source, label = "AI", f"AI ({result.model_version})"
            probability, confidence = result.probability, result.confidence
            model_version, latency = result.model_version, result.latency_ms
            notice = "Cold-start profile: no attendance history, overbooking disabled." \
                if cold_start else ""
        else:
            tier = "UNKNOWN" if features is None else traditional.traditional_tier(features)
            review_status = "ACCEPTED"
            source, label = "RULES", "Standard method (rules)"
            probability = confidence = None
            model_version, latency = "rules-1.0", None
            notice = "AI assistant unavailable - the standard method was used." \
                if fallback_reason != "INSUFFICIENT_DATA" else \
                "Not enough patient data for a prediction - the standard method was used."
        prediction_id = self.repo.insert_prediction(
            appointment_id, no_show_probability=probability, confidence_score=confidence,
            risk_tier=tier, source=source, model_version=model_version, status=review_status,
            overbook_suggested=int(overbook_suggested), cold_start=int(cold_start),
            fallback_reason=fallback_reason)
        self.repo.add_audit(prediction_id, "AUTO_SCORED", latency_ms=latency,
                            circuit_breaker_state=self.breaker.state)
        self.log.write("ai_decision", request_id=request_id, appointment_id=appointment_id,
                       prediction_id=prediction_id, source=source, model_version=model_version,
                       probability=probability, confidence=confidence, latency_ms=latency,
                       risk_tier=tier, review_status=review_status,
                       fallback_reason=fallback_reason, breaker_state=self.breaker.state,
                       complaint_hash=text_fingerprint(req.complaint))
        return BookingOutcome(request_id, "BOOKED", appointment_id, prediction_id, tier, source,
                              label, review_status, overbook_suggested, notice, probability)
