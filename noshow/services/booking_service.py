"""AppointmentService: the OpenEMR booking workflow with the AI step inserted.

Order of operations (Assignment 2, Figure 3):
validate -> red-flag bypass -> slot rules -> save appointment -> features ->
AI (timeout + circuit breaker) or traditional fallback -> decision policy ->
save prediction + audit -> structured log.
"""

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
    PredictionResult,
    PredictorError,
    PredictorTimeoutError,
    PredictorUnavailableError,
)
from noshow.data.repository import Repository
from noshow.logging_setup import EventLog
from noshow.rules import business_rules
from noshow.rules.validation import BookingRequest, ValidationError, validate_booking
from noshow.services.age_thresholds import AgeThresholdError, AgeThresholds, load_age_thresholds
from noshow.services.circuit_breaker import CircuitBreaker
from noshow.services.decision_policy import Decision, DecisionPolicy
from noshow.services.privacy import text_fingerprint


@dataclass
class BookingOutcome:
    request_id: str
    status: str  # BOOKED | REJECTED | EMERGENCY_REFERRAL
    appointment_id: int | None = None
    prediction_id: int | None = None
    risk_tier: str | None = None
    source: str | None = None  # AI | RULES
    label: str = ""
    review_status: str | None = None
    overbook_suggested: bool = False
    notice: str = ""
    probability: float | None = None


class AppointmentService:
    def __init__(
        self,
        repo: Repository,
        predictor: NoShowPredictor | None,
        settings: Settings,
        log: EventLog,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.repo = repo
        self.predictor = predictor
        self.settings = settings
        self.log = log
        self.breaker = breaker or CircuitBreaker(
            settings.breaker_failures, settings.breaker_reset_seconds
        )
        self.policy = DecisionPolicy(
            settings.review_low,
            settings.review_high,
            settings.max_overbooks_per_session,
            self._load_age_thresholds(),
        )
        self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="ai")

    # ------------------------------------------------------------------ public
    def book(self, raw: dict, today: date | None = None) -> BookingOutcome:
        request_id = uuid.uuid4().hex[:12]
        today = today or date.today()
        try:
            req = validate_booking(raw, today)
            patient = self._check_references(req)
        except ValidationError as exc:
            self.log.write("booking_rejected", request_id=request_id, reason=str(exc))
            return BookingOutcome(request_id, "REJECTED", notice=str(exc))

        flag = business_rules.find_red_flag(req.complaint)
        if flag:
            self.log.write(
                "emergency_bypass",
                request_id=request_id,
                red_flag=flag,
                complaint_hash=text_fingerprint(req.complaint),
            )
            return BookingOutcome(
                request_id,
                "EMERGENCY_REFERRAL",
                label="Deterministic rule",
                notice=f"Red-flag symptom '{flag}': follow emergency protocol. AI was not used.",
            )

        overbooks = self.repo.overbooks_in_session(req.provider_id, req.date)
        refusal = self._slot_refusal(req, overbooks)
        if refusal:
            self.log.write("booking_rejected", request_id=request_id, reason=refusal)
            return BookingOutcome(request_id, "REJECTED", notice=refusal)

        appointment_id = self.repo.insert_appointment(
            req.patient_id,
            req.provider_id,
            req.date,
            req.start_time.strftime("%H:%M"),
            req.complaint,
            req.sms_reminder,
            overbook=req.overbook,
        )
        features, cold_start = self._build_features(req, patient, today)
        result, reason = self._predict(features)
        if result is not None:
            age = features.age if features else None
            decision = self.policy.from_ai(result, cold_start, overbooks, age=age)
        else:
            decision = self.policy.from_rules(features, reason)
        if decision.blocked_rule:
            self.log.write(
                "rule_blocked_ai_suggestion", request_id=request_id, rule=decision.blocked_rule
            )
        prediction_id = self._record(
            request_id, appointment_id, decision, result, reason, cold_start, req.complaint
        )
        return BookingOutcome(
            request_id,
            "BOOKED",
            appointment_id,
            prediction_id,
            decision.risk_tier,
            decision.source,
            decision.label,
            decision.review_status,
            decision.overbook_suggested,
            decision.notice,
            result.probability if result else None,
        )

    # ----------------------------------------------------------------- helpers
    def _load_age_thresholds(self) -> AgeThresholds | None:
        """Optional per-age-band review_low (R-06). A bad file never stops booking."""
        try:
            thresholds = load_age_thresholds(
                self.settings.age_thresholds_path, self.settings.review_high
            )
        except AgeThresholdError as exc:
            self.log.write(
                "age_thresholds_rejected",
                reason=str(exc),
                action="using global review_low for all ages",
                review_low=self.settings.review_low,
            )
            return None
        if thresholds is not None:
            self.log.write(
                "age_thresholds_loaded",
                source=thresholds.source,
                model_version=thresholds.model_version,
                thresholds=thresholds.review_low,
            )
        return thresholds

    def _check_references(self, req: BookingRequest):
        patient = self.repo.patient(req.patient_id)
        if patient is None:
            raise ValidationError("patient_id", "unknown patient")
        if self.repo.user(req.provider_id) is None:
            raise ValidationError("provider_id", "unknown provider")
        return patient

    def _slot_refusal(self, req: BookingRequest, overbooks: int) -> str | None:
        taken = self.repo.slot_taken(req.provider_id, req.date, req.start_time.strftime("%H:%M"))
        if taken and not req.overbook:
            return "slot already booked"
        if taken and not business_rules.can_overbook(
            overbooks, self.settings.max_overbooks_per_session
        ):
            return "overbooking limit for this session reached"
        return None

    def _build_features(
        self, req: BookingRequest, patient, today: date
    ) -> tuple[PredictionRequest | None, bool]:
        prior, prior_ns = self.repo.attendance_history(req.patient_id, today)
        if not (patient["DOB"] and patient["sex"]):
            return None, prior == 0
        dob = date.fromisoformat(patient["DOB"])
        age = req.date.year - dob.year - ((req.date.month, req.date.day) < (dob.month, dob.day))
        lead_days = (req.date - today).days
        features = PredictionRequest(
            age=age,
            is_female=int(patient["sex"] == "F"),
            lead_days=lead_days,
            weekday=req.date.weekday(),
            scholarship=patient["scholarship"],
            hypertension=patient["hypertension"],
            diabetes=patient["diabetes"],
            alcoholism=patient["alcoholism"],
            handicap=int(patient["handicap"] > 0),
            sms_received=int(req.sms_reminder and lead_days >= 3),
            prior_appointments=prior,
            prior_no_shows=prior_ns,
        )
        return features, prior == 0

    def _predict(
        self, features: PredictionRequest | None
    ) -> tuple[PredictionResult | None, str | None]:
        if features is None:
            return None, "INSUFFICIENT_DATA"
        if not self.settings.ai_enabled:
            return None, "AI_DISABLED"
        if self.predictor is None:  # enabled, but the provider failed to load (D-04)
            return None, PredictorUnavailableError.reason
        if not self.breaker.allow_request():
            return None, "CIRCUIT_OPEN"
        future = self._pool.submit(self.predictor.predict, features)
        try:
            result = future.result(timeout=self.settings.timeout_ms / 1000)
        except FutureTimeout:
            self.breaker.record_failure()
            return None, PredictorTimeoutError.reason
        except PredictorError as exc:
            self.breaker.record_failure()
            return None, exc.reason
        self.breaker.record_success()
        return result, None

    def _record(
        self,
        request_id: str,
        appointment_id: int,
        decision: Decision,
        result: PredictionResult | None,
        reason: str | None,
        cold_start: bool,
        complaint: str,
    ) -> int:
        probability = result.probability if result else None
        confidence = result.confidence if result else None
        latency = result.latency_ms if result else None
        prediction_id = self.repo.insert_prediction(
            appointment_id,
            no_show_probability=probability,
            confidence_score=confidence,
            risk_tier=decision.risk_tier,
            source=decision.source,
            model_version=decision.model_version,
            status=decision.review_status,
            overbook_suggested=int(decision.overbook_suggested),
            cold_start=int(cold_start),
            fallback_reason=reason,
        )
        state = self.breaker.state
        band_fields: dict[str, object] = (
            {"age_band": decision.age_band, "review_low_used": decision.review_low_used}
            if decision.age_band
            else {}
        )
        self.repo.add_audit(
            prediction_id, "AUTO_SCORED", latency_ms=latency, circuit_breaker_state=state
        )
        self.log.write(
            "ai_decision",
            request_id=request_id,
            appointment_id=appointment_id,
            prediction_id=prediction_id,
            source=decision.source,
            model_version=decision.model_version,
            probability=probability,
            confidence=confidence,
            latency_ms=latency,
            risk_tier=decision.risk_tier,
            review_status=decision.review_status,
            fallback_reason=reason,
            breaker_state=state,
            complaint_hash=text_fingerprint(complaint),
            **band_fields,
        )
        return prediction_id
