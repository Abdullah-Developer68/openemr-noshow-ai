"""Command-line front end standing in for the OpenEMR booking screen.

    python -m noshow.cli book --patient 1001 --provider 7 --date 2027-01-12 \
        --time 10:30 --complaint "follow-up for blood pressure"
    python -m noshow.cli queue --user 2
    python -m noshow.cli accept 5 --user 2
"""

from __future__ import annotations

import argparse
import json

from config.settings import Settings
from noshow.ai.factory import build_predictor
from noshow.ai.interface import PredictorError
from noshow.data.repository import Repository
from noshow.logging_setup import EventLog
from noshow.services.booking_service import AppointmentService
from noshow.services.review_service import PermissionDeniedError, ReviewService


def _service(settings: Settings) -> tuple[AppointmentService, Repository, EventLog]:
    repo = Repository(settings.db_path)
    log = EventLog(settings.log_path)
    try:
        predictor = build_predictor(settings) if settings.ai_enabled else None
    except PredictorError as exc:
        log.write("provider_load_failed", reason=exc.reason)
        predictor = None
    return AppointmentService(repo, predictor, settings, log), repo, log


def render(outcome) -> str:
    lines = [f"Request {outcome.request_id}: {outcome.status}"]
    if outcome.appointment_id:
        lines.append(f"  Appointment #{outcome.appointment_id} saved")
    if outcome.risk_tier:
        prob = f" p={outcome.probability:.2f}" if outcome.probability is not None else ""
        lines.append(f"  No-show risk: {outcome.risk_tier}{prob}   [{outcome.label}]")
        lines.append(f"  Review status: {outcome.review_status}")
    if outcome.overbook_suggested:
        lines.append("  Suggestion: offer this slot for controlled overbooking (needs staff OK)")
    if outcome.notice:
        lines.append(f"  Note: {outcome.notice}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="noshow")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("book")
    b.add_argument("--patient", required=True)
    b.add_argument("--provider", required=True)
    b.add_argument("--date", required=True)
    b.add_argument("--time", required=True)
    b.add_argument("--complaint", required=True)
    b.add_argument("--no-sms", action="store_true")
    q = sub.add_parser("queue")
    q.add_argument("--user", type=int, required=True)
    for name in ("accept", "reject"):
        p = sub.add_parser(name)
        p.add_argument("prediction_id", type=int)
        p.add_argument("--user", type=int, required=True)
        p.add_argument("--reason", default="")
    c = sub.add_parser("correct")
    c.add_argument("prediction_id", type=int)
    c.add_argument("--user", type=int, required=True)
    c.add_argument("--tier", required=True)
    c.add_argument("--reason", required=True)
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    service, repo, log = _service(settings)
    reviews = ReviewService(repo, log)
    try:
        if args.cmd == "book":
            outcome = service.book(
                {
                    "patient_id": args.patient,
                    "provider_id": args.provider,
                    "date": args.date,
                    "start_time": args.time,
                    "complaint": args.complaint,
                    "sms_reminder": not args.no_sms,
                }
            )
            print(render(outcome))
        elif args.cmd == "queue":
            print(json.dumps(reviews.queue(args.user), indent=2))
        elif args.cmd == "accept":
            reviews.accept(args.prediction_id, args.user)
            print(f"Prediction {args.prediction_id} accepted")
        elif args.cmd == "reject":
            reviews.reject(args.prediction_id, args.user, args.reason)
            print(f"Prediction {args.prediction_id} rejected")
        elif args.cmd == "correct":
            reviews.correct(args.prediction_id, args.user, args.tier, args.reason)
            print(f"Prediction {args.prediction_id} corrected to {args.tier}")
    except PermissionDeniedError as exc:
        print(f"Access denied: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
