"""Groups D (system) and H - end-to-end runs through the command-line front end."""

import os
import subprocess
import sys
from datetime import date, timedelta

import pytest

from noshow.data.repository import Repository
from tests.conftest import ROOT, seed_small


def run_cli(tmp_path, *args, **env_overrides):
    env = {
        **os.environ,
        "NOSHOW_DB_PATH": str(tmp_path / "db.sqlite3"),
        "NOSHOW_LOG_PATH": str(tmp_path / "events.jsonl"),
        "NOSHOW_MODEL_PATH": str(ROOT / "models" / "noshow_lgbm.joblib"),
        "NOSHOW_AI_PROVIDER": "lightgbm",
        "NOSHOW_AI_ENABLED": "true",
        **env_overrides,
    }
    return subprocess.run(
        [sys.executable, "-m", "noshow.cli", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.fixture
def db(tmp_path, model_path):
    seed_small(Repository(str(tmp_path / "db.sqlite3")))
    return tmp_path


def book_args(time="10:30", patient="1001"):
    day = (date.today() + timedelta(days=12)).isoformat()
    return [
        "book",
        "--patient",
        patient,
        "--provider",
        "7",
        "--date",
        day,
        "--time",
        time,
        "--complaint",
        "follow-up for blood pressure review",
    ]


def test_tc15_complete_operation_from_input_to_result(db):
    out = run_cli(db, *book_args())
    assert out.returncode == 0, out.stderr
    assert "BOOKED" in out.stdout and "[AI (lgbm-noshow-1.0)]" in out.stdout
    assert "No-show risk:" in out.stdout and "p=" in out.stdout
    assert (db / "events.jsonl").read_text().count('"ai_decision"') == 1


def test_tc35_ai_and_rule_results_are_labelled_differently(db):
    ai = run_cli(db, *book_args("10:30"))
    rules = run_cli(db, *book_args("11:00"), NOSHOW_AI_ENABLED="false")
    assert "[AI (lgbm-noshow-1.0)]" in ai.stdout and "p=" in ai.stdout
    assert "[Standard method (rules)]" in rules.stdout and "p=" not in rules.stdout


def test_tc36_fallback_state_is_shown_and_user_can_continue(db):
    out = run_cli(db, *book_args("10:30"), NOSHOW_MODEL_PATH=str(db / "missing.joblib"))
    assert out.returncode == 0 and "BOOKED" in out.stdout
    assert "AI assistant unavailable - the standard method was used." in out.stdout
    again = run_cli(db, *book_args("10:45"))
    assert "BOOKED" in again.stdout


def test_tc37_accept_edit_reject_regenerate(db):
    repo = Repository(str(db / "db.sqlite3"))
    from config.settings import Settings
    from noshow.ai.mock_adapter import MockPredictor
    from noshow.logging_setup import EventLog
    from noshow.services.booking_service import AppointmentService
    from noshow.services.review_service import ReviewService
    from tests.conftest import TODAY, booking

    log = EventLog(None)
    service = AppointmentService(repo, MockPredictor(0.5), Settings(log_path=""), log)
    ids = [
        service.book(booking(start_time=t), TODAY).prediction_id
        for t in ("09:00", "09:15", "09:30", "09:45")
    ]
    assert run_cli(db, "accept", str(ids[0]), "--user", "2").returncode == 0
    assert (
        run_cli(
            db,
            "correct",
            str(ids[1]),
            "--user",
            "2",
            "--tier",
            "LOW",
            "--reason",
            "confirmed by phone",
        ).returncode
        == 0
    )
    assert run_cli(db, "reject", str(ids[2]), "--user", "2", "--reason", "wrong").returncode == 0
    from noshow.ai.interface import PredictionRequest

    feats = PredictionRequest(30, 1, 10, 2, 0, 0, 0, 0, 0, 1, 3, 1)
    new_p = ReviewService(repo, log).regenerate(ids[3], 2, MockPredictor(0.61), feats)
    repo2 = Repository(str(db / "db.sqlite3"))
    statuses = [repo2.prediction(i)["status"] for i in ids]
    assert statuses == ["ACCEPTED_BY_REVIEWER", "CORRECTED", "REJECTED", "PENDING_REVIEW"]
    assert repo2.prediction(ids[2])["overbook_suggested"] == 0  # rejected: not applied
    assert new_p == 0.61 and repo2.prediction(ids[3])["no_show_probability"] == 0.61
