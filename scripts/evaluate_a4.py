"""Assignment 4 evaluation: replay the 30-case test set through AppointmentService.book().

    python -m scripts.evaluate_a4            # writes results/a4/results.csv

Versions
    V0  AI switched off (NOSHOW_AI_ENABLED=false): the traditional rules decide. 1 run.
    V1  the code at git tag a3-final (exported to a temporary folder).     3 runs.
    V2  the current working tree.                                           3 runs.

Every (version, run) executes in its own Python process so that V1 and V2 can both
import a package called "noshow" and every run starts from a freshly loaded model.
Each case gets its own in-memory database holding one patient built from the case
features, so no case can influence another.

A case is "flagged" when the risk tier is MEDIUM or HIGH (V1, V2) or HIGH (V0).
It passes when flagged == (expected == NO_SHOW).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTSET = ROOT / "data" / "a4" / "testset.csv"
OUT = ROOT / "results" / "a4" / "results.csv"
MODEL = ROOT / "models" / "noshow_lgbm.joblib"  # git-ignored: shared by V1 and V2
THRESHOLDS = ROOT / "models" / "age_thresholds.json"  # V2 only; the V1 code never reads it
V1_TAG = "a3-final"
RUNS = {"V0": 1, "V1": 3, "V2": 3}
COLUMNS = [
    "case_id", "category", "version", "run", "risk_tier", "probability",
    "source", "flagged", "expected", "pass", "response_ms",
    "review_status", "overbook_suggested", "fallback_used",
]  # fmt: skip
COMPLAINT = "routine follow-up visit"  # neutral text: must not trigger a red flag
PROVIDER_ID, PATIENT_ID = 7, 1001


# ---------------------------------------------------------------- worker side
def _settings(settings_cls, ai_enabled: bool):
    """Identical settings for every version; only NOSHOW_AI_ENABLED differs (V0)."""
    env = {
        "NOSHOW_AI_ENABLED": "true" if ai_enabled else "false",
        "NOSHOW_AI_PROVIDER": "lightgbm",
        "NOSHOW_MODEL_PATH": str(MODEL),
        "NOSHOW_AI_TIMEOUT_MS": "300",
        "NOSHOW_REVIEW_LOW": "0.35",
        "NOSHOW_REVIEW_HIGH": "0.65",
        "NOSHOW_MAX_OVERBOOKS_PER_SESSION": "2",
        "NOSHOW_BREAKER_FAILURES": "5",
        "NOSHOW_BREAKER_RESET_SECONDS": "60",
        "NOSHOW_DB_PATH": ":memory:",
        "NOSHOW_LOG_PATH": "",
        "NOSHOW_AGE_THRESHOLDS_PATH": str(THRESHOLDS),  # ignored by the V1 Settings class
    }
    return settings_cls.from_env(env)  # explicit env: the local .env is not read


def _seed_case(repo, case: dict, today: date, day: date) -> None:
    """Create one patient whose booking reproduces the case features exactly."""
    age = int(case["age"])
    repo.add_user(PROVIDER_ID, "dr.provider", "provider")
    repo.add_patient(
        pid=PATIENT_ID,
        fname="Patient",
        lname="P-1001",
        DOB=date(day.year - age, 1, 1).isoformat(),  # Jan 1 -> age on `day` is exactly `age`
        sex="F" if int(case["is_female"]) else "M",
        phone_cell="0300-0000000",
        postal_code="00000",
        scholarship=int(case["scholarship"]),
        hypertension=int(case["hypertension"]),
        diabetes=int(case["diabetes"]),
        alcoholism=int(case["alcoholism"]),
        handicap=int(case["handicap"]),
    )
    prior, prior_ns = int(case["prior_appointments"]), int(case["prior_no_shows"])
    for k in range(prior):  # earlier visits with a known outcome, all before `today`
        eid = repo.insert_appointment(
            PATIENT_ID,
            PROVIDER_ID,
            today - timedelta(days=7 * (k + 1)),
            "09:00",
            "follow-up",
            True,
            status="Completed",
        )
        repo.add_feedback(eid, "No-Show" if k < prior_ns else "Arrived")


def worker(version: str, run: int, code_root: Path, out_file: Path) -> None:
    sys.path.insert(0, str(code_root))
    import noshow
    from config.settings import Settings
    from noshow.data.repository import Repository
    from noshow.logging_setup import EventLog
    from noshow.services.booking_service import AppointmentService

    if not Path(noshow.__file__).resolve().is_relative_to(code_root.resolve()):
        raise RuntimeError(f"{version}: imported noshow from {noshow.__file__}, not {code_root}")

    ai_on = version != "V0"
    settings = _settings(Settings, ai_on)
    predictor = None
    if ai_on:
        from noshow.ai.factory import build_predictor
        from noshow.ai.interface import PredictionRequest

        predictor = build_predictor(settings)
        # Warm-up call (not a test case) so the first case does not pay the one-off
        # start-up cost and hit the 300 ms timeout.
        predictor.predict(PredictionRequest(40, 0, 5, 1, 0, 0, 0, 0, 0, 0, 0, 0))

    with TESTSET.open(newline="", encoding="utf-8") as fh:
        cases = list(csv.DictReader(fh))

    rows = []
    for case in cases:
        day = date.fromisoformat(case["appointment_day"])
        today = day - timedelta(days=int(case["lead_days"]))
        assert day.weekday() == int(case["weekday"]), case["case_id"]
        repo = Repository(":memory:")
        _seed_case(repo, case, today, day)
        service = AppointmentService(repo, predictor, settings, EventLog(None))
        raw = {
            "patient_id": PATIENT_ID,
            "provider_id": PROVIDER_ID,
            "date": day.isoformat(),
            "start_time": "10:30",
            "complaint": COMPLAINT,
            "sms_reminder": bool(int(case["sms_received"])),
        }
        t0 = time.perf_counter()
        outcome = service.book(raw, today=today)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        service._pool.shutdown(wait=False)

        tier = outcome.risk_tier or outcome.status  # REJECTED / EMERGENCY_REFERRAL if not booked
        flagged = tier == "HIGH" if version == "V0" else tier in ("MEDIUM", "HIGH")
        expected_flag = case["expected"] == "NO_SHOW"
        rows.append(
            {
                "case_id": case["case_id"],
                "category": case["category"],
                "version": version,
                "run": run,
                "risk_tier": tier,
                "probability": "" if outcome.probability is None else f"{outcome.probability:.6f}",
                "source": outcome.source or "",
                "flagged": flagged,
                "expected": case["expected"],
                "pass": flagged == expected_flag,
                "response_ms": round(elapsed_ms, 3),
                "review_status": outcome.review_status or "",
                "overbook_suggested": outcome.overbook_suggested,
                "fallback_used": ai_on and outcome.source == "RULES",
            }
        )
    out_file.write_text(json.dumps(rows), encoding="utf-8")


# ---------------------------------------------------------------- driver side
def export_tag(tag: str, dest: Path) -> None:
    """Extract the source tree of a git tag (no checkout, working tree untouched)."""
    data = subprocess.run(
        ["git", "archive", "--format=tar", tag], cwd=ROOT, check=True, capture_output=True
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(dest, filter="data")


def run_worker(version: str, run: int, code_root: Path, tmp: Path) -> list[dict]:
    out_file = tmp / f"{version}_{run}.json"
    subprocess.run(
        [
            sys.executable, str(Path(__file__).resolve()), "--worker", version,
            "--run", str(run), "--root", str(code_root), "--out", str(out_file),
        ],
        cwd=ROOT,
        check=True,
    )  # fmt: skip
    return json.loads(out_file.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--run", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.run, args.root, args.out)
        return

    if not MODEL.exists():
        sys.exit(f"trained model missing: {MODEL} (run python -m scripts.train)")
    rows: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        v1_root = tmp / "v1_tree"
        v1_root.mkdir()
        export_tag(V1_TAG, v1_root)
        roots = {"V0": ROOT, "V1": v1_root, "V2": ROOT}
        for version in ("V0", "V1", "V2"):
            for run in range(1, RUNS[version] + 1):
                rows += run_worker(version, run, roots[version], tmp)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {len(rows)} rows to {OUT}")
    for version in ("V0", "V1", "V2"):
        for run in range(1, RUNS[version] + 1):
            sel = [r for r in rows if r["version"] == version and r["run"] == run]
            passed = sum(r["pass"] for r in sel)
            print(f"{version} run {run}: {passed}/{len(sel)} passed")
    expected_source = {"V0": "RULES", "V1": "AI", "V2": "AI"}
    odd = [r for r in rows if r["source"] != expected_source[r["version"]]]
    if odd:
        print(f"WARNING: {len(odd)} rows used an unexpected source (fallback or not booked):")
        for r in odd:
            print(
                f"  {r['version']} run {r['run']} {r['case_id']}: {r['source']!r} {r['risk_tier']}"
            )


if __name__ == "__main__":
    main()
