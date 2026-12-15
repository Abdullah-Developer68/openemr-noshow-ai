"""Group G - performance, concurrency, secrets and access control."""

import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest

from noshow.ai.lightgbm_adapter import LightGBMPredictor
from noshow.ai.mock_adapter import MockPredictor
from noshow.services.review_service import PermissionDeniedError, ReviewService
from tests.conftest import ROOT, TODAY, booking

SLOTS = [f"{h:02d}:{m:02d}" for h in range(8, 17) for m in (0, 15, 30, 45)]  # 36 per day


def slot(i):
    return (TODAY + timedelta(days=1 + i // len(SLOTS))).isoformat(), SLOTS[i % len(SLOTS)]


@pytest.mark.slow
def test_tc31_response_time_target(make_service, model_path, record_property):
    service = make_service(LightGBMPredictor(model_path))
    timings = []
    for i in range(1000):
        day, start = slot(i)
        t0 = time.perf_counter()
        outcome = service.book(booking(date=day, start_time=start), TODAY)
        timings.append((time.perf_counter() - t0) * 1000)
        assert outcome.source == "AI"
    p95 = statistics.quantiles(timings, n=100)[94]
    record_property("p95_ms", round(p95, 2))
    print(
        f"\nTC-31 booking latency over 1000 requests: median="
        f"{statistics.median(timings):.2f} ms p95={p95:.2f} ms max={max(timings):.2f} ms"
    )
    assert p95 < 300


def test_tc32_concurrent_requests(make_service, repo):
    service = make_service(MockPredictor(0.2, delay_s=0.01))
    with ThreadPoolExecutor(max_workers=25) as pool:
        outcomes = list(
            pool.map(
                lambda i: service.book(booking(date=slot(i)[0], start_time=slot(i)[1]), TODAY),
                range(50),
            )
        )
    assert all(o.status == "BOOKED" for o in outcomes)
    ids = [o.appointment_id for o in outcomes]
    assert len(set(ids)) == 50
    n_pred = repo.conn.execute("SELECT COUNT(*) FROM ai_appointment_predictions").fetchone()[0]
    assert n_pred == 50


def test_tc33_no_secrets_in_repository():
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    files = [f for f in tracked.stdout.split() if not f.endswith((".csv", ".png"))]
    scan = subprocess.run(
        [sys.executable, "-m", "detect_secrets", "scan", *files],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert scan.returncode == 0
    assert '"results": {}' in scan.stdout.replace("\n", "").replace("  ", "")


def test_tc34_access_control_for_review_actions(make_service, repo, log):
    outcome = make_service(MockPredictor(0.5)).book(booking(), TODAY)
    reviews = ReviewService(repo, log)
    with pytest.raises(PermissionDeniedError):
        reviews.queue(user_id=1)  # receptionist
    with pytest.raises(PermissionDeniedError):
        reviews.correct(outcome.prediction_id, user_id=1, tier="LOW", reason="x")
    assert [e["event"] for e in log.events[-2:]] == ["access_denied", "access_denied"]
    assert repo.prediction(outcome.prediction_id)["status"] == "PENDING_REVIEW"
