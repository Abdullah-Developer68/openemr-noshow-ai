"""Choose a review_low per age band on the VALIDATION split (risk register R-06).

    python -m scripts.calibrate_thresholds --recall-floor 0.35

For each age band (0-12, 13-35, 36-64, 65+):

    review_low = min(global review_low,
                     highest threshold, rounded down to 2 decimals, whose recall
                     in the band is >= the recall floor)

A booking is flagged (MEDIUM or HIGH) when p >= review_low, the same test the
decision policy uses. Only time_split()["validation"] is scored; the test split
is never read, so the test-set figures in the report stay unbiased.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config.settings import Settings
from noshow.ai.features import prepare, time_split
from noshow.services.age_thresholds import (
    BAND_NAMES,
    CALIBRATION_SPLIT,
    age_band,
    band_definitions,
    load_age_thresholds,
)
from scripts.train import DATA

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "noshow_lgbm.joblib"
DEFAULT_OUT = ROOT / "models" / "age_thresholds.json"
DEFAULT_RECALL_FLOOR = 0.35
GRID_CENTS = range(100, -1, -1)  # 1.00, 0.99, ..., 0.00: two-decimal thresholds, high to low


def highest_threshold(scores_of_no_shows: np.ndarray, recall_floor: float) -> float | None:
    """Highest 2-decimal threshold t with share(no-show scores >= t) >= recall_floor.

    Scanning the 0.01 grid from the top gives the exact threshold rounded down to
    2 decimals, without float rounding surprises. None if the band has no no-shows.
    """
    if scores_of_no_shows.size == 0:
        return None
    for cents in GRID_CENTS:
        threshold = cents / 100
        if float(np.mean(scores_of_no_shows >= threshold)) >= recall_floor:
            return threshold
    return 0.0  # not reached for recall_floor <= 1: at t = 0 every no-show is flagged


def flag_metrics(
    y: np.ndarray, scores: np.ndarray, threshold: float | np.ndarray
) -> dict[str, float | None]:
    """Recall and flag rate when p >= threshold counts as flagged (MEDIUM or HIGH)."""
    flagged = scores >= threshold
    positives = int(y.sum())
    recall = float(flagged[y == 1].sum() / positives) if positives else None
    return {
        "recall": None if recall is None else round(recall, 4),
        "flag_rate": round(float(flagged.mean()), 4) if len(y) else None,
    }


def calibrate_band(
    y: np.ndarray, scores: np.ndarray, global_low: float, recall_floor: float
) -> tuple[float, dict[str, object]]:
    candidate = highest_threshold(scores[y == 1], recall_floor)
    threshold = global_low if candidate is None else min(global_low, candidate)
    chosen = flag_metrics(y, scores, threshold)
    at_global = flag_metrics(y, scores, global_low)
    report: dict[str, object] = {
        "n": len(y),
        "no_shows": int(y.sum()),
        "highest_threshold_meeting_floor": candidate,
        "review_low": threshold,
        "recall": chosen["recall"],
        "flag_rate": chosen["flag_rate"],
        "recall_floor_met": candidate is not None,
        "recall_at_global_review_low": at_global["recall"],
        "flag_rate_at_global_review_low": at_global["flag_rate"],
    }
    return threshold, report


def score_validation(model_path: Path) -> tuple[pd.DataFrame, np.ndarray, dict]:
    bundle = joblib.load(model_path)
    df, _ = prepare(str(DATA))
    validation = time_split(df)[CALIBRATION_SPLIT]  # the test split is never touched
    scores = bundle["model"].predict_proba(validation[bundle["features"]])[:, 1]
    return validation, scores, bundle


def calibrate(
    validation: pd.DataFrame, scores: np.ndarray, global_low: float, recall_floor: float
) -> tuple[dict[str, float], dict[str, dict[str, object]], np.ndarray]:
    bands = validation["age"].map(age_band).to_numpy()
    y = validation["no_show"].to_numpy()
    thresholds: dict[str, float] = {}
    metrics: dict[str, dict[str, object]] = {}
    per_row_low = np.full(len(y), global_low)
    for band in BAND_NAMES:
        mask = bands == band
        thresholds[band], metrics[band] = calibrate_band(
            y[mask], scores[mask], global_low, recall_floor
        )
        per_row_low[mask] = thresholds[band]
    return thresholds, metrics, per_row_low


def build_document(
    args: argparse.Namespace, validation: pd.DataFrame, scores: np.ndarray, bundle: dict
) -> dict[str, object]:
    thresholds, metrics, per_row_low = calibrate(
        validation, scores, args.review_low, args.recall_floor
    )
    y = validation["no_show"].to_numpy()
    days = validation["appointment_day"]
    return {
        "purpose": "Per-age-band review_low (LOW/MEDIUM boundary), risk register R-06",
        "rule": (
            "review_low = min(global_review_low, highest 2-decimal threshold whose "
            "recall in the band is >= recall_floor); review_high is unchanged"
        ),
        "model_version": bundle["model_version"],
        "model_trained_at": bundle.get("trained_at"),
        "split": CALIBRATION_SPLIT,
        "split_dates": {"from": str(days.min().date()), "to": str(days.max().date())},
        "split_rows": len(validation),
        "recall_floor": args.recall_floor,
        "global_review_low": args.review_low,
        "review_high": args.review_high,
        "bands": band_definitions(),
        "thresholds": thresholds,
        "validation_metrics": metrics,
        "validation_overall": {
            "with_band_thresholds": flag_metrics(y, scores, per_row_low),
            "with_global_review_low": flag_metrics(y, scores, args.review_low),
        },
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--recall-floor", type=float, default=DEFAULT_RECALL_FLOOR)
    parser.add_argument("--review-low", type=float, default=settings.review_low)
    parser.add_argument("--review-high", type=float, default=settings.review_high)
    args = parser.parse_args()
    if not 0.0 < args.recall_floor <= 1.0:
        parser.error("--recall-floor must be in (0, 1]")
    if not 0.0 <= args.review_low <= args.review_high <= 1.0:
        parser.error("need 0 <= --review-low <= --review-high <= 1")
    return args


def main() -> None:
    args = parse_args()
    validation, scores, bundle = score_validation(args.model)
    document = build_document(args, validation, scores, bundle)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    load_age_thresholds(str(args.out), args.review_high)  # the service must accept the file
    print(json.dumps({k: document[k] for k in ("thresholds", "validation_metrics")}, indent=2))
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
