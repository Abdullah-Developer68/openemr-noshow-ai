"""Supplementary A4 check: V0, V1 and V2 flags on the whole A3 test period (26,450 rows).

    python -m scripts.evaluate_a4_full        # writes results/a4/full_split.json

The 30-case set (scripts/evaluate_a4.py) is the assignment's test set; it is small, so this
script repeats the comparison on every appointment of 1-8 June 2016 with the same model.
V1 and V2 use DecisionPolicy directly (V1 = no age thresholds, which is the A3 logic);
V0 uses the traditional points rule. Nothing here is fitted on the test period.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from noshow.ai.features import FEATURES, prepare, time_split
from noshow.ai.interface import PredictionRequest
from noshow.rules.traditional import risk_points
from noshow.services.age_thresholds import AGE_BANDS, age_band, load_age_thresholds
from noshow.services.decision_policy import DecisionPolicy
from scripts.train import DATA

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "a4" / "full_split.json"
REVIEW_LOW, REVIEW_HIGH = 0.35, 0.65


def block(y: np.ndarray, flag: np.ndarray) -> dict:
    tp = int(((flag == 1) & (y == 1)).sum())
    fp = int(((flag == 1) & (y == 0)).sum())
    pos = int(y.sum())
    return {
        "n": len(y),
        "no_shows": pos,
        "flag_rate": round(float(flag.mean()), 4),
        "recall": round(tp / pos, 4) if pos else None,
        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "pass_rate": round(float((flag == y).mean()), 4),
    }


def main() -> None:
    df, _ = prepare(str(DATA))
    test = time_split(df)["test"]
    bundle = joblib.load(ROOT / "models" / "noshow_lgbm.joblib")
    p = bundle["model"].predict_proba(test[FEATURES])[:, 1]
    version = bundle["model_version"]
    thresholds = load_age_thresholds(str(ROOT / "models" / "age_thresholds.json"), REVIEW_HIGH)
    v1 = DecisionPolicy(REVIEW_LOW, REVIEW_HIGH, 2)
    v2 = DecisionPolicy(REVIEW_LOW, REVIEW_HIGH, 2, thresholds)
    ages = test["age"].to_numpy()
    flag_v1 = (p >= np.array([v1.review_low_for(a, version)[0] for a in ages])).astype(int)
    flag_v2 = (p >= np.array([v2.review_low_for(a, version)[0] for a in ages])).astype(int)
    reqs = (
        PredictionRequest(**{f: int(v) for f, v in zip(FEATURES, row, strict=True)})
        for row in test[FEATURES].to_numpy()
    )
    flag_v0 = np.array([int(risk_points(r) >= 2) for r in reqs])
    high_v1 = int((p > REVIEW_HIGH).sum())
    y = test["no_show"].to_numpy()
    bands = np.array([age_band(a) for a in ages])
    out = {
        "rows": len(test),
        "period": "2016-06-01 to 2016-06-08 (A3 test split)",
        "thresholds": thresholds.review_low if thresholds else None,
        "high_tier_count_v1_and_v2": high_v1,
        "overall": {
            name: block(y, f) for name, f in (("V0", flag_v0), ("V1", flag_v1), ("V2", flag_v2))
        },
        "by_age_band": {
            band: {
                name: block(y[bands == band], f[bands == band])
                for name, f in (("V0", flag_v0), ("V1", flag_v1), ("V2", flag_v2))
            }
            for band, _, _ in AGE_BANDS
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
