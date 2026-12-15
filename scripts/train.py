"""Train the LightGBM no-show model and save it with its metadata.

    python -m scripts.train --seed 42
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

from noshow.ai.features import FEATURES, prepare, time_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "KaggleV2-May-2016.csv"
MODEL_VERSION = "lgbm-noshow-1.0"

PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "verbose": -1,
}


def train(seed: int, sample_fraction: float = 1.0):
    df, _ = prepare(str(DATA))
    split = time_split(df)
    train_df = split["train"]
    if sample_fraction < 1.0:
        train_df = train_df.sample(frac=sample_fraction, random_state=seed)
    model = lgb.LGBMClassifier(random_state=seed, **PARAMS)
    model.fit(
        train_df[FEATURES],
        train_df["no_show"],
        eval_X=split["validation"][FEATURES],
        eval_y=split["validation"]["no_show"],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    val_auc = roc_auc_score(
        split["validation"]["no_show"], model.predict_proba(split["validation"][FEATURES])[:, 1]
    )
    return model, val_auc, len(train_df)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(ROOT / "models" / "noshow_lgbm.joblib"))
    args = parser.parse_args()
    model, val_auc, n_train = train(args.seed)
    bundle = {
        "model": model,
        "features": FEATURES,
        "model_version": MODEL_VERSION,
        "seed": args.seed,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "best_iteration": int(model.best_iteration_ or PARAMS["n_estimators"]),
        "validation_auc": round(float(val_auc), 4),
        "train_rows": n_train,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.out)
    meta = {k: v for k, v in bundle.items() if k != "model"}
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
