"""Full-scale evaluation: traditional rules vs LightGBM on the same test cases.

    python -m scripts.evaluate --seed 42            # writes results/*.json|csv|png

Everything is computed on the chronological test split (1-8 June 2016).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import time
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from noshow.ai.features import FEATURES, prepare, time_split
from noshow.ai.interface import PredictionRequest
from noshow.ai.lightgbm_adapter import LightGBMPredictor
from noshow.rules.traditional import risk_points, traditional_score
from scripts.train import DATA, train

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
REVIEW_LOW, REVIEW_HIGH = 0.35, 0.65


def rules_scores(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    reqs = [
        PredictionRequest(**{f: int(v) for f, v in zip(FEATURES, row, strict=True)})
        for row in df[FEATURES].to_numpy()
    ]
    score = np.array([traditional_score(r) for r in reqs])
    flag = np.array([risk_points(r) >= 2 for r in reqs]).astype(int)
    return score, flag


def metric_block(y, score, flag) -> dict:
    return {
        "roc_auc": round(roc_auc_score(y, score), 4),
        "pr_auc": round(average_precision_score(y, score), 4),
        "brier": round(brier_score_loss(y, score), 4),
        "flag_rate": round(float(flag.mean()), 4),
        "precision": round(precision_score(y, flag, zero_division=0), 4),
        "recall": round(recall_score(y, flag), 4),
        "f1": round(f1_score(y, flag), 4),
    }


def bootstrap_auc(y, a, b, n=1000, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    auc_a, auc_b, diff = [], [], []
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        if y[s].min() == y[s].max():
            continue
        x, z = roc_auc_score(y[s], a[s]), roc_auc_score(y[s], b[s])
        auc_a.append(x)
        auc_b.append(z)
        diff.append(x - z)

    def ci(v):
        return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]

    return {"ai_auc_95ci": ci(auc_a), "rules_auc_95ci": ci(auc_b), "difference_95ci": ci(diff)}


def groups(test: pd.DataFrame) -> dict[str, pd.Series]:
    lead, age = test["lead_days"], test["age"]
    return {
        "All appointments": lead >= 0,
        "Lead 0 days (same day)": lead == 0,
        "Lead 1-7 days": lead.between(1, 7),
        "Lead 8-30 days": lead.between(8, 30),
        "Lead > 30 days": lead > 30,
        "No attendance history": test["prior_appointments"] == 0,
        "Has attendance history": test["prior_appointments"] > 0,
        "Previous no-show": test["prior_no_shows"] > 0,
        "Age 0-12": age <= 12,
        "Age 13-35": age.between(13, 35),
        "Age 36-64": age.between(36, 64),
        "Age 65+": age >= 65,
        "Rare: alcoholism": test["alcoholism"] == 1,
        "Rare: handicap": test["handicap"] == 1,
    }


def group_table(test, y, ai_p, ai_flag, r_score, r_flag) -> pd.DataFrame:
    rows = []
    for name, mask in groups(test).items():
        m = mask.to_numpy()
        yy = y[m]
        both = yy.min() != yy.max()
        rows.append(
            {
                "group": name,
                "n": int(m.sum()),
                "no_show_rate": round(float(yy.mean()), 3),
                "ai_auc": round(roc_auc_score(yy, ai_p[m]), 3) if both else None,
                "rules_auc": round(roc_auc_score(yy, r_score[m]), 3) if both else None,
                "ai_recall": round(recall_score(yy, ai_flag[m], zero_division=0), 3),
                "rules_recall": round(recall_score(yy, r_flag[m], zero_division=0), 3),
                "ai_flag_rate": round(float(ai_flag[m].mean()), 3),
                "rules_flag_rate": round(float(r_flag[m].mean()), 3),
            }
        )
    return pd.DataFrame(rows)


def latency(model_path: Path, test: pd.DataFrame, n=1000) -> dict:
    predictor = LightGBMPredictor(str(model_path))
    sample = test.sample(n=n, random_state=1)
    reqs = [
        PredictionRequest(**{f: int(v) for f, v in zip(FEATURES, row, strict=True)})
        for row in sample[FEATURES].to_numpy()
    ]
    predictor.predict(reqs[0])  # warm-up
    ai_ms, rule_ms = [], []
    for r in reqs:
        t0 = time.perf_counter()
        predictor.predict(r)
        ai_ms.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        risk_points(r)
        rule_ms.append((time.perf_counter() - t0) * 1000)

    def summary(v):
        return {
            "median_ms": round(statistics.median(v), 3),
            "p95_ms": round(statistics.quantiles(v, n=100)[94], 3),
            "max_ms": round(max(v), 3),
        }

    return {
        "requests": n,
        "ai": summary(ai_ms),
        "rules": summary(rule_ms),
        "model_file_kb": round(model_path.stat().st_size / 1024, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "api_cost": "0 (model runs locally, no paid API)",
    }


def error_cases(test, y, ai_p, r_flag, k=4) -> list[dict]:
    t = test.assign(y=y, p=ai_p, rules_flag=r_flag)
    picks = {
        "Missed: same-day no-show": t[(t.y == 1) & (t.lead_days == 0)].nsmallest(k, "p"),
        "Missed: first-time patient, short lead": t[
            (t.y == 1) & (t.prior_appointments == 0) & (t.lead_days.between(1, 7))
        ].nsmallest(k, "p"),
        "False alarm: long lead but attended": t[(t.y == 0) & (t.lead_days > 30)].nlargest(k, "p"),
        "False alarm: repeat no-show patient attended": t[
            (t.y == 0) & (t.prior_no_shows >= 2)
        ].nlargest(k, "p"),
        "Missed: elderly with history of attending": t[
            (t.y == 1) & (t.age >= 65) & (t.prior_appointments > 0)
        ].nsmallest(k, "p"),
    }
    cols = [
        "appointment_id",
        "age",
        "lead_days",
        "sms_received",
        "prior_appointments",
        "prior_no_shows",
        "p",
        "rules_flag",
        "y",
    ]
    out = []
    for kind, frame in picks.items():
        for rec in frame[cols].to_dict("records"):
            rec["p"] = round(float(rec["p"]), 3)
            out.append({"type": kind, **{c: (int(v) if c != "p" else v) for c, v in rec.items()}})
    counts = {}
    flagged_threshold = REVIEW_LOW
    for kind, mask in {
        "Missed: same-day no-show": (t.y == 1) & (t.lead_days == 0) & (t.p < flagged_threshold),
        "Missed: first-time patient, short lead": (t.y == 1)
        & (t.prior_appointments == 0)
        & t.lead_days.between(1, 7)
        & (t.p < flagged_threshold),
        "False alarm: long lead but attended": (t.y == 0)
        & (t.lead_days > 30)
        & (t.p >= flagged_threshold),
        "False alarm: repeat no-show patient attended": (t.y == 0)
        & (t.prior_no_shows >= 2)
        & (t.p >= flagged_threshold),
        "Missed: elderly with history of attending": (t.y == 1)
        & (t.age >= 65)
        & (t.prior_appointments > 0)
        & (t.p < flagged_threshold),
    }.items():
        counts[kind] = int(mask.sum())
    return out, counts


def plots(y, ai_p, r_score, table: pd.DataFrame, tiers: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig_dir = OUT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=200)
    for name, s, color in [
        ("LightGBM (AI)", ai_p, "#7c3aed"),
        ("Traditional rules", r_score, "#64748b"),
    ]:
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name}  AUC={roc_auc_score(y, s):.3f}")
    ax.plot([0, 1], [0, 1], ls="--", color="#cbd5e1", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title(f"ROC curve on the test split (n={len(y)})")
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "roc_curve.png")
    plt.close(fig)

    t = table[table["ai_auc"].notna()].iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=200)
    pos = np.arange(len(t))
    ax.barh(pos + 0.2, t["ai_auc"], height=0.38, color="#7c3aed", label="LightGBM (AI)")
    ax.barh(pos - 0.2, t["rules_auc"], height=0.38, color="#94a3b8", label="Traditional rules")
    ax.set_yticks(pos, [f"{g} (n={n})" for g, n in zip(t["group"], t["n"], strict=True)])
    ax.axvline(0.5, color="#cbd5e1", ls="--", lw=1)
    ax.set_xlim(0.4, 0.85)
    ax.set_xlabel("ROC-AUC")
    ax.set_title("ROC-AUC by input group (test split)")
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "auc_by_group.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=200)
    names = list(tiers)
    shares = [tiers[n]["share"] * 100 for n in names]
    rates = [tiers[n]["observed_no_show_rate"] * 100 for n in names]
    bars = ax.bar(names, shares, color=["#16a34a", "#d97706", "#dc2626"], width=0.55)
    for b, s, r in zip(bars, shares, rates, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 1,
            f"{s:.1f}% of bookings\nno-show rate {r:.1f}%",
            ha="center",
            fontsize=8,
        )
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of test bookings (%)")
    ax.set_title("Policy tiers (LOW < 0.35 <= MEDIUM <= 0.65 < HIGH)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "policy_tiers.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", default="42,7,123,2024,99")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    df, cleaning = prepare(str(DATA))
    split = time_split(df)
    test = split["test"]
    y = test["no_show"].to_numpy()

    # Pilot (as planned in Assignment 1): 10 % of the training rows.
    pilot_model, pilot_val_auc, pilot_n = train(args.seed, sample_fraction=0.10)
    pilot_auc = roc_auc_score(y, pilot_model.predict_proba(test[FEATURES])[:, 1])

    model, val_auc, n_train = train(args.seed)
    ai_p = model.predict_proba(test[FEATURES])[:, 1]
    ai_flag = (ai_p >= REVIEW_LOW).astype(int)  # MEDIUM or HIGH -> staff action
    r_score, r_flag = rules_scores(test)

    # Workload-matched comparison: AI flags the same number of bookings as the rules.
    k = int(r_flag.sum())
    top_k = np.zeros_like(r_flag)
    top_k[np.argsort(-ai_p)[:k]] = 1

    seed_aucs = {}
    for s in [int(x) for x in args.seeds.split(",")]:
        m, _, _ = train(s)
        seed_aucs[s] = round(roc_auc_score(y, m.predict_proba(test[FEATURES])[:, 1]), 4)

    tiers = {}
    for name, mask in {
        "LOW": ai_p < REVIEW_LOW,
        "MEDIUM": (ai_p >= REVIEW_LOW) & (ai_p <= REVIEW_HIGH),
        "HIGH": ai_p > REVIEW_HIGH,
    }.items():
        tiers[name] = {
            "n": int(mask.sum()),
            "share": round(float(mask.mean()), 4),
            "observed_no_show_rate": round(float(y[mask].mean()), 4) if mask.any() else None,
        }

    table = group_table(test, y, ai_p, ai_flag, r_score, r_flag)
    cases, error_counts = error_cases(test, y, ai_p, r_flag)
    lat = latency(ROOT / "models" / "noshow_lgbm.joblib", test)
    importance = sorted(
        zip(FEATURES, model.booster_.feature_importance("gain"), strict=True), key=lambda t: -t[1]
    )
    gain_total = sum(v for _, v in importance)

    results = {
        "dataset": {
            "source": "Kaggle 'Medical Appointment No Shows' (joniarroba), 110,527 rows",
            "rows_after_cleaning": len(df),
            "removed": cleaning,
            "split": {
                k2: {
                    "rows": len(v),
                    "no_show_rate": round(float(v.no_show.mean()), 4),
                    "from": str(v.appointment_day.min().date()),
                    "to": str(v.appointment_day.max().date()),
                }
                for k2, v in split.items()
            },
        },
        "pilot": {
            "train_rows": pilot_n,
            "validation_auc": round(pilot_val_auc, 4),
            "test_auc": round(pilot_auc, 4),
        },
        "config": {
            "seed": args.seed,
            "model": "LightGBM LGBMClassifier",
            "best_iteration": int(model.best_iteration_),
            "train_rows": n_train,
            "validation_auc": round(val_auc, 4),
            "ai_flag_threshold": REVIEW_LOW,
            "rules_flag": "risk_points >= 2",
        },
        "metrics": {
            "ai": metric_block(y, ai_p, ai_flag),
            "rules": metric_block(y, r_score, r_flag),
            "ai_workload_matched": {
                "flag_rate": round(float(top_k.mean()), 4),
                "precision": round(precision_score(y, top_k), 4),
                "recall": round(recall_score(y, top_k), 4),
                "f1": round(f1_score(y, top_k), 4),
            },
            "always_show_baseline_accuracy": round(float(1 - y.mean()), 4),
        },
        "bootstrap": bootstrap_auc(y, ai_p, r_score),
        "seed_variation": {
            "test_auc_by_seed": seed_aucs,
            "mean": round(statistics.mean(seed_aucs.values()), 4),
            "stdev": round(statistics.stdev(seed_aucs.values()), 4),
        },
        "policy_tiers": tiers,
        "latency_and_resources": lat,
        "feature_importance_gain_share": {f: round(v / gain_total, 3) for f, v in importance},
        "error_case_counts": error_counts,
        "environment": {
            "python": platform.python_version(),
            "lightgbm": lightgbm.__version__,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "cpu_count": os.cpu_count(),
            "machine": platform.machine(),
        },
    }
    (OUT / "evaluation.json").write_text(json.dumps(results, indent=2))
    table.to_csv(OUT / "group_metrics.csv", index=False)
    pd.DataFrame(cases).to_csv(OUT / "error_cases.csv", index=False)
    plots(y, ai_p, r_score, table, tiers)
    print(
        json.dumps(
            {
                k3: results[k3]
                for k3 in ("pilot", "metrics", "bootstrap", "seed_variation", "policy_tiers")
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
