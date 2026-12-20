"""Build the Assignment 4 test set (30 cases) BEFORE any version is run.

    python -m scripts.make_testset            # writes data/a4/testset.csv

Source: the chronological TEST split of the Kaggle no-show data (1-8 June 2016).
No model or threshold is ever fitted on this split, and the cases are chosen
only from patient attributes and the recorded outcome, never from a model score.
The 20 appointments examined one by one in Assignment 3 (results/error_cases.csv)
are excluded, so no case was used as an Assignment 3 test case.

Correct answer for every case: the recorded outcome (column "No-show" in the
dataset). A method's output is right when it flags a patient who did not come
and does not flag a patient who came.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from noshow.ai.features import FEATURES, prepare, time_split
from scripts.train import DATA

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "a4" / "testset.csv"
SEED = 2026

# (category, subgroup, condition on attributes, no-shows wanted, attended wanted)
COMMON = [
    (
        "common",
        "typical adult; lead <= 30 d; at most 1 earlier no-show",
        lambda d: (
            d.age.between(13, 64)
            & (d.alcoholism == 0)
            & (d.handicap == 0)
            & (d.lead_days <= 30)
            & (d.prior_no_shows <= 1)
        ),
        7,
        8,
    ),
]
RARE = [
    ("rare", "age 65 or over", lambda d: d.age >= 65, 2, 2),
    ("rare", "alcoholism recorded", lambda d: d.alcoholism == 1, 1, 1),
    ("rare", "handicap recorded", lambda d: d.handicap == 1, 1, 1),
    ("rare", "booked more than 60 days ahead", lambda d: d.lead_days > 60, 1, 1),
]
# Difficult or misleading: the strongest signal points the wrong way. Same
# definitions as the error groups of Assignment 3 Q4(c), written as attribute
# rules (no model score is used), but different appointments.
DIFFICULT = [
    (
        "difficult",
        "loyal patient (>= 3 visits; 0 no-shows) misses a same-day booking",
        lambda d: (d.lead_days == 0) & (d.prior_appointments >= 3) & (d.prior_no_shows == 0),
        1,
        0,
    ),
    (
        "difficult",
        "patient aged 65+ with no earlier no-show misses",
        lambda d: (d.age >= 65) & (d.prior_no_shows == 0),
        1,
        0,
    ),
    (
        "difficult",
        "child with >= 2 earlier no-shows attends",
        lambda d: (d.age <= 12) & (d.prior_no_shows >= 2),
        0,
        1,
    ),
    (
        "difficult",
        "child; first visit; booked > 30 days ahead; attends",
        lambda d: (d.age <= 12) & (d.lead_days > 30) & (d.prior_appointments == 0),
        0,
        1,
    ),
    (
        "difficult",
        "first-time patient booked 1-3 days ahead misses",
        lambda d: (d.prior_appointments == 0) & d.lead_days.between(1, 3),
        1,
        0,
    ),
]


def candidate_pool() -> pd.DataFrame:
    df, _ = prepare(str(DATA))
    test = time_split(df)["test"]
    used_in_a3 = set(pd.read_csv(ROOT / "results" / "error_cases.csv")["appointment_id"])
    pool = test[~test["appointment_id"].isin(used_in_a3)]
    # The booking workflow sends an SMS only when lead >= 3 days, so a row with an SMS
    # on a shorter lead cannot be replayed through AppointmentService.book().
    replayable = ~((pool["sms_received"] == 1) & (pool["lead_days"] < 3))
    return pool[replayable & (pool["lead_days"] <= 180)]


def main() -> None:
    pool = candidate_pool()
    chosen: list[pd.DataFrame] = []
    taken: set[int] = set()
    for category, subgroup, cond, n_noshow, n_attended in COMMON + RARE + DIFFICULT:
        stratum = pool[cond(pool) & ~pool["appointment_id"].isin(taken)]
        for outcome, n in ((1, n_noshow), (0, n_attended)):
            if n == 0:
                continue
            rows = stratum[stratum["no_show"] == outcome].sample(n=n, random_state=SEED)
            rows = rows.assign(category=category, subgroup=subgroup)
            taken.update(rows["appointment_id"])
            chosen.append(rows)
    out = pd.concat(chosen, ignore_index=True)
    out.insert(0, "case_id", [f"A4-{i:02d}" for i in range(1, len(out) + 1)])
    out["expected"] = out["no_show"].map({1: "NO_SHOW", 0: "ATTENDED"})
    out["appointment_day"] = out["appointment_day"].dt.strftime("%Y-%m-%d")
    cols = ["case_id", "category", "subgroup", "appointment_id", "appointment_day"]
    out = out[cols + FEATURES + ["expected"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(out.groupby(["category", "expected"]).size().to_string())
    print(f"wrote {len(out)} cases to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
