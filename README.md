# OpenEMR No-Show AI: working prototype (CSE325 Assignments 03 and 04)

A working Python prototype of the AI-assisted appointment booking feature designed in
Assignments 1 and 2. It simulates the OpenEMR calendar tables (plus the four `ai_*` tables
from Assignment 2) in SQLite, predicts the chance that a patient will miss an appointment,
and always keeps a non-AI path that works when the AI is off, slow, broken or wrong.

Group members: Saira Ahmed (FA23-BSE-129) and Abdullah (FA23-BSE-137).

## What it does

| Step | Module |
|---|---|
| Validate the booking request (clinic hours, 15-minute slots, date range, unsafe text) | `noshow/rules/validation.py` |
| Red-flag complaint, e.g. "chest pain": emergency referral, AI is **not** called | `noshow/rules/business_rules.py` |
| Slot conflict and overbooking cap (max 2 per session) | `noshow/rules/business_rules.py` |
| No-show risk from the AI provider behind one interface | `noshow/ai/interface.py` + adapters |
| Timeout (300 ms), circuit breaker (5 failures, 60 s), output checks | `noshow/services/booking_service.py`, `circuit_breaker.py` |
| Standard points-based method when the AI is unavailable | `noshow/rules/traditional.py` |
| Review queue for medium-risk results; reviewer/admin roles only | `noshow/services/review_service.py` |
| JSON-lines event log with no names, phone numbers or complaint text | `noshow/logging_setup.py`, `services/privacy.py` |

AI providers (choose with `NOSHOW_AI_PROVIDER`): `lightgbm` (in-process model, default),
`remote` (HTTP model service with an API key read from the environment), `mock` (tests).

## Setup

Python 3.12 is required.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env                       # .env is git-ignored; put real keys only there
python -m scripts.download_data            # public Kaggle no-show dataset, checked by SHA-256
python -m scripts.train                    # writes models/noshow_lgbm.joblib (seed 42)
```

## Run

```bash
bash scripts/demo_run.sh                   # normal, red-flag, invalid and fallback bookings
python -m noshow.cli --help                # book / queue / accept / reject / correct
python -m scripts.serve_model              # optional: the model as a local HTTP service
```

## Test, measure, evaluate

```bash
pytest                                     # fast suite (slow tests skipped)
pytest -m "" --cov=noshow --cov=config     # everything, with coverage
ruff check . && ruff format --check .
radon cc -s -a noshow config && python -m scripts.coupling
python -m scripts.evaluate                 # AI vs standard method on the same test split
```

Saved outputs: `docs/test_reports/` (first and final test runs, demo run),
`docs/lint_reports/` (ruff before/after, complexity and coupling), `results/`
(metrics, per-group results, error cases, figures).

## Data

Medical Appointment No Shows (Brazil, 2016, 110,527 appointments, public on Kaggle).
It is not OpenEMR data and contains no names. The raw CSV is not committed; the download
script fetches it and verifies its checksum. Neighbourhood is not used as a feature.

## Known limits

- The urgency text classifier from Assignment 1 is **not** implemented (no labelled triage
  data). Red-flag keyword rules are used instead.
- A command-line interface stands in for the OpenEMR screens from Assignment 2.
- Test ROC-AUC is 0.729, below the 0.82 target set in Assignment 1. See the report.

## Assignment 4: V2 and the three-version comparison

Tags: `a3-final` is the Assignment 3 submission (V1); `a4-final` is this version (V2).

V2 adds one review threshold per age band (0-12, 13-35, 36-64, 65+), fitted on the
validation split only, because V1 almost never flagged patients aged 65+ (A3 error analysis,
risk R-06). It changes only the LOW/MEDIUM boundary; the HIGH/overbooking boundary is the same.

```bash
python -m scripts.make_testset            # data/a4/testset.csv: 30 new cases (seed 2026)
python -m scripts.calibrate_thresholds    # models/age_thresholds.json (validation split only)
pytest -m "" -v                           # A3 suite + new tests TC-40..TC-59 (tests/a4)
python -m scripts.evaluate_a4             # V0, V1 (exported from tag a3-final), V2 -> results/a4/results.csv
python -m scripts.evaluate_a4_full        # same versions on all 26,450 test-period rows
```

- Plan, pass rule and acceptance criteria (committed before the runs): `docs/a4/evaluation_plan.md`
- Prompts and raw outputs of every AI tool used: `docs/a4/ai_log/`
- Test outputs (regression on V1 and V2, new tests, evaluation runs): `docs/a4/test_reports/`
- Switch V2 off (V1 behaviour): `NOSHOW_AGE_THRESHOLDS_PATH=` (empty)
