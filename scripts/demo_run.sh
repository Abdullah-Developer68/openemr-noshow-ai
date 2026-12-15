#!/usr/bin/env bash
# One complete run of the real booking operation, from input to stored result.
# Usage: bash scripts/demo_run.sh   (after setup steps in README.md)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
export NOSHOW_DB_PATH=data/demo.sqlite3 NOSHOW_LOG_PATH=logs/demo_events.jsonl
rm -f "$NOSHOW_DB_PATH" "$NOSHOW_LOG_PATH"
$PY -m scripts.seed_demo_db --db "$NOSHOW_DB_PATH" --patients 60
DAY=$($PY -c "import datetime as d; print(d.date.today() + d.timedelta(days=12))")
echo "== 1. Normal booking (AI enabled, provider=lightgbm)"
$PY -m noshow.cli book --patient 1001 --provider 7 --date "$DAY" --time 10:30 \
    --complaint "Follow-up for blood pressure medication"
echo "== 2. Red-flag complaint (AI bypassed by deterministic rule)"
$PY -m noshow.cli book --patient 1002 --provider 7 --date "$DAY" --time 10:45 \
    --complaint "Sudden chest pain and shortness of breath since morning"
echo "== 3. Invalid input (rejected before the AI is called)"
$PY -m noshow.cli book --patient 1003 --provider 7 --date "$DAY" --time 18:00 \
    --complaint "Routine check-up"
echo "== 4. Same booking with the model file missing (fallback path)"
NOSHOW_MODEL_PATH=models/missing.joblib $PY -m noshow.cli book --patient 1004 --provider 7 \
    --date "$DAY" --time 11:00 --complaint "Routine check-up"
echo "== 5. Event log written for this run"
cat "$NOSHOW_LOG_PATH"
