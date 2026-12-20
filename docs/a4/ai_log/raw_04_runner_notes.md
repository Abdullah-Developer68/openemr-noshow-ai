Raw reply text of prompt 04 (Claude Code 2.1.353, model claude-sonnet-5-5). The code block
of the same reply is saved unchanged in raw_04_runner_code.py.

---

The script is below. I haven't saved it into the repo, since you said not to edit files. A copy is at `/tmp/claude-1000/-home-abdullah--t3-scratch-2026-12-20-sqe-assignment3-fa23-bse-137-9c9d8892/0f9deaba-aabc-456b-8821-050c75b606d8/scratchpad/evaluate_a4.py`. I couldn't run the V1 and V2 AI runs here: the system `python3` has no `lightgbm` or `pandas`, and the repo has no `.venv`. I did run V0 through `book()` using a patched copy (`ROOT` set to the repo), with these results:
- V0 gave 30 rows, all with source RULES, and 15 of 30 passed.
- The `a3-final` export from `git archive` extracts cleanly and loads under the same worker code.
- `git status` was unchanged.

Save it as `scripts/evaluate_a4.py` and run `python -m scripts.evaluate_a4` from the repo root, inside the project's virtualenv.

[code block: see raw_04_runner_code.py]

**How it works**
- **Building each case:** `testset.csv` holds features, not patients. For each case the script creates a fresh in-memory `Repository` with one patient and calls `book()` with `today = appointment_day - lead_days`.
  - The date of birth is 1 January of (booking year minus age), so the age comes out exact.
  - Sex, scholarship, hypertension, diabetes, alcoholism and handicap are copied across.
  - `prior_appointments` earlier visits are added, the first `prior_no_shows` marked No-Show and the rest Arrived.
  - `sms_reminder` equals `sms_received`. I checked all 30 rows: weekday matches the date, SMS is never set with a lead under 3 days, and no-shows never exceed prior appointments.
- **Versions:** V0 uses `NOSHOW_AI_ENABLED=false` with no predictor, so `book()` takes the traditional-rules path. V1 is exported with `git archive a3-final` into a temp folder, so your working tree is untouched. V2 is the working tree.
- **Isolation:** each version and run is its own subprocess. A check confirms `noshow` was imported from the intended tree.
- **Settings:** `Settings.from_env` gets an explicit dict, so `.env` is ignored and all versions use identical values, with a 300 ms timeout. Only the AI flag differs for V0.
- **Output:** `results/a4/results.csv` has 210 rows (30 for V0 plus 90 each for V1 and V2) with your 11 columns. `response_ms` times only the `book()` call. A booking that isn't completed (rejected or emergency) is recorded in `risk_tier` and counts as not flagged. The script prints the pass count per run and warns if any row didn't use the expected source (AI for V1 and V2, RULES for V0).

**Things you should know**
- **V1 and V2 code is identical:** `git diff a3-final` touches only `data/a4/testset.csv`, `docs/a4/evaluation_plan.md` and `scripts/make_testset.py`, and nothing under `noshow/` or `config/`. Unless you change the V2 code before running, V1 and V2 will give identical flags and probabilities, and only timing will differ.
- **Same model file for both:** `models/noshow_lgbm.joblib` is git-ignored, so the tag can't supply its own copy. V1 and V2 both load the local one.
- **Warm-up call:** each AI run makes one unrecorded prediction before the 30 cases, so the first case doesn't hit the 300 ms timeout and fall back to rules. Remove it if you want cold-start latency included.
