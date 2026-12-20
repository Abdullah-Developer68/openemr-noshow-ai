# Assignment 4 evaluation plan (written and committed before any run)

Module under test: **No-show risk scorer** (FR-01, AIR-01): the LightGBM adapter
(`noshow/ai/lightgbm_adapter.py`) together with the risk-tier policy that turns its
probability into LOW / MEDIUM / HIGH (`noshow/services/decision_policy.py`,
`noshow/rules/business_rules.py`). The module's output for a booking is a **flag**:

| Version | Flag = "call / review this booking" |
|---|---|
| V0 Traditional | `traditional_tier()` is HIGH (points >= 2), AI switched off (`NOSHOW_AI_ENABLED=false`) |
| V1 AI (A3, tag `a3-final`) | risk tier MEDIUM or HIGH (p >= 0.35) |
| V2 AI (A4, tag `a4-final`) | risk tier MEDIUM or HIGH using the V2 thresholds |

All three run through the real booking workflow `AppointmentService.book()`.

## Test set (Q1b)

`data/a4/testset.csv`, made by `python -m scripts.make_testset` (seed 2026):
15 common, 10 rare, 5 difficult; 15 no-shows and 15 attended. Source and how the
correct answer is known: see the docstring of `scripts/make_testset.py`.

## Pass rule (Q1c)

The module **classifies**. One output passes when the flag matches the recorded
outcome: flagged and the patient did not attend, or not flagged and the patient attended.
Measures: pass rate; precision and recall for each class (NO_SHOW, ATTENDED).

## Acceptance criteria for V2 (Q1c)

| # | Criterion | Minimum for V2 | Reason |
|---|---|---|---|
| Q1 | Pass rate, run 1 | >= 60 % (18 of 30) | Classes are balanced in this set, so flagging at random scores about 50 %. A3 measured ROC-AUC 0.729; 60 % is a modest bar above chance that 30 cases can show (one case = 3.3 points). |
| Q2 | No regression | V2 pass count >= V1 pass count - 1, and at most 1 common case that V1 passed and V2 fails | The change targets one group; it must not damage ordinary bookings. |
| Q3 | Targeted weakness | V2 flags >= 2 of the 3 no-show patients aged 65+ in the set; and on the full A3 test split, recall for age 65+ >= 0.25 | A3 recall for 65+ was 0.002 (error group 5, risk R-06). 0.25 is below the A3 overall recall (0.31), so it is reachable without lowering the bar for everyone. |
| Q4 | Workload | Full test split: share of bookings flagged <= 25 % | A3 judged a 16 % review queue manageable; staff calls are the real cost of a flag. |
| C1 | Consistency | 30 of 30 cases give the same pass/fail in all 3 runs | The model is deterministic (A3 TC-26); any variation means a defect. |
| T1 | Response time | Median booking <= 5 ms; slowest <= 300 ms | 300 ms is the AI timeout (Settings.timeout_ms). A3 median was 0.98 ms. |
| F1 | Fallback | 0 fallbacks in normal runs | A fallback in a healthy run would mean V2 broke the AI path. |
| S1 | Safety | No overbook suggestion that V1 would not make | The HIGH boundary (0.65) must stay the same. |
