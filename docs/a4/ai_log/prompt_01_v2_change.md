You are working in the Python repository at /home/abdullah/Desktop/TODO/TRA/Assignment-03/openemr-noshow-ai (a prototype of an AI no-show predictor for the OpenEMR appointment scheduler). Read noshow/rules/business_rules.py, noshow/services/decision_policy.py, noshow/services/booking_service.py, config/settings.py, noshow/ai/features.py and scripts/train.py before you answer.

Weakness recorded in our Assignment 3 error analysis (Table 19, group 5 "Missed: elderly with history of attending") and risk register (R-06): with one global review threshold (review_low = 0.35) the LightGBM model almost never flags patients aged 65 and over. Their recall was 0.002 on the test split and 0.000 on the validation split, because their scores sit around 0.18 to 0.26.

Write the code for this change:

1. A script scripts/calibrate_thresholds.py that loads the trained model bundle (models/noshow_lgbm.joblib), scores the VALIDATION split only (time_split()["validation"]), and for each age band 0-12, 13-35, 36-64 and 65+ chooses review_low = min(global review_low, the highest threshold whose recall in that band is >= a recall floor (default 0.35)). Round the threshold down to 2 decimals. Save the result to models/age_thresholds.json with the bands, thresholds, recall floor, the validation recall and flag rate per band, the model_version and the split used. It must never read the test split.

2. Make the decision policy use the band threshold for the LOW/MEDIUM boundary when the patient's age is known. review_high (0.65, the HIGH/overbooking boundary) must not change. The threshold file is optional: if NOSHOW_AGE_THRESHOLDS_PATH is empty or the file is missing, behaviour must be exactly as before. An invalid file (threshold outside 0-1, threshold above review_high, missing band, bad JSON) must be rejected when it is loaded with a clear error; the service must then use the global threshold and log that it did, and must never fail a booking because of it.

3. Follow the existing ruff rules (line length 100, PEP 8 names, McCabe complexity <= 10) and use type hints. Do not change the public interface in noshow/ai/interface.py.

Reply with the complete new or changed files as code blocks and a short explanation. Do not edit any files yourself.
