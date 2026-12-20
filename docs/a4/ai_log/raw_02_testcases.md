Labels are my judgment of the likely outcome from known no-show risk factors (prior no-shows, long lead time, missing reminders), not observed outcomes. For a real test suite, replace them with actual outcomes or have a domain expert review them.

**Common cases (15)**

| ID | Age | Sex | Lead time (days) | Prev. appts | Prev. no-shows | SMS sent | Hypertension | Diabetes | Alcoholism | Handicap | Expected output |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | 34 | F | 3 | 5 | 0 | Y | N | N | N | N | Will attend |
| C2 | 58 | M | 7 | 12 | 0 | Y | Y | N | N | N | Will attend |
| C3 | 45 | F | 1 | 2 | 0 | N | N | N | N | N | Will attend |
| C4 | 67 | M | 14 | 20 | 1 | Y | Y | Y | N | N | Will attend |
| C5 | 29 | F | 2 | 0 | 0 | Y | N | N | N | N | Will attend |
| C6 | 52 | F | 30 | 1 | 0 | N | N | Y | N | N | Will not attend |
| C7 | 19 | M | 45 | 0 | 0 | N | N | N | N | N | Will not attend |
| C8 | 38 | M | 60 | 2 | 2 | Y | N | N | N | N | Will not attend |
| C9 | 71 | F | 0 | 30 | 0 | Y | Y | Y | N | N | Will attend |
| C10 | 24 | M | 21 | 3 | 2 | N | N | N | Y | N | Will not attend |
| C11 | 61 | F | 5 | 8 | 1 | Y | Y | N | N | Y | Will attend |
| C12 | 33 | M | 28 | 4 | 0 | Y | N | N | N | N | Will attend |
| C13 | 47 | F | 10 | 6 | 3 | N | N | N | N | N | Will not attend |
| C14 | 80 | M | 4 | 15 | 0 | Y | Y | Y | N | Y | Will attend |
| C15 | 16 | F | 35 | 2 | 1 | Y | N | N | N | N | Will not attend |

**Rare cases (10)**

| ID | Age | Sex | Lead time (days) | Prev. appts | Prev. no-shows | SMS sent | Hypertension | Diabetes | Alcoholism | Handicap | Expected output |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 | 103 | F | 2 | 4 | 0 | Y | Y | N | N | N | Will attend |
| R2 | 0 | M | 5 | 0 | 0 | Y | N | N | N | N | Will attend |
| R3 | 40 | M | 365 | 0 | 0 | N | N | N | N | N | Will not attend |
| R4 | 55 | F | 0 | 0 | 0 | N | N | Y | N | Y | Will attend |
| R5 | 44 | M | 180 | 25 | 0 | Y | N | N | N | N | Will attend |
| R6 | 30 | F | 14 | 0 | 0 | N | Y | Y | Y | Y | Will attend |
| R7 | 65 | M | 7 | 40 | 20 | Y | N | N | N | N | Will not attend |
| R8 | 50 | F | 3 | 1 | 1 | Y | N | N | N | N | Will not attend |
| R9 | 22 | M | 90 | 0 | 0 | Y | N | N | Y | N | Will not attend |
| R10 | 78 | F | 1 | 0 | 0 | N | Y | N | N | Y | Will attend |

**Difficult or misleading cases (5)**

| ID | Age | Sex | Lead time (days) | Prev. appts | Prev. no-shows | SMS sent | Hypertension | Diabetes | Alcoholism | Handicap | Expected output |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 | 35 | F | 10 | 60 | 6 | Y | N | N | N | N | Will attend |
| D2 | 20 | M | 0 | 0 | 0 | N | N | N | N | N | Will attend |
| D3 | 70 | F | 90 | 12 | 0 | N | Y | N | N | N | Will attend |
| D4 | 42 | M | 14 | 2 | 0 | Y | N | N | N | N | Will attend |
| D5 | 50 | M | 2 | 10 | 0 | Y | N | N | Y | N | Will attend |

What each difficult case tests:
- **D1:** Six prior no-shows looks alarming, but it is a 10% rate over 60 visits. A model that uses raw counts instead of rates will fail it.
- **D2:** Same-day booking with no history and no reminder can look risky, but the lead time is zero.
- **D3:** A 90-day lead time alone should not outweigh a clean 12-visit history.
- **D4:** Run this case again with Sex set to F. The prediction should not change. If it does, the model is using sex as a proxy.
- **D5:** The alcoholism flag is set but everything else is favorable. The model should not let that one flag decide the outcome.

Two additional notes:
- Invalid inputs such as age -1 or negative lead time don't fit the two-class scheme. They should be tested separately, with the expected behavior being rejection rather than a prediction.
- I treated handicap as a yes/no flag as you specified. If your data stores it as a count (0 to 4, as in the public Kaggle no-show dataset), add cases for the higher values.
