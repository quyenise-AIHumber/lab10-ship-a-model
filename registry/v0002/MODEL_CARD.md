# StationWatch model card — v0002

## Intended use
Predict the chance that a bike-share station runs empty within the next hour.
Help an operations lead prioritize review or possible replenishment; do not
trigger an automatic van dispatch without validated business rules.

## Model
Version: v0002. Stage: released.
Candidate: logistic_C_0.1. Model family: logistic.
Warning threshold: 0.35.
Model SHA-256: `88baea6f297765ce93a378d0e9a7f5e2ed6a8ae5a9ff7782612349305899f204`.

## Data
6,000 synthetic station-hour observations; 3,600 train, 1,200 validation,
1,200 held-out test. Source: unchanged instructor `bike_data.py`.
Training split seed: 42.
Training-data fingerprint: `1682295f967da9593c102e6af3da4d47c875570579da6fb7985091640359ccf0`.
Eight input features; target `runs_empty` (1 = runs empty in next hour).

## Results
Majority-class validation F2: 0.0000.
Selected model validation F2: 0.7189;
recall: 0.7384; missed shortages: 79;
false alarms: 120.
Across seeds [42, 43, 44], validation F2 mean
0.7316, range
0.7189–0.7483.
Test scored once, after selection: F2=0.7268, accuracy=0.8442, recall=0.7417, false negatives=78, false alarms=109.

## Limits
All records are synthetic and do not establish field performance.
No station IDs or real time series are available for station/time holdout tests.
The 0.35 threshold has not been cost-optimized
for van capacity.
False alarms and missed shortages require operational review.
The stored joblib model is a pickle: load ONLY trusted files created by
this project; a checksum detects accidental or unauthorized changes to the
model file but does not make an untrusted pickle safe.
