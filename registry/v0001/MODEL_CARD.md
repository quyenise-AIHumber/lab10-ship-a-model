# StationWatch model card — v0001

## Intended use
Predict the chance that a bike-share station runs empty within the next hour.
Help an operations lead prioritize review or possible replenishment; do not
trigger an automatic van dispatch without validated business rules.

## Model
Version: v0001. Stage: validation_only.
Candidate: forest_depth_4. Model family: forest.
Warning threshold: 0.35.
Model SHA-256: `68936a0c723df56b43e32ce5a0e60a10858fc5f8dc8bcc7a996a6964e6a351e6`.

## Data
6,000 synthetic station-hour observations; 3,600 train, 1,200 validation,
1,200 held-out test. Source: unchanged instructor `bike_data.py`.
Training split seed: 42.
Training-data fingerprint: `1682295f967da9593c102e6af3da4d47c875570579da6fb7985091640359ccf0`.
Eight input features; target `runs_empty` (1 = runs empty in next hour).

## Results
Majority-class validation F2: 0.0000.
Selected model validation F2: 0.7238;
recall: 0.7550; missed shortages: 74;
false alarms: 139.
Across seeds [42], validation F2 mean
0.7238, range
0.7238–0.7238.
Test data have NOT been evaluated for this validation-only version.

## Limits
All records are synthetic and do not establish field performance.
No station IDs or real time series are available for station/time holdout tests.
The 0.35 threshold has not been cost-optimized
for van capacity.
False alarms and missed shortages require operational review.
The stored joblib model is a pickle: load ONLY trusted files created by
this project; a checksum detects accidental or unauthorized changes to the
model file but does not make an untrusted pickle safe.
