# StationWatch - Operations Handover

## Purpose and operating version
StationWatch estimates the chance that a bike-share station will run out of bicycles in the following hour. The released version is **v0002** using **logistic_C_0.1**, with a warning threshold of **35%**. To start the local app, set `MODEL_ROOT=registry` and `MODEL_VERSION=v0002`, then run `python -m stationwatch.serve`. The output supports an operations review; it does not authorize automatic van dispatch.

## Why this model was selected
We selected the model using validation F2-score, which emphasizes recall because missing a shortage can be more costly than reviewing a false alarm. The most-common-label baseline achieved **0.0000** validation F2; the selected model achieved **0.7189**, with **0.7384** recall. Candidates within 0.01 F2 were treated as practically close, with fewer false alarms used as a tie-breaker. The near-tie group was: **logistic_C_0.1, forest_depth_4, forest_depth_6, forest_depth_10**. This tolerance is an operational selection rule, not proof of statistical significance.

## Stability and final test
With seeds **42, 43, 44**, mean validation F2 was **0.7316**, spanning **0.7189** to **0.7483**. After selection, the held-out test data were evaluated once. Test accuracy was **0.8442**, F2 was **0.7268**, and recall was **0.7417**. The model missed **78** actual shortages and raised **109** false alarms. Those counts matter for dispatch workload and customer availability; accuracy alone would conceal them.

## Traceability, reproducibility and limits
Experiment settings are stored in `configs/`; run history is in `runs/runs.jsonl`, and the comparison is in `reports/results.csv`. Training-data fingerprint: `1682295f967da9593c102e6af3da4d47c875570579da6fb7985091640359ccf0`. The released registry metadata records the model checksum, software versions and source-code commit. From a fresh clone, install the environment and run `python -m stationwatch.cli` to regenerate the validation sweep; the CSV logger appends rows, so compare candidate metrics with the committed reference.

All observations were synthetic. There are no station identifiers, genuine time-series observations, field dispatch costs or calibration evidence. Performance on future hours and unfamiliar stations is unproven. Before operational use, collect real data, test chronologically, set an intervention policy and monitor missed shortages and false alarms.
