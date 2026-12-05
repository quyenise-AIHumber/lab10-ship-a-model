"""Write a truthful model card directly from saved metadata."""


def model_card(metadata):
    """Render headings and measured numbers, never invented performance."""

    version = metadata["version"]
    config = metadata["config"]
    val = metadata["validation_metrics"]
    baseline = metadata["baseline_validation"]
    stability = metadata["seed_summary"]
    test = metadata.get("test_metrics")

    test_text = (
        "Test data have NOT been evaluated for this validation-only version."
        if test is None
        else (
            "Test scored once, after selection: "
            f"F2={test['test_f2']:.4f}, "
            f"accuracy={test['test_accuracy']:.4f}, "
            f"recall={test['test_recall']:.4f}, "
            f"false negatives={test['test_fn']}, "
            f"false alarms={test['test_fp']}."
        )
    )

    return f"""# StationWatch model card — {version}

## Intended use
Predict the chance that a bike-share station runs empty within the next hour.
Help an operations lead prioritize review or possible replenishment; do not
trigger an automatic van dispatch without validated business rules.

## Model
Version: {version}. Stage: {metadata["stage"]}.
Candidate: {metadata["candidate"]}. Model family: {config["model_type"]}.
Warning threshold: {config["warning_threshold"]:.2f}.
Model SHA-256: `{metadata["model_sha256"]}`.

## Data
6,000 synthetic station-hour observations; 3,600 train, 1,200 validation,
1,200 held-out test. Source: unchanged instructor `bike_data.py`.
Training split seed: {config["seed"]}.
Training-data fingerprint: `{metadata["data_fingerprint"]}`.
Eight input features; target `runs_empty` (1 = runs empty in next hour).

## Results
Majority-class validation F2: {baseline["val_f2"]:.4f}.
Selected model validation F2: {val["val_f2"]:.4f};
recall: {val["val_recall"]:.4f}; missed shortages: {val["val_fn"]};
false alarms: {val["val_fp"]}.
Across seeds {stability["seeds"]}, validation F2 mean
{stability["mean_f2"]:.4f}, range
{stability["min_f2"]:.4f}–{stability["max_f2"]:.4f}.
{test_text}

## Limits
All records are synthetic and do not establish field performance.
No station IDs or real time series are available for station/time holdout tests.
The {config["warning_threshold"]:.2f} threshold has not been cost-optimized
for van capacity.
False alarms and missed shortages require operational review.
The stored joblib model is a pickle: load ONLY trusted files created by
this project; a checksum detects accidental or unauthorized changes to the
model file but does not make an untrusted pickle safe.
"""
