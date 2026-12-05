"""Choose a candidate using validation ONLY; repeat on three split seeds."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import pandas as pd

from stationwatch.cli import CANDIDATES
from stationwatch.data import fingerprint, split_station_hours
from stationwatch.tracking import append_run
from stationwatch.train import train_and_validate

METRIC_FIELDS = (
    "val_accuracy",
    "val_precision",
    "val_recall",
    "val_f2",
    "val_tp",
    "val_fp",
    "val_fn",
    "val_tn",
)


def choose_candidate(results, seed, fingerprint_value, threshold):
    """Compare matching validation runs; avoid stale or smoke-test rows.

    Scores within 0.01 F2 are practically close (NOT a significance test).
    Within that band, use fewer false alarms to break the tie.
    """
    subset = results.loc[
        (results["seed"] == seed)
        & (results["fingerprint"] == fingerprint_value)
        & (abs(results["threshold"] - threshold) < 1e-12)
        & (results["train_rows"] == 3600)
        & (results["val_rows"] == 1200)
    ].copy()

    baseline = subset.loc[subset["candidate"] == "majority"]
    if baseline.empty:
        raise ValueError("Missing matching majority baseline")

    candidates = []

    for name, settings in CANDIDATES:
        rows = subset.loc[subset["candidate"] == name]

        if rows.empty:
            raise ValueError(f"Missing matching candidate: {name}")

        # If the CSV has repeated runs, take the latest one.
        row = rows.iloc[-1]

        if row["model_type"] != settings["model_type"]:
            raise ValueError(f"Inconsistent model type for {name}")

        if settings["model_type"] == "logistic":
            if abs(float(row["logistic_c"]) - settings["logistic_c"]) > 1e-12:
                raise ValueError(f"Inconsistent C for {name}")

        elif int(row["forest_max_depth"]) != settings["forest_max_depth"]:
            raise ValueError(f"Inconsistent depth for {name}")

        candidates.append(row)

    best_f2 = max(float(row["val_f2"]) for row in candidates)

    near_ties = [row for row in candidates if best_f2 - float(row["val_f2"]) <= 0.01]

    winner = min(
        near_ties,
        key=lambda row: (
            int(row["val_fp"]),
            -float(row["val_f2"]),
            str(row["candidate"]),
        ),
    )

    settings_by_name = dict(CANDIDATES)

    return {
        "candidate": str(winner["candidate"]),
        "settings": settings_by_name[str(winner["candidate"])],
        "selection_rule": (
            "Maximize validation F2. Treat scores within 0.01 F2 as "
            "practically close; break those ties by fewer false alarms. "
            "0.01 is a policy tolerance, not statistical significance."
        ),
        "near_ties": [str(row["candidate"]) for row in near_ties],
        "validation": {
            key: (
                float(winner[key])
                if key
                not in (
                    "val_tp",
                    "val_fp",
                    "val_fn",
                    "val_tn",
                )
                else int(winner[key])
            )
            for key in METRIC_FIELDS
        },
        "baseline_validation": {
            key: (
                float(baseline.iloc[-1][key])
                if key
                not in (
                    "val_tp",
                    "val_fp",
                    "val_fn",
                    "val_tn",
                )
                else int(baseline.iloc[-1][key])
            )
            for key in METRIC_FIELDS
        },
    }


def seed_summary(repeats):
    """Calculate mean and range over three validation seeds."""

    scores = [float(row["val_f2"]) for row in repeats]

    recalls = [float(row["val_recall"]) for row in repeats]

    return {
        "seeds": [int(row["seed"]) for row in repeats],
        "mean_f2": sum(scores) / len(scores),
        "min_f2": min(scores),
        "max_f2": max(scores),
        "mean_recall": sum(recalls) / len(recalls),
    }


def create_selection(
    base_config,
    results_path="reports/results.csv",
):
    """Choose on validation and repeat selected settings."""

    target = Path("reports/selection.json")

    if target.exists():
        raise FileExistsError("Selection already exists; do not retune after test")

    data = split_station_hours(base_config.seed)

    digest = fingerprint(data["train"])

    results = pd.read_csv(results_path)

    chosen = choose_candidate(
        results,
        base_config.seed,
        digest,
        base_config.warning_threshold,
    )

    chosen_config = replace(
        base_config,
        **chosen["settings"],
    )

    repeat_rows = []

    for seed in range(
        base_config.seed,
        base_config.seed + 3,
    ):
        config = replace(
            chosen_config,
            seed=seed,
        )

        split = split_station_hours(seed)

        split_hash = fingerprint(split["train"])

        start = perf_counter()

        _, metrics = train_and_validate(
            config,
            split["train"],
            split["val"],
        )

        append_run(
            config,
            f"repeat_{chosen['candidate']}_seed{seed}",
            metrics,
            split_hash,
            len(split["train"]),
            len(split["val"]),
            perf_counter() - start,
            runs_dir=config.runs_dir,
            results_file="reports/seed_repeats.csv",
        )

        repeat_rows.append(
            {
                "seed": seed,
                "fingerprint": split_hash,
                **metrics,
            }
        )

    chosen.update(
        {
            "reference_seed": base_config.seed,
            "reference_fingerprint": digest,
            "config": asdict(chosen_config),
            "seed_repeats": repeat_rows,
            "seed_summary": seed_summary(repeat_rows),
        }
    )

    target.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    target.write_text(
        json.dumps(chosen, indent=2),
        encoding="utf-8",
    )

    return chosen
