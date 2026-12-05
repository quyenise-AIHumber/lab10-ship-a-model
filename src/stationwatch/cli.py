"""Run a majority baseline and six validation candidates."""

import argparse
from dataclasses import replace
from time import perf_counter

import pandas as pd

from stationwatch.config import load_config
from stationwatch.data import (
    fingerprint,
    split_station_hours,
)
from stationwatch.tracking import append_run
from stationwatch.train import (
    majority_baseline,
    train_and_validate,
)

CANDIDATES = [
    (
        "logistic_C_0.1",
        {"model_type": "logistic", "logistic_c": 0.1},
    ),
    (
        "logistic_C_1",
        {"model_type": "logistic", "logistic_c": 1.0},
    ),
    (
        "logistic_C_10",
        {"model_type": "logistic", "logistic_c": 10.0},
    ),
    (
        "forest_depth_4",
        {"model_type": "forest", "forest_max_depth": 4},
    ),
    (
        "forest_depth_6",
        {"model_type": "forest", "forest_max_depth": 6},
    ),
    (
        "forest_depth_10",
        {"model_type": "forest", "forest_max_depth": 10},
    ),
]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/base.yaml",
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    base = load_config(args.config)

    parts = split_station_hours(seed=base.seed)

    train = parts["train"]
    val = parts["val"]

    digest = fingerprint(train)

    print(f"Split: train={len(train)} val={len(val)} test={len(parts['test'])}")

    print(
        "Training fingerprint:",
        digest[:16],
    )

    # Keep smoke results separate from full results.
    report_file = "reports/results_smoke.csv" if args.smoke else "reports/results.csv"

    log_folder = f"{base.runs_dir}/smoke" if args.smoke else base.runs_dir

    # Baseline
    start = perf_counter()

    metrics = majority_baseline(
        train,
        val,
    )

    append_run(
        base,
        "majority",
        metrics,
        digest,
        len(train),
        len(val),
        perf_counter() - start,
        runs_dir=log_folder,
        results_file=report_file,
    )

    print(f"majority: F2={metrics['val_f2']:.3f}, recall={metrics['val_recall']:.3f}")

    # Smoke test uses one candidate only.
    candidates = CANDIDATES[:1] if args.smoke else CANDIDATES

    for name, overrides in candidates:
        config = replace(
            base,
            **overrides,
        )

        start = perf_counter()

        _, metrics = train_and_validate(
            config,
            train,
            val,
        )

        append_run(
            config,
            name,
            metrics,
            digest,
            len(train),
            len(val),
            perf_counter() - start,
            runs_dir=log_folder,
            results_file=report_file,
        )

        print(
            f"{name}: "
            f"F2={metrics['val_f2']:.3f}, "
            f"recall={metrics['val_recall']:.3f}, "
            f"false alarms={metrics['val_fp']}"
        )

    table = pd.read_csv(report_file)

    print(
        "\nRecorded validation runs:",
        len(table),
    )

    print(
        table[
            [
                "candidate",
                "val_f2",
                "val_recall",
                "val_precision",
                "val_fp",
            ]
        ].to_string(index=False)
    )

    print("TEST DATA WERE NOT SCORED.")


if __name__ == "__main__":
    main()
