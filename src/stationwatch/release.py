"""Lab 10 Part 3: select -> pilot -> finalize -> verify."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from stationwatch.cli import CANDIDATES
from stationwatch.config import Config, load_config
from stationwatch.data import (
    features_and_target,
    fingerprint,
    split_station_hours,
)
from stationwatch.registry import (
    list_versions,
    load_version,
    save_version,
)
from stationwatch.selection import create_selection
from stationwatch.train import (
    build_model,
    majority_baseline,
    train_and_validate,
    validation_metrics,
)

SELECTION_FILE = Path("reports/selection.json")
FINAL_FILE = Path("reports/final.json")
TEST_LOCK = Path("reports/test_evaluation.lock")


def read_selection(config):
    """Read and validate the saved selection before release."""

    if not SELECTION_FILE.exists():
        raise FileNotFoundError("Run 'select' before saving versions")

    data = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))

    effective = Config(**data["config"])

    if effective.seed != config.seed:
        raise ValueError("Selection seed differs from current config")

    if effective.warning_threshold != config.warning_threshold:
        raise ValueError("Selection threshold differs from current config")

    split = split_station_hours(effective.seed)

    if fingerprint(split["train"]) != data["reference_fingerprint"]:
        raise ValueError("Training fingerprint differs from selection")

    return data, effective, split


def save_pilot(base_config):
    """Save an alternative validation-only model as v0001."""

    if list_versions(base_config.registry_dir):
        raise FileExistsError("Pilot must be first version; registry not empty")

    selection, _, split = read_selection(base_config)

    all_settings = dict(CANDIDATES)

    pilot_name = (
        "forest_depth_4"
        if selection["candidate"] != "forest_depth_4"
        else "logistic_C_1"
    )

    config = replace(
        base_config,
        **all_settings[pilot_name],
    )

    model, metrics = train_and_validate(
        config,
        split["train"],
        split["val"],
    )

    baseline = majority_baseline(
        split["train"],
        split["val"],
    )

    one_seed_summary = {
        "seeds": [config.seed],
        "mean_f2": metrics["val_f2"],
        "min_f2": metrics["val_f2"],
        "max_f2": metrics["val_f2"],
        "mean_recall": metrics["val_recall"],
    }

    target = save_version(
        model=model,
        config=config,
        candidate=pilot_name,
        stage="validation_only",
        validation_metrics=metrics,
        baseline_validation=baseline,
        seed_summary=one_seed_summary,
        fingerprint_value=selection["reference_fingerprint"],
    )

    print(f"Saved pilot: {target} (NO TEST DATA SCORED)")

    return target


def claim_test_evaluation():
    """Create a persistent write-once guard before test scoring."""

    if FINAL_FILE.exists() or TEST_LOCK.exists():
        raise FileExistsError(
            "Test evaluation already started or completed; "
            "do NOT score held-out test rows again"
        )

    TEST_LOCK.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with TEST_LOCK.open(
        "x",
        encoding="utf-8",
    ) as handle:
        handle.write("Test evaluation claimed; do not repeat test scoring.\n")


def finalize(base_config):
    """Train selected model, score test once, and save v0002."""

    selection, config, split = read_selection(base_config)

    if list_versions(config.registry_dir) != ["v0001"]:
        raise ValueError("Expected only pilot v0001 before finalizing")

    _, pilot_metadata = load_version(
        config.registry_dir,
        "v0001",
    )

    if pilot_metadata["stage"] != "validation_only":
        raise ValueError("Pilot version must be validation-only")

    # Fit the selected model on training data.
    # The held-out test has not been used yet.
    x_train, y_train = features_and_target(split["train"])

    model = build_model(config)

    model.fit(
        x_train,
        y_train,
    )

    # Mark the one-time test evaluation BEFORE scoring.
    claim_test_evaluation()

    x_test, y_test = features_and_target(split["test"])

    index = list(model.classes_).index(1)

    probabilities = model.predict_proba(x_test)[:, index]

    predictions = (probabilities >= config.warning_threshold).astype(int)

    test = {
        name.replace(
            "val_",
            "test_",
            1,
        ): value
        for name, value in validation_metrics(
            y_test,
            predictions,
        ).items()
    }

    saved = save_version(
        model=model,
        config=config,
        candidate=selection["candidate"],
        stage="released",
        validation_metrics=selection["validation"],
        baseline_validation=selection["baseline_validation"],
        seed_summary=selection["seed_summary"],
        fingerprint_value=selection["reference_fingerprint"],
        test_metrics=test,
    )

    if saved.name != "v0002":
        raise RuntimeError("Expected release to be version v0002")

    _, metadata = load_version(
        config.registry_dir,
        "v0002",
    )

    final = {
        "shipped_version": "v0002",
        "candidate": selection["candidate"],
        "selection_rule": selection["selection_rule"],
        "near_ties": selection["near_ties"],
        "baseline_validation": selection["baseline_validation"],
        "validation": selection["validation"],
        "seed_summary": selection["seed_summary"],
        "test": test,
        "data_fingerprint": selection["reference_fingerprint"],
        "model_sha256": metadata["model_sha256"],
        "test_evaluated_once": True,
    }

    with FINAL_FILE.open(
        "x",
        encoding="utf-8",
    ) as handle:
        json.dump(
            final,
            handle,
            indent=2,
        )

    print(f"Saved release: {saved}")

    print(
        "ONE-TIME TEST METRICS:",
        test,
    )

    return final


def main():
    """Command-line interface for Part 3 operations."""

    parser = argparse.ArgumentParser(
        description=("Validation selection and immutable model releases")
    )

    parser.add_argument(
        "action",
        choices=[
            "select",
            "pilot",
            "finalize",
            "verify",
        ],
    )

    parser.add_argument(
        "--config",
        default="configs/base.yaml",
    )

    parser.add_argument(
        "--version",
        default="latest",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    if args.action == "select":
        selection = create_selection(config)

        print(
            "Chosen:",
            selection["candidate"],
        )

        print(
            "Practically close:",
            ", ".join(selection["near_ties"]),
        )

        print(
            "Three-seed F2 summary:",
            selection["seed_summary"],
        )

        print("TEST DATA WERE NOT SCORED")

    elif args.action == "pilot":
        save_pilot(config)

    elif args.action == "finalize":
        finalize(config)

    else:
        _, metadata = load_version(
            config.registry_dir,
            args.version,
        )

        print(
            "Integrity PASS:",
            metadata["version"],
        )

        print(
            "Candidate:",
            metadata["candidate"],
        )

        print(
            "SHA-256:",
            metadata["model_sha256"],
        )


if __name__ == "__main__":
    main()
