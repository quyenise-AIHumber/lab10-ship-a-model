"""Fast tests for validation selection, versioning and integrity."""

import json
from dataclasses import replace

import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from stationwatch.cli import CANDIDATES
from stationwatch.config import Config
from stationwatch.registry import (
    list_versions,
    load_version,
    save_version,
)
from stationwatch.release import claim_test_evaluation
from stationwatch.selection import (
    choose_candidate,
    seed_summary,
)


def demo_model():
    """Small model for fast automated tests."""

    return DummyClassifier(strategy="most_frequent").fit(
        [[0], [1], [2]],
        [0, 1, 0],
    )


def demo_metrics():
    """Example validation metrics for test fixtures."""

    return {
        "val_accuracy": 0.75,
        "val_precision": 0.5,
        "val_recall": 0.6,
        "val_f2": 0.576923,
        "val_tp": 6,
        "val_fp": 6,
        "val_fn": 4,
        "val_tn": 24,
    }


def demo_summary():
    """Example three-seed summary for test fixtures."""

    return {
        "seeds": [42, 43, 44],
        "mean_f2": 0.6,
        "min_f2": 0.58,
        "max_f2": 0.62,
        "mean_recall": 0.63,
    }


def save_demo(root, stage="validation_only"):
    """Save a small disposable model version."""

    return save_version(
        model=demo_model(),
        config=replace(
            Config(),
            registry_dir=str(root),
        ),
        candidate="logistic_C_1",
        stage=stage,
        validation_metrics=demo_metrics(),
        baseline_validation={
            **demo_metrics(),
            "val_f2": 0,
        },
        seed_summary=demo_summary(),
        fingerprint_value="abc123",
    )


# -----------------------------------------------------
# TEST 1: Two saves create two distinct versions.
# -----------------------------------------------------


def test_two_versions_and_latest(tmp_path):
    first = save_demo(tmp_path)

    first_bytes = (first / "model.joblib").read_bytes()

    second = save_demo(
        tmp_path,
        "released",
    )

    assert [
        first.name,
        second.name,
    ] == [
        "v0001",
        "v0002",
    ]

    assert (first / "model.joblib").read_bytes() == first_bytes

    assert list_versions(tmp_path) == [
        "v0001",
        "v0002",
    ]

    _, info = load_version(
        tmp_path,
        "latest",
    )

    assert info["version"] == "v0002"


# -----------------------------------------------------
# TEST 2: Loaded model gives the same prediction.
# -----------------------------------------------------


def test_loaded_model_predicts_same(tmp_path):
    save_demo(tmp_path)

    loaded, _ = load_version(
        tmp_path,
        "v0001",
    )

    assert loaded.predict([[3]]).tolist() == demo_model().predict([[3]]).tolist()


# -----------------------------------------------------
# TEST 3: Corrupted model must be refused.
# -----------------------------------------------------


def test_corrupt_model_refused_before_unpickle(tmp_path):
    saved = save_demo(tmp_path)

    with (saved / "model.joblib").open("ab") as handle:
        handle.write(b"tampered")

    with pytest.raises(
        ValueError,
        match="Checksum mismatch",
    ):
        load_version(
            tmp_path,
            "v0001",
        )


# -----------------------------------------------------
# TEST 4: Missing versions produce a clear error.
# -----------------------------------------------------


def test_missing_version_lists_available(tmp_path):
    save_demo(tmp_path)

    with pytest.raises(
        FileNotFoundError,
        match="Available: v0001",
    ):
        load_version(
            tmp_path,
            "v9999",
        )


# -----------------------------------------------------
# TEST 5: Metadata includes traceability fields.
# -----------------------------------------------------


def test_metadata_contains_traceability(tmp_path):
    saved = save_demo(tmp_path)

    info = json.loads((saved / "metadata.json").read_text())

    assert info["data_fingerprint"] == "abc123"

    assert len(info["model_sha256"]) == 64

    assert "scikit-learn" in info["library_versions"]

    assert info["test_metrics"] is None


# -----------------------------------------------------
# TEST 6: Model card contains required sections.
# -----------------------------------------------------


def test_generated_card_has_required_sections(tmp_path):
    saved = save_demo(tmp_path)

    card = (saved / "MODEL_CARD.md").read_text()

    for heading in (
        "## Intended use",
        "## Model",
        "## Data",
        "## Results",
        "## Limits",
    ):
        assert heading in card

    assert "Majority-class validation F2" in card

    assert "NOT been evaluated" in card


# -----------------------------------------------------
# TEST 7: Close scores are tied by false alarms.
# -----------------------------------------------------


def test_selection_tie_breaks_by_fewer_false_alarms():
    rows = [
        {
            "candidate": "majority",
            "seed": 42,
            "fingerprint": "hash",
            "threshold": 0.35,
            "train_rows": 3600,
            "val_rows": 1200,
            "model_type": "baseline",
            "logistic_c": 1.0,
            "forest_max_depth": 6,
            "val_f2": 0.0,
            "val_fp": 0,
        }
    ]

    for idx, (name, overrides) in enumerate(CANDIDATES):
        rows.append(
            {
                "candidate": name,
                "seed": 42,
                "fingerprint": "hash",
                "threshold": 0.35,
                "train_rows": 3600,
                "val_rows": 1200,
                "model_type": overrides["model_type"],
                "logistic_c": overrides.get(
                    "logistic_c",
                    1.0,
                ),
                "forest_max_depth": overrides.get(
                    "forest_max_depth",
                    6,
                ),
                "val_f2": (0.718 if idx == 0 else 0.724),
                "val_fp": (105 if idx == 0 else 130 + idx),
            }
        )

    for row in rows:
        for metric in (
            "val_accuracy",
            "val_precision",
            "val_recall",
        ):
            row[metric] = 0.8

        for metric in (
            "val_tp",
            "val_fn",
            "val_tn",
        ):
            row[metric] = 25

    result = choose_candidate(
        pd.DataFrame(rows),
        42,
        "hash",
        0.35,
    )

    assert result["candidate"] == "logistic_C_0.1"

    assert len(result["near_ties"]) == 6


# -----------------------------------------------------
# TEST 8: Three-seed mean and range are correct.
# -----------------------------------------------------


def test_seed_summary_mean_and_range():
    repeats = [
        {
            "seed": 42,
            "val_f2": 0.5,
            "val_recall": 0.6,
        },
        {
            "seed": 43,
            "val_f2": 0.7,
            "val_recall": 0.8,
        },
        {
            "seed": 44,
            "val_f2": 0.6,
            "val_recall": 0.7,
        },
    ]

    summary = seed_summary(repeats)

    assert summary["mean_f2"] == pytest.approx(0.6)

    assert summary["min_f2"] == 0.5

    assert summary["max_f2"] == 0.7

    assert summary["mean_recall"] == pytest.approx(0.7)


# -----------------------------------------------------
# TEST 9: Test evaluation is allowed only once.
# -----------------------------------------------------


def test_one_time_test_guard(
    tmp_path,
    monkeypatch,
):
    import stationwatch.release as release

    monkeypatch.setattr(
        release,
        "FINAL_FILE",
        tmp_path / "final.json",
    )

    monkeypatch.setattr(
        release,
        "TEST_LOCK",
        tmp_path / "test.lock",
    )

    claim_test_evaluation()

    with pytest.raises(
        FileExistsError,
        match="already started",
    ):
        claim_test_evaluation()
