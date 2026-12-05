"""Test data splitting, tracking and validation models."""

import json

import pytest

from stationwatch.config import Config
from stationwatch.data import (
    fingerprint,
    split_station_hours,
)
from stationwatch.tracking import append_run
from stationwatch.train import (
    majority_baseline,
    train_and_validate,
)


def test_split_is_disjoint_and_correct_size():
    data = split_station_hours(seed=42)

    assert [len(data[k]) for k in ("train", "val", "test")] == [3600, 1200, 1200]

    a, b, c = (set(data[k].index) for k in ("train", "val", "test"))

    assert not (a & b or a & c or b & c)
    assert len(a | b | c) == 6000


def test_fingerprint_same_data_same_hash():
    a = split_station_hours(42)["train"]
    b = split_station_hours(42)["train"]
    c = split_station_hours(43)["train"]

    assert fingerprint(a) == fingerprint(b)
    assert fingerprint(a) != fingerprint(c)


@pytest.mark.parametrize(
    "model_type",
    ["logistic", "forest"],
)
def test_models_outperform_baseline_on_f2(model_type):
    data = split_station_hours(seed=42)

    config = Config(model_type=model_type)

    baseline = majority_baseline(
        data["train"],
        data["val"],
    )

    _, result = train_and_validate(
        config,
        data["train"],
        data["val"],
    )

    assert result["val_f2"] > baseline["val_f2"]


def test_same_settings_same_metrics():
    data = split_station_hours(seed=42)

    config = Config(
        model_type="forest",
        forest_max_depth=4,
    )

    _, first = train_and_validate(
        config,
        data["train"],
        data["val"],
    )

    _, second = train_and_validate(
        config,
        data["train"],
        data["val"],
    )

    assert first == second


def test_run_log_written(tmp_path):
    config = Config()

    metrics = {
        "val_accuracy": 0.75,
        "val_precision": 0,
        "val_recall": 0,
        "val_f2": 0,
        "val_tp": 0,
        "val_fp": 0,
        "val_fn": 5,
        "val_tn": 15,
    }

    append_run(
        config,
        "majority",
        metrics,
        "testhash",
        50,
        20,
        0.01,
        runs_dir=tmp_path / "runs",
        results_file=tmp_path / "results.csv",
    )

    entry = json.loads((tmp_path / "runs" / "runs.jsonl").read_text().strip())

    assert entry["candidate"] == "majority"
    assert entry["fingerprint"] == "testhash"

    assert entry["config"]["warning_threshold"] == 0.35
