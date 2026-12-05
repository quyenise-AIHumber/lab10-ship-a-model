"""Tests for configuration precedence and validation."""

from dataclasses import FrozenInstanceError

import pytest

from stationwatch.config import load_config


@pytest.mark.parametrize(
    ("environment", "overrides", "expected"),
    [
        ({}, {}, 11),
        ({"STATIONWATCH_SEED": "22"}, {}, 22),
        ({"STATIONWATCH_SEED": "22"}, {"seed": 33}, 33),
    ],
)
def test_precedence(tmp_path, environment, overrides, expected):
    path = tmp_path / "config.yaml"
    path.write_text("seed: 11\n", encoding="utf-8")

    config = load_config(
        path,
        overrides=overrides,
        environ=environment,
    )

    assert config.seed == expected


def test_unknown_yaml_field_fails(tmp_path):
    path = tmp_path / "wrong.yaml"

    path.write_text(
        "threshhold: 0.3\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Unknown YAML setting",
    ):
        load_config(path, environ={})


def test_unknown_environment_field_fails():
    with pytest.raises(
        ValueError,
        match="Unknown environment setting",
    ):
        load_config(environ={"STATIONWATCH_SEEDD": "42"})


@pytest.mark.parametrize(
    "threshold",
    [0.0, 1.0, -0.1, 1.1],
)
def test_invalid_threshold_fails(threshold):
    with pytest.raises(
        ValueError,
        match="warning_threshold",
    ):
        load_config(
            overrides={"warning_threshold": threshold},
            environ={},
        )


def test_config_is_frozen():
    config = load_config(environ={})

    with pytest.raises(FrozenInstanceError):
        config.seed = 99
