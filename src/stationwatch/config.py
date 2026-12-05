"""Validated settings with four levels of precedence."""

import math
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    seed: int = 42
    model_type: str = "logistic"
    logistic_c: float = 1.0
    forest_max_depth: int = 6
    warning_threshold: float = 0.35
    runs_dir: str = "runs"
    registry_dir: str = "registry"

    def __post_init__(self):
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer")

        if self.model_type not in {"logistic", "forest"}:
            raise ValueError("model_type must be logistic or forest")

        if not math.isfinite(self.logistic_c) or self.logistic_c <= 0:
            raise ValueError("logistic_c must be a positive finite number")

        if (
            isinstance(self.forest_max_depth, bool)
            or not isinstance(self.forest_max_depth, int)
            or self.forest_max_depth < 1
        ):
            raise ValueError("forest_max_depth must be a positive integer")

        if not (
            math.isfinite(self.warning_threshold) and 0 < self.warning_threshold < 1
        ):
            raise ValueError("warning_threshold must be between 0 and 1")

        for name in ("runs_dir", "registry_dir"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} cannot be blank")


def _convert(name, value):
    """Convert numerical settings safely."""

    if name in {"seed", "forest_max_depth"}:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be an integer")

        if isinstance(value, float) and not value.is_integer():
            raise ValueError(f"{name} must be an integer")

        try:
            return int(value)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{name} must be an integer") from error

    if name in {"logistic_c", "warning_threshold"}:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be numeric")

        try:
            return float(value)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{name} must be numeric") from error

    if not isinstance(value, str):
        raise ValueError(f"{name} must be text")

    return value


def load_config(
    yaml_path=None,
    overrides=None,
    environ: Mapping | None = None,
):
    """Apply defaults, YAML, environment, then overrides."""

    settings = asdict(Config())

    # Second priority: YAML file
    if yaml_path is not None:
        payload = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}

        if not isinstance(payload, dict):
            raise ValueError("YAML configuration must be a mapping")

        for key, value in payload.items():
            if key not in settings:
                raise ValueError(f"Unknown YAML setting: {key}")

            settings[key] = value

    # Third priority: environment variables
    source = os.environ if environ is None else environ

    for key, value in source.items():
        if key.startswith("STATIONWATCH_"):
            field = key.removeprefix("STATIONWATCH_").lower()

            if field not in settings:
                raise ValueError(f"Unknown environment setting: {key}")

            settings[field] = value

    # Highest priority: explicit overrides
    for key, value in (overrides or {}).items():
        if key not in settings:
            raise ValueError(f"Unknown override setting: {key}")

        settings[key] = value

    converted = {name: _convert(name, value) for name, value in settings.items()}

    return Config(**converted)
