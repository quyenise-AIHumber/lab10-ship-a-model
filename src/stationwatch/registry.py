"""Immutable versioned model storage and SHA-256 integrity checking."""

import hashlib
import json
import re
import shutil
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version as package_version
from pathlib import Path

import joblib
from bike_data import FEATURES, TARGET

from stationwatch.card import model_card
from stationwatch.tracking import git_commit

VERSION_PATTERN = re.compile(r"v\d{4}$")

LIBRARIES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "joblib",
    "PyYAML",
]


def model_hash(path):
    """Hash a model file without loading or executing it."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def list_versions(root="registry"):
    """List valid model versions in ascending order."""

    path = Path(root)

    if not path.exists():
        return []

    return sorted(
        item.name
        for item in path.iterdir()
        if (item.is_dir() and VERSION_PATTERN.fullmatch(item.name))
    )


def save_version(
    model,
    config,
    candidate,
    stage,
    validation_metrics,
    baseline_validation,
    seed_summary,
    fingerprint_value,
    test_metrics=None,
):
    """Create the next version without overwriting earlier versions."""

    root = Path(config.registry_dir)
    root.mkdir(parents=True, exist_ok=True)

    existing = list_versions(root)

    next_number = int(existing[-1][1:]) + 1 if existing else 1

    version_name = f"v{next_number:04d}"
    target = root / version_name

    # Existing version directories cannot be overwritten.
    target.mkdir(exist_ok=False)

    try:
        model_file = target / "model.joblib"

        joblib.dump(model, model_file)

        metadata = {
            "version": version_name,
            "stage": stage,
            "candidate": candidate,
            "created_utc": datetime.now(UTC).isoformat(),
            "config": asdict(config),
            "validation_metrics": validation_metrics,
            "baseline_validation": baseline_validation,
            "seed_summary": seed_summary,
            "test_metrics": test_metrics,
            "data_fingerprint": fingerprint_value,
            "dataset": {
                "train": 3600,
                "validation": 1200,
                "test": 1200,
            },
            "feature_names": FEATURES,
            "target_name": TARGET,
            "git_commit": git_commit(),
            "library_versions": {name: package_version(name) for name in LIBRARIES},
            "model_file": "model.joblib",
            "model_sha256": model_hash(model_file),
        }

        (target / "metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        (target / "MODEL_CARD.md").write_text(
            model_card(metadata),
            encoding="utf-8",
        )

    except Exception:
        # Do not retain an incomplete model version.
        shutil.rmtree(target)
        raise

    return target


def load_version(root="registry", name="latest"):
    """Verify checksum before loading a locally trusted model."""

    available = list_versions(root)

    if not available:
        raise FileNotFoundError(f"No model versions found in {root}")

    selected = available[-1] if name == "latest" else name

    if selected not in available:
        raise FileNotFoundError(
            f"Model version {selected} not found. Available: {', '.join(available)}"
        )

    path = Path(root) / selected

    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))

    if metadata["version"] != selected or metadata["model_file"] != "model.joblib":
        raise ValueError(f"Invalid version metadata for {selected}")

    model_file = path / "model.joblib"

    actual_hash = model_hash(model_file)

    if actual_hash != metadata["model_sha256"]:
        raise ValueError(f"Checksum mismatch for {selected}: REFUSING to load")

    # joblib uses pickle.
    # Only load trusted model files created by this project.
    model = joblib.load(model_file)

    return model, metadata
