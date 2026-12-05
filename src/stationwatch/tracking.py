"""Record auditable validation experiments."""

import csv
import json
import subprocess
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

COLUMNS = [
    "run_id",
    "candidate",
    "model_type",
    "seed",
    "train_rows",
    "val_rows",
    "logistic_c",
    "forest_max_depth",
    "threshold",
    "fingerprint",
    "git_commit",
    "val_accuracy",
    "val_precision",
    "val_recall",
    "val_f2",
    "val_tp",
    "val_fp",
    "val_fn",
    "val_tn",
    "seconds",
    "timestamp",
]


def git_commit():
    """Get current code version or report unknown."""

    result = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode == 0:
        return result.stdout.strip()

    return "unknown"


def append_run(
    config,
    candidate,
    metrics,
    fingerprint,
    train_rows,
    val_rows,
    seconds,
    runs_dir="runs",
    results_file="reports/results.csv",
):
    """Append one completed run to JSONL and CSV."""

    record = {
        "run_id": uuid.uuid4().hex[:12],
        "candidate": candidate,
        "model_type": ("baseline" if candidate == "majority" else config.model_type),
        "seed": config.seed,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "logistic_c": config.logistic_c,
        "forest_max_depth": config.forest_max_depth,
        "threshold": config.warning_threshold,
        "fingerprint": fingerprint,
        "git_commit": git_commit(),
        **metrics,
        "seconds": round(seconds, 3),
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
    }

    log_path = Path(runs_dir) / "runs.jsonl"
    log_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with log_path.open(
        "a",
        encoding="utf-8",
    ) as file:
        file.write(
            json.dumps(
                {
                    **record,
                    "config": asdict(config),
                },
                allow_nan=False,
            )
            + "\n"
        )

    csv_path = Path(results_file)
    csv_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    is_new = not csv_path.exists() or csv_path.stat().st_size == 0

    with csv_path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=COLUMNS,
        )

        if is_new:
            writer.writeheader()

        writer.writerow(record)

    return record
