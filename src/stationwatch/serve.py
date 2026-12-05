
"""Run the approved StationWatch model with a local Gradio interface."""

import json
import math
import os
import sys

import gradio as gr
import pandas as pd

from bike_data import FEATURES
from stationwatch.registry import load_version

CAPACITIES = {15, 19, 23, 27, 35}

INTEGER_RANGES = {
    "hour": (5, 22),
    "weekday": (0, 6),
    "capacity": (15, 35),
    "bikes_now": (0, 35),
    "event_nearby": (0, 1),
    "minutes_since_restock": (0, 719),
}

FLOAT_RANGES = {
    "temp_c": (-40.0, 60.0),
    "rain_mm": (0.0, 100.0),
}


def validate_station(*values):
    """Validate and order all eight model inputs."""

    if len(values) != len(FEATURES):
        raise ValueError(
            f"Expected {len(FEATURES)} station inputs"
        )

    clean = {}

    for field, value in zip(FEATURES, values, strict=True):
        if value is None or value == "":
            raise ValueError(f"Missing input: {field}")

        if isinstance(value, bool):
            raise ValueError(
                f"Invalid numeric input: {field}"
            )

        try:
            number = float(value)
        except (ValueError, TypeError) as error:
            raise ValueError(
                f"{field} must be numeric"
            ) from error

        if not math.isfinite(number):
            raise ValueError(
                f"{field} must be finite"
            )

        if field in INTEGER_RANGES:
            low, high = INTEGER_RANGES[field]

            if not number.is_integer():
                raise ValueError(
                    f"{field} must be a whole number"
                )

            if not low <= number <= high:
                raise ValueError(
                    f"{field} must be from {low} to {high}"
                )

            clean[field] = int(number)

        else:
            low, high = FLOAT_RANGES[field]

            if not low <= number <= high:
                raise ValueError(
                    f"{field} must be from {low} to {high}"
                )

            clean[field] = number

    if clean["capacity"] not in CAPACITIES:
        raise ValueError(
            f"capacity must be one of {sorted(CAPACITIES)}"
        )

    if clean["bikes_now"] > clean["capacity"]:
        raise ValueError(
            "bikes_now cannot exceed capacity"
        )

    return clean


def predict_station(model, metadata, *values):
    """Return estimated shortage risk and operational message."""

    inputs = validate_station(*values)

    if metadata["feature_names"] != FEATURES:
        raise ValueError(
            "Model feature list does not match expected inputs"
        )

    frame = pd.DataFrame(
        [inputs],
        columns=FEATURES,
    )

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            "Saved model cannot predict runs_empty=1"
        )

    probability = float(
        model.predict_proba(frame)[
            0, classes.index(1)
        ]
    )

    if (
        not math.isfinite(probability)
        or not 0 <= probability <= 1
    ):
        raise ValueError(
            "Model produced an invalid probability"
        )

    threshold = float(
        metadata["config"]["warning_threshold"]
    )

    if not 0 < threshold < 1:
        raise ValueError(
            "Stored warning threshold is invalid"
        )

    if probability >= threshold:
        decision = (
            "WARNING: Estimated shortage risk meets the "
            "stored threshold. Review the station for "
            "possible replenishment."
        )
    else:
        decision = (
            "LOWER RISK: Estimated shortage risk is below "
            "the stored threshold. Continue monitoring."
        )

    return round(probability * 100, 2), decision


def safe_predict(model, metadata, *values):
    """Return readable input errors instead of tracebacks."""

    try:
        return predict_station(
            model,
            metadata,
            *values,
        )

    except (TypeError, ValueError) as error:
        return None, f"Input error: {error}"


def build_app(model, metadata):
    """Build the browser interface."""

    version = metadata["version"]

    threshold = float(
        metadata["config"]["warning_threshold"]
    )

    with gr.Blocks(
        title="StationWatch - Bike shortage warning"
    ) as app:

        gr.Markdown(
            "# StationWatch | One-hour bike shortage warning"
        )

        gr.Markdown(
            f"Serving **{version}**. "
            f"Stored warning threshold: **{threshold:.0%}**. "
            "Model trained on synthetic data; "
            "human review is required."
        )

        with gr.Row():
            hour = gr.Number(
                label="Hour (5-22)",
                value=17,
                precision=0,
            )

            weekday = gr.Number(
                label="Weekday (0-6)",
                value=2,
                precision=0,
            )

            temp_c = gr.Number(
                label="Temperature (C)",
                value=20,
            )

            rain_mm = gr.Number(
                label="Rainfall (mm)",
                value=0,
            )

        with gr.Row():
            capacity = gr.Number(
                label="Station capacity",
                value=19,
                precision=0,
            )

            bikes_now = gr.Number(
                label="Bikes available",
                value=2,
                precision=0,
            )

            event = gr.Number(
                label="Nearby event (0/1)",
                value=1,
                precision=0,
            )

            restock = gr.Number(
                label="Minutes since restock (0-719)",
                value=400,
                precision=0,
            )

        submit = gr.Button(
            "Estimate shortage risk",
            variant="primary",
        )

        with gr.Row():
            risk = gr.Number(
                label="Chance of running empty in next hour (%)",
                precision=2,
                interactive=False,
            )

            action = gr.Textbox(
                label="Operational interpretation",
                lines=2,
                interactive=False,
            )

        def respond(*values):
            return safe_predict(
                model,
                metadata,
                *values,
            )

        submit.click(
            fn=respond,
            inputs=[
                hour,
                weekday,
                temp_c,
                rain_mm,
                capacity,
                bikes_now,
                event,
                restock,
            ],
            outputs=[
                risk,
                action,
            ],
        )

        gr.Markdown(
            "**Limit:** This is a synthetic-data "
            "educational model, not a validated "
            "real-world dispatch system."
        )

    return app


def main():
    """Load the requested version and start Gradio."""

    root = os.environ.get(
        "MODEL_ROOT",
        "registry",
    )

    requested = os.environ.get(
        "MODEL_VERSION",
        "v0002",
    )

    try:
        model, metadata = load_version(
            root,
            requested,
        )

    except (
        FileNotFoundError,
        ValueError,
        OSError,
        KeyError,
        json.JSONDecodeError,
    ) as error:
        print(
            f"STARTUP ERROR: {error}",
            flush=True,
        )
        return 2

    print(
        f"StationWatch started | "
        f"version={metadata['version']} | "
        f"root={root} | "
        f"URL=http://127.0.0.1:7860",
        flush=True,
    )

    app = build_app(
        model,
        metadata,
    )

    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
