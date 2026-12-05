"""Generate the Lab 10 business report from measured results."""

import json
from pathlib import Path


def main():
    final_path = Path("reports/final.json")
    output_path = Path("REPORT.md")

    if output_path.exists():
        raise FileExistsError("REPORT.md already exists. Review it before overwriting.")

    final = json.loads(final_path.read_text(encoding="utf-8"))

    version = final["shipped_version"]
    candidate = final["candidate"]

    baseline = final["baseline_validation"]
    val = final["validation"]
    seeds = final["seed_summary"]
    test = final["test"]

    close = ", ".join(final["near_ties"])
    if not close:
        close = "no additional candidates"

    metadata_path = Path("registry") / version / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if metadata["model_sha256"] != final["model_sha256"]:
        raise ValueError("Final results and release metadata do not match.")

    threshold = float(metadata["config"]["warning_threshold"])

    report = (
        "# StationWatch - Operations Handover\n\n"
        "## Purpose and operating version\n"
        "StationWatch estimates the chance that a bike-share station "
        "will run out of bicycles in the following hour. "
        f"The released version is **{version}** using "
        f"**{candidate}**, with a warning threshold of "
        f"**{threshold:.0%}**. "
        "To start the local app, set `MODEL_ROOT=registry` and "
        f"`MODEL_VERSION={version}`, then run "
        "`python -m stationwatch.serve`. "
        "The output supports an operations review; "
        "it does not authorize automatic van dispatch.\n\n"
        "## Why this model was selected\n"
        "We selected the model using validation F2-score, "
        "which emphasizes recall because missing a shortage "
        "can be more costly than reviewing a false alarm. "
        "The most-common-label baseline achieved "
        f"**{baseline['val_f2']:.4f}** validation F2; "
        f"the selected model achieved **{val['val_f2']:.4f}**, "
        f"with **{val['val_recall']:.4f}** recall. "
        "Candidates within 0.01 F2 were treated as practically "
        "close, with fewer false alarms used as a tie-breaker. "
        f"The near-tie group was: **{close}**. "
        "This tolerance is an operational selection rule, "
        "not proof of statistical significance.\n\n"
        "## Stability and final test\n"
        f"With seeds **{', '.join(map(str, seeds['seeds']))}**, "
        f"mean validation F2 was **{seeds['mean_f2']:.4f}**, "
        f"spanning **{seeds['min_f2']:.4f}** to "
        f"**{seeds['max_f2']:.4f}**. "
        "After selection, the held-out test data were "
        "evaluated once. "
        f"Test accuracy was **{test['test_accuracy']:.4f}**, "
        f"F2 was **{test['test_f2']:.4f}**, "
        f"and recall was **{test['test_recall']:.4f}**. "
        f"The model missed **{test['test_fn']}** actual "
        f"shortages and raised **{test['test_fp']}** false alarms. "
        "Those counts matter for dispatch workload and customer "
        "availability; accuracy alone would conceal them.\n\n"
        "## Traceability, reproducibility and limits\n"
        "Experiment settings are stored in `configs/`; "
        "run history is in `runs/runs.jsonl`, and the comparison "
        "is in `reports/results.csv`. "
        "Training-data fingerprint: "
        f"`{final['data_fingerprint']}`. "
        "The released registry metadata records the model "
        "checksum, software versions and source-code commit. "
        "From a fresh clone, install the environment and run "
        "`python -m stationwatch.cli` to regenerate the "
        "validation sweep; the CSV logger appends rows, so "
        "compare candidate metrics with the committed reference.\n\n"
        "All observations were synthetic. There are no station "
        "identifiers, genuine time-series observations, field "
        "dispatch costs or calibration evidence. "
        "Performance on future hours and unfamiliar stations "
        "is unproven. Before operational use, collect real data, "
        "test chronologically, set an intervention policy and "
        "monitor missed shortages and false alarms.\n"
    )

    word_count = len(report.split())

    if not 250 <= word_count <= 400:
        raise ValueError(f"Report has {word_count} words; required range is 250-400.")

    output_path.write_text(
        report,
        encoding="utf-8",
    )

    print("REPORT.md generated successfully.")
    print("Word count:", word_count)
    print("Released version:", version)
    print("Selected model:", candidate)


if __name__ == "__main__":
    main()
