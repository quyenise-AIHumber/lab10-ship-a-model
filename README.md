
# stationwatch: will this station run out of bikes?

Model card: [Released v0002 model card](registry/v0002/MODEL_CARD.md)

Run: `$env:MODEL_ROOT="registry"; $env:MODEL_VERSION="v0002"; python -m stationwatch.serve`

## What it does

StationWatch predicts the probability that a bike-share station
will run out of bicycles during the next hour.

The model uses eight inputs: hour, weekday, temperature,
rainfall, station capacity, available bicycles, nearby events,
and minutes since the previous restock.

Its purpose is to help an operations team identify stations
that may need replenishment.

This project uses synthetic data. Predictions are for
demonstration and require human review.

## How to run it

Create the Python environment from the repository root:

    conda env create -f environment.yml
    conda activate lab10-ship-a-model

Install the local package if needed:

    python -m pip install -e .

Run the validation experiment sweep:

    python -m stationwatch.cli

This appends experiment results to reports/results.csv.
Compare results with the original committed runs.

Start the application:

    $env:MODEL_ROOT = "registry"
    $env:MODEL_VERSION = "v0002"
    python -m stationwatch.serve

Open http://127.0.0.1:7860 in a browser.

Run the automated checks:

    python -m ruff format --check .
    python -m ruff check .
    python -m pytest

## Configuration

Configuration is managed using a validated, frozen Config
dataclass in src/stationwatch/config.py.

Priority, from lowest to highest:

1. Python defaults
2. YAML configuration files
3. STATIONWATCH_* environment variables
4. Explicit overrides supplied to the configuration loader

Configuration examples:

- configs/base.yaml
- configs/forest.yaml
- .env.example

The model application uses MODEL_ROOT and MODEL_VERSION
environment variables to select the saved model.

Invalid configuration settings are rejected with clear errors.

## Data and split

The unchanged instructor-provided bike_data.py generates
6,000 synthetic station-hour observations.

Each record contains eight input features and one binary
target: runs_empty.

Target values:

- 0: Station does not run empty in the following hour.
- 1: Station runs empty in the following hour.

A stratified 60/20/20 split creates:

- Training: 3,600 rows
- Validation: 1,200 rows
- Test: 1,200 rows

The split is reproducible using a fixed random seed.

A SHA-256 fingerprint identifies the training records.
The held-out test set was evaluated once after model selection.

## Experiments

The project compares a majority-class baseline with six
candidate models:

- Logistic Regression, C = 0.1
- Logistic Regression, C = 1
- Logistic Regression, C = 10
- Random Forest, max_depth = 4
- Random Forest, max_depth = 6
- Random Forest, max_depth = 10

Model selection uses validation F2-score because detecting
actual shortages is important for operational decisions.

Candidates within 0.01 F2 are treated as practically close.
Fewer false alarms are used as the tie-breaker.

The selected configuration was repeated on three seeds to
evaluate stability.

Detailed evidence:

- [All candidate results](reports/results.csv)
- [Validation selection](reports/selection.json)
- [Three-seed experiments](reports/seed_repeats.csv)
- [Final test results](reports/final.json)
- [Business handover](REPORT.md)

## Versions

The registry contains two committed versions.

v0001:
Validation-only pilot model.

v0002:
Released model selected using validation results, with
held-out test evaluation recorded once.

Each version contains:

- model.joblib
- metadata.json
- MODEL_CARD.md

The metadata records model settings, evaluation metrics,
training-data fingerprint, software versions, Git commit,
and the SHA-256 hash of the saved model.

The registry checks the model file hash before loading.

Security warning: joblib uses Python pickle serialization.
Loading an untrusted model can execute malicious code.
Only load model files created by trusted sources.

## Running the app

The Gradio application is defined in:

src/stationwatch/serve.py

Set:

    $env:MODEL_ROOT = "registry"
    $env:MODEL_VERSION = "v0002"

Run:

    python -m stationwatch.serve

The application validates all eight inputs and displays
the estimated shortage probability and an operational message.

Invalid or missing inputs generate readable errors.

An unavailable model version is rejected at startup.

Application verification evidence:

[Application checks](reports/app_check.txt)

## Tests

Tests are located in the tests/ folder.

They cover:

- Configuration precedence and invalid settings
- Data split and reproducibility
- Training-data fingerprints
- Baseline and model validation
- Experiment logging
- Model selection and seed stability
- Model version creation and loading
- SHA-256 integrity checking
- Model-card content
- Application input validation
- Prediction probabilities
- Missing model versions

Run:

    python -m pytest -v

Formatting and linting:

    python -m ruff format --check .
    python -m ruff check .

## Limitations

All observations are synthetic rather than real station
operations.

The dataset lacks station identifiers and real chronological
history. Consequently, random-split performance does not
establish future real-world performance.

Model probabilities have not been validated for calibration
against actual operations.

The warning threshold has not been optimized against van
availability, replenishment cost, or customer service impact.

A real deployment requires actual station data, chronological
validation, monitoring, and operational approval.

Predictions should support human decision-making rather than
automatically trigger dispatch.
