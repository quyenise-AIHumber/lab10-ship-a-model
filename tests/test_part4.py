"""Lab 10 Part 4: Automated tests for the StationWatch app."""

import numpy as np
import pytest
from bike_data import FEATURES

from stationwatch import serve

# ---------------------------------------------------------
# TEST DATA
# ---------------------------------------------------------

GOOD_INPUT = (
    17,  # Hour
    2,  # Weekday
    20.0,  # Temperature
    0.0,  # Rainfall
    19,  # Station capacity
    2,  # Bikes available
    1,  # Nearby event
    400,  # Minutes since restock
)


class FakeModel:
    """Simulate a trained model for fast testing."""

    classes_ = np.array([0, 1])

    def predict_proba(self, frame):
        assert list(frame.columns) == FEATURES
        assert len(frame) == 1

        return np.array([[0.38, 0.62]])


def metadata(threshold=0.35):
    """Create sample model metadata."""

    return {
        "version": "v0002",
        "feature_names": FEATURES,
        "config": {
            "warning_threshold": threshold,
        },
    }


# ---------------------------------------------------------
# TEST 1: VALID INPUTS
# ---------------------------------------------------------


def test_accepts_eight_valid_inputs():
    values = serve.validate_station(*GOOD_INPUT)

    assert list(values) == FEATURES
    assert values["bikes_now"] == 2
    assert values["hour"] == 17


# ---------------------------------------------------------
# TEST 2: MISSING INPUTS
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "index",
    [0, 3, 5],
)
def test_missing_inputs_have_clear_messages(index):
    inputs = list(GOOD_INPUT)
    inputs[index] = None

    with pytest.raises(
        ValueError,
        match="Missing input",
    ):
        serve.validate_station(*inputs)


# ---------------------------------------------------------
# TEST 3: INVALID OR OUT-OF-RANGE INPUTS
# ---------------------------------------------------------


@pytest.mark.parametrize(
    ("index", "bad"),
    [
        (0, 24),  # Invalid hour
        (1, 7),  # Invalid weekday
        (2, float("nan")),  # Invalid temperature
        (3, -1),  # Negative rainfall
        (4, 16),  # Unsupported capacity
        (5, 20),  # Bikes exceed capacity
        (6, 2),  # Invalid event flag
        (7, 720),  # Invalid restock time
    ],
)
def test_invalid_or_out_of_range_rejected(
    index,
    bad,
):
    inputs = list(GOOD_INPUT)
    inputs[index] = bad

    with pytest.raises(ValueError):
        serve.validate_station(*inputs)


# ---------------------------------------------------------
# TEST 4: FRACTIONAL HOUR
# ---------------------------------------------------------


def test_fractional_hour_rejected():
    inputs = list(GOOD_INPUT)
    inputs[0] = 16.5

    with pytest.raises(
        ValueError,
        match="whole number",
    ):
        serve.validate_station(*inputs)


# ---------------------------------------------------------
# TEST 5: CORRECT PREDICTION PROBABILITY
# ---------------------------------------------------------


def test_probability_is_from_positive_class():
    risk, message = serve.predict_station(
        FakeModel(),
        metadata(),
        *GOOD_INPUT,
    )

    assert risk == pytest.approx(62.0)
    assert "WARNING" in message


# ---------------------------------------------------------
# TEST 6: STORED WARNING THRESHOLD
# ---------------------------------------------------------


def test_uses_threshold_saved_with_model():
    risk, message = serve.predict_station(
        FakeModel(),
        metadata(threshold=0.70),
        *GOOD_INPUT,
    )

    assert risk == pytest.approx(62.0)
    assert "LOWER RISK" in message


# ---------------------------------------------------------
# TEST 7: FRIENDLY ERROR FOR INVALID INPUT
# ---------------------------------------------------------


def test_invalid_input_returns_friendly_error():
    inputs = list(GOOD_INPUT)
    inputs[0] = None

    probability, message = serve.safe_predict(
        FakeModel(),
        metadata(),
        *inputs,
    )

    assert probability is None
    assert "Input error" in message
    assert "hour" in message


# ---------------------------------------------------------
# TEST 8: GRADIO APP CAN BE CREATED
# ---------------------------------------------------------


def test_gradio_blocks_can_be_created():
    app = serve.build_app(
        FakeModel(),
        metadata(),
    )

    assert isinstance(
        app,
        serve.gr.Blocks,
    )


# ---------------------------------------------------------
# TEST 9: MISSING MODEL VERSION
# ---------------------------------------------------------


def test_missing_version_prints_clear_error(
    monkeypatch,
    capsys,
):
    def fake_load(root, version):
        raise FileNotFoundError(
            f"Model version {version} not found. Available: v0001, v0002"
        )

    monkeypatch.setattr(
        serve,
        "load_version",
        fake_load,
    )

    monkeypatch.setenv(
        "MODEL_ROOT",
        "registry",
    )

    monkeypatch.setenv(
        "MODEL_VERSION",
        "v9999",
    )

    assert serve.main() == 2

    output = capsys.readouterr().out

    assert "STARTUP ERROR" in output
    assert "v9999" in output
    assert "Available: v0001, v0002" in output


# ---------------------------------------------------------
# TEST 10: INVALID FEATURE ORDER
# ---------------------------------------------------------


def test_invalid_metadata_feature_order_rejected():
    data = metadata()

    data["feature_names"] = list(reversed(FEATURES))

    with pytest.raises(
        ValueError,
        match="feature list",
    ):
        serve.predict_station(
            FakeModel(),
            data,
            *GOOD_INPUT,
        )
