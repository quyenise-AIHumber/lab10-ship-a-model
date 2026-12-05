"""Create one fixed, stratified split and identify the training data."""

from hashlib import sha256

from bike_data import FEATURES, TARGET, make_station_hours
from sklearn.model_selection import train_test_split


def split_station_hours(seed=42):
    """Keep original row indices to verify no overlap."""

    all_rows = make_station_hours()

    train, holdout = train_test_split(
        all_rows,
        test_size=0.40,
        random_state=seed,
        stratify=all_rows[TARGET],
    )

    val, test = train_test_split(
        holdout,
        test_size=0.50,
        random_state=seed,
        stratify=holdout[TARGET],
    )

    return {
        "train": train.sort_index(),
        "val": val.sort_index(),
        "test": test.sort_index(),
    }


def fingerprint(train_rows):
    """SHA-256 of training rows, values and original indices."""

    payload = train_rows.sort_index().to_csv(
        index=True,
        float_format="%.17g",
        lineterminator="\n",
    )

    return sha256(payload.encode("utf-8")).hexdigest()


def features_and_target(frame):
    """Separate input features from the target column."""

    return frame[FEATURES], frame[TARGET]
