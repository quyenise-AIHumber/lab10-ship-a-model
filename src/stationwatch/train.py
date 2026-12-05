"""Train baselines and candidate models using validation data only."""

import numpy as np
from bike_data import TARGET
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stationwatch.data import features_and_target


def validation_metrics(actual, predicted):
    """Calculate shortage detection and false-alarm metrics."""

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1],
    ).ravel()

    return {
        "val_accuracy": float(accuracy_score(actual, predicted)),
        "val_precision": float(precision_score(actual, predicted, zero_division=0)),
        "val_recall": float(recall_score(actual, predicted, zero_division=0)),
        "val_f2": float(
            fbeta_score(
                actual,
                predicted,
                beta=2,
                zero_division=0,
            )
        ),
        "val_tp": int(tp),
        "val_fp": int(fp),
        "val_fn": int(fn),
        "val_tn": int(tn),
    }


def majority_baseline(train_rows, val_rows):
    """Predict the most common TRAINING label."""

    label = int(train_rows[TARGET].mode().iloc[0])

    predictions = np.full(
        len(val_rows),
        label,
        dtype=int,
    )

    return validation_metrics(
        val_rows[TARGET],
        predictions,
    )


def build_model(config, model_seed=None):
    """Create the requested model with controlled settings."""

    seed = config.seed if model_seed is None else model_seed

    if config.model_type == "logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=config.logistic_c,
                max_iter=1000,
                random_state=seed,
            ),
        )

    if config.model_type == "forest":
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=config.forest_max_depth,
            random_state=seed,
            n_jobs=1,
        )

    raise ValueError("Model type must be logistic or forest.")


def train_and_validate(
    config,
    train_rows,
    val_rows,
    model_seed=None,
):
    """Fit on training data and score validation only."""

    model = build_model(
        config,
        model_seed=model_seed,
    )

    x_train, y_train = features_and_target(train_rows)

    x_val, y_val = features_and_target(val_rows)

    model.fit(x_train, y_train)

    positive_index = list(model.classes_).index(1)

    probability = model.predict_proba(x_val)[:, positive_index]

    predicted = (probability >= config.warning_threshold).astype(int)

    return model, validation_metrics(
        y_val,
        predicted,
    )
