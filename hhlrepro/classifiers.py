from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from .labels import score

HIDDEN_LAYERS = (512, 256, 256, 256, 256)


def build_classifier(seed: int) -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=HIDDEN_LAYERS,
        activation="relu",
        solver="sgd",
        learning_rate_init=0.01,
        momentum=0.9,
        learning_rate="adaptive",
        n_iter_no_change=15,
        tol=1e-4,
        max_iter=200,
        batch_size=256,
        random_state=seed,
    )


def fit_and_score(
    features: np.ndarray,
    labels: np.ndarray,
    seed: int,
    test_fraction: float,
) -> tuple[MLPClassifier, StandardScaler, dict[str, float], np.ndarray]:
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_fraction,
        stratify=labels,
        random_state=seed,
    )
    scaler = StandardScaler().fit(x_train)
    model = build_classifier(seed)
    model.fit(scaler.transform(x_train), y_train)
    predictions = model.predict(scaler.transform(x_test))
    return model, scaler, score(y_test, predictions), x_test


def predict_scores(
    model: MLPClassifier, scaler: StandardScaler, features: np.ndarray
) -> np.ndarray:
    return model.predict_proba(scaler.transform(features))[:, 1]


def cross_validated_accuracy(
    features: np.ndarray,
    labels: np.ndarray,
    seed: int,
    folds: int,
) -> dict[str, list[float]]:
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    train_scores: list[float] = []
    test_scores: list[float] = []
    for train_index, test_index in splitter.split(features, labels):
        scaler = StandardScaler().fit(features[train_index])
        model = build_classifier(seed)
        model.fit(scaler.transform(features[train_index]), labels[train_index])
        train_scores.append(
            float(model.score(scaler.transform(features[train_index]), labels[train_index]))
        )
        test_scores.append(
            float(model.score(scaler.transform(features[test_index]), labels[test_index]))
        )
    return {"train": train_scores, "test": test_scores}
