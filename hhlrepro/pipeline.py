from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .classifiers import build_classifier, fit_and_score
from .config import Config
from .dataset import depth_stage, ideal_stage, measure_batch
from .features import feature_view, matrix_features, raw_view
from .iris import bin_proportions, draw_iris_matrices, match_distribution
from .labels import balanced_threshold, label_from_depth, score
from .matrices import condition_number, generate_matrix_set, random_hermitian

CACHE_ROOT = Path(os.environ.get("HHLREPRO_CACHE", "/marimo/work/cache"))
METRIC_KEYS = ("accuracy", "f1", "recall", "specificity")


def _digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _depth_path(tag: str, payload: dict) -> Path:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    return CACHE_ROOT / f"{tag}-{_digest(payload)}.pkl"


def _frame_from(entries: list[dict], results: list[dict], extra_key: str | None = None) -> pd.DataFrame:
    rows = []
    for entry, result in zip(entries, results):
        row = {
            "size": int(np.shape(entry["matrix"])[0]),
            "sparsity": int(entry["sparsity"]),
            "kappa": float(entry["kappa"]),
            "depth": float(result["depth"]),
            "censored": bool(result["censored"]),
            "seconds": float(result["seconds"]),
            "matrix": entry["matrix"],
        }
        if extra_key is not None:
            row[extra_key] = entry[extra_key]
        rows.append(row)
    return pd.DataFrame(rows)


def random_depth_frame(config: Config, on_progress=None) -> pd.DataFrame:
    payload = {
        "sizes": list(config.sizes),
        "per_size": config.matrices_per_size,
        "seed": config.seed,
        "kappa_max": config.kappa_max,
        "instruction_cap": config.instruction_cap,
        "depth_cap": config.decompose_depth_cap,
        "version": 3,
    }
    path = _depth_path("depth", payload)
    if path.exists():
        return pd.read_pickle(path)
    entries = generate_matrix_set(
        config.sizes, config.matrices_per_size, config.kappa_max, config.seed
    )
    frame = _frame_from(entries, measure_batch(entries, config, on_progress))
    frame.to_pickle(path)
    return frame


def ideal_curve(config: Config, on_size=None) -> list[dict]:
    payload = {
        "sizes": list(config.ideal_sizes),
        "instruction_cap": config.ideal_instruction_cap,
        "depth_cap": config.ideal_depth_cap,
        "version": 2,
    }
    path = _depth_path("ideal", payload)
    if path.exists():
        return pd.read_pickle(path).to_dict("records")
    rows = ideal_stage(config, on_size)
    pd.DataFrame(rows).to_pickle(path)
    return rows


def iris_depth_frame(config: Config, on_progress=None) -> pd.DataFrame:
    payload = {
        "draws": config.iris_draws,
        "kappa_max": config.kappa_max,
        "seed": config.seed,
        "depth_cap": config.decompose_depth_cap,
        "version": 2,
    }
    path = _depth_path("iris", payload)
    if path.exists():
        return pd.read_pickle(path)
    matrices = draw_iris_matrices(config.iris_draws, config.kappa_max, config.seed)
    entries = []
    for dilated, original in matrices:
        entries.append(
            {
                "matrix": dilated,
                "raw": original,
                "sparsity": 4,
                "kappa": condition_number(dilated),
            }
        )
    frame = _frame_from(entries, measure_batch(entries, config, on_progress), extra_key="raw")
    frame.to_pickle(path)
    return frame


def iris_like_frame(config: Config, pool_size: int, on_progress=None) -> pd.DataFrame:
    payload = {
        "pool": pool_size,
        "kappa_max": config.kappa_max,
        "seed": config.seed,
        "depth_cap": config.decompose_depth_cap,
        "version": 2,
    }
    path = _depth_path("irisl", payload)
    if path.exists():
        return pd.read_pickle(path)
    rng = np.random.default_rng(np.random.SeedSequence([config.seed, 991]))
    entries = []
    attempts = 0
    while len(entries) < pool_size and attempts < pool_size * 300:
        attempts += 1
        matrix = random_hermitian(4, 4, rng)
        kappa = condition_number(matrix)
        if not np.isfinite(kappa) or kappa > config.kappa_max:
            continue
        entries.append({"matrix": matrix, "sparsity": 4, "kappa": kappa})
    frame = _frame_from(entries, measure_batch(entries, config, on_progress))
    frame.to_pickle(path)
    return frame


def design_matrix(frame: pd.DataFrame, dataset: int) -> tuple[np.ndarray, list[str]]:
    rows: list[list[float]] = []
    names: list[str] = []
    for record in frame.itertuples(index=False):
        if dataset == 4:
            matrix = getattr(record, "raw") if hasattr(record, "raw") else record.matrix
            values = raw_view(matrix)
        else:
            values = feature_view(matrix_features(record.matrix, record.kappa), dataset)
        if not names:
            names = list(values)
        rows.append([values[name] for name in names])
    return np.asarray(rows, dtype=float), names


def labels_for(frame: pd.DataFrame, cutoff: float) -> np.ndarray:
    return label_from_depth(frame["depth"].to_numpy(), cutoff)


def classify_stage(config: Config, frame: pd.DataFrame, cutoff: float, tag: str, on_model=None) -> dict:
    outputs: dict[str, dict] = {}
    for dataset in config.feature_sets:
        subset = frame if dataset != 4 else frame[frame["size"] == 4]
        if subset.empty:
            continue
        labels = labels_for(subset, cutoff)
        if labels.min() == labels.max():
            outputs[f"dataset{dataset}"] = {
                "skipped": "single class",
                "samples": int(len(labels)),
                "positive_rate": float(labels.mean()),
            }
            if on_model is not None:
                on_model(tag, f"dataset{dataset}", {"accuracy": 0.0, "f1": 0.0, "recall": 0.0, "specificity": 0.0})
            continue
        features, names = design_matrix(subset, dataset)
        metrics = [
            fit_and_score(features, labels, seed, config.test_fraction)[2]
            for seed in config.seeds
        ]
        averaged = {
            "metrics": {key: float(np.mean([m[key] for m in metrics])) for key in METRIC_KEYS},
            "spread": {key: float(np.std([m[key] for m in metrics])) for key in METRIC_KEYS},
            "features": len(names),
            "samples": int(len(labels)),
            "positive_rate": float(labels.mean()),
        }
        outputs[f"dataset{dataset}"] = averaged
        if on_model is not None:
            on_model(tag, f"dataset{dataset}", averaged["metrics"])
    return {"cutoff": float(cutoff), "tag": tag, "results": outputs}


def _fit_generic(config: Config, frame: pd.DataFrame, dataset: int, seed: int):
    subset = frame if dataset != 4 else frame[frame["size"] == 4]
    labels = labels_for(subset, config.depth_cutoff)
    features, _ = design_matrix(subset, dataset)
    scaler = StandardScaler().fit(features)
    model = build_classifier(seed)
    model.fit(scaler.transform(features), labels)
    return model, scaler


def iris_transfer_stage(config: Config, generic: pd.DataFrame, iris_frame: pd.DataFrame) -> dict:
    iris_labels = label_from_depth(iris_frame["depth"].to_numpy(), config.depth_cutoff)
    outputs: dict[str, dict] = {}
    for dataset in config.feature_sets:
        subset = generic if dataset != 4 else generic[generic["size"] == 4]
        train_labels = labels_for(subset, config.depth_cutoff)
        if train_labels.min() == train_labels.max():
            outputs[f"dataset{dataset}"] = {"skipped": "single class"}
            continue
        iris_features, _ = design_matrix(iris_frame, dataset)
        per_seed = []
        for seed in config.seeds:
            model, scaler = _fit_generic(config, generic, dataset, seed)
            predictions = model.predict(scaler.transform(iris_features))
            per_seed.append(score(iris_labels, predictions))
        outputs[f"dataset{dataset}"] = {
            key: float(np.mean([entry[key] for entry in per_seed])) for key in METRIC_KEYS
        }
    return {
        "iris_samples": int(len(iris_frame)),
        "iris_positive_rate": float(iris_labels.mean()),
        "cutoff": config.depth_cutoff,
        "results": outputs,
    }


def iris_like_stage(config: Config, iris_frame: pd.DataFrame, pool: pd.DataFrame) -> dict:
    target = bin_proportions(iris_frame["kappa"].to_numpy(), config.kappa_max, config.iris_like_bins)
    selected = match_distribution(
        pool["kappa"].to_numpy(),
        target,
        config.kappa_max,
        config.iris_like_bins,
        len(pool) // 2,
    )
    subset = pool.iloc[selected].reset_index(drop=True)
    validation = classify_stage(config, subset, config.depth_cutoff, "iris_like")
    iris_labels = label_from_depth(iris_frame["depth"].to_numpy(), config.depth_cutoff)
    transfer: dict[str, dict] = {}
    for dataset in config.feature_sets:
        train_labels = labels_for(subset, config.depth_cutoff)
        if train_labels.min() == train_labels.max():
            transfer[f"dataset{dataset}"] = {"skipped": "single class"}
            continue
        features, _ = design_matrix(subset, dataset)
        iris_features, _ = design_matrix(iris_frame, dataset)
        per_seed = []
        thresholds = []
        for seed in config.seeds:
            scaler = StandardScaler().fit(features)
            model = build_classifier(seed)
            model.fit(scaler.transform(features), train_labels)
            probabilities = model.predict_proba(scaler.transform(features))[:, 1]
            threshold = balanced_threshold(probabilities, train_labels)
            thresholds.append(threshold)
            iris_probabilities = model.predict_proba(scaler.transform(iris_features))[:, 1]
            per_seed.append(score(iris_labels, (iris_probabilities >= threshold).astype(int)))
        transfer[f"dataset{dataset}"] = (
            {key: float(np.mean([entry[key] for entry in per_seed])) for key in METRIC_KEYS}
            | {"threshold": float(np.mean(thresholds))}
            | {"samples": int(len(subset)), "positive_rate": float(train_labels.mean())}
        )
    return {
        "selected": int(len(subset)),
        "target_proportions": [float(value) for value in target],
        "validation": validation["results"],
        "iris": transfer,
    }


def summarise_depth(frame: pd.DataFrame, cutoff: float) -> dict:
    labels = label_from_depth(frame["depth"].to_numpy(), cutoff)
    by_size = {}
    for size in sorted(frame["size"].unique()):
        subset = frame[frame["size"] == size]
        size_labels = label_from_depth(subset["depth"].to_numpy(), cutoff)
        by_size[str(int(size))] = {
            "samples": int(len(subset)),
            "positive_rate": float(size_labels.mean()),
            "median_depth": float(np.median(subset["depth"])),
            "censored": int(subset["censored"].sum()),
        }
    return {
        "samples": int(len(frame)),
        "positive_rate": float(labels.mean()),
        "censored": int(frame["censored"].sum()),
        "by_size": by_size,
        "median_seconds": float(frame["seconds"].median()),
    }

