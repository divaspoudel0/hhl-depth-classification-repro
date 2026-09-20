from __future__ import annotations

import numpy as np
from sklearn.datasets import load_iris

from .matrices import condition_number, scale_to_unit_norm


def iris_data() -> np.ndarray:
    return load_iris().data.astype(float)


def dilate(matrix: np.ndarray) -> np.ndarray:
    size = matrix.shape[0]
    dilated = np.zeros((2 * size, 2 * size), dtype=float)
    dilated[:size, size:] = matrix
    dilated[size:, :size] = matrix.T
    return dilated


def draw_iris_matrices(
    draws: int, kappa_max: float, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    data = iris_data()
    rng = np.random.default_rng(np.random.SeedSequence([seed, 4404]))
    matrices: list[tuple[np.ndarray, np.ndarray]] = []
    attempts = 0
    while len(matrices) < draws and attempts < draws * 400:
        attempts += 1
        rows = rng.choice(data.shape[0], size=4, replace=False)
        candidate = data[rows]
        if abs(np.linalg.det(candidate)) < 1e-9:
            continue
        if condition_number(candidate) > kappa_max:
            continue
        normalised = candidate / np.linalg.norm(candidate, 2)
        matrices.append((scale_to_unit_norm(dilate(candidate)), normalised))
    return matrices


def kappa_bin_edges(kappa_max: float, bins: int) -> np.ndarray:
    return np.linspace(0.0, kappa_max, bins + 1)


def bin_proportions(kappas: np.ndarray, kappa_max: float, bins: int) -> np.ndarray:
    edges = kappa_bin_edges(kappa_max, bins)
    counts, _ = np.histogram(kappas, bins=edges)
    total = counts.sum()
    return counts / total if total else counts


def match_distribution(
    pool_kappas: np.ndarray,
    target_proportions: np.ndarray,
    kappa_max: float,
    bins: int,
    total: int,
) -> list[int]:
    edges = kappa_bin_edges(kappa_max, bins)
    indices = np.digitize(pool_kappas, edges) - 1
    indices = np.clip(indices, 0, bins - 1)
    selected: list[int] = []
    for bin_index, proportion in enumerate(target_proportions):
        members = np.flatnonzero(indices == bin_index)
        wanted = int(round(proportion * total))
        if members.size == 0 or wanted == 0:
            continue
        chosen = members[:wanted] if members.size >= wanted else members
        selected.extend(int(index) for index in chosen)
    return selected
