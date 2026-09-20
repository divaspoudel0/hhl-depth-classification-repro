from __future__ import annotations

import numpy as np


def sparsity_pattern(n: int, s: int, rng: np.random.Generator) -> np.ndarray:
    mask = np.zeros((n, n), dtype=bool)
    np.fill_diagonal(mask, True)
    rows = [1] * n
    candidates = [(i, j) for i in range(n) for j in range(i + 1, n)]
    order = rng.permutation(len(candidates))
    for idx in order:
        i, j = candidates[idx]
        if rows[i] >= s or rows[j] >= s:
            continue
        if rng.random() < 0.5:
            continue
        mask[i, j] = True
        mask[j, i] = True
        rows[i] += 1
        rows[j] += 1
    return mask


def scale_to_unit_norm(matrix: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(matrix, 2)
    if norm == 0.0:
        return matrix
    return matrix / norm


def condition_number(matrix: np.ndarray) -> float:
    singular = np.linalg.svd(matrix, compute_uv=False)
    smallest = singular[-1]
    if smallest <= 0.0:
        return np.inf
    return float(singular[0] / smallest)


def random_hermitian(n: int, s: int, rng: np.random.Generator) -> np.ndarray:
    mask = sparsity_pattern(n, s, rng)
    values = rng.normal(size=(n, n))
    matrix = np.where(mask, values, 0.0)
    matrix = (matrix + matrix.T) / 2.0
    diagonal = rng.uniform(0.5, 1.5, size=n)
    np.fill_diagonal(matrix, diagonal)
    return scale_to_unit_norm(matrix)


def uniform_b(n: int) -> np.ndarray:
    return np.ones(n, dtype=float) / np.sqrt(n)


def generate_matrix_set(
    sizes: tuple[int, ...],
    per_size: int,
    kappa_max: float,
    seed: int,
    counts: dict[int, int] | None = None,
) -> list[dict]:
    rows: list[dict] = []
    for size in sizes:
        wanted = per_size if counts is None else int(counts.get(size, 0))
        rng = np.random.default_rng(np.random.SeedSequence([seed, size]))
        accepted = 0
        attempts = 0
        while accepted < wanted and attempts < wanted * 400:
            attempts += 1
            s = int(rng.integers(1, size + 1))
            matrix = random_hermitian(size, s, rng)
            kappa = condition_number(matrix)
            if not np.isfinite(kappa) or kappa > kappa_max:
                continue
            rows.append(
                {
                    "size": size,
                    "sparsity": s,
                    "kappa": kappa,
                    "matrix": matrix,
                }
            )
            accepted += 1
    return rows


def ideal_matrix(n: int) -> np.ndarray:
    half = n // 2
    diagonal = np.array([1.0] * half + [0.5] * (n - half))
    return np.diag(diagonal)
