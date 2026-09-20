from __future__ import annotations

import numpy as np


def _stats(values: np.ndarray) -> tuple[float, float, float, float]:
    if values.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    return (
        float(np.min(values)),
        float(np.max(values)),
        float(np.mean(values)),
        float(np.std(values)),
    )


def _signed_stats(values: np.ndarray) -> tuple[float, float, float, float]:
    return _stats(np.abs(values))


def structure_features(matrix: np.ndarray) -> dict[str, float]:
    n = matrix.shape[0]
    nonzero = matrix != 0.0
    row_counts = nonzero.sum(axis=1)
    column_counts = nonzero.sum(axis=0)
    diagonals = 0
    for offset in range(-(n - 1), n):
        if np.any(np.diagonal(matrix, offset=offset) != 0.0):
            diagonals += 1
    matching = nonzero & nonzero.T
    nnz = float(nonzero.sum())
    features: dict[str, float] = {
        "sparsity": float(row_counts.max()),
        "sparsity_to_size": float(row_counts.max()) / n,
        "nnz": nnz,
        "fill_rate": nnz / (n * n),
        "non_void_diagonals": float(diagonals),
        "symmetry": float(np.allclose(matrix, matrix.T)),
        "relative_symmetric_rate": float(matching.sum()) / nnz if nnz else 0.0,
    }
    for label, values in (
        ("row_nnz", row_counts.astype(float)),
        ("col_nnz", column_counts.astype(float)),
    ):
        low, high, mean, std = _stats(values)
        features[f"{label}_min"] = low
        features[f"{label}_max"] = high
        features[f"{label}_mean"] = mean
        features[f"{label}_std"] = std
    return features


def value_features(matrix: np.ndarray) -> dict[str, float]:
    n = matrix.shape[0]
    features: dict[str, float] = {}
    families = {
        "element": matrix.ravel(),
        "row_mean": matrix.mean(axis=1),
        "col_mean": matrix.mean(axis=0),
        "row_std": matrix.std(axis=1),
        "col_std": matrix.std(axis=0),
        "row_sum": matrix.sum(axis=1),
        "col_sum": matrix.sum(axis=0),
    }
    for label, values in families.items():
        low, high, mean, std = _stats(values)
        features[f"{label}_min"] = low
        features[f"{label}_max"] = high
        features[f"{label}_mean"] = mean
        features[f"{label}_std"] = std
    mask = matrix != 0.0
    nonzero_families = {
        "nz_element": matrix[mask],
        "nz_row_mean": np.array([_signed_stats(row[row != 0])[2] for row in matrix]),
        "nz_col_mean": np.array([_signed_stats(column[column != 0])[2] for column in matrix.T]),
        "nz_row_std": np.array([_signed_stats(row[row != 0])[3] for row in matrix]),
        "nz_col_std": np.array([_signed_stats(column[column != 0])[3] for column in matrix.T]),
        "nz_row_sum": np.array([row[row != 0].sum() for row in matrix]),
        "nz_col_sum": np.array([column[column != 0].sum() for column in matrix.T]),
    }
    for label, values in nonzero_families.items():
        low, high, mean, std = _stats(values)
        features[f"{label}_min"] = low
        features[f"{label}_max"] = high
        features[f"{label}_mean"] = mean
        features[f"{label}_std"] = std
    upper = matrix[np.triu_indices(n, 1)]
    lower = matrix[np.tril_indices(n, -1)]
    for label, values in (("upper", upper), ("lower", lower)):
        _, _, mean, std = _stats(values)
        features[f"{label}_mean"] = mean
        features[f"{label}_std"] = std
    diagonal = np.diagonal(matrix)
    _, _, mean, std = _stats(diagonal)
    features["diagonal_mean"] = mean
    features["diagonal_std"] = std
    features["norm_one"] = float(np.linalg.norm(matrix, 1))
    features["norm_two"] = float(np.linalg.norm(matrix, 2))
    features["norm_inf"] = float(np.linalg.norm(matrix, np.inf))
    features["norm_frobenius"] = float(np.linalg.norm(matrix, "fro"))
    symmetric = (matrix + matrix.T) / 2.0
    asymmetric = (matrix - matrix.T) / 2.0
    features["symmetric_frobenius"] = float(np.linalg.norm(symmetric, "fro"))
    features["asymmetric_frobenius"] = float(np.linalg.norm(asymmetric, "fro"))
    return features


def diagonal_features(matrix: np.ndarray) -> dict[str, float]:
    n = matrix.shape[0]
    nonzero = matrix != 0.0
    lower_bandwidth = 0
    upper_bandwidth = 0
    for offset in range(1, n):
        below = np.any(np.diagonal(nonzero, offset=-offset))
        above = np.any(np.diagonal(nonzero, offset=offset))
        if below:
            lower_bandwidth = offset
        if above:
            upper_bandwidth = offset
    widths = []
    for column in range(n):
        rows = np.flatnonzero(nonzero[:, column])
        widths.append(0 if rows.size == 0 else rows[-1] - rows[0])
    widths_array = np.asarray(widths, dtype=float)
    distances = []
    differences = []
    row_max_differences = []
    for row in range(n):
        for column in range(n):
            if matrix[row, column] == 0.0:
                continue
            distances.append(abs(row - column))
            differences.append(matrix[row, column] - matrix[row, row])
        occupied = np.flatnonzero(nonzero[row])
        if occupied.size:
            peak = occupied[np.argmax(np.abs(matrix[row, occupied]))]
            row_max_differences.append(matrix[row, peak] - matrix[row, row])
    diagonal = np.diagonal(matrix)
    diagonal_abs = np.abs(diagonal)
    off_sum = np.abs(matrix).sum(axis=1) - diagonal_abs
    column_off_sum = np.abs(matrix).sum(axis=0) - diagonal_abs
    row_dominant = float(np.mean(diagonal_abs > off_sum)) if n else 0.0
    column_dominant = float(np.mean(diagonal_abs > column_off_sum)) if n else 0.0
    positive = diagonal_abs[diagonal_abs > 0.0]
    features = {
        "lower_bandwidth": float(lower_bandwidth),
        "upper_bandwidth": float(upper_bandwidth),
        "column_width_mean": float(widths_array.mean()),
        "column_width_max": float(widths_array.max()),
        "distance_from_diagonal_mean": float(np.mean(distances)) if distances else 0.0,
        "distance_from_diagonal_std": float(np.std(distances)) if distances else 0.0,
        "difference_from_diagonal_mean": float(np.mean(differences)) if differences else 0.0,
        "difference_from_diagonal_std": float(np.std(differences)) if differences else 0.0,
        "row_max_difference_from_diagonal_mean": float(np.mean(row_max_differences))
        if row_max_differences
        else 0.0,
        "row_max_difference_from_diagonal_std": float(np.std(row_max_differences))
        if row_max_differences
        else 0.0,
        "diagonal_dominant_rows": row_dominant,
        "diagonal_dominant_columns": column_dominant,
        "diagonal_value_rate": float(positive.min() / positive.max()) if positive.size else 0.0,
    }
    return features


def gershgorin_features(matrix: np.ndarray) -> dict[str, float]:
    diagonal = np.diagonal(matrix)
    radii = np.abs(matrix).sum(axis=1) - np.abs(diagonal)
    centers = np.real(diagonal)
    upper = centers + radii
    lower = centers - radii
    lambda_max = float(np.max(np.abs(upper)))
    lambda_min = float(np.min(np.abs(lower)))
    if lambda_min <= 0.0:
        lambda_min = 1e-12
    overlap = 0.0
    intervals = sorted(zip(lower, upper))
    for (_, right), (left_next, _) in zip(intervals, intervals[1:]):
        overlap += max(0.0, right - left_next)
    return {
        "gershgorin_lambda_max": lambda_max,
        "gershgorin_lambda_min": lambda_min,
        "gershgorin_ratio": lambda_max / lambda_min,
        "gershgorin_overlap": overlap,
    }


def cassini_features(matrix: np.ndarray) -> dict[str, float]:
    diagonal = np.diagonal(matrix)
    radii = np.abs(matrix).sum(axis=1) - np.abs(diagonal)
    centers = np.real(diagonal)
    products = radii[:, None] * radii[None, :]
    distances = np.abs(centers[:, None] - centers[None, :])
    reach = np.sqrt(distances**2 + products)
    lambda_max = float(np.max(np.abs(centers)))
    lambda_min = float(np.min(np.abs(centers)))
    if lambda_min <= 0.0:
        lambda_min = 1e-12
    return {
        "cassini_lambda_max": lambda_max + float(np.max(radii)),
        "cassini_lambda_min": lambda_min,
        "cassini_ratio": (lambda_max + float(np.max(radii))) / lambda_min,
        "cassini_reach_mean": float(np.mean(reach)),
    }


def matrix_features(matrix: np.ndarray, condition: float) -> dict[str, float]:
    features: dict[str, float] = {}
    features.update(structure_features(matrix))
    features.update(value_features(matrix))
    features.update(diagonal_features(matrix))
    features.update(gershgorin_features(matrix))
    features.update(cassini_features(matrix))
    features["condition_number"] = float(condition)
    return features


def feature_view(features: dict[str, float], dataset: int) -> dict[str, float]:
    condition_keys = {
        "condition_number",
        "gershgorin_lambda_max",
        "gershgorin_lambda_min",
        "gershgorin_ratio",
        "gershgorin_overlap",
        "cassini_lambda_max",
        "cassini_lambda_min",
        "cassini_ratio",
        "cassini_reach_mean",
    }
    if dataset == 1:
        return dict(features)
    if dataset == 2:
        return {k: v for k, v in features.items() if k != "condition_number"}
    if dataset == 3:
        return {k: v for k, v in features.items() if k not in condition_keys}
    raise ValueError(f"feature view {dataset} has no tabular representation")


def raw_view(matrix: np.ndarray) -> dict[str, float]:
    return {f"raw_{i}": float(value) for i, value in enumerate(matrix.ravel())}
