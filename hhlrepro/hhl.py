from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np

warnings.filterwarnings("ignore")

from qiskit.algorithms.linear_solvers import HHL  # noqa: E402

MAX_DECOMPOSITION_ROUNDS = 40


@dataclass(frozen=True)
class DepthMeasurement:
    depth: float
    censored: bool
    decomposition_rounds: int
    qubits: int
    gate_count: int
    seconds: float


def build_circuit(matrix: np.ndarray, vector: np.ndarray):
    built = HHL().construct_circuit(matrix, vector)
    if isinstance(built, tuple):
        return built[0]
    return built


def is_elementary(circuit) -> bool:
    return all(getattr(item.operation, "definition", None) is None for item in circuit.data)


def full_depth(
    circuit, instruction_cap: int, depth_cap: float, deadline: float | None = None
) -> tuple[float, bool, int, int]:
    """Decompose every gate; stop early once depth provably exceeds the cutoff."""
    current = circuit
    gate_count = len(current.data)
    for round_index in range(1, MAX_DECOMPOSITION_ROUNDS + 1):
        depth = float(current.depth())
        if depth > depth_cap or gate_count > instruction_cap:
            return depth, True, round_index - 1, gate_count
        if deadline is not None and time.perf_counter() > deadline:
            return depth, True, round_index - 1, gate_count
        if is_elementary(current):
            return depth, False, round_index - 1, gate_count
        current = current.decompose()
        gate_count = len(current.data)
    return float(current.depth()), True, MAX_DECOMPOSITION_ROUNDS, gate_count


def measure(
    matrix: np.ndarray,
    vector: np.ndarray,
    instruction_cap: int,
    depth_cap: float,
    max_seconds: float,
) -> DepthMeasurement:
    started = time.perf_counter()
    circuit = build_circuit(matrix, vector)
    depth, censored, rounds, gate_count = full_depth(
        circuit, instruction_cap, depth_cap, started + max_seconds
    )
    return DepthMeasurement(
        depth=depth,
        censored=censored,
        decomposition_rounds=rounds,
        qubits=int(circuit.num_qubits),
        gate_count=int(gate_count),
        seconds=time.perf_counter() - started,
    )


def measure_task(payload: dict) -> dict:
    matrix = payload["matrix"]
    vector = np.ones(matrix.shape[0], dtype=float) / np.sqrt(matrix.shape[0])
    result = measure(
        matrix,
        vector,
        payload["instruction_cap"],
        payload["depth_cap"],
        payload["max_seconds"],
    )
    return {
        "index": payload["index"],
        "depth": result.depth,
        "censored": result.censored,
        "decomposition_rounds": result.decomposition_rounds,
        "qubits": result.qubits,
        "gate_count": result.gate_count,
        "seconds": result.seconds,
    }
