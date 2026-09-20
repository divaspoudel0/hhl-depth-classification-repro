from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import dataclass

import numpy as np

from .config import Config
from .hhl import measure_task
from .matrices import generate_matrix_set, ideal_matrix


@dataclass(frozen=True)
class DepthRecord:
    size: int
    sparsity: int
    kappa: float
    depth: float
    censored: bool
    seconds: float


def _payloads(entries: list[dict], config: Config) -> list[dict]:
    return [
        {
            "index": index,
            "matrix": entry["matrix"],
            "instruction_cap": config.instruction_cap,
            "depth_cap": config.decompose_depth_cap,
            "max_seconds": config.max_seconds,
        }
        for index, entry in enumerate(entries)
    ]


def measure_batch(
    entries: list[dict], config: Config, on_result=None
) -> list[dict]:
    workers = max(1, min(len(entries), config.workers))
    payloads = _payloads(entries, config)
    if workers == 1:
        results = []
        for payload in payloads:
            result = measure_task(payload)
            results.append(result)
            if on_result is not None:
                on_result(result)
        return results
    context = mp.get_context("fork")
    collected: list[dict] = []
    with context.Pool(processes=workers) as pool:
        for result in pool.imap_unordered(measure_task, payloads, chunksize=1):
            collected.append(result)
            if on_result is not None:
                on_result(result)
    collected.sort(key=lambda item: item["index"])
    return collected


def depth_stage(config: Config) -> list[dict]:
    entries = generate_matrix_set(
        config.sizes, config.matrices_per_size, config.kappa_max, config.seed
    )
    results = measure_batch(entries, config)
    rows = []
    for entry, result in zip(entries, results):
        rows.append(
            {
                "size": int(entry["size"]),
                "sparsity": int(entry["sparsity"]),
                "kappa": float(entry["kappa"]),
                "depth": float(result["depth"]),
                "censored": bool(result["censored"]),
                "seconds": float(result["seconds"]),
            }
        )
    return rows


def ideal_stage(config: Config, on_size=None) -> list[dict]:
    local = Config(
        **{
            **config.as_dict(),
            "instruction_cap": config.ideal_instruction_cap,
            "decompose_depth_cap": config.ideal_depth_cap,
            "max_seconds": config.ideal_max_seconds,
        }
    )
    rows = []
    for size in config.ideal_sizes:
        entry = {"matrix": ideal_matrix(size)}
        result = measure_batch([entry], local)[0]
        row = {
            "size": int(size),
            "depth": float(result["depth"]),
            "censored": bool(result["censored"]),
            "seconds": float(result["seconds"]),
            "qubits": int(result["qubits"]),
        }
        rows.append(row)
        if on_size is not None:
            on_size(row)
    return rows
