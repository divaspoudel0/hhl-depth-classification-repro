from __future__ import annotations

import multiprocessing as mp
import os
import threading
import time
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


class Heartbeat:
    """Prints an activity line while a single measurement runs, so a long
    decomposition is distinguishable from a hang."""

    def __init__(self, label: str, period: float = 30.0) -> None:
        self.label = label
        self.period = period
        self._stop = threading.Event()
        self._started = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self.period):
            elapsed = time.perf_counter() - self._started
            print(f"{self.label} still running after {elapsed:.0f}s", flush=True)

    def __enter__(self) -> "Heartbeat":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> bool:
        self._stop.set()
        return False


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
    with context.Pool(processes=workers) as pool, Heartbeat(
        f"depth batch of {len(payloads)}", period=120.0
    ):
        for result in pool.imap_unordered(measure_task, payloads, chunksize=1):
            collected.append(result)
            if on_result is not None:
                on_result(result)
    collected.sort(key=lambda item: item["index"])
    return collected


def ideal_stage(config: Config, sizes=None, on_size=None) -> list[dict]:
    local = Config(
        **{
            **config.as_dict(),
            "instruction_cap": config.ideal_instruction_cap,
            "decompose_depth_cap": config.ideal_depth_cap,
            "max_seconds": config.ideal_max_seconds,
        }
    )
    rows = []
    for size in sizes if sizes is not None else config.ideal_sizes:
        entry = {"matrix": ideal_matrix(size)}
        with Heartbeat(f"IDEAL n={size}"):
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
