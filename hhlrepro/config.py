from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Config:
    seed: int = 20250528
    sizes: tuple[int, ...] = (2, 4, 8, 16)
    matrices_per_size: int = 1200
    size_counts: dict[str, int] | None = None
    kappa_max: float = 1000.0
    depth_cutoff: float = 1_000_000.0
    alternate_cutoff: float = 500_000.0
    decompose_depth_cap: float = 1_500_000.0
    instruction_cap: int = 4_000_000
    ideal_sizes: tuple[int, ...] = (2, 4, 8, 16, 32, 64, 128)
    ideal_depth_cap: float = 40_000_000.0
    ideal_instruction_cap: int = 40_000_000
    ideal_max_seconds: float = 10_800.0
    max_seconds: float = 420.0
    workers: int = 16
    feature_sets: tuple[int, ...] = (1, 2, 3, 4)
    test_fraction: float = 0.2
    cv_folds: int = 5
    iris_draws: int = 8301
    iris_like_bins: int = 5
    iris_like_pool: int = 1200
    seeds: tuple[int, ...] = (0, 1, 2)
    run_stages: tuple[str, ...] = ("ideal", "depth", "classify", "iris_like")

    def count_for(self, size: int) -> int:
        if not self.size_counts:
            return int(self.matrices_per_size)
        return int(self.size_counts.get(str(size), 0))

    def matrix_total(self) -> int:
        return sum(self.count_for(size) for size in self.sizes)

    @classmethod
    def load(cls, path: Path) -> "Config":
        raw: dict[str, Any] = {}
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
        allowed = set(cls.__dataclass_fields__)
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        sequence_fields = {"sizes", "ideal_sizes", "feature_sets", "seeds", "run_stages"}
        normalised = {
            key: tuple(value) if key in sequence_fields else value
            for key, value in raw.items()
        }
        return cls(**normalised)

    def as_dict(self) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for key in self.__dataclass_fields__:
            value = getattr(self, key)
            output[key] = list(value) if isinstance(value, tuple) else value
        return output
