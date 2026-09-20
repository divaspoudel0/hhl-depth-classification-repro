from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

from .config import Config
from .pipeline import (
    classify_stage,
    ideal_curve,
    iris_depth_frame,
    iris_like_frame,
    iris_like_stage,
    iris_transfer_stage,
    random_depth_frame,
    summarise_depth,
)

CONFIG_PATH = Path(__file__).resolve().parent.parent / "repro_config.json"
OUTPUT_ROOT = Path("results")

try:
    import orx_run as orx
except Exception as exc:
    sys.stderr.write(f"orx_run unavailable ({exc!r}), so this run reports no progress\n")

    class _Off:
        def __getattr__(self, name):
            return self

        def __call__(self, *args, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    orx = _Off()


def _emit(prefix: str, payload: dict) -> None:
    print(f"RESULT {prefix} {json.dumps(payload, default=str)}", flush=True)


class Reporter:
    def __init__(self, config: Config) -> None:
        self.phases = self._plan(config)
        orx.plan(self.phases)
        first = self.phases[0]
        self.run = orx.progress(
            phase=first["phase"], total=first.get("of"), unit=first.get("unit")
        )
        self.current = first["phase"]

    @staticmethod
    def _plan(config: Config) -> list[dict]:
        phases = []
        if "ideal" in config.run_stages:
            phases.append(
                {"phase": "ideal", "of": len(config.ideal_sizes), "unit": "sizes"}
            )
        if "depth" in config.run_stages:
            phases.append(
                {
                    "phase": "depth",
                    "of": len(config.sizes) * config.matrices_per_size,
                    "unit": "matrices",
                }
            )
        if "classify" in config.run_stages:
            phases.append(
                {"phase": "classify", "of": len(config.feature_sets) * 2, "unit": "models"}
            )
        if "iris" in config.run_stages or "iris_like" in config.run_stages:
            phases.append(
                {"phase": "iris", "of": config.iris_draws, "unit": "matrices"}
            )
        if "iris_like" in config.run_stages:
            phases.append(
                {"phase": "iris_like", "of": config.iris_like_pool, "unit": "matrices"}
            )
        if not phases:
            phases.append({"phase": "run"})
        return phases

    def enter(self, name: str, total: int | None = None, unit: str | None = None) -> None:
        if name == self.current:
            return
        self.run.phase(name, total=total, unit=unit)
        self.current = name

    def step(self, step: int, **metrics) -> None:
        self.run.step(step, **metrics)

    def row(self, name: str, **cells) -> None:
        self.run.row(name, **cells)


def main() -> int:
    config = Config.load(CONFIG_PATH)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    reporter = Reporter(config)
    summary: dict[str, dict] = {}
    print(f"config {json.dumps(config.as_dict())}", flush=True)

    if "ideal" in config.run_stages:
        reporter.enter("ideal", len(config.ideal_sizes), "sizes")
        done = [0]

        def on_size(row: dict) -> None:
            done[0] += 1
            reporter.step(done[0], depth=row["depth"])
            reporter.row("ideal", size=row["size"], depth=row["depth"])
            print(
                f"IDEAL n={row['size']} depth={row['depth']:,.0f} censored={row['censored']} "
                f"seconds={row['seconds']:.1f}",
                flush=True,
            )

        rows = ideal_curve(config, on_size)
        curve = summarize_curve(rows)
        summary["ideal"] = curve
        _emit("ideal", curve)

    frame = None
    if "depth" in config.run_stages:
        reporter.enter(
            "depth", len(config.sizes) * config.matrices_per_size, "matrices"
        )
        reporter.step(0)
        done = [0]

        def on_matrix(result: dict) -> None:
            done[0] += 1
            reporter.step(done[0], depth=result["depth"])

        frame = random_depth_frame(config, on_matrix)
        depth_summary = summarise_depth(frame, config.depth_cutoff)
        alt_summary = summarise_depth(frame, config.alternate_cutoff)
        summary["depth"] = depth_summary
        summary["depth_alternate"] = alt_summary
        _emit("depth", depth_summary)
        _emit("depth_alternate", alt_summary)

    if "classify" in config.run_stages:
        if frame is None:
            frame = random_depth_frame(config)
        reporter.enter("classify", len(config.feature_sets) * 2, "models")
        done = [0]

        def on_model(tag: str, dataset: str, scores: dict) -> None:
            done[0] += 1
            reporter.step(done[0], accuracy=scores["accuracy"], f1=scores["f1"])
            reporter.row("models", model=f"{tag}/{dataset}", **scores)

        primary = classify_stage(
            config, frame, config.depth_cutoff, "primary", on_model
        )
        alternate = classify_stage(
            config, frame, config.alternate_cutoff, "alternate", on_model
        )
        summary["classify"] = primary
        summary["classify_alternate"] = alternate
        _emit("classify", primary)
        _emit("classify_alternate", alternate)

    iris_frame = None
    if "iris" in config.run_stages or "iris_like" in config.run_stages:
        reporter.enter("iris", config.iris_draws, "matrices")
        reporter.step(0)
        done = [0]

        def on_iris(result: dict) -> None:
            done[0] += 1
            reporter.step(done[0], depth=result["depth"])

        iris_frame = iris_depth_frame(config, on_iris)
        summary["iris_dataset"] = {
            "samples": int(len(iris_frame)),
            "positive_rate": float((iris_frame["depth"] < config.depth_cutoff).mean()),
            "median_kappa": float(iris_frame["kappa"].median()),
            "median_depth": float(iris_frame["depth"].median()),
        }
        _emit("iris_dataset", summary["iris_dataset"])

    if "iris" in config.run_stages:
        if frame is None:
            frame = random_depth_frame(config)
        transfer = iris_transfer_stage(config, frame, iris_frame)
        summary["iris_transfer"] = transfer
        _emit("iris_transfer", transfer)

    if "iris_like" in config.run_stages:
        reporter.enter("iris_like", config.iris_like_pool, "matrices")
        reporter.step(0)
        done = [0]

        def on_pool(result: dict) -> None:
            done[0] += 1
            reporter.step(done[0], depth=result["depth"])

        pool = iris_like_frame(config, config.iris_like_pool, on_pool)
        matched = iris_like_stage(config, iris_frame, pool)
        summary["iris_like"] = matched
        _emit("iris_like", matched)

    output = OUTPUT_ROOT / "summary.json"
    output.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"wrote {output}", flush=True)
    return 0


def summarize_curve(rows: list[dict]) -> dict:
    measured = {int(row["size"]): float(row["depth"]) for row in rows}
    ratios = {}
    for size in sorted(measured):
        previous = measured.get(size // 2)
        if previous:
            ratios[str(size)] = measured[size] / previous
    censored = [int(row["size"]) for row in rows if row["censored"]]
    return {
        "depths": measured,
        "growth_ratio_per_doubling": ratios,
        "censored_sizes": censored,
        "max_size": max(measured) if measured else 0,
        "max_depth": max(measured.values()) if measured else 0,
    }


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
