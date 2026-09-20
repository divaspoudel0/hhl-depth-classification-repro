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


def _emit(prefix: str, payload: dict) -> None:
    print(f"RESULT {prefix} {json.dumps(payload, default=str)}", flush=True)


def main() -> int:
    config = Config.load(CONFIG_PATH)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}

    print(f"config {json.dumps(config.as_dict())}", flush=True)

    if "ideal" in config.run_stages:
        rows = ideal_curve(config)
        for row in rows:
            print(
                f"IDEAL n={row['size']} depth={row['depth']:,.0f} censored={row['censored']} "
                f"seconds={row['seconds']:.1f}",
                flush=True,
            )
        curve = summarize_curve(rows)
        summary["ideal"] = curve
        _emit("ideal", curve)

    frame = None
    if "depth" in config.run_stages:
        frame = random_depth_frame(config)
        depth_summary = summarise_depth(frame, config.depth_cutoff)
        alt_summary = summarise_depth(frame, config.alternate_cutoff)
        summary["depth"] = depth_summary
        summary["depth_alternate"] = alt_summary
        _emit("depth", depth_summary)
        _emit("depth_alternate", alt_summary)

    if "classify" in config.run_stages:
        if frame is None:
            frame = random_depth_frame(config)
        primary = classify_stage(config, frame, config.depth_cutoff, "primary")
        alternate = classify_stage(config, frame, config.alternate_cutoff, "alternate")
        summary["classify"] = primary
        summary["classify_alternate"] = alternate
        _emit("classify", primary)
        _emit("classify_alternate", alternate)

    iris_frame = None
    if "iris" in config.run_stages or "iris_like" in config.run_stages:
        iris_frame = iris_depth_frame(config)
        summary["iris_dataset"] = {
            "samples": int(len(iris_frame)),
            "positive_rate": float(
                (iris_frame["depth"] < config.depth_cutoff).mean()
            ),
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
        pool = iris_like_frame(config, config.iris_like_pool)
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
