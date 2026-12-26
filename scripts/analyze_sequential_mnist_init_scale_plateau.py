#!/usr/bin/env python3
"""Score sequential-MNIST initialization sweeps for a linear-loss plateau."""

from __future__ import annotations

# Resolve this checkout before any environment-installed package.
from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '__notebook__.py')).resolve()
_layout_root = next((p for p in _layout_file.parents if (p / 'pyproject.toml').is_file()), None)
if _layout_root is not None:
    _layout_sys.path.insert(0, str(_layout_root))
    _layout_sys.path.insert(0, str(_layout_root / 'src'))


import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml


def validation_indices(n_examples: int, count: int | None, seed: int) -> np.ndarray:
    if count is None or count >= n_examples:
        return np.arange(n_examples)
    return np.random.RandomState(seed).choice(n_examples, size=count, replace=False)


def deduplicate_curve(
    steps: list[int], losses: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    if len(steps) != len(losses):
        raise ValueError("steps and validation losses must have equal length")
    latest = {int(step): float(loss) for step, loss in zip(steps, losses, strict=True)}
    ordered_steps = np.asarray(sorted(latest), dtype=int)
    ordered_losses = np.asarray([latest[step] for step in ordered_steps], dtype=float)
    return ordered_steps, ordered_losses


def first_persistent_below(
    values: np.ndarray,
    threshold: float,
    start: int,
    persistence: int,
) -> int | None:
    for index in range(start, len(values) - persistence + 1):
        if np.all(values[index : index + persistence] < threshold):
            return index
    return None


def plateau_diagnostic(
    steps: np.ndarray,
    losses: np.ndarray,
    reference: float,
    tolerance: float,
    persistence: int,
    min_plateau_steps: int,
) -> dict:
    lower = reference * (1.0 - tolerance)
    upper = reference * (1.0 + tolerance)
    in_band = (losses >= lower) & (losses <= upper)
    entries = np.flatnonzero(in_band)
    if not len(entries):
        return {
            "band_lower": lower,
            "band_upper": upper,
            "entry_step": None,
            "escape_step": None,
            "dwell_steps": 0,
            "band_time_fraction": 0.0,
            "right_censored": False,
            "plateau": False,
        }

    entry = int(entries[0])
    escape = first_persistent_below(losses, lower, entry + 1, persistence)
    end = len(steps) - 1 if escape is None else escape
    dwell = int(steps[end] - steps[entry])
    right_censored = escape is None

    if end > entry:
        widths = np.diff(steps[entry : end + 1])
        band_time = float(np.sum(widths * in_band[entry:end]))
        band_fraction = band_time / max(float(steps[end] - steps[entry]), 1.0)
    else:
        band_fraction = 1.0

    return {
        "band_lower": lower,
        "band_upper": upper,
        "entry_step": int(steps[entry]),
        "escape_step": None if escape is None else int(steps[escape]),
        "dwell_steps": dwell,
        "band_time_fraction": band_fraction,
        "right_censored": right_censored,
        "plateau": bool(dwell >= min_plateau_steps and band_fraction >= 0.5),
    }


def read_run(
    run_dir: Path,
    labels: np.ndarray,
    linear_predictions: np.ndarray,
    tolerance: float,
    persistence: int,
    min_plateau_steps: int,
) -> dict | None:
    curve_path = run_dir / "training_losses.json"
    config_path = run_dir / "run_config.yaml"
    if not curve_path.is_file() or not config_path.is_file():
        return None

    curve = json.loads(curve_path.read_text())
    config = yaml.safe_load(config_path.read_text())
    steps, losses = deduplicate_curve(curve["steps"], curve["val_losses"])

    indices = validation_indices(
        len(labels),
        config.get("val_subset"),
        int(config.get("data_seed", 0)) + 1,
    )
    targets = np.eye(10, dtype=np.float32)[labels[indices]] - 0.1
    reference = float(np.square(linear_predictions[indices] - targets).mean())
    diagnostic = plateau_diagnostic(
        steps,
        losses,
        reference=reference,
        tolerance=tolerance,
        persistence=persistence,
        min_plateau_steps=min_plateau_steps,
    )
    return {
        "condition": run_dir.parent.name,
        "seed": int(config["seed"]),
        "init_scale": float(config["global_init_scale"]),
        "linear_reference_mse": reference,
        "final_val_loss": float(losses[-1]),
        "minimum_val_loss": float(losses.min()),
        **diagnostic,
        "steps": steps.tolist(),
        "val_losses": losses.tolist(),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = [key for key in rows[0] if key not in {"steps", "val_losses"}]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)


def plot_runs(path: Path, rows: list[dict], tolerance: float) -> None:
    figure, axis = plt.subplots(figsize=(7.1, 4.5))
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.92, len(rows)))
    ordered_rows = sorted(rows, key=lambda item: item["init_scale"])
    for color, row in zip(colors, ordered_rows, strict=True):
        label = f"s={row['init_scale']:g}"
        if row["plateau"]:
            label += f" (dwell {row['dwell_steps']} steps)"
        axis.plot(
            np.log10(np.asarray(row["steps"]) + 1.0),
            row["val_losses"],
            color=color,
            linewidth=1.7,
            label=label,
        )

    reference = float(np.mean([row["linear_reference_mse"] for row in rows]))
    axis.axhspan(
        reference * (1.0 - tolerance),
        reference * (1.0 + tolerance),
        color="0.6",
        alpha=0.14,
        linewidth=0,
        label=f"linear reference ±{100 * tolerance:g}%",
    )
    axis.axhline(reference, color="0.35", linestyle="--", linewidth=1.0)
    tick_steps = np.asarray([0, 10, 50, 100, 500, 1000, 4000])
    axis.set_xticks(np.log10(tick_steps + 1.0), [f"{step:g}" for step in tick_steps])
    axis.set_yscale("log")
    axis.set_xlabel("optimizer step")
    axis.set_ylabel("validation MSE")
    axis.set_title("Sequential MNIST: initialization-scale plateau screen")
    axis.legend(frameon=False, fontsize=8)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight")
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--linear-reference", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.1)
    parser.add_argument("--persistence", type=int, default=3)
    parser.add_argument("--min-plateau-steps", type=int, default=200)
    args = parser.parse_args()

    if not 0.0 < args.tolerance < 1.0:
        raise ValueError("tolerance must lie strictly between zero and one")
    with np.load(args.linear_reference) as artifacts:
        labels = artifacts["labels"].copy()
        predictions = artifacts["test_prediction"].copy()

    rows = [
        result
        for run_dir in sorted(args.sweep_dir.glob("*/seed_*"))
        if (
            result := read_run(
                run_dir,
                labels,
                predictions,
                tolerance=args.tolerance,
                persistence=args.persistence,
                min_plateau_steps=args.min_plateau_steps,
            )
        )
        is not None
    ]
    if not rows:
        raise RuntimeError(f"No completed runs found under {args.sweep_dir}")

    out_dir = args.out_dir or args.sweep_dir / "plateau_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "runs.csv", rows)
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "definition": (
                    "A plateau enters the ±tolerance band around the empirical "
                    "linear-reference MSE and dwells for at least the requested "
                    "number of optimizer steps before three consecutive "
                    "validation points fall below the band."
                ),
                "tolerance": args.tolerance,
                "persistence": args.persistence,
                "min_plateau_steps": args.min_plateau_steps,
                "runs": rows,
            },
            indent=2,
        )
    )
    plot_runs(out_dir / "init_scale_plateau_screen.png", rows, args.tolerance)
    print(f"Analyzed {len(rows)} runs -> {out_dir}")


if __name__ == "__main__":
    main()
