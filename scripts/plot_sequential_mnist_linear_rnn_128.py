#!/usr/bin/env python3
"""Plot matched 128-state linear-RNN validation curves and summarize endpoints."""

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


def deduplicate(steps: list[int], losses: list[float]) -> tuple[np.ndarray, np.ndarray]:
    latest = {int(step): float(loss) for step, loss in zip(steps, losses, strict=True)}
    ordered = np.asarray(sorted(latest), dtype=int)
    return ordered, np.asarray([latest[step] for step in ordered], dtype=float)


def validation_indices(n: int, count: int | None, seed: int) -> np.ndarray:
    if count is None or count >= n:
        return np.arange(n)
    return np.random.RandomState(seed).choice(n, size=count, replace=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--linear-reference", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    runs = []
    for run_dir in sorted(args.sweep_dir.glob("linear128/seed_*")):
        curve = json.loads((run_dir / "training_losses.json").read_text())
        config = yaml.safe_load((run_dir / "run_config.yaml").read_text())
        steps, losses = deduplicate(curve["steps"], curve["val_losses"])
        runs.append({
            "seed": int(config["seed"]),
            "steps": steps,
            "losses": losses,
            "config": config,
        })
    if not runs:
        raise RuntimeError(f"No runs found under {args.sweep_dir}")
    common_steps = runs[0]["steps"]
    if any(not np.array_equal(run["steps"], common_steps) for run in runs[1:]):
        raise RuntimeError("Validation steps differ across seeds")
    curves = np.stack([run["losses"] for run in runs])

    with np.load(args.linear_reference) as artifact:
        labels = artifact["labels"]
        predictions = artifact["test_prediction"]
    config = runs[0]["config"]
    indices = validation_indices(
        len(labels), config.get("val_subset"), int(config.get("data_seed", 0)) + 1
    )
    targets = np.eye(10, dtype=np.float32)[labels[indices]] - 0.1
    reference = float(np.square(predictions[indices] - targets).mean())

    mean = curves.mean(axis=0)
    sem = curves.std(axis=0, ddof=1) / np.sqrt(len(runs))
    final_values = curves[:, -1]
    final_mean = float(final_values.mean())
    final_sem = float(final_values.std(ddof=1) / np.sqrt(len(runs)))
    tail = common_steps >= 8000
    tail_slopes = [
        float(np.polyfit(common_steps[tail], curve[tail], 1)[0]) for curve in curves
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "seed": run["seed"],
            "final_step": int(common_steps[-1]),
            "final_val_mse": float(run["losses"][-1]),
            "minimum_val_mse": float(run["losses"].min()),
            "tail_slope_per_1000_steps": tail_slopes[index] * 1000.0,
        }
        for index, run in enumerate(runs)
    ]
    with (args.out_dir / "linear128_seed_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    checkpoints = {}
    for step in (1000, 3000, 5000, 8000, 10000):
        where = np.flatnonzero(common_steps == step)
        if len(where):
            index = int(where[0])
            checkpoints[str(step)] = {
                "mean": float(mean[index]),
                "sem": float(sem[index]),
            }
    summary = {
        "n_seeds": len(runs),
        "hidden_size": 128,
        "dynamics_type": "rate",
        "activation": "Identity",
        "linear_filter_reference_mse": reference,
        "final_step": int(common_steps[-1]),
        "final_mse_mean": final_mean,
        "final_mse_sem": final_sem,
        "final_gap_absolute": final_mean - reference,
        "final_gap_percent_of_reference": 100.0 * (final_mean / reference - 1.0),
        "mean_tail_slope_per_1000_steps": float(np.mean(tail_slopes) * 1000.0),
        "checkpoints": checkpoints,
        "runs": rows,
    }
    (args.out_dir / "linear128_summary.json").write_text(json.dumps(summary, indent=2))

    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    for axis in axes:
        for curve in curves:
            axis.plot(common_steps, curve, color="0.65", linewidth=1.0, alpha=0.55)
        axis.fill_between(
            common_steps, mean - sem, mean + sem, color="#0072B2", alpha=0.2, linewidth=0
        )
        axis.plot(common_steps, mean, color="#0072B2", linewidth=2.2, label="128-state linear RNN")
        axis.axhline(
            reference, color="#CC79A7", linestyle=(0, (6, 3)), linewidth=1.8,
            label="unrestricted linear filter",
        )
        axis.grid(axis="y", color="0.90", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlabel("optimizer step")
    axes[0].set_xlim(0, 10000)
    axes[0].set_yscale("log")
    axes[0].set_title("Full training trace")
    axes[0].set_ylabel("validation MSE")
    axes[1].set_xlim(7000, 10000)
    late = common_steps >= 7000
    late_lower = min(reference, float(curves[:, late].min()))
    late_upper = max(reference, float(curves[:, late].max()))
    late_padding = 0.08 * (late_upper - late_lower)
    axes[1].set_ylim(late_lower - late_padding, late_upper + late_padding)
    axes[1].set_title("Late-training zoom")
    axes[1].set_ylabel("validation MSE")
    axes[1].legend(frameon=False, fontsize=8.5)
    figure.suptitle("Sequential MNIST: 128-state linear rate RNN (5 seeds)")
    figure.tight_layout()
    figure.savefig(args.out_dir / "linear128_training_traces.png", dpi=220, bbox_inches="tight")
    figure.savefig(args.out_dir / "linear128_training_traces.pdf", bbox_inches="tight")
    plt.close(figure)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
