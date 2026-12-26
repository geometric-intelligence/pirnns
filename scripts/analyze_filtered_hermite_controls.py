#!/usr/bin/env python3
"""Combine the matched-pole Hermite result with feature and memory controls."""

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
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml


CONDITIONS = (
    ("linear", "Linear, raw input"),
    ("tanh", "Tanh, raw input"),
    ("lifted_linear_recurrent", "Linear, lifted input"),
    ("raw_tanh_memoryless", "Tanh, no memory"),
)
COLORS = {"q1": "#4477AA", "q2": "#CC6677"}


def load_condition(root: Path, condition: str) -> list[dict]:
    runs = []
    for curve_path in sorted((root / condition).glob("seed_*/training_losses.json")):
        result_path = curve_path.parent / "job_result.yaml"
        if result_path.exists():
            with result_path.open() as handle:
                result = yaml.safe_load(handle)
            if not result.get("completed_at") and result.get("status") != "completed":
                continue
        with curve_path.open() as handle:
            curve = json.load(handle)
        if not curve.get("val_accuracies_per_bit"):
            continue
        runs.append(
            {
                "seed": int(curve_path.parent.name.removeprefix("seed_")),
                "q1": float(curve["val_accuracies_per_bit"]["channel_0"][-1]),
                "q2": float(curve["val_accuracies_per_bit"]["channel_1"][-1]),
            }
        )
    return runs


def summarize(baseline_dir: Path, controls_dir: Path) -> dict:
    pole = 0.95
    horizon = 100
    finite_target_variance = sum(
        1.0 - pole ** (2 * (time_index + 1)) for time_index in range(horizon)
    )
    summary = {
        "shared_target_pole_radius": pole,
        "analytic_memoryless_r_squared": {
            "stationary_limit": 1.0 - pole**2,
            "finite_horizon_T100": (
                horizon * (1.0 - pole**2) / finite_target_variance
            ),
        },
        "conditions": {},
        "interpretation": {
            "linear_raw": "has memory but cannot synthesize the q=2 innovation",
            "tanh_raw": "has both nonlinear feature synthesis and recurrence",
            "linear_lifted": "is given q=2 explicitly and tests memory alone",
            "tanh_memoryless": "has nonlinearity but cannot accumulate the pole",
        },
    }
    for condition, label in CONDITIONS:
        root = baseline_dir if condition in ("linear", "tanh") else controls_dir
        runs = load_condition(root, condition)
        condition_summary = {
            "label": label,
            "n_complete": len(runs),
            "seeds": [run["seed"] for run in runs],
        }
        for order in ("q1", "q2"):
            values = np.asarray([run[order] for run in runs], dtype=float)
            condition_summary[order] = {
                "values": values.tolist(),
                "mean": float(values.mean()) if len(values) else None,
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            }
        summary["conditions"][condition] = condition_summary
    return summary


def plot(summary: dict, output_path: Path) -> None:
    names = [condition for condition, _ in CONDITIONS]
    labels = [summary["conditions"][name]["label"] for name in names]
    x = np.arange(len(names), dtype=float)
    width = 0.35
    figure, axis = plt.subplots(figsize=(7.2, 4.1))
    for offset, order in zip((-0.5, 0.5), ("q1", "q2"), strict=True):
        means = [summary["conditions"][name][order]["mean"] for name in names]
        stds = [summary["conditions"][name][order]["std"] for name in names]
        axis.bar(
            x + offset * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            color=COLORS[order],
            label=order,
        )
    axis.axhline(0.0, color="0.55", linewidth=0.8)
    axis.set_xticks(x, labels, rotation=15, ha="right")
    axis.set_ylabel("validation $R^2$")
    axis.set_ylim(-0.08, 1.04)
    axis.set_title("Same target pole: functional order and memory are separable")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline_dir", type=Path)
    parser.add_argument("controls_dir", type=Path)
    args = parser.parse_args()
    summary = summarize(args.baseline_dir, args.controls_dir)
    output_json = args.controls_dir / "combined_proof_of_life_summary.json"
    output_figure = args.controls_dir / "combined_proof_of_life_r2.png"
    with output_json.open("w") as handle:
        json.dump(summary, handle, indent=2)
    plot(summary, output_figure)
    print(json.dumps(summary, indent=2))
    print(f"Saved {output_json}")
    print(f"Saved {output_figure}")


if __name__ == "__main__":
    main()
