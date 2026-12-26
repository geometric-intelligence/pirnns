#!/usr/bin/env python3
"""Compare joint and single-output filtered-Hermite order acquisition."""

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


COLORS = ("#4477AA", "#EE6677", "#228833", "#AA3377")


def sustained_crossing(
    steps: np.ndarray, values: np.ndarray, threshold: float, consecutive: int = 3
) -> int | None:
    above = values >= threshold
    for index in range(max(0, len(values) - consecutive + 1)):
        if above[index : index + consecutive].all():
            return int(steps[index])
    return None


def load_single_runs(root: Path) -> dict[int, list[dict]]:
    runs: dict[int, list[dict]] = {}
    for path in sorted(root.glob("q*/seed_*/training_losses.json")):
        run_dir = path.parent
        config = yaml.safe_load((run_dir / "run_config.yaml").read_text())
        curve = json.loads(path.read_text())
        steps = np.asarray(curve.get("steps", []), dtype=int)
        if not len(steps) or steps[-1] < int(config["max_steps"]):
            continue
        order = int(config["hermite_orders"][0])
        values = np.asarray(curve["val_accuracies_per_bit"]["channel_0"], dtype=float)
        runs.setdefault(order, []).append(
            {
                "seed": int(run_dir.name.removeprefix("seed_")),
                "steps": steps,
                "r_squared": values,
            }
        )
    return runs


def load_joint_runs(root: Path) -> dict[int, list[dict]]:
    runs: dict[int, list[dict]] = {order: [] for order in range(1, 5)}
    for path in sorted((root / "raw_tanh_rate").glob("seed_*/training_losses.json")):
        run_dir = path.parent
        config = yaml.safe_load((run_dir / "run_config.yaml").read_text())
        curve = json.loads(path.read_text())
        steps = np.asarray(curve.get("steps", []), dtype=int)
        if not len(steps) or steps[-1] < int(config["max_steps"]):
            continue
        for channel, order in enumerate(config["hermite_orders"]):
            runs[order].append(
                {
                    "seed": int(run_dir.name.removeprefix("seed_")),
                    "steps": steps,
                    "r_squared": np.asarray(
                        curve["val_accuracies_per_bit"][f"channel_{channel}"],
                        dtype=float,
                    ),
                }
            )
    return runs


def summarize_group(runs: dict[int, list[dict]], threshold: float) -> dict:
    output = {}
    for order in range(1, 5):
        order_runs = runs.get(order, [])
        final = np.asarray([run["r_squared"][-1] for run in order_runs])
        crossings = [
            sustained_crossing(run["steps"], run["r_squared"], threshold)
            for run in order_runs
        ]
        finite = np.asarray([value for value in crossings if value is not None])
        output[str(order)] = {
            "n": len(order_runs),
            "final_values": final.tolist(),
            "final_mean": float(final.mean()) if len(final) else None,
            "final_std": float(final.std(ddof=1)) if len(final) > 1 else 0.0,
            "acquisition_steps": crossings,
            "acquisition_fraction": (
                float(len(finite) / len(crossings)) if crossings else None
            ),
            "acquisition_mean": float(finite.mean()) if len(finite) else None,
            "acquisition_std": float(finite.std(ddof=1)) if len(finite) > 1 else 0.0,
        }
    return output


def plot(
    single_runs: dict[int, list[dict]], summary: dict, output_path: Path
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(11.3, 3.5))
    for order in range(1, 5):
        runs = single_runs.get(order, [])
        if not runs:
            continue
        common_steps = sorted(set.intersection(*(set(run["steps"]) for run in runs)))
        values = []
        for run in runs:
            lookup = {step: index for index, step in enumerate(run["steps"])}
            values.append([run["r_squared"][lookup[step]] for step in common_steps])
        values = np.asarray(values)
        mean = values.mean(axis=0)
        error = values.std(axis=0) / np.sqrt(len(values))
        axes[0].plot(common_steps, mean, color=COLORS[order - 1], label=rf"$q={order}$")
        axes[0].fill_between(
            common_steps,
            mean - error,
            mean + error,
            color=COLORS[order - 1],
            alpha=0.16,
            linewidth=0,
        )
    axes[0].axhline(summary["threshold"], color="0.5", linestyle="--", linewidth=0.9)
    axes[0].set_xlabel("optimizer step")
    axes[0].set_ylabel(r"validation $R^2$")
    axes[0].set_ylim(-0.08, 1.04)
    axes[0].set_title("A  Orders trained in isolation")
    axes[0].legend(frameon=False, ncol=2)

    x = np.arange(1, 5)
    for label, group, color, marker in (
        ("joint outputs", "joint", "#4477AA", "o"),
        ("single output", "single", "#EE6677", "s"),
    ):
        means = np.asarray(
            [summary[group][str(order)]["acquisition_mean"] for order in x], dtype=float
        )
        errors = np.asarray(
            [summary[group][str(order)]["acquisition_std"] for order in x], dtype=float
        )
        axes[1].errorbar(x, means, yerr=errors, marker=marker, color=color, capsize=3, label=label)
    axes[1].set_xlabel("Hermite order $q$")
    axes[1].set_ylabel(rf"step to sustained $R^2\geq {summary['threshold']:.2f}$")
    axes[1].set_title("B  Intrinsic order difficulty vs competition")
    axes[1].legend(frameon=False)

    width = 0.35
    for offset, label, group, color in (
        (-0.5, "joint outputs", "joint", "#4477AA"),
        (0.5, "single output", "single", "#EE6677"),
    ):
        means = [summary[group][str(order)]["final_mean"] for order in x]
        errors = [summary[group][str(order)]["final_std"] for order in x]
        axes[2].bar(x + offset * width, means, width, yerr=errors, color=color, capsize=2, label=label)
    axes[2].set_xlabel("Hermite order $q$")
    axes[2].set_ylabel(r"final validation $R^2$")
    axes[2].set_ylim(0.0, 1.04)
    axes[2].set_title("C  Final learnability")
    axes[2].legend(frameon=False)

    axes[1].set_xticks(range(1, 5))
    axes[2].set_xticks(range(1, 5))
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Filtered Hermite single-order controls")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("joint_dir", type=Path)
    parser.add_argument("single_dir", type=Path)
    parser.add_argument("--threshold", type=float, default=0.75)
    args = parser.parse_args()
    single_runs = load_single_runs(args.single_dir)
    joint_runs = load_joint_runs(args.joint_dir)
    summary = {
        "threshold": args.threshold,
        "definition": (
            "Single-output controls test whether increasing acquisition time "
            "with Hermite order persists without competition among outputs."
        ),
        "joint": summarize_group(joint_runs, args.threshold),
        "single": summarize_group(single_runs, args.threshold),
    }
    path = args.single_dir / "single_vs_joint_order_summary.json"
    path.write_text(json.dumps(summary, indent=2))
    figure_path = args.single_dir / "single_vs_joint_order_benchmark.png"
    plot(single_runs, summary, figure_path)
    print(json.dumps(summary, indent=2))
    print(f"Saved {figure_path}")


if __name__ == "__main__":
    main()
