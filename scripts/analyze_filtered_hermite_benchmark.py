#!/usr/bin/env python3
"""Analyze the controlled filtered-Hermite functional-order benchmark."""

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
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml


CONDITION_ORDER = (
    "raw_linear",
    "raw_tanh_rate",
    "raw_tanh_voltage",
    "lifted_linear",
    "raw_tanh_memoryless",
)
CONDITION_LABELS = {
    "raw_linear": "linear\nraw input",
    "raw_tanh_rate": "tanh rate\nraw input",
    "raw_tanh_voltage": "tanh voltage\nraw input",
    "lifted_linear": "linear\nlifted input",
    "raw_tanh_memoryless": "tanh rate\nno recurrence",
}
ORDER_COLORS = ("#4477AA", "#EE6677", "#228833", "#AA3377")


def normalized_hermite(x: np.ndarray, order: int) -> np.ndarray:
    """Return probabilists' Hermite polynomial He_q(x) / sqrt(q!)."""
    if order == 0:
        return np.ones_like(x)
    if order == 1:
        return x
    previous, current = np.ones_like(x), x
    for degree in range(1, order):
        previous, current = current, x * current - degree * previous
    return current / np.sqrt(float(math.factorial(order)))


def load_runs(sweep_dir: Path, include_partial: bool) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = {}
    for curve_path in sorted(sweep_dir.glob("*/seed_*/training_losses.json")):
        condition = curve_path.parents[1].name
        run_dir = curve_path.parent
        with curve_path.open() as handle:
            curve = json.load(handle)
        with (run_dir / "run_config.yaml").open() as handle:
            config = yaml.safe_load(handle)
        steps = np.asarray(curve.get("steps", []), dtype=int)
        complete = bool(len(steps) and steps[-1] >= int(config["max_steps"]))
        if not steps.size or (not include_partial and not complete):
            continue
        metadata_path = run_dir / "task_metadata.json"
        metadata = json.loads(metadata_path.read_text())
        orders = [entry["hermite_order"] for entry in metadata["channel_order"]]
        values = np.asarray(
            [
                curve["val_accuracies_per_bit"][f"channel_{index}"]
                for index in range(len(orders))
            ],
            dtype=float,
        )
        runs.setdefault(condition, []).append(
            {
                "seed": int(run_dir.name.removeprefix("seed_")),
                "steps": steps,
                "orders": orders,
                "r_squared": values,
                "complete": complete,
                "run_dir": str(run_dir),
            }
        )
    return runs


def first_sustained_crossing(
    steps: np.ndarray,
    values: np.ndarray,
    threshold: float,
    consecutive: int = 3,
) -> int | None:
    above = values >= threshold
    for index in range(max(0, len(values) - consecutive + 1)):
        if above[index : index + consecutive].all():
            return int(steps[index])
    return None


def summarize(runs: dict[str, list[dict]], threshold: float) -> dict:
    rng = np.random.RandomState(314159)
    x = rng.standard_normal(500_000)
    innovations = np.stack(
        [normalized_hermite(x, order) for order in range(1, 5)], axis=1
    )
    pole = 0.95
    horizon = 100
    finite_target_variance = sum(
        1.0 - pole ** (2 * (time_index + 1)) for time_index in range(horizon)
    )
    summary: dict = {
        "target": {
            "orders": [1, 2, 3, 4],
            "shared_pole_radius": pole,
            "empirical_innovation_correlation": np.corrcoef(
                innovations, rowvar=False
            ).tolist(),
            "analytic_raw_linear_final_r_squared": [1.0, 0.0, 0.0, 0.0],
            "analytic_lifted_linear_final_r_squared": [1.0] * 4,
            "analytic_memoryless_stationary_r_squared": 1.0 - pole**2,
            "analytic_memoryless_finite_horizon_r_squared": (
                horizon * (1.0 - pole**2) / finite_target_variance
            ),
        },
        "acquisition_threshold": threshold,
        "conditions": {},
    }
    for condition in CONDITION_ORDER:
        condition_runs = runs.get(condition, [])
        entry: dict = {
            "n_runs": len(condition_runs),
            "n_complete": sum(run["complete"] for run in condition_runs),
            "seeds": [run["seed"] for run in condition_runs],
            "orders": {},
        }
        if not condition_runs:
            summary["conditions"][condition] = entry
            continue
        for channel, order in enumerate(condition_runs[0]["orders"]):
            final_values = np.asarray(
                [run["r_squared"][channel, -1] for run in condition_runs]
            )
            crossings = [
                first_sustained_crossing(
                    run["steps"], run["r_squared"][channel], threshold
                )
                for run in condition_runs
            ]
            finite_crossings = np.asarray(
                [value for value in crossings if value is not None], dtype=float
            )
            entry["orders"][str(order)] = {
                "final_r_squared": final_values.tolist(),
                "final_mean": float(final_values.mean()),
                "final_std": (
                    float(final_values.std(ddof=1)) if len(final_values) > 1 else 0.0
                ),
                "acquisition_steps": crossings,
                "acquisition_fraction": float(len(finite_crossings) / len(crossings)),
                "acquisition_mean": (
                    float(finite_crossings.mean()) if len(finite_crossings) else None
                ),
                "acquisition_std": (
                    float(finite_crossings.std(ddof=1))
                    if len(finite_crossings) > 1
                    else 0.0
                ),
            }
        summary["conditions"][condition] = entry
    return summary


def common_curves(condition_runs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    common_steps = sorted(set.intersection(*(set(run["steps"]) for run in condition_runs)))
    steps = np.asarray(common_steps, dtype=int)
    curves = []
    for run in condition_runs:
        lookup = {int(step): index for index, step in enumerate(run["steps"])}
        curves.append(
            np.stack([run["r_squared"][:, lookup[int(step)]] for step in steps], axis=1)
        )
    return steps, np.asarray(curves)


def plot_summary(
    runs: dict[str, list[dict]], summary: dict, output_path: Path
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10.8, 7.8))

    correlation = np.asarray(summary["target"]["empirical_innovation_correlation"])
    image = axes[0, 0].imshow(correlation, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
    for row in range(4):
        for column in range(4):
            axes[0, 0].text(
                column,
                row,
                f"{correlation[row, column]:.3f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(correlation[row, column]) > 0.65 else "black",
            )
    axes[0, 0].set_xticks(range(4), [r"$q=1$", r"$q=2$", r"$q=3$", r"$q=4$"])
    axes[0, 0].set_yticks(range(4), [r"$q=1$", r"$q=2$", r"$q=3$", r"$q=4$"])
    axes[0, 0].set_title(r"A  Innovation correlations (all target poles $r=0.95$)")
    figure.colorbar(image, ax=axes[0, 0], fraction=0.046, pad=0.04, label="correlation")

    curve_condition = "raw_tanh_rate"
    condition_runs = runs.get(curve_condition, [])
    if condition_runs:
        steps, curves = common_curves(condition_runs)
        for channel in range(curves.shape[1]):
            mean = curves[:, channel, :].mean(axis=0)
            standard_error = curves[:, channel, :].std(axis=0) / np.sqrt(len(curves))
            axes[0, 1].plot(
                steps,
                mean,
                color=ORDER_COLORS[channel],
                label=rf"$q={channel + 1}$",
            )
            axes[0, 1].fill_between(
                steps,
                mean - standard_error,
                mean + standard_error,
                color=ORDER_COLORS[channel],
                alpha=0.18,
                linewidth=0,
            )
    axes[0, 1].axhline(
        summary["acquisition_threshold"], color="0.45", linestyle="--", linewidth=0.9
    )
    axes[0, 1].set_xlabel("optimizer step")
    axes[0, 1].set_ylabel(r"validation $R^2$")
    axes[0, 1].set_ylim(-0.08, 1.04)
    axes[0, 1].set_title("B  Nonlinear orders are acquired progressively")
    axes[0, 1].legend(frameon=False, ncol=2)

    shown_conditions = [
        condition for condition in CONDITION_ORDER if summary["conditions"][condition]["n_runs"]
    ]
    heatmap = np.asarray(
        [
            [
                summary["conditions"][condition]["orders"][str(order)]["final_mean"]
                for order in range(1, 5)
            ]
            for condition in shown_conditions
        ]
    )
    image = axes[1, 0].imshow(heatmap, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
    for row in range(len(shown_conditions)):
        for column in range(4):
            value = heatmap[row, column]
            axes[1, 0].text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value < 0.45 else "black",
                fontsize=8,
            )
    axes[1, 0].set_xticks(range(4), [r"$q=1$", r"$q=2$", r"$q=3$", r"$q=4$"])
    axes[1, 0].set_yticks(
        range(len(shown_conditions)), [CONDITION_LABELS[item] for item in shown_conditions]
    )
    axes[1, 0].set_title("C  Feature-synthesis and recurrence controls")
    figure.colorbar(image, ax=axes[1, 0], fraction=0.046, pad=0.04, label=r"final $R^2$")

    for condition, marker in (("raw_tanh_rate", "o"), ("raw_tanh_voltage", "s")):
        condition_summary = summary["conditions"].get(condition, {})
        means, errors = [], []
        for order in range(1, 5):
            order_summary = condition_summary.get("orders", {}).get(str(order), {})
            means.append(order_summary.get("acquisition_mean", np.nan))
            errors.append(order_summary.get("acquisition_std", 0.0))
        axes[1, 1].errorbar(
            range(1, 5),
            np.asarray(means, dtype=float),
            yerr=np.asarray(errors, dtype=float),
            marker=marker,
            capsize=3,
            label=CONDITION_LABELS[condition].replace("\n", " "),
        )
    axes[1, 1].set_xticks(range(1, 5))
    axes[1, 1].set_xlabel("Hermite order $q$")
    axes[1, 1].set_ylabel(
        rf"first step with sustained $R^2 \geq {summary['acquisition_threshold']:.2f}$"
    )
    axes[1, 1].set_title("D  Acquisition time increases with order")
    axes[1, 1].legend(frameon=False)

    for axis in (axes[0, 1], axes[1, 1]):
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Filtered Hermite: a controlled functional-order benchmark", y=1.01)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def plot_log_learning_error(
    runs: dict[str, list[dict]], output_path: Path
) -> None:
    networks = ("raw_tanh_rate", "raw_tanh_voltage")
    figure, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), sharey=True)
    for axis, condition in zip(axes, networks, strict=True):
        condition_runs = runs.get(condition, [])
        if condition_runs:
            steps, curves = common_curves(condition_runs)
            for channel in range(curves.shape[1]):
                errors = np.clip(1.0 - curves[:, channel, :], 1e-5, None)
                geometric_mean = np.exp(np.mean(np.log(errors), axis=0))
                axis.loglog(
                    steps,
                    geometric_mean,
                    color=ORDER_COLORS[channel],
                    label=rf"$q={channel + 1}$",
                )
        axis.set_xlabel("optimizer step")
        axis.set_title(CONDITION_LABELS[condition].replace("\n", " "))
        axis.grid(True, which="both", color="0.9", linewidth=0.5)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"geometric mean validation error $1-R^2$")
    axes[-1].legend(frameon=False, ncol=2)
    figure.suptitle("Filtered Hermite convergence by functional order")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--include-partial", action="store_true")
    args = parser.parse_args()

    runs = load_runs(args.sweep_dir, include_partial=args.include_partial)
    if not runs:
        raise RuntimeError(f"No eligible runs found under {args.sweep_dir}")
    summary = summarize(runs, threshold=args.threshold)
    suffix = "partial" if args.include_partial else "complete"
    summary_path = args.sweep_dir / f"functional_order_summary_{suffix}.json"
    figure_path = args.sweep_dir / f"functional_order_benchmark_{suffix}.png"
    summary_path.write_text(json.dumps(summary, indent=2))
    plot_summary(runs, summary, figure_path)
    log_figure_path = (
        args.sweep_dir / f"functional_order_learning_error_loglog_{suffix}.png"
    )
    plot_log_learning_error(runs, log_figure_path)
    print(json.dumps(summary, indent=2))
    print(f"Saved {summary_path}")
    print(f"Saved {figure_path}")
    print(f"Saved {log_figure_path}")


if __name__ == "__main__":
    main()
