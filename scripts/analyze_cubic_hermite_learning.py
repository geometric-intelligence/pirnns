#!/usr/bin/env python3
"""Analyze and plot cubic-Hermite learning trajectories."""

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


COLORS = {
    "linear_only": "#4477AA",
    "residual_only": "#CC6677",
    "cubic_mixture": "#228833",
    "a1": "#4477AA",
    "a3": "#CC6677",
}
LABELS = {
    "linear_only": r"$3H_1=3x$",
    "residual_only": r"$H_3=x^3-3x$",
    "cubic_mixture": r"$3H_1+H_3=x^3$",
}


def first_persistent_crossing(
    steps: np.ndarray, progress: np.ndarray, threshold: float, consecutive: int = 3
) -> int | None:
    above = np.asarray(progress) >= threshold
    for index in range(max(0, len(above) - consecutive + 1)):
        if above[index : index + consecutive].all():
            return int(steps[index])
    return None


def coefficient_progress(values: np.ndarray, target: float) -> np.ndarray:
    denominator = abs(float(values[0]) - target)
    if denominator < 1e-12:
        denominator = max(abs(target), 1.0)
    return 1.0 - np.abs(values - target) / denominator


def load_runs(root: Path) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = {}
    for path in sorted(root.glob("*/seed_*/trajectory.npz")):
        target = path.parents[1].name
        with np.load(path) as payload:
            run = {key: payload[key] for key in payload.files}
        run["run_dir"] = path.parent
        run["seed"] = int(path.parent.name.removeprefix("seed_"))
        runs.setdefault(target, []).append(run)
    return runs


def summarize_run(target: str, run: dict) -> dict:
    steps = run["steps"].astype(int)
    b = run["b_coefficients"]
    target_b = run["target_b_coefficients"]
    active_orders = np.flatnonzero(np.abs(target_b) > 0)
    acquisition = {}
    for order in active_orders:
        progress = coefficient_progress(b[:, order], float(target_b[order]))
        acquisition[str(int(order))] = {
            "t10": first_persistent_crossing(steps, progress, 0.1),
            "t50": first_persistent_crossing(steps, progress, 0.5),
            "t90": first_persistent_crossing(steps, progress, 0.9),
        }
    final_mc = run["eval_mse_monte_carlo"][-1]
    return {
        "target": target,
        "seed": int(run["seed"]),
        "acquisition": acquisition,
        "final": {
            "step": int(steps[-1]),
            "quadrature_mse": float(run["train_mse_quadrature"][-1]),
            "monte_carlo_mse": float(final_mc),
            "a1": float(run["a_coefficients"][-1, 1]),
            "a3": float(run["a_coefficients"][-1, 3]),
            "tail_error": float(run["tail_error_above_max_order"][-1]),
        },
    }


def aggregate_summaries(summaries: list[dict]) -> dict:
    orders = sorted(
        {order for summary in summaries for order in summary["acquisition"]}
    )
    acquisition = {}
    for order in orders:
        acquisition[order] = {}
        for field in ("t10", "t50", "t90"):
            values = [
                summary["acquisition"].get(order, {}).get(field)
                for summary in summaries
            ]
            finite = [value for value in values if value is not None]
            acquisition[order][field] = {
                "values": values,
                "median": float(np.median(finite)) if finite else None,
                "n_acquired": len(finite),
            }
    final_fields = ("quadrature_mse", "monte_carlo_mse", "a1", "a3", "tail_error")
    final = {}
    for field in final_fields:
        values = np.asarray([summary["final"][field] for summary in summaries])
        final[field] = {
            "values": values.tolist(),
            "median": float(np.median(values)),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
        }
    return {
        "n_runs": len(summaries),
        "seeds": [summary["seed"] for summary in summaries],
        "acquisition": acquisition,
        "final": final,
    }


def paired_comparisons(per_run_summaries: dict[str, list[dict]]) -> dict:
    by_target_seed = {
        target: {summary["seed"]: summary for summary in summaries}
        for target, summaries in per_run_summaries.items()
    }
    common_seeds = sorted(
        set(by_target_seed["cubic_mixture"]) & set(by_target_seed["residual_only"])
    )
    ordering = []
    foothold = []
    for seed in common_seeds:
        cubic = by_target_seed["cubic_mixture"][seed]["acquisition"]
        residual = by_target_seed["residual_only"][seed]["acquisition"]
        ordering.append(
            {
                "seed": seed,
                "delta_t50_h3_minus_h1": cubic["3"]["t50"] - cubic["1"]["t50"],
                "linear_first_interval": max(0, cubic["3"]["t10"] - cubic["1"]["t90"]),
            }
        )
        foothold_record = {"seed": seed}
        foothold_record.update(
            {
                field: cubic["3"][field] - residual["3"][field]
                for field in ("t10", "t50", "t90")
            }
        )
        foothold.append(foothold_record)

    def medians(records: list[dict], fields: tuple[str, ...]) -> dict:
        return {
            field: float(np.median([record[field] for record in records]))
            for field in fields
        }

    return {
        "cubic_ordering": {
            "per_seed": ordering,
            "medians": medians(
                ordering, ("delta_t50_h3_minus_h1", "linear_first_interval")
            ),
        },
        "h3_mixture_minus_pure_acquisition_delay": {
            "definition": "Positive values mean H3 was acquired later inside x^3 than as a pure H3 target.",
            "per_seed": foothold,
            "medians": medians(foothold, ("t10", "t50", "t90")),
        },
    }


def _stack(runs: list[dict], field: str) -> np.ndarray:
    reference_steps = runs[0]["steps"]
    for run in runs[1:]:
        if not np.array_equal(run["steps"], reference_steps):
            raise ValueError("Aggregate plotting requires identical metric steps")
    return np.stack([run[field] for run in runs])


def _plot_median_iqr(axis, steps, values, color, label) -> None:
    median = np.median(values, axis=0)
    lower, upper = np.percentile(values, [25, 75], axis=0)
    for curve in values:
        axis.plot(steps, curve, color=color, linewidth=0.7, alpha=0.25)
    axis.plot(steps, median, color=color, linewidth=2.0, label=label)
    axis.fill_between(steps, lower, upper, color=color, alpha=0.16, linewidth=0)


def plot_discovery_aggregate(runs: dict[str, list[dict]], output_path: Path) -> None:
    cubic_runs = runs["cubic_mixture"]
    steps = cubic_runs[0]["steps"]
    coefficients = _stack(cubic_runs, "a_coefficients")
    losses = _stack(cubic_runs, "train_mse_quadrature")
    p1 = np.stack(
        [
            coefficient_progress(
                run["b_coefficients"][:, 1], run["target_b_coefficients"][1]
            )
            for run in cubic_runs
        ]
    )
    p3 = np.stack(
        [
            coefficient_progress(
                run["b_coefficients"][:, 3], run["target_b_coefficients"][3]
            )
            for run in cubic_runs
        ]
    )
    residual_progress = np.stack(
        [
            coefficient_progress(
                run["b_coefficients"][:, 3], run["target_b_coefficients"][3]
            )
            for run in runs["residual_only"]
        ]
    )

    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.3))
    _plot_median_iqr(axes[0, 0], steps, losses, "#222222", "median")
    axes[0, 0].axhline(15.0, color="0.65", linestyle=":", label="zero predictor: 15")
    axes[0, 0].axhline(6.0, color="#4477AA", linestyle="--", label="best linear: 6")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_xlabel("optimizer step")
    axes[0, 0].set_ylabel("population-like MSE")
    axes[0, 0].set_title("A  Cubic loss")
    axes[0, 0].legend(frameon=False)

    _plot_median_iqr(axes[0, 1], steps, coefficients[:, :, 1], COLORS["a1"], r"$a_1$")
    _plot_median_iqr(axes[0, 1], steps, coefficients[:, :, 3], COLORS["a3"], r"$a_3$")
    axes[0, 1].axhline(3.0, color=COLORS["a1"], linestyle="--", linewidth=0.9)
    axes[0, 1].axhline(1.0, color=COLORS["a3"], linestyle="--", linewidth=0.9)
    axes[0, 1].set_xlabel("optimizer step")
    axes[0, 1].set_ylabel("unnormalized Hermite coefficient")
    axes[0, 1].set_title("B  Hermite acquisition")
    axes[0, 1].legend(frameon=False)

    _plot_median_iqr(axes[1, 0], steps, p1, COLORS["a1"], r"$H_1$")
    _plot_median_iqr(axes[1, 0], steps, p3, COLORS["a3"], r"$H_3$")
    for threshold in (0.1, 0.5, 0.9):
        axes[1, 0].axhline(threshold, color="0.82", linewidth=0.7)
    axes[1, 0].set_ylim(-0.1, 1.05)
    axes[1, 0].set_xlabel("optimizer step")
    axes[1, 0].set_ylabel("coefficient progress")
    axes[1, 0].set_title("C  Cubic target: order separation")
    axes[1, 0].legend(frameon=False)

    _plot_median_iqr(
        axes[1, 1],
        steps,
        residual_progress,
        COLORS["residual_only"],
        r"pure $H_3$",
    )
    _plot_median_iqr(
        axes[1, 1],
        steps,
        p3,
        COLORS["cubic_mixture"],
        r"$H_3$ inside $x^3$",
    )
    axes[1, 1].set_ylim(-0.1, 1.05)
    axes[1, 1].set_xlabel("optimizer step")
    axes[1, 1].set_ylabel(r"$H_3$ coefficient progress")
    axes[1, 1].set_title("D  Linear component delays $H_3$ in discovery runs")
    axes[1, 1].legend(frameon=False)

    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(f"Cubic Hermite acquisition: {len(cubic_runs)} paired seeds")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def plot_primary(runs: dict[str, dict], output_path: Path) -> None:
    cubic = runs["cubic_mixture"]
    steps = cubic["steps"]
    a = cubic["a_coefficients"]
    b = cubic["b_coefficients"]
    target_b = cubic["target_b_coefficients"]
    p1 = coefficient_progress(b[:, 1], target_b[1])
    p3 = coefficient_progress(b[:, 3], target_b[3])

    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.3))
    axes[0, 0].plot(steps, cubic["train_mse_quadrature"], color="#222222")
    axes[0, 0].axhline(15.0, color="0.65", linestyle=":", label="zero predictor: 15")
    axes[0, 0].axhline(6.0, color="#4477AA", linestyle="--", label="best linear: 6")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_xlabel("optimizer step")
    axes[0, 0].set_ylabel("population-like MSE")
    axes[0, 0].set_title("A  Cubic loss trajectory")
    axes[0, 0].legend(frameon=False)

    axes[0, 1].plot(steps, a[:, 1], color=COLORS["a1"], label=r"$a_1$")
    axes[0, 1].plot(steps, a[:, 3], color=COLORS["a3"], label=r"$a_3$")
    axes[0, 1].axhline(3.0, color=COLORS["a1"], linestyle="--", linewidth=0.9)
    axes[0, 1].axhline(1.0, color=COLORS["a3"], linestyle="--", linewidth=0.9)
    axes[0, 1].set_xlabel("optimizer step")
    axes[0, 1].set_ylabel("unnormalized Hermite coefficient")
    axes[0, 1].set_title("B  Hermite acquisition")
    axes[0, 1].legend(frameon=False)

    axes[1, 0].plot(steps, p1, color=COLORS["a1"], label=r"$H_1$")
    axes[1, 0].plot(steps, p3, color=COLORS["a3"], label=r"$H_3$")
    for threshold in (0.1, 0.5, 0.9):
        axes[1, 0].axhline(threshold, color="0.82", linewidth=0.7)
    axes[1, 0].set_ylim(-0.1, 1.05)
    axes[1, 0].set_xlabel("optimizer step")
    axes[1, 0].set_ylabel("coefficient progress")
    axes[1, 0].set_title("C  Normalized acquisition progress")
    axes[1, 0].legend(frameon=False)

    contributions = cubic["order_error_contributions"]
    axes[1, 1].semilogy(
        steps,
        np.maximum(contributions[:, 1], 1e-14),
        color=COLORS["a1"],
        label=r"$E_1$",
    )
    axes[1, 1].semilogy(
        steps,
        np.maximum(contributions[:, 3], 1e-14),
        color=COLORS["a3"],
        label=r"$E_3$",
    )
    axes[1, 1].semilogy(
        steps,
        np.maximum(cubic["tail_error_above_max_order"], 1e-14),
        color="0.35",
        label=r"$E_{>8}$",
    )
    axes[1, 1].set_xlabel("optimizer step")
    axes[1, 1].set_ylabel("MSE contribution")
    axes[1, 1].set_title("D  Error by functional order")
    axes[1, 1].legend(frameon=False)

    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Cubic Hermite acquisition: first paired smoke run")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def _nearest_index(steps: np.ndarray, requested: int | None) -> int | None:
    if requested is None:
        return None
    return int(np.argmin(np.abs(steps.astype(int) - requested)))


def plot_predictions(cubic: dict, summary: dict, output_path: Path) -> None:
    steps = cubic["prediction_steps"].astype(int)
    acquisition = summary["acquisition"]
    requested = [
        0,
        acquisition["1"]["t50"],
        acquisition["1"]["t90"],
        acquisition["3"]["t10"],
        acquisition["3"]["t50"],
        acquisition["3"]["t90"],
        int(steps[-1]),
    ]
    indices = []
    for value in requested:
        index = _nearest_index(steps, value)
        if index is not None and index not in indices:
            indices.append(index)

    x = cubic["grid_values"]
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    axes[0].plot(x, x**3, color="black", linewidth=2.1, label=r"target $x^3$")
    axes[0].plot(x, 3.0 * x, color="0.55", linestyle="--", linewidth=1.5, label=r"$3x$")
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(indices)))
    for color, index in zip(colors, indices, strict=True):
        axes[0].plot(
            x,
            cubic["prediction_grid"][index],
            color=color,
            linewidth=1.15,
            label=f"step {steps[index]}",
        )
        axes[1].plot(
            x,
            cubic["prediction_grid"][index] - 3.0 * x,
            color=color,
            linewidth=1.15,
            label=f"step {steps[index]}",
        )
    axes[1].plot(x, x**3 - 3.0 * x, color="black", linewidth=2.1, label=r"$H_3$")
    for axis in axes:
        axis.set_xlim(-3.5, 3.5)
        axis.set_ylim(-24, 24)
        axis.set_xlabel(r"$x$")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"$f_t(x)$")
    axes[0].set_title("A  Learned function")
    axes[1].set_ylabel(r"$f_t(x)-3x$")
    axes[1].set_title("B  Residual relative to the linear predictor")
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def plot_controls(runs: dict[str, dict], output_path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for target in ("residual_only", "cubic_mixture"):
        run = runs[target]
        progress = coefficient_progress(
            run["b_coefficients"][:, 3], run["target_b_coefficients"][3]
        )
        axes[0].plot(run["steps"], progress, color=COLORS[target], label=LABELS[target])
    axes[0].set_xlabel("optimizer step")
    axes[0].set_ylabel(r"$H_3$ coefficient progress")
    axes[0].set_ylim(-0.1, 1.05)
    axes[0].set_title("A  Does the linear foothold change $H_3$ learning?")
    axes[0].legend(frameon=False)

    cubic = runs["cubic_mixture"]
    axes[1].plot(
        cubic["steps"],
        cubic["monomial_c_x"],
        color=COLORS["a1"],
        label=r"$c_x=a_1-3a_3$",
    )
    axes[1].plot(
        cubic["steps"],
        cubic["monomial_c_x3"],
        color=COLORS["a3"],
        label=r"$c_{x^3}=a_3$",
    )
    axes[1].axhline(0.0, color="0.75", linewidth=0.8)
    axes[1].set_xlabel("optimizer step")
    axes[1].set_ylabel("derived monomial coefficient")
    axes[1].set_title("B  Equivalent monomial coordinates")
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_dir", type=Path)
    args = parser.parse_args()
    runs = load_runs(args.experiment_dir)
    missing = {"linear_only", "residual_only", "cubic_mixture"} - set(runs)
    if missing:
        raise RuntimeError(f"Missing required target runs: {sorted(missing)}")

    per_run_summaries = {
        target: [summarize_run(target, run) for run in target_runs]
        for target, target_runs in runs.items()
    }
    summaries = {
        target: {
            "runs": target_summaries,
            "aggregate": aggregate_summaries(target_summaries),
        }
        for target, target_summaries in per_run_summaries.items()
    }
    summaries["comparisons"] = paired_comparisons(per_run_summaries)
    summary_path = args.experiment_dir / "smoke_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2) + "\n")
    representative_runs = {
        target: target_runs[0] for target, target_runs in runs.items()
    }
    plot_primary(
        representative_runs, args.experiment_dir / "cubic_acquisition_seed0.png"
    )
    plot_predictions(
        representative_runs["cubic_mixture"],
        per_run_summaries["cubic_mixture"][0],
        args.experiment_dir / "cubic_predictions_seed0.png",
    )
    plot_controls(representative_runs, args.experiment_dir / "cubic_controls_seed0.png")
    plot_discovery_aggregate(
        runs, args.experiment_dir / "cubic_discovery_aggregate.png"
    )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
