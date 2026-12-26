#!/usr/bin/env python3
"""Rank activation/initialization regimes by cubic Hermite-order separation."""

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

try:
    from scripts.analyze_cubic_hermite_learning import (
        coefficient_progress,
        first_persistent_crossing,
    )
except (
    ModuleNotFoundError
):  # Direct execution puts scripts/ rather than the repo on PATH.
    from analyze_cubic_hermite_learning import (  # type: ignore[no-redef]
        coefficient_progress,
        first_persistent_crossing,
    )


ACTIVATION_ORDER = ("tanh", "relu", "residual_quadratic")
ACTIVATION_LABELS = {
    "tanh": "tanh",
    "relu": "ReLU",
    "residual_quadratic": r"$z+\beta z^2/(1+z^2)$",
}
COLORS = {"h1": "#4477AA", "h3": "#CC6677"}


def _optional_difference(later: int | None, earlier: int | None) -> int | None:
    if later is None or earlier is None:
        return None
    return int(later - earlier)


def _finite_median(values: list[float | int | None]) -> float | None:
    finite = [float(value) for value in values if value is not None]
    return float(np.median(finite)) if finite else None


def _load_run(path: Path, condition: str, reference: bool = False) -> dict:
    with np.load(path) as payload:
        trajectory = {key: payload[key] for key in payload.files}
    config_path = path.parent / "run_config.json"
    config = json.loads(config_path.read_text())
    config.setdefault("activation", "tanh")
    config.setdefault("activation_coefficient", 0.5)
    steps = trajectory["steps"].astype(int)
    a = trajectory["a_coefficients"]
    b = trajectory["b_coefficients"]
    target_b = trajectory["target_b_coefficients"]
    p1 = coefficient_progress(b[:, 1], float(target_b[1]))
    p3 = coefficient_progress(b[:, 3], float(target_b[3]))
    acquisition = {}
    for label, progress in (("h1", p1), ("h3", p3)):
        acquisition[label] = {
            f"t{int(100 * threshold)}": first_persistent_crossing(
                steps, progress, threshold
            )
            for threshold in (0.1, 0.5, 0.9)
        }

    delta_t50 = _optional_difference(acquisition["h3"]["t50"], acquisition["h1"]["t50"])
    strict_gap = _optional_difference(
        acquisition["h3"]["t10"], acquisition["h1"]["t90"]
    )
    separation_area = float(
        np.trapz(np.maximum(p1 - p3, 0.0), steps) / max(int(steps[-1]), 1)
    )
    final_mc_mse = float(trajectory["eval_mse_monte_carlo"][-1])
    final_a1_error = abs(float(a[-1, 1]) - 3.0)
    final_a3_error = abs(float(a[-1, 3]) - 1.0)
    valid = bool(
        acquisition["h1"]["t90"] is not None
        and acquisition["h3"]["t90"] is not None
        and math.isfinite(final_mc_mse)
        and final_mc_mse <= 0.25
        and final_a1_error <= 0.15
        and final_a3_error <= 0.10
    )
    return {
        "condition": condition,
        "reference": reference,
        "seed": int(config["seed"]),
        "activation": str(config["activation"]),
        "activation_coefficient": float(config["activation_coefficient"]),
        "init_scale": float(config["init_scale"]),
        "bias": bool(config["bias"]),
        "steps": steps,
        "p1": p1,
        "p3": p3,
        "acquisition": acquisition,
        "delta_t50_h3_minus_h1": delta_t50,
        "strict_linear_first_gap": strict_gap,
        "separation_area": separation_area,
        "final": {
            "quadrature_mse": float(trajectory["train_mse_quadrature"][-1]),
            "monte_carlo_mse": final_mc_mse,
            "a1": float(a[-1, 1]),
            "a3": float(a[-1, 3]),
            "a1_absolute_error": final_a1_error,
            "a3_absolute_error": final_a3_error,
        },
        "valid": valid,
        "trajectory_path": str(path),
    }


def load_runs(sweep_dir: Path, reference_dir: Path | None) -> list[dict]:
    runs = []
    for path in sorted(sweep_dir.glob("*/cubic_mixture/seed_*/trajectory.npz")):
        runs.append(_load_run(path, condition=path.parents[2].name))
    if reference_dir is not None:
        for path in sorted(reference_dir.glob("cubic_mixture/seed_*/trajectory.npz")):
            runs.append(
                _load_run(path, condition="original_tanh_bias_free", reference=True)
            )
    if not runs:
        raise RuntimeError(f"No cubic-mixture trajectories found below {sweep_dir}")
    return runs


def aggregate_conditions(runs: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for run in runs:
        grouped.setdefault(run["condition"], []).append(run)
    aggregates = []
    for condition, condition_runs in grouped.items():
        first = condition_runs[0]
        fields = (
            "delta_t50_h3_minus_h1",
            "strict_linear_first_gap",
            "separation_area",
        )
        aggregate = {
            "condition": condition,
            "reference": first["reference"],
            "activation": first["activation"],
            "activation_coefficient": first["activation_coefficient"],
            "init_scale": first["init_scale"],
            "bias": first["bias"],
            "n_runs": len(condition_runs),
            "n_valid": sum(run["valid"] for run in condition_runs),
            "all_valid": all(run["valid"] for run in condition_runs),
            "seeds": [run["seed"] for run in condition_runs],
            "runs": [
                {
                    key: value
                    for key, value in run.items()
                    if key not in {"steps", "p1", "p3"}
                }
                for run in condition_runs
            ],
        }
        for field in fields:
            aggregate[field] = {
                "values": [run[field] for run in condition_runs],
                "median": _finite_median([run[field] for run in condition_runs]),
            }
        for field in ("monte_carlo_mse", "a1", "a3"):
            values = [run["final"][field] for run in condition_runs]
            aggregate[f"final_{field}"] = {
                "values": values,
                "median": float(np.median(values)),
            }
        aggregates.append(aggregate)

    def ranking_key(record: dict) -> tuple:
        valid_rank = 0 if record["all_valid"] else 1
        strict_gap = record["strict_linear_first_gap"]["median"]
        delta_t50 = record["delta_t50_h3_minus_h1"]["median"]
        return (
            valid_rank,
            -(strict_gap if strict_gap is not None else -math.inf),
            -(delta_t50 if delta_t50 is not None else -math.inf),
        )

    return sorted(aggregates, key=ranking_key)


def _screen_records(aggregates: list[dict]) -> list[dict]:
    return [
        record for record in aggregates if not record["reference"] and record["bias"]
    ]


def plot_rankings(aggregates: list[dict], output_path: Path) -> None:
    records = _screen_records(aggregates)
    activations = [
        activation
        for activation in ACTIVATION_ORDER
        if any(record["activation"] == activation for record in records)
    ]
    scales = sorted({record["init_scale"] for record in records})
    lookup = {
        (record["activation"], record["init_scale"]): record for record in records
    }
    metrics = (
        ("delta_t50_h3_minus_h1", r"$\Delta t_{50}$"),
        ("strict_linear_first_gap", r"$t_{10}^{(3)}-t_{90}^{(1)}$"),
        ("final_monte_carlo_mse", "final MC MSE"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(12.2, 3.6), constrained_layout=True)
    for axis, (field, title) in zip(axes, metrics, strict=True):
        matrix = np.full((len(activations), len(scales)), np.nan)
        for row, activation in enumerate(activations):
            for column, scale in enumerate(scales):
                record = lookup.get((activation, scale))
                if record is not None:
                    matrix[row, column] = record[field]["median"]
        cmap = "RdBu_r" if field == "strict_linear_first_gap" else "viridis"
        image = axis.imshow(matrix, aspect="auto", cmap=cmap)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                if np.isfinite(value):
                    display = f"{value:.3f}" if "mse" in field else f"{value:.0f}"
                    axis.text(
                        column,
                        row,
                        display,
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if value > np.nanmedian(matrix) else "black",
                    )
        axis.set_xticks(range(len(scales)), [f"{scale:g}" for scale in scales])
        axis.set_yticks(
            range(len(activations)),
            [ACTIVATION_LABELS[name] for name in activations],
        )
        axis.set_xlabel("initialization scale")
        axis.set_title(title)
        figure.colorbar(image, ax=axis, shrink=0.78)
    figure.suptitle("Search for stronger Hermite-order separation")
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def plot_progress(runs: list[dict], output_path: Path) -> None:
    screen = [run for run in runs if not run["reference"] and run["bias"]]
    activations = [
        activation
        for activation in ACTIVATION_ORDER
        if any(run["activation"] == activation for run in screen)
    ]
    scales = sorted({run["init_scale"] for run in screen})
    figure, axes = plt.subplots(
        len(activations),
        1,
        figsize=(8.2, 2.7 * len(activations)),
        sharex=True,
        squeeze=False,
    )
    scale_colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(scales)))
    for row, activation in enumerate(activations):
        axis = axes[row, 0]
        for scale, color in zip(scales, scale_colors, strict=True):
            matching = [
                run
                for run in screen
                if run["activation"] == activation and run["init_scale"] == scale
            ]
            if not matching:
                continue
            reference_steps = matching[0]["steps"]
            if not all(
                np.array_equal(run["steps"], reference_steps) for run in matching
            ):
                raise ValueError("Replicates must use identical metric steps")
            p1 = np.median(np.stack([run["p1"] for run in matching]), axis=0)
            p3 = np.median(np.stack([run["p3"] for run in matching]), axis=0)
            axis.plot(
                reference_steps, p1, color=color, linewidth=1.6, label=f"s={scale:g}"
            )
            axis.plot(reference_steps, p3, color=color, linewidth=1.2, linestyle="--")
        axis.axhline(0.1, color="0.85", linewidth=0.7)
        axis.axhline(0.9, color="0.85", linewidth=0.7)
        axis.set_ylim(-0.1, 1.05)
        axis.set_ylabel("progress")
        axis.set_title(ACTIVATION_LABELS[activation])
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, ncol=len(scales), fontsize=8)
        axis.text(
            0.99,
            0.04,
            r"solid: $H_1$   dashed: $H_3$",
            transform=axis.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
        )
    axes[-1, 0].set_xlabel("optimizer step")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def plot_bias_free_tanh_controls(runs: list[dict], output_path: Path) -> None:
    selected = [run for run in runs if run["activation"] == "tanh" and not run["bias"]]
    grouped: dict[float, list[dict]] = {}
    for run in selected:
        grouped.setdefault(run["init_scale"], []).append(run)
    scales = sorted(grouped)
    figure, axis = plt.subplots(figsize=(8.4, 4.3))
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(scales)))
    for scale, color in zip(scales, colors, strict=True):
        scale_runs = grouped[scale]
        steps = scale_runs[0]["steps"]
        if not all(np.array_equal(run["steps"], steps) for run in scale_runs):
            raise ValueError(
                "Bias-free tanh replicates must use identical metric steps"
            )
        p1 = np.median(np.stack([run["p1"] for run in scale_runs]), axis=0)
        p3 = np.median(np.stack([run["p3"] for run in scale_runs]), axis=0)
        label = f"s={scale:g} (n={len(scale_runs)})"
        axis.plot(steps, p1, color=color, linewidth=1.8, label=label)
        axis.plot(steps, p3, color=color, linewidth=1.4, linestyle="--")
    for threshold in (0.1, 0.9):
        axis.axhline(threshold, color="0.84", linewidth=0.7)
    axis.set_ylim(-0.1, 1.05)
    axis.set_xlabel("optimizer step")
    axis.set_ylabel("coefficient progress")
    axis.set_title("Bias-free tanh: delayed transition and trapping boundary")
    axis.legend(frameon=False, ncol=2)
    axis.text(
        0.99,
        0.04,
        r"solid: $H_1$   dashed: $H_3$",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
    )
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def plot_top_candidate_predictions(
    runs: list[dict], aggregates: list[dict], output_path: Path
) -> None:
    top = next(
        record
        for record in aggregates
        if not record["reference"] and record["all_valid"]
    )
    candidate = min(
        (run for run in runs if run["condition"] == top["condition"]),
        key=lambda run: run["seed"],
    )
    with np.load(candidate["trajectory_path"]) as payload:
        prediction_steps = payload["prediction_steps"].astype(int)
        prediction_grid = payload["prediction_grid"]
        grid_values = payload["grid_values"]

    h1_t90 = candidate["acquisition"]["h1"]["t90"]
    h3_t10 = candidate["acquisition"]["h3"]["t10"]
    h3_t50 = candidate["acquisition"]["h3"]["t50"]
    h3_t90 = candidate["acquisition"]["h3"]["t90"]
    requested = [
        (0, "initial"),
        (h1_t90, r"$H_1$ 90%"),
        (h3_t10 - 25 if h3_t10 is not None else None, "late linear plateau"),
        (h3_t50, r"$H_3$ 50%"),
        (h3_t90, r"$H_3$ 90%"),
        (int(prediction_steps[-1]), "final"),
    ]
    checkpoints = []
    seen = set()
    for requested_step, label in requested:
        if requested_step is None:
            continue
        index = int(np.argmin(np.abs(prediction_steps - requested_step)))
        if index not in seen:
            checkpoints.append((index, label))
            seen.add(index)

    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
    axes[0].plot(
        grid_values, grid_values**3, color="black", linewidth=2.0, label=r"$x^3$"
    )
    axes[0].plot(
        grid_values,
        3.0 * grid_values,
        color="0.55",
        linestyle="--",
        linewidth=1.5,
        label=r"$3x$",
    )
    axes[1].plot(
        grid_values,
        grid_values**3 - 3.0 * grid_values,
        color="black",
        linewidth=2.0,
        label=r"$H_3$",
    )
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(checkpoints)))
    for color, (index, label) in zip(colors, checkpoints, strict=True):
        step = int(prediction_steps[index])
        display = f"{label} (step {step})"
        axes[0].plot(
            grid_values,
            prediction_grid[index],
            color=color,
            linewidth=1.2,
            label=display,
        )
        axes[1].plot(
            grid_values,
            prediction_grid[index] - 3.0 * grid_values,
            color=color,
            linewidth=1.2,
            label=display,
        )
    for axis in axes:
        axis.set_xlim(-3.5, 3.5)
        axis.set_ylim(-24, 24)
        axis.set_xlabel(r"$x$")
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=7.5, ncol=2)
    axes[0].set_ylabel(r"$f_t(x)$")
    axes[0].set_title("A  Learned function")
    axes[1].set_ylabel(r"$f_t(x)-3x$")
    axes[1].set_title("B  Nonlinear residual")
    figure.suptitle(
        f"Top regime: {top['condition']}, representative seed {candidate['seed']}"
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--reference-dir", type=Path)
    args = parser.parse_args()
    runs = load_runs(args.sweep_dir, args.reference_dir)
    aggregates = aggregate_conditions(runs)
    payload = {
        "validity_rule": {
            "h1_t90_acquired": True,
            "h3_t90_acquired": True,
            "maximum_final_mc_mse": 0.25,
            "maximum_final_a1_absolute_error": 0.15,
            "maximum_final_a3_absolute_error": 0.10,
        },
        "ranking_rule": (
            "Valid regimes first, then descending median strict linear-first gap, "
            "then descending median delta_t50."
        ),
        "conditions": aggregates,
    }
    summary_path = args.sweep_dir / "regime_sweep_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2) + "\n")
    plot_rankings(aggregates, args.sweep_dir / "regime_sweep_rankings.png")
    plot_progress(runs, args.sweep_dir / "regime_sweep_progress.png")
    plot_bias_free_tanh_controls(
        runs, args.sweep_dir / "bias_free_tanh_init_controls.png"
    )
    plot_top_candidate_predictions(
        runs, aggregates, args.sweep_dir / "top_regime_predictions.png"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
