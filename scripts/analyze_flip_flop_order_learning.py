#!/usr/bin/env python3
"""Probe which orthogonal functional orders a tanh RNN captures over training."""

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
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(1, str(REPOSITORY_ROOT / "src/learning_dynamics"))

from learning_dynamics.datamodules.signed_flip_flop import (
    decompose_flip_flop_functional_orders,
    flip_flop_order_r_squared,
    simulate_signed_flip_flop_trajectories,
)
from learning_dynamics.train import _create_rnn_model


EXPERIMENT_RE = re.compile(r"^tanh_p([0-9.]+)$")
COLORS = ("#4477AA", "#EE6677", "#228833", "#AA3377", "#66CCEE")


def _checkpoint_paths(run_dir: Path) -> list[Path]:
    paths = [run_dir / "checkpoints" / "untrained.ckpt"]
    paths.extend(sorted((run_dir / "checkpoints").glob("checkpoint-step=*.ckpt")))
    return [path for path in paths if path.exists()]


def _predict(
    model: torch.nn.Module,
    inputs: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    outputs = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            batch = torch.from_numpy(inputs[start : start + batch_size]).to(device)
            _, prediction = model(inputs=batch)
            outputs.append(prediction.cpu().numpy())
    return np.concatenate(outputs, axis=0)


def _projection_diagnostics(
    prediction: np.ndarray,
    target: np.ndarray,
    components: np.ndarray,
) -> dict:
    prediction_flat = prediction.reshape(-1).astype(np.float64)
    target_flat = target.reshape(-1).astype(np.float64)
    component_matrix = components.reshape(-1, components.shape[-1]).astype(np.float64)
    mse = np.mean((prediction_flat - target_flat) ** 2)
    target_variance = np.var(target_flat)
    prediction_flat -= prediction_flat.mean()
    target_flat -= target_flat.mean()
    component_matrix -= component_matrix.mean(axis=0, keepdims=True)

    gram = component_matrix.T @ component_matrix / len(prediction_flat)
    cross = component_matrix.T @ prediction_flat / len(prediction_flat)
    ridge = 1e-10 * max(float(np.trace(gram)), 1.0)
    coefficients = np.linalg.solve(gram + ridge * np.eye(len(gram)), cross)
    component_variances = np.diag(gram)
    component_correlations = cross / np.sqrt(
        np.maximum(component_variances * np.var(prediction_flat), 1e-20)
    )
    return {
        "r_squared": float(1.0 - mse / target_variance),
        "projection_coefficients": coefficients.tolist(),
        "projection_correlations": component_correlations.tolist(),
        "projected_target_variance_fractions": (
            coefficients * component_variances / target_variance
        ).tolist(),
    }


def analyze_run(
    run_dir: Path,
    max_gate_order: int,
    n_trajectories: int,
    analysis_seed: int,
    batch_size: int,
    device: torch.device,
) -> dict:
    config_path = next(run_dir.glob("config_seed*.yaml"))
    config = yaml.safe_load(config_path.read_text())
    p_pulse = float(config["p_pulse"])
    seed = int(config["seed"])
    inputs, targets, _ = simulate_signed_flip_flop_trajectories(
        num_trajectories=n_trajectories,
        num_time_steps=int(config["num_time_steps"]),
        n_bits=1,
        p_pulse=p_pulse,
        pulse_amplitude=float(config.get("pulse_amplitude", 1.0)),
        rng=np.random.RandomState(analysis_seed),
    )
    components = decompose_flip_flop_functional_orders(
        inputs,
        p_pulse=p_pulse,
        max_gate_order=max_gate_order,
        pulse_amplitude=float(config.get("pulse_amplitude", 1.0)),
    )
    burn_in = int(config.get("loss_burn_in_steps", 0))
    scored_target = targets[:, burn_in:, 0]
    scored_components = components[:, burn_in:, 0, :]
    target_projection_control = _projection_diagnostics(
        scored_target, scored_target, scored_components
    )
    target_coefficients = np.asarray(
        target_projection_control["projection_coefficients"]
    )

    records = []
    for checkpoint_path in _checkpoint_paths(run_dir):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        _, lightning_module = _create_rnn_model(dict(config))
        lightning_module.load_state_dict(checkpoint["state_dict"], strict=True)
        model = lightning_module.model.to(device)
        prediction = _predict(model, inputs, device=device, batch_size=batch_size)
        diagnostics = _projection_diagnostics(
            prediction[:, burn_in:, 0], scored_target, scored_components
        )
        diagnostics["relative_projection_coefficients"] = (
            np.asarray(diagnostics["projection_coefficients"]) / target_coefficients
        ).tolist()
        diagnostics.update(
            {
                "step": int(checkpoint.get("global_step", 0)),
                "checkpoint": str(checkpoint_path),
            }
        )
        records.append(diagnostics)
        del model, lightning_module, checkpoint
    records.sort(key=lambda record: record["step"])
    return {
        "p_pulse": p_pulse,
        "seed": seed,
        "polynomial_orders": [2 * order + 1 for order in range(max_gate_order + 1)],
        "target_projection_control": target_projection_control,
        "records": records,
    }


def summarize_thresholds(runs: list[dict], threshold: float) -> dict:
    individual = {}
    for run in runs:
        key = f"p{run['p_pulse']:g}_seed{run['seed']}"
        by_order = {}
        coefficients = np.asarray(
            [record["relative_projection_coefficients"] for record in run["records"]]
        )
        steps = np.asarray([record["step"] for record in run["records"]])
        for order_index, polynomial_order in enumerate(run["polynomial_orders"]):
            crossings = np.flatnonzero(coefficients[:, order_index] >= threshold)
            by_order[str(polynomial_order)] = (
                int(steps[crossings[0]]) if len(crossings) else None
            )
        individual[key] = by_order

    aggregate = {}
    for p_pulse in sorted({run["p_pulse"] for run in runs}):
        selected = [run for run in runs if run["p_pulse"] == p_pulse]
        by_order = {}
        for polynomial_order in selected[0]["polynomial_orders"]:
            values = [
                individual[f"p{p_pulse:g}_seed{run['seed']}"][str(polynomial_order)]
                for run in selected
            ]
            finite = np.asarray([value for value in values if value is not None])
            by_order[str(polynomial_order)] = {
                "values": values,
                "fraction_crossing": float(len(finite) / len(values)),
                "mean_step_among_crossings": (
                    float(finite.mean()) if len(finite) else None
                ),
                "std_step_among_crossings": (
                    float(finite.std(ddof=1)) if len(finite) > 1 else 0.0
                ),
            }
        aggregate[f"p{p_pulse:g}"] = by_order
    return {"individual": individual, "aggregate": aggregate}


def _aligned_mean(runs: list[dict], key: str, column: int | None = None):
    common_steps = sorted(
        set.intersection(*[{record["step"] for record in run["records"]} for run in runs])
    )
    values = []
    for run in runs:
        by_step = {record["step"]: record for record in run["records"]}
        if column is None:
            values.append([by_step[step][key] for step in common_steps])
        else:
            values.append([by_step[step][key][column] for step in common_steps])
    array = np.asarray(values, dtype=float)
    return np.asarray(common_steps), array.mean(axis=0), array.std(axis=0, ddof=1)


def _aligned_array(runs: list[dict], key: str, column: int | None = None):
    common_steps = sorted(
        set.intersection(*[{record["step"] for record in run["records"]} for run in runs])
    )
    values = []
    for run in runs:
        by_step = {record["step"]: record for record in run["records"]}
        if column is None:
            values.append([by_step[step][key] for step in common_steps])
        else:
            values.append([by_step[step][key][column] for step in common_steps])
    return np.asarray(common_steps), np.asarray(values, dtype=float)


def plot(runs: list[dict], output_path: Path, max_gate_order: int) -> None:
    p_values = sorted({run["p_pulse"] for run in runs})
    figure, axes = plt.subplots(
        2, len(p_values), figsize=(4.0 * len(p_values), 7.1), squeeze=False
    )
    for column, p_pulse in enumerate(p_values):
        selected = [run for run in runs if run["p_pulse"] == p_pulse]
        prediction_axis = axes[0, column]
        order_axis = axes[1, column]
        steps, mean_r2, std_r2 = _aligned_mean(selected, "r_squared")
        prediction_axis.plot(steps, mean_r2, color="black", linewidth=1.8)
        prediction_axis.fill_between(
            steps, mean_r2 - std_r2, mean_r2 + std_r2, color="black", alpha=0.15
        )
        for order_index in range(max_gate_order + 1):
            ceiling = flip_flop_order_r_squared(p_pulse, order_index)
            prediction_axis.axhline(
                ceiling,
                color=COLORS[order_index],
                linewidth=0.9,
                linestyle="--",
                alpha=0.7,
            )
            order = 2 * order_index + 1
            coeff_steps, mean, std = _aligned_mean(
                selected, "relative_projection_coefficients", order_index
            )
            order_axis.plot(
                coeff_steps,
                mean,
                color=COLORS[order_index],
                linewidth=1.7,
                label=f"order {order}",
            )
            order_axis.fill_between(
                coeff_steps,
                mean - std,
                mean + std,
                color=COLORS[order_index],
                alpha=0.14,
            )
        prediction_axis.set_title(f"$p={p_pulse:g}$")
        prediction_axis.set_ylim(-0.05, 1.02)
        order_axis.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
        order_axis.axhline(0.0, color="black", linewidth=0.6)
        order_axis.set_ylim(-0.2, 1.2)
        order_axis.set_xlabel("optimizer step")
        for axis in (prediction_axis, order_axis):
            axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("overall prediction  $R^2$")
    axes[1, 0].set_ylabel("fraction of target projection")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, ncol=5, loc="lower center")
    figure.suptitle("Acquisition of orthogonal functional orders")
    figure.tight_layout(rect=(0.0, 0.06, 1.0, 0.97))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_loglog(runs: list[dict], output_path: Path, max_gate_order: int) -> None:
    """Plot positive residuals, since raw R-squared and coefficients cross zero."""
    p_values = sorted({run["p_pulse"] for run in runs})
    figure, axes = plt.subplots(
        2, len(p_values), figsize=(4.0 * len(p_values), 7.1), squeeze=False
    )
    floor = 1e-5
    for column, p_pulse in enumerate(p_values):
        selected = [run for run in runs if run["p_pulse"] == p_pulse]
        prediction_axis = axes[0, column]
        order_axis = axes[1, column]
        steps, r_squared = _aligned_array(selected, "r_squared")
        positive = steps > 0
        steps = steps[positive]
        prediction_error = np.maximum(1.0 - r_squared[:, positive], floor)
        prediction_center = np.exp(np.mean(np.log(prediction_error), axis=0))
        prediction_axis.loglog(steps, prediction_center, color="black", linewidth=1.8)
        prediction_axis.fill_between(
            steps,
            prediction_error.min(axis=0),
            prediction_error.max(axis=0),
            color="black",
            alpha=0.15,
        )
        for order_index in range(max_gate_order + 1):
            order = 2 * order_index + 1
            coeff_steps, coefficients = _aligned_array(
                selected, "relative_projection_coefficients", order_index
            )
            coeff_positive = coeff_steps > 0
            coefficient_error = np.maximum(
                np.abs(1.0 - coefficients[:, coeff_positive]), floor
            )
            coefficient_center = np.exp(
                np.mean(np.log(coefficient_error), axis=0)
            )
            order_axis.loglog(
                coeff_steps[coeff_positive],
                coefficient_center,
                color=COLORS[order_index],
                linewidth=1.7,
                label=f"order {order}",
            )
            order_axis.fill_between(
                coeff_steps[coeff_positive],
                coefficient_error.min(axis=0),
                coefficient_error.max(axis=0),
                color=COLORS[order_index],
                alpha=0.12,
            )
        prediction_axis.set_title(f"$p={p_pulse:g}$")
        order_axis.set_xlabel("optimizer step")
        for axis in (prediction_axis, order_axis):
            axis.grid(True, which="both", linewidth=0.45, alpha=0.25)
            axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("prediction residual  $1-R^2$")
    axes[1, 0].set_ylabel(r"projection residual  $|1-a_r|$")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, ncol=5, loc="lower center")
    figure.suptitle("Log-log convergence of functional-order learning")
    figure.tight_layout(rect=(0.0, 0.06, 1.0, 0.97))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--max-gate-order", type=int, default=4)
    parser.add_argument("--n-trajectories", type=int, default=2048)
    parser.add_argument("--analysis-seed", type=int, default=271828)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--coefficient-threshold", type=float, default=0.8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    run_dirs = []
    for candidate in sorted(args.sweep_dir.glob("*/seed_*")):
        if EXPERIMENT_RE.match(candidate.parent.name) and (candidate / "job_result.yaml").exists():
            run_dirs.append(candidate)
    if not run_dirs:
        raise RuntimeError(f"No completed runs found under {args.sweep_dir}")

    runs = [
        analyze_run(
            run_dir,
            max_gate_order=args.max_gate_order,
            n_trajectories=args.n_trajectories,
            analysis_seed=args.analysis_seed,
            batch_size=args.batch_size,
            device=device,
        )
        for run_dir in run_dirs
    ]
    summary = {
        "interpretation": (
            "Each curve is the predictor's projection coefficient divided by the "
            "exact target's coefficient on the same finite sample and truncated "
            "basis. A value of one means that component is fully represented; zero "
            "means it is absent. Raw and control coefficients are retained per run."
        ),
        "loglog_interpretation": (
            "Raw R-squared and projection fractions pass through zero, so the "
            "log-log figure shows the positive residuals 1-R^2 and |1-a_r|. "
            "Lines are geometric means and bands span the three seeds."
        ),
        "coefficient_threshold": args.coefficient_threshold,
        "evaluation": {
            "n_trajectories": args.n_trajectories,
            "analysis_seed": args.analysis_seed,
            "batch_size": args.batch_size,
            "max_gate_order": args.max_gate_order,
            "device": str(device),
        },
        "analytic_cumulative_r_squared": {
            f"p{p_pulse:g}": {
                str(2 * order + 1): flip_flop_order_r_squared(p_pulse, order)
                for order in range(args.max_gate_order + 1)
            }
            for p_pulse in sorted({run["p_pulse"] for run in runs})
        },
        "steps_to_coefficient_threshold": summarize_thresholds(
            runs, args.coefficient_threshold
        ),
        "runs": runs,
    }
    output_json = args.sweep_dir / "functional_order_learning_summary.json"
    output_figure = args.sweep_dir / "functional_order_learning.png"
    output_loglog_figure = args.sweep_dir / "functional_order_learning_loglog.png"
    output_json.write_text(json.dumps(summary, indent=2))
    plot(runs, output_figure, args.max_gate_order)
    plot_loglog(runs, output_loglog_figure, args.max_gate_order)
    print(
        json.dumps(
            summary["steps_to_coefficient_threshold"]["aggregate"], indent=2
        )
    )
    print(f"Saved {output_json}")
    print(f"Saved {output_figure}")
    print(f"Saved {output_loglog_figure}")


if __name__ == "__main__":
    main()
