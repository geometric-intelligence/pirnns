#!/usr/bin/env python3
"""Analyze the context-gated dual-memory proof-of-life experiment."""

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
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(1, str(REPOSITORY_ROOT / "src/learning_dynamics"))

from learning_dynamics.datamodules.context_gated_memory import (  # noqa: E402
    context_gated_memory_components,
    context_gated_target_autocorrelation,
    generate_context_gated_memory_trajectories,
)
from learning_dynamics.train import _create_rnn_model  # noqa: E402


NETWORK_COLORS = {"linear": "#777777", "tanh": "#AA3377"}
COMPONENT_COLORS = {"linear": "#4477AA", "routing": "#CC6677"}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--n-trajectories", type=int, default=2048)
    parser.add_argument("--audit-trajectories", type=int, default=10000)
    parser.add_argument("--analysis-seed", type=int, default=161803)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-lag", type=int, default=50)
    parser.add_argument("--coefficient-threshold", type=float, default=0.8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def _checkpoint_paths(run_dir: Path) -> list[Path]:
    paths = [run_dir / "checkpoints" / "untrained.ckpt"]
    paths.extend(sorted((run_dir / "checkpoints").glob("checkpoint-step=*.ckpt")))
    return [path for path in paths if path.exists()]


def _predict(
    model: torch.nn.Module,
    inputs: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    outputs = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            batch = torch.from_numpy(inputs[start : start + batch_size]).to(device)
            _, prediction = model(inputs=batch)
            outputs.append(prediction.cpu().numpy())
    return np.concatenate(outputs)


def _projection(
    prediction: np.ndarray,
    target: np.ndarray,
    components: np.ndarray,
) -> dict:
    prediction_flat = prediction.reshape(-1).astype(np.float64)
    target_flat = target.reshape(-1).astype(np.float64)
    matrix = components.reshape(-1, 2).astype(np.float64)
    mse = np.mean((prediction_flat - target_flat) ** 2)
    target_variance = np.var(target_flat)
    prediction_flat -= prediction_flat.mean()
    matrix -= matrix.mean(axis=0, keepdims=True)
    gram = matrix.T @ matrix / len(matrix)
    cross = matrix.T @ prediction_flat / len(matrix)
    ridge = 1e-10 * max(float(np.trace(gram)), 1.0)
    coefficients = np.linalg.solve(gram + ridge * np.eye(2), cross)
    return {
        "r_squared": float(1.0 - mse / target_variance),
        "projection_coefficients": coefficients.tolist(),
    }


def _analyze_run(
    run_dir: Path,
    inputs: np.ndarray,
    targets: np.ndarray,
    components: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> dict:
    config_path = next(run_dir.glob("config_seed*.yaml"))
    config = yaml.safe_load(config_path.read_text())
    burn_in = int(config["loss_burn_in_steps"])
    scored_target = targets[:, burn_in:, 0]
    scored_components = components[:, burn_in:]
    target_control = _projection(
        scored_target, scored_target, scored_components
    )
    target_coefficients = np.asarray(target_control["projection_coefficients"])
    records = []
    for checkpoint_path in _checkpoint_paths(run_dir):
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        _, lightning_module = _create_rnn_model(dict(config))
        lightning_module.load_state_dict(checkpoint["state_dict"], strict=True)
        model = lightning_module.model.to(device)
        prediction = _predict(model, inputs, batch_size, device)
        diagnostics = _projection(
            prediction[:, burn_in:, 0], scored_target, scored_components
        )
        diagnostics["relative_projection_coefficients"] = (
            np.asarray(diagnostics["projection_coefficients"])
            / target_coefficients
        ).tolist()
        diagnostics["step"] = int(checkpoint.get("global_step", 0))
        diagnostics["checkpoint"] = str(checkpoint_path)
        records.append(diagnostics)
        del model, lightning_module, checkpoint
        if device.type == "cuda":
            torch.cuda.empty_cache()
    records.sort(key=lambda record: record["step"])
    network = run_dir.parent.name
    return {
        "network": network,
        "seed": int(config["seed"]),
        "target_projection_control": target_control,
        "records": records,
    }


def _autocovariance(values: np.ndarray, max_lag: int) -> np.ndarray:
    centered = values.astype(np.float64) - np.mean(values)
    return np.asarray(
        [
            np.mean(
                centered[:, lag:]
                * centered[:, : centered.shape[1] - lag or None]
            )
            for lag in range(max_lag + 1)
        ]
    )


def _input_target_cross_covariance(
    inputs: np.ndarray, target: np.ndarray, max_lag: int
) -> np.ndarray:
    """Return E[x_t y_{t+lag}] for each input channel and nonnegative lag."""
    centered_inputs = inputs.astype(np.float64) - np.mean(
        inputs, axis=(0, 1), keepdims=True
    )
    centered_target = target.astype(np.float64) - np.mean(target)
    result = np.empty((inputs.shape[-1], max_lag + 1), dtype=np.float64)
    for lag in range(max_lag + 1):
        input_slice = centered_inputs[:, : inputs.shape[1] - lag or None]
        target_slice = centered_target[:, lag:]
        result[:, lag] = np.mean(
            input_slice * target_slice[..., None], axis=(0, 1)
        )
    return result


def _audit_task(
    memory_poles: tuple[float, float],
    context_correlation: float,
    num_time_steps: int,
    burn_in: int,
    n_trajectories: int,
    max_lag: int,
    seed: int,
) -> dict:
    inputs, targets, _ = generate_context_gated_memory_trajectories(
        num_trajectories=n_trajectories,
        num_time_steps=num_time_steps,
        memory_poles=memory_poles,
        context_correlation=context_correlation,
        rng=np.random.RandomState(seed),
    )
    components = context_gated_memory_components(inputs, memory_poles)
    target = targets[:, burn_in:, 0]
    scored_inputs = inputs[:, burn_in:]
    scored_components = components[:, burn_in:]
    lags = np.arange(max_lag + 1)
    empirical_target = _autocovariance(target, max_lag)
    empirical_linear = _autocovariance(scored_components[..., 0], max_lag)
    empirical_routing = _autocovariance(scored_components[..., 1], max_lag)
    q1, q2 = memory_poles
    theoretical_linear = 0.25 * (q1**lags + q2**lags)
    theoretical_routing = 0.25 * (
        (context_correlation * q1) ** lags
        + (context_correlation * q2) ** lags
    )
    theoretical_target = context_gated_target_autocorrelation(
        lags, memory_poles, context_correlation
    )
    empirical_input_target = _input_target_cross_covariance(
        scored_inputs, target, max_lag
    )
    theoretical_input_target = np.stack(
        [
            0.5 * np.sqrt(1.0 - q1**2) * q1**lags,
            0.5 * np.sqrt(1.0 - q2**2) * q2**lags,
            np.zeros_like(lags, dtype=float),
        ]
    )
    target_variance = float(np.var(target))
    linear_r_squared = float(
        1.0
        - np.mean((target - scored_components[..., 0]) ** 2) / target_variance
    )
    correlation = float(
        np.corrcoef(scored_components.reshape(-1, 2), rowvar=False)[0, 1]
    )
    return {
        "lags": lags.tolist(),
        "empirical_target_autocovariance": empirical_target.tolist(),
        "empirical_linear_autocovariance": empirical_linear.tolist(),
        "empirical_routing_autocovariance": empirical_routing.tolist(),
        "theoretical_target_autocovariance": theoretical_target.tolist(),
        "theoretical_linear_autocovariance": theoretical_linear.tolist(),
        "theoretical_routing_autocovariance": theoretical_routing.tolist(),
        "empirical_input_target_cross_covariance": empirical_input_target.tolist(),
        "theoretical_input_target_cross_covariance": theoretical_input_target.tolist(),
        "max_abs_target_autocovariance_error": float(
            np.max(np.abs(empirical_target - theoretical_target))
        ),
        "max_abs_input_target_cross_covariance_error": float(
            np.max(np.abs(empirical_input_target - theoretical_input_target))
        ),
        "component_correlation": correlation,
        "empirical_linear_r_squared": linear_r_squared,
        "component_variances": np.var(scored_components, axis=(0, 1)).tolist(),
    }


def _aligned(runs: list[dict], key: str, column: int | None = None):
    steps = sorted(
        set.intersection(
            *[{record["step"] for record in run["records"]} for run in runs]
        )
    )
    values = []
    for run in runs:
        by_step = {record["step"]: record for record in run["records"]}
        if column is None:
            values.append([by_step[step][key] for step in steps])
        else:
            values.append([by_step[step][key][column] for step in steps])
    return np.asarray(steps), np.asarray(values, dtype=float)


def _plot_band(axis, steps, values, color, label):
    center = values.mean(axis=0)
    std = values.std(axis=0, ddof=1)
    axis.plot(steps, center, color=color, linewidth=1.8, label=label)
    axis.fill_between(steps, center - std, center + std, color=color, alpha=0.15)


def _thresholds(runs: list[dict], threshold: float) -> dict:
    result = {}
    for run in runs:
        coefficients = np.asarray(
            [record["relative_projection_coefficients"] for record in run["records"]]
        )
        steps = np.asarray([record["step"] for record in run["records"]])
        values = {}
        for index, name in enumerate(("linear", "routing")):
            crossings = np.flatnonzero(coefficients[:, index] >= threshold)
            values[name] = int(steps[crossings[0]]) if len(crossings) else None
        result[f"{run['network']}_seed{run['seed']}"] = values
    return result


def _plot(audit: dict, runs: list[dict], output_path: Path) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(14.2, 7.4))
    lags = np.asarray(audit["lags"])
    axes[0, 0].semilogy(
        lags,
        audit["theoretical_target_autocovariance"],
        color="black",
        linewidth=1.8,
        label="target: four-pole sum",
    )
    axes[0, 0].scatter(
        lags[::3],
        np.asarray(audit["empirical_target_autocovariance"])[::3],
        color="black",
        s=13,
        zorder=3,
        label="simulation",
    )
    axes[0, 0].semilogy(
        lags,
        audit["theoretical_linear_autocovariance"],
        color=COMPONENT_COLORS["linear"],
        linestyle="--",
        label="linear component",
    )
    axes[0, 0].semilogy(
        lags,
        audit["theoretical_routing_autocovariance"],
        color=COMPONENT_COLORS["routing"],
        linestyle="--",
        label="routing component",
    )
    axes[0, 0].set_xlabel("lag")
    axes[0, 0].set_ylabel("autocovariance")
    axes[0, 0].set_title("Known target pole mixture")
    axes[0, 0].legend(frameon=False, fontsize=8)

    empirical_cross = np.asarray(audit["empirical_input_target_cross_covariance"])
    theoretical_cross = np.asarray(audit["theoretical_input_target_cross_covariance"])
    for index, (label, color) in enumerate(
        (("memory 1 innovation", "#228833"), ("memory 2 innovation", "#EE7733"))
    ):
        axes[0, 1].semilogy(
            lags, theoretical_cross[index], color=color, linewidth=1.7, label=label
        )
        axes[0, 1].scatter(
            lags[::3], empirical_cross[index, ::3], color=color, s=12, zorder=3
        )
    axes[0, 1].plot(
        lags,
        empirical_cross[2],
        color="#999999",
        linewidth=1,
        label="context (zero)",
    )
    axes[0, 1].set_xlabel("lag")
    axes[0, 1].set_ylabel(r"$C_{xy}$")
    axes[0, 1].set_title(r"Only $q_1,q_2$ appear in $C_{xy}$")
    axes[0, 1].legend(frameon=False, fontsize=8)

    by_network = {
        network: [run for run in runs if run["network"] == network]
        for network in ("linear", "tanh")
    }
    positions = np.arange(2)
    for position, network in enumerate(("linear", "tanh")):
        final = np.asarray([run["records"][-1]["r_squared"] for run in by_network[network]])
        axes[0, 2].bar(
            position,
            final.mean(),
            yerr=final.std(ddof=1),
            color=NETWORK_COLORS[network],
            alpha=0.8,
            capsize=3,
        )
        axes[0, 2].scatter(
            np.full_like(final, position, dtype=float), final, color="black", s=14, zorder=3
        )
    axes[0, 2].axhline(0.5, color=COMPONENT_COLORS["linear"], linestyle="--")
    axes[0, 2].axhline(1.0, color="black", linestyle=":")
    axes[0, 2].set_xticks(positions, ["linear RNN", "tanh RNN"])
    axes[0, 2].set_ylim(0.0, 1.04)
    axes[0, 2].set_ylabel("held-out $R^2$")
    axes[0, 2].set_title("Nonlinear routing closes the linear gap")

    for network in ("linear", "tanh"):
        steps, values = _aligned(by_network[network], "r_squared")
        _plot_band(
            axes[1, 0], steps, values, NETWORK_COLORS[network], f"{network} RNN"
        )
    axes[1, 0].axhline(0.5, color=COMPONENT_COLORS["linear"], linestyle="--", linewidth=1)
    axes[1, 0].axhline(1.0, color="black", linestyle=":", linewidth=1)
    axes[1, 0].set_ylim(-0.05, 1.04)
    axes[1, 0].set_xlabel("optimizer step")
    axes[1, 0].set_ylabel("held-out $R^2$")
    axes[1, 0].set_title("Learning trajectory")
    axes[1, 0].legend(frameon=False)

    tanh_runs = by_network["tanh"]
    for index, (name, color) in enumerate(COMPONENT_COLORS.items()):
        steps, values = _aligned(
            tanh_runs, "relative_projection_coefficients", column=index
        )
        _plot_band(axes[1, 1], steps, values, color, name)
    axes[1, 1].axhline(1.0, color="black", linestyle=":", linewidth=1)
    axes[1, 1].axhline(0.0, color="black", linewidth=0.6)
    axes[1, 1].set_ylim(-0.15, 1.2)
    axes[1, 1].set_xlabel("optimizer step")
    axes[1, 1].set_ylabel("fraction of target projection")
    axes[1, 1].set_title("Tanh RNN acquires routing after memory")
    axes[1, 1].legend(frameon=False)

    for index, (name, color) in enumerate(COMPONENT_COLORS.items()):
        steps, values = _aligned(
            tanh_runs, "relative_projection_coefficients", column=index
        )
        positive_steps = steps > 0
        _plot_band(
            axes[1, 2],
            steps[positive_steps],
            np.clip(values[:, positive_steps] ** 2, 1e-6, None),
            color,
            name,
        )
    axes[1, 2].axhline(1.0, color="black", linestyle=":", linewidth=1)
    axes[1, 2].set_xscale("log")
    axes[1, 2].set_yscale("log")
    axes[1, 2].set_xlabel("optimizer step")
    axes[1, 2].set_ylabel("squared target projection")
    axes[1, 2].set_title("Functional-order energy (log--log)")
    axes[1, 2].legend(frameon=False)

    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Context-gated dual-memory task")
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = _parse_args()
    sweep_dir = args.sweep_dir.resolve()
    run_dirs = [
        path.parent
        for path in sorted(sweep_dir.glob("*/seed_*/job_result.yaml"))
    ]
    if not run_dirs:
        raise RuntimeError(f"No completed runs found under {sweep_dir}")
    reference_config = yaml.safe_load(next(run_dirs[0].glob("config_seed*.yaml")).read_text())
    memory_poles = tuple(float(value) for value in reference_config["memory_poles"])
    context_correlation = float(reference_config["context_correlation"])
    num_time_steps = int(reference_config["num_time_steps"])
    burn_in = int(reference_config["loss_burn_in_steps"])
    inputs, targets, _ = generate_context_gated_memory_trajectories(
        num_trajectories=args.n_trajectories,
        num_time_steps=num_time_steps,
        memory_poles=memory_poles,
        context_correlation=context_correlation,
        rng=np.random.RandomState(args.analysis_seed),
    )
    components = context_gated_memory_components(inputs, memory_poles)

    requested_device = args.device
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        requested_device = "cpu"
    device = torch.device(requested_device)
    runs = []
    for index, run_dir in enumerate(run_dirs, start=1):
        print(f"[{index}/{len(run_dirs)}] {run_dir}", flush=True)
        runs.append(
            _analyze_run(
                run_dir, inputs, targets, components, args.batch_size, device
            )
        )
    audit = _audit_task(
        memory_poles=memory_poles,
        context_correlation=context_correlation,
        num_time_steps=num_time_steps,
        burn_in=burn_in,
        n_trajectories=args.audit_trajectories,
        max_lag=args.max_lag,
        seed=args.analysis_seed + 1,
    )
    final_r_squared = {
        network: {
            "values": [
                run["records"][-1]["r_squared"]
                for run in runs
                if run["network"] == network
            ]
        }
        for network in ("linear", "tanh")
    }
    for row in final_r_squared.values():
        values = np.asarray(row["values"])
        row["mean"] = float(values.mean())
        row["std"] = float(values.std(ddof=1))
    target_poles = [
        memory_poles[0],
        memory_poles[1],
        context_correlation * memory_poles[0],
        context_correlation * memory_poles[1],
    ]
    result = {
        "task": {
            "memory_poles": memory_poles,
            "context_correlation": context_correlation,
            "target_poles": target_poles,
            "target_mode_weights": [0.25] * 4,
            "one_sided_z_transform_residues": [
                0.25 * pole for pole in target_poles
            ],
            "population_linear_r_squared": 0.5,
        },
        "evaluation": {
            "n_trajectories": args.n_trajectories,
            "audit_trajectories": args.audit_trajectories,
            "analysis_seed": args.analysis_seed,
            "device": str(device),
        },
        "audit": audit,
        "final_r_squared": final_r_squared,
        "steps_to_component_threshold": _thresholds(
            runs, args.coefficient_threshold
        ),
        "coefficient_threshold": args.coefficient_threshold,
        "runs": runs,
    }
    output_json = sweep_dir / "context_gated_memory_summary.json"
    output_figure = sweep_dir / "context_gated_memory_proof_of_life.png"
    output_json.write_text(json.dumps(result, indent=2))
    _plot(audit, runs, output_figure)
    print(json.dumps({"final_r_squared": final_r_squared, "audit": audit}, indent=2))
    print(f"Saved {output_json}")
    print(f"Saved {output_figure}")


if __name__ == "__main__":
    main()
