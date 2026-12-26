#!/usr/bin/env python3
"""Unify functional, best-linear, spectral, and state-space diagnostics.

For every checkpoint in the small-p signed flip-flop sweep, this script
combines four views of the learned predictor:

1. acquisition of the target's orthogonal functional components;
2. the empirical finite-lag best linear approximation (BLA) of the RNN;
3. the input/output-relevant origin linearization, including modal residues;
4. nonlinear-field and state-Jacobian residuals along task trajectories.

The exact scalar Wiener filter is the linear reference: H_k = (1-p)^k.
"""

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
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
import torch
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(1, str(REPOSITORY_ROOT / "src/learning_dynamics"))

from learning_dynamics.datamodules.signed_flip_flop import (  # noqa: E402
    flip_flop_order_variance,
    simulate_signed_flip_flop_trajectories,
)
from learning_dynamics.train import _create_rnn_model  # noqa: E402


EXPERIMENT_RE = re.compile(r"^tanh_p([0-9.]+)$")
COLORS = {
    "wiener": "#4477AA",
    "higher": "#CC6677",
    "bla": "#228833",
    "origin": "#AA3377",
    "origin_bla": "#66CCEE",
    "uniform": "#999999",
    "readout": "#EE7733",
    "residue": "#0077BB",
    "field": "#009988",
    "jacobian": "#CC3311",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--functional-summary", type=Path, default=None)
    parser.add_argument("--n-trajectories", type=int, default=512)
    parser.add_argument("--n-state-trajectories", type=int, default=32)
    parser.add_argument("--analysis-seed", type=int, default=314159)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--p-values", type=float, nargs="*", default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def _checkpoint_paths(run_dir: Path) -> list[Path]:
    paths = [run_dir / "checkpoints" / "untrained.ckpt"]
    paths.extend(sorted((run_dir / "checkpoints").glob("checkpoint-step=*.ckpt")))
    return [path for path in paths if path.exists()]


def _load_checkpoint_model(
    config: dict, checkpoint_path: Path, device: torch.device
) -> tuple[torch.nn.Module, int]:
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    _, lightning_module = _create_rnn_model(dict(config))
    lightning_module.load_state_dict(checkpoint["state_dict"], strict=True)
    model = lightning_module.model.to(device).eval()
    step = int(checkpoint.get("global_step", 0))
    return model, step


def _trajectory_data(
    config: dict, n_trajectories: int, analysis_seed: int
) -> tuple[np.ndarray, np.ndarray]:
    p_pulse = float(config["p_pulse"])
    inputs, targets, _ = simulate_signed_flip_flop_trajectories(
        num_trajectories=n_trajectories,
        num_time_steps=int(config["num_time_steps"]),
        n_bits=1,
        p_pulse=p_pulse,
        pulse_amplitude=float(config.get("pulse_amplitude", 1.0)),
        rng=np.random.RandomState(analysis_seed + round(10000 * p_pulse)),
    )
    return inputs, targets


def _lag_design(inputs: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Return centered lag design and its covariance.

    Output time starts at max_lag+1 so the forced pulse at t=0 never appears
    in the design. Column k is x[t-k].
    """
    scalar = np.asarray(inputs[..., 0], dtype=np.float64)
    if scalar.shape[1] <= max_lag + 1:
        raise ValueError("trajectory is too short for the requested lag horizon")
    windows = np.lib.stride_tricks.sliding_window_view(
        scalar, window_shape=max_lag + 1, axis=1
    )
    design = np.ascontiguousarray(windows[:, 1:, ::-1].reshape(-1, max_lag + 1))
    means = design.mean(axis=0)
    design -= means
    gram = design.T @ design / len(design)
    return design, gram


def _fit_bla(
    centered_design: np.ndarray,
    gram: np.ndarray,
    outputs: np.ndarray,
    max_lag: int,
) -> np.ndarray:
    values = np.asarray(outputs[:, max_lag + 1 :, 0], dtype=np.float64).reshape(-1)
    values -= values.mean()
    cross = centered_design.T @ values / len(values)
    ridge = 1e-8 * max(float(np.trace(gram) / len(gram)), 1e-12)
    return np.linalg.solve(gram + ridge * np.eye(len(gram)), cross)


def _gram_inner(left: np.ndarray, right: np.ndarray, gram: np.ndarray) -> float:
    return float(np.real(np.conjugate(left) @ gram @ right))


def _relative_filter_distance(
    left: np.ndarray, right: np.ndarray, gram: np.ndarray
) -> float:
    delta = np.asarray(left) - np.asarray(right)
    denominator = max(_gram_inner(right, right, gram), np.finfo(float).tiny)
    return math.sqrt(max(_gram_inner(delta, delta, gram), 0.0) / denominator)


def _filter_alignment(
    estimate: np.ndarray, reference: np.ndarray, gram: np.ndarray
) -> float:
    denominator = max(_gram_inner(reference, reference, gram), np.finfo(float).tiny)
    return _gram_inner(estimate, reference, gram) / denominator


def _origin_linear_system(model: torch.nn.Module) -> dict[str, np.ndarray | float]:
    """Linearize the rate-RNN recurrent map at h=0, x=0."""
    recurrent_step = model.rnn_step
    if recurrent_step.dynamics_type != "rate":
        raise ValueError("This analysis currently expects rate dynamics")
    if recurrent_step.activation.__class__.__name__ != "Tanh":
        raise ValueError("This analysis currently expects tanh activation")
    if recurrent_step.layer_norm is not None:
        raise ValueError("Layer normalization is not supported")

    scale = float(recurrent_step.recurrent_weight_scale)
    recurrent = (
        scale * recurrent_step.W_rec.weight.detach().cpu().double().numpy()
    )
    input_matrix = recurrent_step.W_in.weight.detach().cpu().double().numpy()
    hidden_size = recurrent.shape[0]
    recurrent_bias = (
        np.zeros(hidden_size)
        if recurrent_step.W_rec.bias is None
        else scale * recurrent_step.W_rec.bias.detach().cpu().double().numpy()
    )
    input_bias = (
        np.zeros(hidden_size)
        if recurrent_step.W_in.bias is None
        else recurrent_step.W_in.bias.detach().cpu().double().numpy()
    )
    preactivation_origin = recurrent_bias + input_bias
    derivative_origin = 1.0 - np.tanh(preactivation_origin) ** 2
    alpha = recurrent_step.current_alphas.detach().cpu().double().numpy().reshape(-1)
    tau = (
        recurrent_step.current_time_constants.detach()
        .cpu()
        .double()
        .numpy()
        .reshape(-1)
    )
    if alpha.size == 1:
        alpha = np.repeat(alpha, hidden_size)
    if tau.size == 1:
        tau = np.repeat(tau, hidden_size)

    identity = np.eye(hidden_size)
    A = np.diag(1.0 - alpha) + (alpha * derivative_origin)[:, None] * recurrent
    B = (alpha * derivative_origin)[:, None] * input_matrix
    C = model.effective_readout_weight.detach().cpu().double().numpy()

    field_A = (1.0 / tau)[:, None] * (
        -identity + derivative_origin[:, None] * recurrent
    )
    field_B = (derivative_origin / tau)[:, None] * input_matrix
    field_offset = np.tanh(preactivation_origin) / tau
    map_offset = alpha * np.tanh(preactivation_origin)
    return {
        "A": A,
        "B": B,
        "C": C,
        "recurrent": recurrent,
        "input_matrix": input_matrix,
        "preactivation_origin": preactivation_origin,
        "derivative_origin": derivative_origin,
        "tau": tau,
        "field_A": field_A,
        "field_B": field_B,
        "field_offset": field_offset,
        "origin_map_drift_norm": float(np.linalg.norm(map_offset)),
    }


def _origin_impulse_response(system: dict, max_lag: int) -> np.ndarray:
    state = np.asarray(system["B"], dtype=np.float64)
    A = np.asarray(system["A"], dtype=np.float64)
    C = np.asarray(system["C"], dtype=np.float64)
    values = []
    for _ in range(max_lag + 1):
        values.append(float((C @ state).squeeze()))
        state = A @ state
    return np.asarray(values)


def _spectral_relevance(system: dict, target_pole: float) -> dict[str, float]:
    A = np.asarray(system["A"], dtype=np.float64)
    B = np.asarray(system["B"], dtype=np.float64)
    C = np.asarray(system["C"], dtype=np.float64)
    eigenvalues, right_vectors = np.linalg.eig(A)
    inverse = np.linalg.inv(right_vectors)
    output_factors = (C @ right_vectors).reshape(-1)
    input_factors = (inverse @ B).reshape(-1)
    residues = output_factors * input_factors

    distances = np.abs(eigenvalues - target_pole)
    uniform = np.full(len(eigenvalues), 1.0 / len(eigenvalues))
    readout_mass = np.abs(output_factors) ** 2
    residue_mass = np.abs(residues) ** 2

    def weighted_mean(weights: np.ndarray) -> float:
        total = float(weights.sum())
        return float(np.sum(weights * distances) / total) if total > 0 else float("nan")

    residue_total = float(residue_mass.sum())
    residue_rank = (
        float(residue_total**2 / np.sum(residue_mass**2))
        if np.sum(residue_mass**2) > 0
        else 0.0
    )
    direct = complex((C @ B).squeeze())
    return {
        "spectral_radius": float(np.max(np.abs(eigenvalues))),
        "uniform_pole_distance": weighted_mean(uniform),
        "readout_weighted_pole_distance": weighted_mean(readout_mass),
        "residue_weighted_pole_distance": weighted_mean(residue_mass),
        "residue_energy_effective_rank": residue_rank,
        "residue_cancellation_factor": (
            float(np.sum(np.abs(residues)) / abs(direct))
            if abs(direct) > np.finfo(float).tiny
            else float("inf")
        ),
        "eigenvector_condition_number": float(np.linalg.cond(right_vectors)),
    }


def _predict_and_collect_states(
    model: torch.nn.Module,
    inputs: np.ndarray,
    n_state_trajectories: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    predictions = []
    sampled_states = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            stop = min(start + batch_size, len(inputs))
            batch = torch.from_numpy(inputs[start:stop]).to(device)
            hidden, prediction = model(inputs=batch)
            predictions.append(prediction.cpu().numpy())
            if start < n_state_trajectories:
                take = min(n_state_trajectories - start, hidden.shape[0])
                sampled_states.append(hidden[:take].cpu().numpy())
    return np.concatenate(predictions), np.concatenate(sampled_states)


def _state_nonlinearity_metrics(
    system: dict,
    inputs: np.ndarray,
    hidden: np.ndarray,
    burn_in: int,
    device: torch.device,
) -> dict[str, float]:
    count = hidden.shape[0]
    previous = np.concatenate(
        [
            np.zeros((count, 1, hidden.shape[-1]), dtype=hidden.dtype),
            hidden[:, :-1],
        ],
        axis=1,
    )
    previous_t = torch.from_numpy(previous[:, burn_in:]).to(device=device, dtype=torch.float64)
    input_t = torch.from_numpy(inputs[:count, burn_in:]).to(device=device, dtype=torch.float64)
    recurrent = torch.as_tensor(system["recurrent"], dtype=torch.float64, device=device)
    input_matrix = torch.as_tensor(system["input_matrix"], dtype=torch.float64, device=device)
    bias = torch.as_tensor(
        system["preactivation_origin"], dtype=torch.float64, device=device
    )
    tau_inverse = torch.as_tensor(
        1.0 / np.asarray(system["tau"]), dtype=torch.float64, device=device
    )
    field_A = torch.as_tensor(system["field_A"], dtype=torch.float64, device=device)
    field_B = torch.as_tensor(system["field_B"], dtype=torch.float64, device=device)
    field_offset = torch.as_tensor(
        system["field_offset"], dtype=torch.float64, device=device
    )
    derivative_origin = torch.as_tensor(
        system["derivative_origin"], dtype=torch.float64, device=device
    )

    with torch.inference_mode():
        preactivation = torch.nn.functional.linear(previous_t, recurrent, bias)
        preactivation += torch.nn.functional.linear(input_t, input_matrix)
        drive = torch.tanh(preactivation)
        field = (-previous_t + drive) * tau_inverse
        linear_field = field_offset
        linear_field = linear_field + torch.nn.functional.linear(previous_t, field_A)
        linear_field = linear_field + torch.nn.functional.linear(input_t, field_B)
        residual = field - linear_field

        derivative = 1.0 - drive**2
        derivative_delta = derivative - derivative_origin
        recurrent_row_norm_sq = torch.sum(recurrent**2, dim=1)
        jacobian_difference_sq = torch.sum(
            (derivative_delta * tau_inverse) ** 2 * recurrent_row_norm_sq
        )
        n_states = previous_t.shape[0] * previous_t.shape[1]
        field_denominator = torch.sum(field**2).item()
        eta_field = math.sqrt(
            torch.sum(residual**2).item()
            / max(field_denominator, np.finfo(float).tiny)
        )
        field_jacobian_norm = float(np.linalg.norm(system["field_A"], ord="fro"))
        eta_jacobian = (
            math.sqrt(jacobian_difference_sq.item() / n_states)
            / max(field_jacobian_norm, np.finfo(float).tiny)
        )
    return {
        "eta_field": eta_field,
        "eta_jacobian": eta_jacobian,
        "n_states": int(n_states),
    }


def _functional_lookup(summary: dict) -> dict[tuple[float, int, int], dict]:
    result = {}
    for run in summary["runs"]:
        p_pulse = float(run["p_pulse"])
        seed = int(run["seed"])
        for record in run["records"]:
            result[(p_pulse, seed, int(record["step"]))] = record
    return result


def _functional_metrics(record: dict, p_pulse: float) -> dict[str, float]:
    coefficients = np.asarray(record["projection_coefficients"], dtype=float)
    relative = np.asarray(record["relative_projection_coefficients"], dtype=float)
    variances = np.asarray(
        [flip_flop_order_variance(p_pulse, order) for order in range(len(coefficients))]
    )
    linear_energy = float(coefficients[0] ** 2 * variances[0])
    higher_energy = float(np.sum(coefficients[1:] ** 2 * variances[1:]))
    target_higher_energy = float(np.sum(variances[1:]))
    represented_energy = linear_energy + higher_energy
    return {
        "r_squared": float(record["r_squared"]),
        "wiener_component_acquisition": float(relative[0]),
        "higher_order_energy_acquisition": (
            higher_energy / target_higher_energy if target_higher_energy > 0 else 0.0
        ),
        "task_aligned_nonlinearity_share": (
            higher_energy / represented_energy if represented_energy > 1e-16 else 0.0
        ),
    }


def _analyze_run(
    run_dir: Path,
    functional: dict,
    n_trajectories: int,
    n_state_trajectories: int,
    analysis_seed: int,
    batch_size: int,
    device: torch.device,
) -> dict:
    config_path = next(run_dir.glob("config_seed*.yaml"))
    config = yaml.safe_load(config_path.read_text())
    p_pulse = float(config["p_pulse"])
    seed = int(config["seed"])
    burn_in = int(config["loss_burn_in_steps"])
    max_lag = burn_in
    inputs, targets = _trajectory_data(config, n_trajectories, analysis_seed)
    design, gram = _lag_design(inputs, max_lag)
    target_bla = _fit_bla(design, gram, targets, max_lag)
    analytic_wiener = (1.0 - p_pulse) ** np.arange(max_lag + 1)
    target_bla_audit = _relative_filter_distance(target_bla, analytic_wiener, gram)

    records = []
    for checkpoint_path in _checkpoint_paths(run_dir):
        model, step = _load_checkpoint_model(config, checkpoint_path, device)
        prediction, hidden = _predict_and_collect_states(
            model,
            inputs,
            n_state_trajectories=n_state_trajectories,
            batch_size=batch_size,
            device=device,
        )
        prediction_bla = _fit_bla(design, gram, prediction, max_lag)
        system = _origin_linear_system(model)
        origin_filter = _origin_impulse_response(system, max_lag)
        spectral = _spectral_relevance(system, target_pole=1.0 - p_pulse)
        state_metrics = _state_nonlinearity_metrics(
            system,
            inputs,
            hidden,
            burn_in=burn_in,
            device=device,
        )
        function_record = functional.get((p_pulse, seed, step))
        if function_record is None:
            raise KeyError(f"No functional record for p={p_pulse}, seed={seed}, step={step}")
        record = {
            "step": step,
            "checkpoint": str(checkpoint_path),
            **_functional_metrics(function_record, p_pulse),
            "bla_to_wiener_distance": _relative_filter_distance(
                prediction_bla, target_bla, gram
            ),
            "bla_wiener_alignment": _filter_alignment(
                prediction_bla, target_bla, gram
            ),
            "origin_to_wiener_distance": _relative_filter_distance(
                origin_filter, target_bla, gram
            ),
            "origin_to_bla_distance": _relative_filter_distance(
                origin_filter, prediction_bla, gram
            ),
            **spectral,
            **state_metrics,
            "origin_map_drift_norm": float(system["origin_map_drift_norm"]),
        }
        records.append(record)
        print(
            f"p={p_pulse:g} seed={seed} step={step:4d} "
            f"a1={record['wiener_component_acquisition']:.3f} "
            f"BLA={record['bla_to_wiener_distance']:.3g} "
            f"origin={record['origin_to_wiener_distance']:.3g} "
            f"eta=({record['eta_field']:.3g},{record['eta_jacobian']:.3g})",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    records.sort(key=lambda item: item["step"])
    return {
        "p_pulse": p_pulse,
        "seed": seed,
        "max_lag": max_lag,
        "target_bla_to_analytic_wiener_distance": target_bla_audit,
        "records": records,
    }


def _aligned_values(runs: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    steps = sorted(
        set.intersection(*[{record["step"] for record in run["records"]} for run in runs])
    )
    values = []
    for run in runs:
        by_step = {record["step"]: record for record in run["records"]}
        values.append([by_step[step][key] for step in steps])
    return np.asarray(steps), np.asarray(values, dtype=float)


def _plot_line_band(axis, steps, values, *, color, label, log=False) -> None:
    center = np.nanmedian(values, axis=0)
    lower = np.nanmin(values, axis=0)
    upper = np.nanmax(values, axis=0)
    if log:
        floor = 1e-6
        center = np.maximum(center, floor)
        lower = np.maximum(lower, floor)
        upper = np.maximum(upper, floor)
        axis.semilogy(steps, center, color=color, linewidth=1.6, label=label)
    else:
        axis.plot(steps, center, color=color, linewidth=1.6, label=label)
    axis.fill_between(steps, lower, upper, color=color, alpha=0.13)


def _plot(runs: list[dict], output_path: Path) -> None:
    p_values = sorted({run["p_pulse"] for run in runs})
    figure, axes = plt.subplots(
        4, len(p_values), figsize=(4.0 * len(p_values), 11.8), squeeze=False
    )
    for column, p_pulse in enumerate(p_values):
        selected = [run for run in runs if run["p_pulse"] == p_pulse]
        specifications = [
            (
                0,
                [
                    ("wiener_component_acquisition", COLORS["wiener"], "Wiener component"),
                    ("higher_order_energy_acquisition", COLORS["higher"], "higher-order energy"),
                ],
                False,
            ),
            (
                1,
                [
                    ("bla_to_wiener_distance", COLORS["bla"], "empirical BLA to Wiener"),
                    ("origin_to_wiener_distance", COLORS["origin"], "origin linearization to Wiener"),
                    ("origin_to_bla_distance", COLORS["origin_bla"], "origin linearization to BLA"),
                ],
                True,
            ),
            (
                2,
                [
                    ("uniform_pole_distance", COLORS["uniform"], "uniform modes"),
                    ("readout_weighted_pole_distance", COLORS["readout"], "readout weighted"),
                    ("residue_weighted_pole_distance", COLORS["residue"], "residue weighted"),
                ],
                True,
            ),
            (
                3,
                [
                    ("eta_field", COLORS["field"], r"$\eta_{\rm field}$"),
                    ("eta_jacobian", COLORS["jacobian"], r"$\eta_J$"),
                ],
                True,
            ),
        ]
        for row, curves, log in specifications:
            axis = axes[row, column]
            for key, color, label in curves:
                steps, values = _aligned_values(selected, key)
                _plot_line_band(axis, steps, values, color=color, label=label, log=log)
            axis.spines[["top", "right"]].set_visible(False)
            if log:
                axis.grid(True, which="both", linewidth=0.4, alpha=0.22)
        instability_steps = []
        for run in selected:
            crossings = [
                record["step"]
                for record in run["records"]
                if record["spectral_radius"] >= 1.0
            ]
            if crossings:
                instability_steps.append(crossings[0])
        if instability_steps:
            instability_step = float(np.median(instability_steps))
            for row in range(4):
                axes[row, column].axvline(
                    instability_step,
                    color="#666666",
                    linestyle=":",
                    linewidth=0.8,
                    alpha=0.8,
                )
            axes[0, column].annotate(
                r"origin $\rho=1$",
                xy=(instability_step, 1.27),
                xytext=(4, 0),
                textcoords="offset points",
                rotation=90,
                va="top",
                fontsize=7.5,
                color="#555555",
            )
        axes[0, column].axhline(1.0, color="black", linestyle=":", linewidth=0.7)
        axes[0, column].set_ylim(-0.08, 1.3)
        axes[0, column].set_title(f"$p={p_pulse:g}$")
        axes[3, column].set_xlabel("optimizer step")

    axes[0, 0].set_ylabel("target component acquired")
    axes[1, 0].set_ylabel("relative filter distance")
    axes[2, 0].set_ylabel(r"distance to Wiener pole $1-p$")
    axes[3, 0].set_ylabel("state-space nonlinearity")
    for row in range(4):
        handles, labels = axes[row, 0].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            frameon=False,
            ncol=len(labels),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.955 - row * 0.225),
        )
    figure.suptitle("Four views of linear-to-nonlinear learning in flip-flop", y=0.995)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.975), h_pad=3.0)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _run_correlations(run: dict) -> dict[str, float]:
    records = run["records"]
    pairs = {
        "wiener_error_vs_bla_distance": (
            [abs(1.0 - row["wiener_component_acquisition"]) for row in records],
            [row["bla_to_wiener_distance"] for row in records],
        ),
        "higher_energy_vs_eta_field": (
            [row["higher_order_energy_acquisition"] for row in records],
            [row["eta_field"] for row in records],
        ),
        "higher_energy_vs_eta_jacobian": (
            [row["higher_order_energy_acquisition"] for row in records],
            [row["eta_jacobian"] for row in records],
        ),
        "bla_distance_vs_origin_distance": (
            [row["bla_to_wiener_distance"] for row in records],
            [row["origin_to_wiener_distance"] for row in records],
        ),
        "bla_distance_vs_residue_pole_distance": (
            [row["bla_to_wiener_distance"] for row in records],
            [row["residue_weighted_pole_distance"] for row in records],
        ),
    }
    result = {}
    for name, (left, right) in pairs.items():
        correlation = spearmanr(left, right, nan_policy="omit").statistic
        result[name] = float(correlation)
    return result


def _summarize_correlations(runs: list[dict]) -> dict:
    individual = {}
    for run in runs:
        key = f"p{run['p_pulse']:g}_seed{run['seed']}"
        individual[key] = _run_correlations(run)
    names = next(iter(individual.values())).keys()
    aggregate = {}
    for name in names:
        values = np.asarray([row[name] for row in individual.values()], dtype=float)
        aggregate[name] = {
            "median": float(np.nanmedian(values)),
            "min": float(np.nanmin(values)),
            "max": float(np.nanmax(values)),
        }
    return {"individual": individual, "aggregate": aggregate}


def main() -> None:
    args = _parse_args()
    sweep_dir = args.sweep_dir.resolve()
    summary_path = (
        args.functional_summary.resolve()
        if args.functional_summary is not None
        else sweep_dir / "functional_order_learning_summary.json"
    )
    functional_summary = json.loads(summary_path.read_text())
    functional = _functional_lookup(functional_summary)
    run_dirs = [
        candidate
        for candidate in sorted(sweep_dir.glob("*/seed_*"))
        if EXPERIMENT_RE.match(candidate.parent.name)
        and (candidate / "job_result.yaml").exists()
    ]
    if args.p_values is not None:
        selected_p = set(args.p_values)
        run_dirs = [
            path
            for path in run_dirs
            if float(EXPERIMENT_RE.match(path.parent.name).group(1)) in selected_p
        ]
    if args.seeds is not None:
        selected_seeds = set(args.seeds)
        run_dirs = [
            path for path in run_dirs if int(path.name.removeprefix("seed_")) in selected_seeds
        ]
    if not run_dirs:
        raise RuntimeError(f"No completed runs found under {sweep_dir}")
    if args.n_state_trajectories > args.n_trajectories:
        raise ValueError("n-state-trajectories cannot exceed n-trajectories")

    requested_device = args.device
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        requested_device = "cpu"
    device = torch.device(requested_device)
    runs = []
    for index, run_dir in enumerate(run_dirs, start=1):
        print(f"[{index}/{len(run_dirs)}] {run_dir}", flush=True)
        runs.append(
            _analyze_run(
                run_dir,
                functional,
                n_trajectories=args.n_trajectories,
                n_state_trajectories=args.n_state_trajectories,
                analysis_seed=args.analysis_seed,
                batch_size=args.batch_size,
                device=device,
            )
        )

    correlations = _summarize_correlations(runs)
    result = {
        "definitions": {
            "wiener_component_acquisition": "Projection coefficient on the target order-1 component, normalized by the target control.",
            "higher_order_energy_acquisition": "Population-variance-weighted energy in target orders 3-9, divided by their target energy.",
            "bla": "Least-squares causal linear projection on lags 0 through loss_burn_in_steps, excluding the forced t=0 pulse.",
            "origin_linearization": "First-order Taylor linearization of the trained rate-RNN map at h=0,x=0, including learned biases in tanh prime.",
            "pole_weightings": "Uniform, squared readout coupling |Cv|^2, or squared biorthogonal modal residue |(Cv)(V^-1 B)|^2.",
            "eta_field": "RMS residual from the affine origin Taylor field divided by RMS field magnitude along held-out trajectories.",
            "eta_jacobian": "RMS Frobenius distance between the state Jacobian along held-out trajectories and at the origin, divided by the origin field-Jacobian Frobenius norm.",
        },
        "evaluation": {
            "n_trajectories": args.n_trajectories,
            "n_state_trajectories": args.n_state_trajectories,
            "analysis_seed": args.analysis_seed,
            "batch_size": args.batch_size,
            "device": str(device),
            "functional_summary": str(summary_path),
        },
        "correlations": correlations,
        "runs": runs,
    }
    output_json = sweep_dir / "unified_linearity_summary.json"
    output_figure = sweep_dir / "unified_linearity_over_training.png"
    output_json.write_text(json.dumps(result, indent=2))
    _plot(runs, output_figure)
    print(json.dumps(correlations["aggregate"], indent=2), flush=True)
    print(f"Saved {output_json}", flush=True)
    print(f"Saved {output_figure}", flush=True)


if __name__ == "__main__":
    main()
