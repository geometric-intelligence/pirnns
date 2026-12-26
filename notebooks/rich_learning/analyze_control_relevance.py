#!/usr/bin/env python3
"""Analyze task-relevant linear control structure of trained RNN checkpoints.

The local system at the origin is written as

    dx[t + 1] = A dx[t] + B du[t]
    dy[t]     = C dx[t].

For flip-flop, ``B`` is the linearized pulse-input map.  For the autonomous
sine-wave task, ``B`` is the fixed initial hidden state, so the Markov sequence
is the linearized autonomous output trajectory ``C A^k x0``.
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
from pathlib import Path

import numpy as np
from scipy.linalg import eig
from scipy.optimize import linear_sum_assignment
import torch
import yaml

from analyze_forced_pulse_checkpoints import (
    _checkpoint_path,
    _load_model,
    _model_linearization,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nonlinear-run-dir", type=Path, required=True)
    parser.add_argument("--linear-run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-steps", type=int, nargs="*", default=[])
    parser.add_argument("--hankel-rows", type=int, default=None)
    parser.add_argument("--hankel-cols", type=int, default=None)
    parser.add_argument("--out-file", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def _load_config(run_dir: Path) -> dict:
    with (run_dir / "run_config.yaml").open() as handle:
        config = yaml.safe_load(handle)
    if config.get("task") == "sine_wave":
        config.setdefault("input_size", 1)
        config.setdefault("output_size", 2 * int(config["n_pairs"]))
    else:
        config.setdefault("input_size", int(config["n_bits"]))
        config.setdefault("output_size", int(config["n_bits"]))
    return config


def _task_spec(config: dict) -> tuple[list[str], np.ndarray, int]:
    if config["task"] == "sine_wave":
        periods = np.asarray(config["periods"], dtype=float) / float(config["dt"])
        labels = [f"T={value:g}" for value in periods]
        positive = np.exp(2j * np.pi / periods)
        poles = np.concatenate([positive, positive.conjugate()])
        return labels, poles, 2 * len(labels)
    probabilities = np.broadcast_to(
        np.asarray(config["p_pulse"], dtype=float), (int(config["n_bits"]),)
    )
    labels = [f"tau={1.0 / value:g}" for value in probabilities]
    poles = 1.0 - probabilities.astype(np.complex128)
    return labels, poles, len(labels)


def _abc_from_blob(path: Path, config: dict) -> dict:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    A = np.asarray(blob["J"], dtype=np.float64)
    C = np.asarray(blob["W_out"], dtype=np.float64)
    if config["task"] == "sine_wave":
        initial = float(config.get("init_hidden_value", 1.0))
        B = np.full((A.shape[0], 1), initial, dtype=np.float64)
        excitation = "fixed initial hidden state x0"
    else:
        alpha = np.asarray(blob["alphas"], dtype=np.float64).reshape(-1)
        W_in = np.asarray(blob["W_in"], dtype=np.float64)
        B = alpha[:, None] * W_in
        excitation = "linearized pulse-input map diag(alpha) W_in"
    return {
        "A": A,
        "B": B,
        "C": C,
        "source": str(path),
        "excitation": excitation,
    }


def _abc_from_checkpoint(
    path: Path,
    config: dict,
    device: torch.device,
) -> dict:
    model = _load_model(config, path, device)
    linearization = _model_linearization(model)
    A = np.asarray(linearization["discrete_jacobian"], dtype=np.float64)
    C = np.asarray(linearization["readout"], dtype=np.float64)
    if config["task"] == "sine_wave":
        initial = float(config.get("init_hidden_value", 1.0))
        B = np.full((A.shape[0], 1), initial, dtype=np.float64)
        excitation = "fixed initial hidden state x0"
    else:
        alpha = np.asarray(linearization["alpha"], dtype=np.float64).reshape(-1)
        W_in = model.rnn_step.W_in.weight.detach().cpu().double().numpy()
        B = alpha[:, None] * W_in
        excitation = "linearized pulse-input map diag(alpha) W_in"
    return {
        "A": A,
        "B": B,
        "C": C,
        "source": str(path),
        "excitation": excitation,
    }


def _markov_parameters(A: np.ndarray, B: np.ndarray, C: np.ndarray, count: int):
    parameters = []
    states = []
    state = B.copy()
    for _ in range(count):
        states.append(state.copy())
        parameters.append(C @ state)
        state = A @ state
    return parameters, states


def _block_hankel(parameters: list[np.ndarray], rows: int, cols: int, shift: int):
    output_size, input_size = parameters[0].shape
    result = np.empty(
        (rows * output_size, cols * input_size), dtype=np.float64
    )
    for row in range(rows):
        for col in range(cols):
            result[
                row * output_size : (row + 1) * output_size,
                col * input_size : (col + 1) * input_size,
            ] = parameters[row + col + shift]
    return result


def _participation_ratio(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    total = float(values.sum())
    squared = float(np.sum(values**2))
    return total * total / squared if squared > 0 else 0.0


def _pole_match(estimated: np.ndarray, targets: np.ndarray) -> dict:
    cost = np.abs(targets[:, None] - estimated[None, :])
    rows, cols = linear_sum_assignment(cost)
    matched = []
    for row, col in zip(rows, cols):
        scale = max(abs(1.0 - targets[row]), np.finfo(float).tiny)
        matched.append(
            {
                "target_index": int(row),
                "estimated_index": int(col),
                "target_real": float(targets[row].real),
                "target_imag": float(targets[row].imag),
                "estimated_real": float(estimated[col].real),
                "estimated_imag": float(estimated[col].imag),
                "raw_error": float(cost[row, col]),
                "relative_error": float(cost[row, col] / scale),
            }
        )
    return {
        "mean_raw_error": float(np.mean([row["raw_error"] for row in matched])),
        "mean_relative_error": float(
            np.mean([row["relative_error"] for row in matched])
        ),
        "matches": matched,
    }


def _era_analysis(
    parameters: list[np.ndarray],
    rows: int,
    cols: int,
    target_order: int,
    task_poles: np.ndarray,
    pole_scale: float,
) -> dict:
    H0 = _block_hankel(parameters, rows, cols, shift=0)
    H1 = _block_hankel(parameters, rows, cols, shift=1)
    U, singular_values, Vh = np.linalg.svd(H0, full_matrices=False)
    tolerance = (
        max(H0.shape)
        * np.finfo(np.float64).eps
        * singular_values[0]
    )
    numerical_rank = int(np.sum(singular_values > tolerance))
    rank = min(target_order, numerical_rank)
    U_r = U[:, :rank]
    V_r = Vh[:rank].T
    inverse_sqrt = np.diag(1.0 / np.sqrt(singular_values[:rank]))
    A_reduced = inverse_sqrt @ U_r.T @ H1 @ V_r @ inverse_sqrt
    poles_discounted = np.linalg.eigvals(A_reduced)
    poles = poles_discounted * pole_scale
    energy = singular_values**2
    energy_total = float(energy.sum())
    cumulative = np.cumsum(energy) / energy_total if energy_total > 0 else energy
    return {
        "rows": rows,
        "cols": cols,
        "numerical_rank": numerical_rank,
        "target_order_reduction_rank": rank,
        "pole_rescaling_factor": pole_scale,
        "singular_values": singular_values[: min(20, singular_values.size)].tolist(),
        "normalized_singular_values": (
            singular_values[: min(20, singular_values.size)] / singular_values[0]
        ).tolist(),
        "hankel_energy_effective_rank": _participation_ratio(energy),
        "n_singular_values_for_99pct_energy": int(
            np.searchsorted(cumulative, 0.99) + 1
        ),
        "reduced_poles": [
            {"real": float(value.real), "imag": float(value.imag)}
            for value in poles
        ],
        "task_pole_match": _pole_match(poles, task_poles),
    }


def _observability_analysis(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    horizon: int,
) -> dict:
    observability_blocks = []
    controllability_blocks = []
    C_power = C.copy()
    B_power = B.copy()
    for _ in range(horizon):
        observability_blocks.append(C_power)
        controllability_blocks.append(B_power)
        C_power = C_power @ A
        B_power = A @ B_power
    observability = np.concatenate(observability_blocks, axis=0)
    controllability = np.concatenate(controllability_blocks, axis=1)
    obs_singular = np.linalg.svd(observability, compute_uv=False)
    ctrl_singular = np.linalg.svd(controllability, compute_uv=False)
    obs_energy = obs_singular**2
    ctrl_energy = ctrl_singular**2
    return {
        "horizon": horizon,
        "observability_singular_values": obs_singular[:20].tolist(),
        "controllability_singular_values": ctrl_singular[:20].tolist(),
        "observability_energy_effective_rank": _participation_ratio(obs_energy),
        "controllability_energy_effective_rank": _participation_ratio(ctrl_energy),
    }


def _output_closure_analysis(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    states: list[np.ndarray],
    task_poles: np.ndarray,
    pole_scale: float,
) -> dict:
    X = np.concatenate(states, axis=1)
    Y = C @ X
    Y_next = C @ A @ X
    covariance = Y @ Y.T
    A_output = Y_next @ Y.T @ np.linalg.pinv(covariance, rcond=1e-12)
    residual = Y_next - A_output @ Y
    denominator = np.linalg.norm(Y_next, ord="fro")
    closure_error = (
        float(np.linalg.norm(residual, ord="fro") / denominator)
        if denominator > 0
        else float("nan")
    )
    poles = np.linalg.eigvals(A_output) * pole_scale
    return {
        "closure_error": closure_error,
        "output_covariance_rank": int(np.linalg.matrix_rank(covariance)),
        "output_poles": [
            {"real": float(value.real), "imag": float(value.imag)}
            for value in poles
        ],
        "task_pole_match": _pole_match(poles, task_poles),
    }


def _residue_analysis(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    config: dict,
    task_poles: np.ndarray,
) -> dict:
    eigenvalues, left_vectors, right_vectors = eig(
        A, left=True, right=True, check_finite=False
    )
    component_count = (
        int(config["n_pairs"])
        if config["task"] == "sine_wave"
        else int(config["n_bits"])
    )
    rows = []
    reconstructed_lag0 = np.zeros_like(C @ B, dtype=np.complex128)
    for index, value in enumerate(eigenvalues):
        right = right_vectors[:, index]
        left = left_vectors[:, index]
        overlap = np.vdot(left, right)
        if abs(overlap) <= 1e-14:
            continue
        output_factor = C @ right
        input_factor = np.conjugate(left) @ B / overlap
        residue = np.outer(output_factor, input_factor)
        reconstructed_lag0 += residue
        if config["task"] == "sine_wave":
            component_weights = [
                float(np.linalg.norm(residue[2 * component : 2 * component + 2]))
                for component in range(component_count)
            ]
        else:
            component_weights = [
                float(np.linalg.norm(residue[component : component + 1]))
                for component in range(component_count)
            ]
        rows.append(
            {
                "eigenvalue": value,
                "residue_norm": float(np.linalg.norm(residue)),
                "component_weights": component_weights,
            }
        )

    direct_markov_norm = float(np.linalg.norm(C @ B))
    summed_residue_norm = float(sum(row["residue_norm"] for row in rows))
    reconstruction_error = float(
        np.linalg.norm(reconstructed_lag0 - C @ B)
        / max(direct_markov_norm, np.finfo(float).tiny)
    )

    # Retain one member of each conjugate pair and combine their weights.
    used = np.zeros(len(rows), dtype=bool)
    groups = []
    for index, row in enumerate(rows):
        if used[index]:
            continue
        value = row["eigenvalue"]
        partner = None
        if abs(value.imag) > 1e-9:
            candidates = [
                other
                for other in range(index + 1, len(rows))
                if not used[other]
            ]
            if candidates:
                errors = np.asarray(
                    [abs(rows[other]["eigenvalue"] - value.conjugate()) for other in candidates]
                )
                candidate = candidates[int(np.argmin(errors))]
                if errors.min() <= 1e-7 * max(1.0, abs(value)):
                    partner = candidate
        indices = [index] if partner is None else [index, partner]
        used[indices] = True
        representative = complex(value.real, abs(value.imag))
        groups.append(
            {
                "eigenvalue": representative,
                "residue_norm": float(
                    np.sqrt(sum(rows[item]["residue_norm"] ** 2 for item in indices))
                ),
                "component_weights": [
                    float(
                        np.sqrt(
                            sum(
                                rows[item]["component_weights"][component] ** 2
                                for item in indices
                            )
                        )
                    )
                    for component in range(component_count)
                ],
            }
        )

    strongest = []
    for component in range(component_count):
        selected = int(
            np.argmax([group["component_weights"][component] for group in groups])
        )
        value = groups[selected]["eigenvalue"]
        if config["task"] == "sine_wave":
            target = task_poles[component]
        else:
            target = task_poles[component]
        scale = max(abs(1.0 - target), np.finfo(float).tiny)
        strongest.append(
            {
                "component": component,
                "eigenvalue_real": float(value.real),
                "eigenvalue_imag_abs": float(abs(value.imag)),
                "residue_weight": groups[selected]["component_weights"][component],
                "task_pole_raw_error": float(abs(value - target)),
                "task_pole_relative_error": float(abs(value - target) / scale),
            }
        )
    masses = np.asarray([group["residue_norm"] ** 2 for group in groups])
    order = np.argsort(masses)[::-1]
    return {
        "eigenvector_condition_number": float(np.linalg.cond(right_vectors)),
        "residue_reconstruction_relative_error_at_lag0": reconstruction_error,
        "residue_cancellation_factor_at_lag0": (
            summed_residue_norm / direct_markov_norm
            if direct_markov_norm > 0
            else float("inf")
        ),
        "residue_energy_effective_rank": _participation_ratio(masses),
        "strongest_mode_per_component": strongest,
        "top_modes": [
            {
                "eigenvalue_real": float(groups[index]["eigenvalue"].real),
                "eigenvalue_imag_abs": float(abs(groups[index]["eigenvalue"].imag)),
                "residue_energy_fraction": float(
                    masses[index] / masses.sum() if masses.sum() > 0 else 0.0
                ),
                "component_weights": groups[index]["component_weights"],
            }
            for index in order[:20]
        ],
    }


def _snapshot_analysis(
    name: str,
    step: int,
    system: dict,
    config: dict,
    labels: list[str],
    task_poles: np.ndarray,
    target_order: int,
    rows: int,
    cols: int,
) -> dict:
    A, B, C = system["A"], system["B"], system["C"]
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(A))))
    # Finite-horizon Gramians and block-Hankel SVDs become numerically dominated
    # by the fastest-growing origin mode once the origin is unstable.  Analyze a
    # discounted system with rho <= 0.98, then rescale the recovered ERA/output
    # poles back to the original z-plane.
    discount = min(1.0, 0.98 / spectral_radius)
    analysis_A = discount * A
    pole_scale = 1.0 / discount
    count = rows + cols
    parameters, states = _markov_parameters(analysis_A, B, C, count=count)
    print(f"  {name}: ERA", flush=True)
    era = _era_analysis(
        parameters, rows, cols, target_order, task_poles, pole_scale
    )
    print(f"  {name}: observability/controllability", flush=True)
    gramian = _observability_analysis(
        analysis_A, B, C, horizon=rows + cols - 1
    )
    print(f"  {name}: output closure", flush=True)
    closure = _output_closure_analysis(
        analysis_A, B, C, states, task_poles, pole_scale
    )
    print(f"  {name}: modal residues", flush=True)
    residues = _residue_analysis(A, B, C, config, task_poles)
    return {
        "name": name,
        "step": step,
        "source": system["source"],
        "spectral_radius": spectral_radius,
        "analysis_discount": discount,
        "excitation": system["excitation"],
        "era": era,
        "finite_horizon_gramians": gramian,
        "output_closure": closure,
        "modal_residues": residues,
    }


def main() -> None:
    args = _parse_args()
    nonlinear_run = args.nonlinear_run_dir.resolve()
    linear_run = args.linear_run_dir.resolve()
    config = _load_config(nonlinear_run)
    linear_config = _load_config(linear_run)
    if config.get("activation") != "Tanh":
        raise ValueError("--nonlinear-run-dir must be a tanh run")
    if linear_config.get("activation") != "Identity":
        raise ValueError("--linear-run-dir must be a linear run")
    for key in ("task", "hidden_size", "dt"):
        if config.get(key) != linear_config.get(key):
            raise ValueError(
                f"Matched runs disagree on {key}: "
                f"{config.get(key)} != {linear_config.get(key)}"
            )
    labels, task_poles, target_order = _task_spec(config)
    default_hankel = 100 if config["task"] == "sine_wave" else 200
    rows = args.hankel_rows or default_hankel
    cols = args.hankel_cols or default_hankel

    requested_device = args.device
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        requested_device = "cpu"
    device = torch.device(requested_device)
    snapshots = [
        (
            "tanh_init",
            0,
            _abc_from_blob(nonlinear_run / "spectral_init.pt", config),
        )
    ]
    val_every = int(config.get("val_every_n_steps", 10))
    for step in args.checkpoint_steps:
        checkpoint = _checkpoint_path(nonlinear_run, step, val_every=val_every)
        snapshots.append(
            (
                f"tanh_step_{step}",
                step,
                _abc_from_checkpoint(checkpoint, config, device),
            )
        )
    snapshots.extend(
        [
            (
                "tanh_final",
                int(config["max_steps"]),
                _abc_from_blob(nonlinear_run / "spectral_final.pt", config),
            ),
            (
                "linear_final",
                int(linear_config["max_steps"]),
                _abc_from_blob(linear_run / "spectral_final.pt", linear_config),
            ),
        ]
    )

    rows_out = []
    for index, (name, step, system) in enumerate(snapshots, start=1):
        print(f"[{index}/{len(snapshots)}] {name}", flush=True)
        rows_out.append(
            _snapshot_analysis(
                name,
                step,
                system,
                config,
                labels,
                task_poles,
                target_order,
                rows,
                cols,
            )
        )

    linear_reference = next(row for row in rows_out if row["name"] == "linear_final")
    reference_poles = np.asarray(
        [
            complex(value["real"], value["imag"])
            for value in linear_reference["era"]["reduced_poles"]
        ]
    )
    reference_hsv = np.asarray(
        linear_reference["era"]["normalized_singular_values"][:target_order],
        dtype=float,
    )
    for row in rows_out:
        poles = np.asarray(
            [
                complex(value["real"], value["imag"])
                for value in row["era"]["reduced_poles"]
            ]
        )
        cost = np.abs(poles[:, None] - reference_poles[None, :])
        left, right = linear_sum_assignment(cost)
        row["era"]["pole_distance_to_linear_final"] = float(
            np.mean(cost[left, right])
        )
        hsv = np.asarray(
            row["era"]["normalized_singular_values"][:target_order],
            dtype=float,
        )
        row["era"]["normalized_hankel_spectrum_distance_to_linear_final"] = float(
            np.linalg.norm(hsv - reference_hsv) / np.sqrt(target_order)
        )

    result = {
        "nonlinear_run_dir": str(nonlinear_run),
        "linear_run_dir": str(linear_run),
        "task": config["task"],
        "labels": labels,
        "task_poles": [
            {"real": float(value.real), "imag": float(value.imag)}
            for value in task_poles
        ],
        "target_order": target_order,
        "interpretation": {
            "era": "Finite-horizon block-Hankel SVD and target-order eigensystem realization algorithm (ERA).",
            "observability": "Singular values of [C; CA; ...] over the same finite horizon.",
            "controllability": "Singular values of [B, AB, ...] over the same finite horizon.",
            "output_closure": "Least-squares autonomous output map on the task-excited Krylov states; small residual means y[t+1] is approximately closed in y[t].",
            "modal_residues": "Biorthogonal local residues (C v_j)(w_j^H B)/(w_j^H v_j), grouped into conjugate pairs.",
        },
        "snapshots": rows_out,
    }
    out_file = (
        args.out_file.resolve()
        if args.out_file is not None
        else nonlinear_run / "analysis" / "control_relevance.json"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w") as handle:
        json.dump(result, handle, indent=2)
    print(f"saved {out_file}", flush=True)


if __name__ == "__main__":
    main()
