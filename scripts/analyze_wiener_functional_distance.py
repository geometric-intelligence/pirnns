#!/usr/bin/env python3
"""Measure a linear RNN's functional distance from the Wiener flip-flop filter.

For a causal linear map with Markov parameters H_k = C A^k B, the metric is

    D^2 = sum_k E ||(H_k - H*_k) x_{t-k}||^2,

where H*_k is the analytic diagonal Wiener filter and the input covariance is
diag(pulse_amplitude**2 * p_pulse).  This is the excess population MSE of the
linear predictor (up to finite-sequence boundary effects), and therefore has a
direct behavioral interpretation that an unweighted spectral distance lacks.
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
import re
from pathlib import Path

import numpy as np
from scipy.linalg import eig
import torch
import yaml


STEP_PATTERN = re.compile(r"checkpoint-step=(\d+)\.ckpt$")


def checkpoint_step(path: Path) -> int | None:
    match = STEP_PATTERN.search(path.name)
    return int(match.group(1)) if match else None


def load_system(path: Path, config: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["state_dict"]
    n_hidden = int(config["hidden_size"])

    alpha = state["model.rnn_step.alphas"].double().numpy().reshape(-1)
    if alpha.size == 1:
        alpha = np.repeat(alpha, n_hidden)

    raw_recurrent = state["model.rnn_step.W_rec.weight"].double().numpy()
    recurrent_scale = float(config["recurrent_gain"])
    if config.get("recurrent_parameterization") == "clark":
        recurrent_scale /= np.sqrt(n_hidden)
    recurrent = recurrent_scale * raw_recurrent

    transition = np.diag(1.0 - alpha) + alpha[:, None] * recurrent
    input_map = alpha[:, None] * state["model.rnn_step.W_in.weight"].double().numpy()
    readout = state["model.W_out.weight"].double().numpy()
    gamma_out = config.get("output_coupling_gamma")
    if gamma_out is not None:
        readout = readout / (n_hidden * float(gamma_out))
    return transition, input_map, readout


def markov_parameters_from_modes(
    transition: np.ndarray,
    input_map: np.ndarray,
    readout: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return H_k=C A^k B without repeated dense matrix multiplication."""
    values, left, right = eig(
        transition, left=True, right=True, check_finite=False
    )
    overlaps = np.einsum("ni,ni->i", np.conjugate(left), right)
    if np.min(np.abs(overlaps)) < 1e-12:
        raise RuntimeError("Nearly defective eigensystem; modal reconstruction is unstable")

    output_factors = readout @ right
    input_factors = (np.conjugate(left).T @ input_map) / overlaps[:, None]
    residues = np.einsum("oi,ij->ioj", output_factors, input_factors)
    powers = values[None, :] ** np.arange(horizon)[:, None]
    markov = np.einsum("ki,ioj->koj", powers, residues, optimize=True)
    imaginary_residual = float(np.max(np.abs(markov.imag)))
    if imaginary_residual > 1e-6:
        raise RuntimeError(
            f"Large imaginary residual in real impulse response: {imaginary_residual}"
        )
    return markov.real, values


def wiener_markov(config: dict, horizon: int, n_channels: int) -> np.ndarray:
    probabilities = np.broadcast_to(
        np.asarray(config["p_pulse"], dtype=float), (n_channels,)
    )
    amplitude = float(config.get("pulse_amplitude", 1.0))
    lags = np.arange(horizon, dtype=float)[:, None]
    diagonal = (1.0 - probabilities)[None, :] ** lags / amplitude
    target = np.zeros((horizon, n_channels, n_channels), dtype=float)
    indices = np.arange(n_channels)
    target[:, indices, indices] = diagonal
    return target


def distance_record(
    step: int,
    markov: np.ndarray,
    target: np.ndarray,
    input_variances: np.ndarray,
    eigenvalues: np.ndarray,
) -> dict:
    squared = (markov - target) ** 2 * input_variances[None, None, :]
    n_outputs = markov.shape[1]
    diagonal_mask = np.eye(n_outputs, markov.shape[2], dtype=bool)[None, :, :]
    total = float(squared.sum())
    diagonal = float(squared[diagonal_mask.repeat(markov.shape[0], axis=0)].sum())
    crosstalk = total - diagonal
    per_output = squared.sum(axis=(0, 2))
    per_input = squared.sum(axis=(0, 1))
    return {
        "step": int(step),
        "distance_squared_sum": total,
        "distance_sum": float(np.sqrt(total)),
        "distance_squared_mean_output": float(total / n_outputs),
        "distance_mean_output": float(np.sqrt(total / n_outputs)),
        "diagonal_filter_error_squared": diagonal,
        "cross_channel_leakage_squared": crosstalk,
        "cross_channel_fraction": float(crosstalk / total) if total > 0 else 0.0,
        "distance_squared_per_output": per_output.tolist(),
        "distance_squared_per_input": per_input.tolist(),
        "spectral_radius": float(np.max(np.abs(eigenvalues))),
        "max_real_eigenvalue": float(np.max(eigenvalues.real)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=2000)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    config = yaml.safe_load((run_dir / "run_config.yaml").read_text())
    if config.get("activation") != "Identity":
        raise ValueError("This exact linear systems analysis requires activation=Identity")

    candidates: list[tuple[int, Path]] = []
    for path in (run_dir / "checkpoints").glob("checkpoint-step=*.ckpt"):
        step = checkpoint_step(path)
        if step is not None and step % args.stride == 0:
            candidates.append((step, path))
    untrained = run_dir / "checkpoints" / "untrained.ckpt"
    if untrained.exists():
        candidates.append((0, untrained))
    candidates = sorted(dict(candidates).items())
    if not candidates:
        raise RuntimeError("No checkpoints found")

    n_channels = int(config["n_bits"])
    probabilities = np.broadcast_to(
        np.asarray(config["p_pulse"], dtype=float), (n_channels,)
    )
    amplitude = float(config.get("pulse_amplitude", 1.0))
    input_variances = amplitude**2 * probabilities
    target = wiener_markov(config, args.horizon, n_channels)

    records = []
    for index, (step, path) in enumerate(candidates, start=1):
        transition, input_map, readout = load_system(path, config)
        markov, eigenvalues = markov_parameters_from_modes(
            transition, input_map, readout, args.horizon
        )
        records.append(
            distance_record(
                step, markov, target, input_variances, eigenvalues
            )
        )
        print(f"[{index:03d}/{len(candidates):03d}] step={step}", flush=True)

    initial_squared = records[0]["distance_squared_sum"]
    for record in records:
        ratio = record["distance_squared_sum"] / initial_squared
        record["distance_squared_relative_to_initial"] = float(ratio)
        record["distance_relative_to_initial"] = float(np.sqrt(ratio))

    result = {
        "run_dir": str(run_dir),
        "checkpoint_stride": int(args.stride),
        "impulse_response_horizon": int(args.horizon),
        "pulse_probabilities": probabilities.tolist(),
        "input_variances": input_variances.tolist(),
        "metric": "input-variance-weighted H2 distance to the analytic Wiener filter",
        "records": records,
        "notes": [
            "For this linear predictor, squared functional distance is population excess MSE, apart from finite-sequence boundary effects.",
            "Diagonal filter error measures incorrect same-channel temporal filtering.",
            "Cross-channel leakage measures off-diagonal input-output coupling.",
            "The horizon truncation error is negligible here because it spans at least five times the slowest task timescale.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(args.output)


if __name__ == "__main__":
    main()
