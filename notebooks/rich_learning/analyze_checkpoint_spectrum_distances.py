#!/usr/bin/env python3
"""Compare tanh-RNN Jacobian spectra with a matched trained linear RNN.

The primary comparison is between three origin Jacobians:

1. the tanh network at initialization,
2. the tanh network at a selected, putatively linear checkpoint, and
3. the matched linear network at the end of training.

All spectra are spectra of the discrete recurrent map Jacobian at the origin.
For tanh voltage dynamics this uses ``phi'(0) = 1``.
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
from scipy.optimize import linear_sum_assignment
from scipy.stats import wasserstein_distance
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
    parser.add_argument("--checkpoint-step", type=int, default=500)
    parser.add_argument("--out-file", type=Path, default=None)
    parser.add_argument("--n-sliced-directions", type=int, default=128)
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


def _snapshot_from_blob(path: Path) -> dict:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return {
        "eigvals": np.asarray(blob["eigvals_eig"], dtype=np.complex128),
        "eigvecs": np.asarray(blob["V"], dtype=np.complex128),
        "readout": np.asarray(blob["W_out"], dtype=np.float64),
        "spectral_radius": float(np.max(np.abs(blob["eigvals_eig"]))),
        "source": str(path),
    }


def _snapshot_from_checkpoint(
    config: dict,
    checkpoint: Path,
    device: torch.device,
) -> dict:
    model = _load_model(config, checkpoint, device)
    linearization = _model_linearization(model)
    eigvals, eigvecs = np.linalg.eig(linearization["discrete_jacobian"])
    return {
        "eigvals": eigvals.astype(np.complex128),
        "eigvecs": eigvecs.astype(np.complex128),
        "readout": np.asarray(linearization["readout"], dtype=np.float64),
        "spectral_radius": float(np.max(np.abs(eigvals))),
        "source": str(checkpoint),
    }


def _component_coupling_weights(snapshot: dict, task: str) -> np.ndarray:
    coupling = np.abs(snapshot["readout"] @ snapshot["eigvecs"]) ** 2
    if task == "sine_wave":
        if coupling.shape[0] % 2:
            raise ValueError("Sine-wave readout must have sine/cosine row pairs")
        coupling = np.stack(
            [
                coupling[2 * index] + coupling[2 * index + 1]
                for index in range(coupling.shape[0] // 2)
            ]
        )
    totals = coupling.sum(axis=1, keepdims=True)
    fallback = np.full_like(coupling, 1.0 / coupling.shape[1])
    return np.divide(coupling, totals, out=fallback, where=totals > 0)


def _uniform_distances(left: np.ndarray, right: np.ndarray) -> dict:
    cost = np.abs(left[:, None] - right[None, :])
    row_w1, col_w1 = linear_sum_assignment(cost)
    row_w2, col_w2 = linear_sum_assignment(cost**2)
    nearest_left = np.min(cost, axis=1)
    nearest_right = np.min(cost, axis=0)
    return {
        "wasserstein_1": float(np.mean(cost[row_w1, col_w1])),
        "wasserstein_2": float(np.sqrt(np.mean(cost[row_w2, col_w2] ** 2))),
        "directed_mean_nearest_left_to_right": float(np.mean(nearest_left)),
        "directed_mean_nearest_right_to_left": float(np.mean(nearest_right)),
        "symmetric_chamfer": float(
            0.5 * (np.mean(nearest_left) + np.mean(nearest_right))
        ),
        "hausdorff": float(max(np.max(nearest_left), np.max(nearest_right))),
    }


def _weighted_sliced_w1(
    left: np.ndarray,
    right: np.ndarray,
    left_weights: np.ndarray,
    right_weights: np.ndarray,
    n_directions: int,
) -> float:
    angles = np.linspace(0.0, np.pi, n_directions, endpoint=False)
    values = []
    for angle in angles:
        direction = np.exp(-1j * angle)
        left_projection = np.real(left * direction)
        right_projection = np.real(right * direction)
        values.append(
            wasserstein_distance(
                left_projection,
                right_projection,
                u_weights=left_weights,
                v_weights=right_weights,
            )
        )
    return float(np.mean(values))


def _pair_metrics(
    left: dict,
    right: dict,
    task: str,
    n_directions: int,
) -> dict:
    result = _uniform_distances(left["eigvals"], right["eigvals"])
    left_weights = _component_coupling_weights(left, task)
    right_weights = _component_coupling_weights(right, task)
    component_values = [
        _weighted_sliced_w1(
            left["eigvals"],
            right["eigvals"],
            left_weights[index],
            right_weights[index],
            n_directions,
        )
        for index in range(left_weights.shape[0])
    ]
    result["readout_weighted_sliced_w1_components"] = component_values
    result["readout_weighted_sliced_w1_mean"] = float(np.mean(component_values))
    return result


def _serialize_snapshot(snapshot: dict) -> dict:
    return {
        "source": snapshot["source"],
        "spectral_radius": snapshot["spectral_radius"],
        "eigvals": [
            {"real": float(value.real), "imag": float(value.imag)}
            for value in snapshot["eigvals"]
        ],
    }


def main() -> None:
    args = _parse_args()
    nonlinear_run = args.nonlinear_run_dir.resolve()
    linear_run = args.linear_run_dir.resolve()
    nonlinear_config = _load_config(nonlinear_run)
    linear_config = _load_config(linear_run)
    if nonlinear_config.get("activation") != "Tanh":
        raise ValueError("--nonlinear-run-dir must contain a tanh run")
    if linear_config.get("activation") != "Identity":
        raise ValueError("--linear-run-dir must contain a linear/Identity run")
    for key in ("task", "hidden_size", "dt"):
        if nonlinear_config.get(key) != linear_config.get(key):
            raise ValueError(
                f"Matched runs disagree on {key}: "
                f"{nonlinear_config.get(key)} != {linear_config.get(key)}"
            )

    requested_device = args.device
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        requested_device = "cpu"
    device = torch.device(requested_device)
    val_every = int(nonlinear_config.get("val_every_n_steps", 10))
    checkpoint = _checkpoint_path(
        nonlinear_run, args.checkpoint_step, val_every=val_every
    )

    snapshots = {
        "nonlinear_init": _snapshot_from_blob(nonlinear_run / "spectral_init.pt"),
        "nonlinear_selected": _snapshot_from_checkpoint(
            nonlinear_config, checkpoint, device
        ),
        "linear_final": _snapshot_from_blob(linear_run / "spectral_final.pt"),
        "nonlinear_final": _snapshot_from_blob(nonlinear_run / "spectral_final.pt"),
    }
    requested_pairs = [
        ("nonlinear_init", "nonlinear_selected"),
        ("nonlinear_selected", "linear_final"),
    ]
    context_pairs = [
        ("nonlinear_init", "linear_final"),
        ("nonlinear_selected", "nonlinear_final"),
        ("linear_final", "nonlinear_final"),
    ]
    distances = {}
    for left_name, right_name in requested_pairs + context_pairs:
        key = f"{left_name}__to__{right_name}"
        print(f"computing {key}", flush=True)
        distances[key] = _pair_metrics(
            snapshots[left_name],
            snapshots[right_name],
            nonlinear_config["task"],
            args.n_sliced_directions,
        )

    output_labels = (
        [f"T={value:g}" for value in nonlinear_config["periods"]]
        if nonlinear_config["task"] == "sine_wave"
        else [
            f"tau={1.0 / float(value):g}"
            for value in nonlinear_config["p_pulse"]
        ]
    )
    result = {
        "nonlinear_run_dir": str(nonlinear_run),
        "linear_run_dir": str(linear_run),
        "task": nonlinear_config["task"],
        "checkpoint_step": args.checkpoint_step,
        "output_labels": output_labels,
        "n_sliced_directions": args.n_sliced_directions,
        "definitions": {
            "wasserstein_1": "Exact balanced 1-Wasserstein distance between uniform empirical spectra in the complex z-plane.",
            "wasserstein_2": "Exact balanced 2-Wasserstein distance between uniform empirical spectra in the complex z-plane.",
            "symmetric_chamfer": "Mean of the two directed mean-nearest-neighbor distances; not a true metric and does not enforce one-to-one matching.",
            "hausdorff": "Maximum of the two directed nearest-neighbor distances; emphasizes the worst unmatched eigenvalue.",
            "readout_weighted_sliced_w1": "Average one-dimensional Wasserstein-1 distance over evenly spaced projection angles, with per-model spectral mass proportional to squared output coupling |W_out v_j|^2.",
        },
        "snapshots": {
            name: _serialize_snapshot(snapshot)
            for name, snapshot in snapshots.items()
        },
        "distances": distances,
    }
    out_file = (
        args.out_file.resolve()
        if args.out_file is not None
        else nonlinear_run
        / "analysis"
        / f"checkpoint_spectrum_distances_step{args.checkpoint_step}.json"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w") as handle:
        json.dump(result, handle, indent=2)
    print(f"saved {out_file}", flush=True)
    for key in [
        "nonlinear_init__to__nonlinear_selected",
        "nonlinear_selected__to__linear_final",
    ]:
        row = distances[key]
        print(
            key,
            json.dumps(
                {
                    "W1": row["wasserstein_1"],
                    "W2": row["wasserstein_2"],
                    "Chamfer": row["symmetric_chamfer"],
                    "Hausdorff": row["hausdorff"],
                    "readout_sliced_W1": row[
                        "readout_weighted_sliced_w1_mean"
                    ],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
