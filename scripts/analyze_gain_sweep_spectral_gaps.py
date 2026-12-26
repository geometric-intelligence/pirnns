#!/usr/bin/env python3
"""Summarize initial and learned spectra for the Figure 2 gain sweep."""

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
import torch
import yaml


def transition_from_checkpoint(path: Path, config: dict) -> np.ndarray:
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    n = int(config["hidden_size"])
    alpha = state["model.rnn_step.alphas"].double().numpy().reshape(-1)
    if alpha.size == 1:
        alpha = np.repeat(alpha, n)
    raw = state["model.rnn_step.W_rec.weight"].double().numpy()
    scale = float(config["recurrent_gain"])
    if config.get("recurrent_parameterization") == "clark":
        scale /= np.sqrt(n)
    return np.diag(1.0 - alpha) + alpha[:, None] * scale * raw


def encode(values: np.ndarray) -> list[list[float]]:
    return [[float(value.real), float(value.imag)] for value in values]


def summarize_run(run_dir: Path) -> dict:
    config = yaml.safe_load((run_dir / "run_config.yaml").read_text())
    task_poles = 1.0 - np.asarray(config["p_pulse"], dtype=float)
    checkpoints = run_dir / "checkpoints"
    initial_values = np.linalg.eigvals(
        transition_from_checkpoint(checkpoints / "untrained.ckpt", config)
    )
    final_values = np.linalg.eigvals(
        transition_from_checkpoint(checkpoints / "checkpoint-step=004000.ckpt", config)
    )

    initial_distances = np.abs(task_poles[:, None] - initial_values[None, :])
    final_distances = np.abs(task_poles[:, None] - final_values[None, :])
    task_rows, matched_indices = linear_sum_assignment(final_distances)
    matched_by_task = np.empty(task_poles.size, dtype=int)
    matched_by_task[task_rows] = matched_indices
    bulk_mask = np.ones(final_values.size, dtype=bool)
    bulk_mask[matched_indices] = False
    final_bulk = final_values[bulk_mask]

    return {
        "gain": float(config["recurrent_gain"]),
        "seed": int(config["seed"]),
        "task_poles": task_poles.tolist(),
        "initial_nearest_gap_by_task": initial_distances.min(axis=1).tolist(),
        "initial_real_axis_gap_by_task": (
            task_poles - initial_values.real.max()
        ).tolist(),
        "initial_mean_nearest_gap": float(initial_distances.min(axis=1).mean()),
        "initial_slowest_nearest_gap": float(initial_distances[-1].min()),
        "initial_spectral_radius": float(np.abs(initial_values).max()),
        "initial_max_real": float(initial_values.real.max()),
        "final_matched_eigenvalues": encode(final_values[matched_by_task]),
        "final_matched_error_by_task": np.abs(
            task_poles - final_values[matched_by_task]
        ).tolist(),
        "final_bulk_nearest_gap_by_task": np.abs(
            task_poles[:, None] - final_bulk[None, :]
        ).min(axis=1).tolist(),
        "final_spectral_radius": float(np.abs(final_values).max()),
        "initial_eigenvalues": encode(initial_values),
        "final_eigenvalues": encode(final_values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for run_config in sorted(args.sweep_dir.glob("g_*/seed_*/run_config.yaml")):
        run_dir = run_config.parent
        row = summarize_run(run_dir)
        rows.append(row)
        print(f"g={row['gain']:.3g} seed={row['seed']}", flush=True)

    result = {
        "sweep_dir": str(args.sweep_dir.resolve()),
        "gap_definition": "minimum complex-plane distance from each analytic task pole to the initial RNN spectrum",
        "runs": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(args.output)


if __name__ == "__main__":
    main()
