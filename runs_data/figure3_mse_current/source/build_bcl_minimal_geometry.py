#!/usr/bin/env python3
"""Build the analytic three-state BCL realization used in Figure 3C.

For independent signed flip-flop channels, the best causal linear predictor has
one state per channel,

    z_i(t) = (1 - p_i) z_i(t - 1) + x_i(t).

This script evaluates that exact recurrence on the same deterministic stimulus
ensemble used for the checkpoint-500/final geometry analysis.  No trained
model or fitted parameter enters this reference realization.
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
from pathlib import Path

import numpy as np


def simulate_inputs_and_targets(
    *, n_trajectories: int, n_steps: int, pulse_rates: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    n_bits = len(pulse_rates)
    inputs = np.zeros((n_trajectories, n_steps, n_bits), dtype=np.float32)
    targets = np.zeros_like(inputs)
    state = (2 * rng.randint(0, 2, size=(n_trajectories, n_bits)) - 1).astype(
        np.float32
    )
    inputs[:, 0] = state
    targets[:, 0] = state
    for time_index in range(1, n_steps):
        pulse_mask = rng.random((n_trajectories, n_bits)) < pulse_rates[None, :]
        sign = (2 * rng.randint(0, 2, size=(n_trajectories, n_bits)) - 1).astype(
            np.float32
        )
        inputs[:, time_index] = pulse_mask * sign
        state[pulse_mask] = sign[pulse_mask]
        targets[:, time_index] = state
    return inputs, targets


def bcl_states(inputs: np.ndarray, pulse_rates: np.ndarray) -> np.ndarray:
    states = np.empty_like(inputs)
    previous = np.zeros((inputs.shape[0], inputs.shape[2]), dtype=np.float32)
    poles = (1.0 - pulse_rates).astype(np.float32)
    for time_index in range(inputs.shape[1]):
        previous = poles * previous + inputs[:, time_index]
        states[:, time_index] = previous
    return states


def state_codes(targets: np.ndarray) -> np.ndarray:
    powers = (1 << np.arange(targets.shape[-1], dtype=np.int64))[None, None, :]
    return np.sum((targets > 0).astype(np.int64) * powers, axis=-1)


def parse_args() -> argparse.Namespace:
    source_dir = Path(__file__).resolve().parent
    figure_dir = source_dir.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=figure_dir
        / "data"
        / "rich_mse"
        / "analysis"
        / "bcl_minimal_geometry"
        / "geometry.npz",
    )
    parser.add_argument("--n-trajectories", type=int, default=64)
    parser.add_argument("--pca-points", type=int, default=30000)
    parser.add_argument("--cloud-points", type=int, default=8000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pulse_rates = np.asarray([0.01, 0.005, 0.0025], dtype=np.float32)
    inputs, targets = simulate_inputs_and_targets(
        n_trajectories=args.n_trajectories,
        n_steps=2000,
        pulse_rates=pulse_rates,
        seed=1729,
    )
    states = bcl_states(inputs, pulse_rates)
    codes = state_codes(targets)
    centroids = np.stack([states[codes == code].mean(axis=0) for code in range(8)])
    # Match the pooled-state sampling used by analyze_mse_geometry.py: sorted
    # indices are drawn from all inference states, and the leading cloud subset
    # is retained for plotting.
    rng = np.random.default_rng(1729)
    total_states = states.shape[0] * states.shape[1]
    n_sample = min(args.pca_points, total_states)
    sample_indices = np.sort(
        rng.choice(total_states, size=n_sample, replace=False)
    )
    cloud_indices = sample_indices[: min(args.cloud_points, n_sample)]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        pulse_rates=pulse_rates,
        poles=1.0 - pulse_rates,
        centroids=centroids.astype(np.float32),
        cloud_states=states.reshape(-1, 3)[cloud_indices].astype(np.float32),
        cloud_state_codes=codes.reshape(-1)[cloud_indices].astype(np.int8),
        trajectory_states=states[:8, ::5].astype(np.float32),
        trajectory_state_codes=codes[:8, ::5].astype(np.int8),
    )
    print(args.output)


if __name__ == "__main__":
    main()
