#!/usr/bin/env python3
"""Verify the exact orthogonal functional-order hierarchy of flip-flop."""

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

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from learning_dynamics.datamodules.signed_flip_flop import (
    decompose_flip_flop_functional_orders,
    flip_flop_order_r_squared,
    flip_flop_order_variance,
    simulate_signed_flip_flop_trajectories,
)


def analyze_pulse_probability(
    p_pulse: float,
    n_trajectories: int,
    num_time_steps: int,
    burn_in: int,
    max_gate_order: int,
    seed: int,
) -> dict:
    inputs, targets, _ = simulate_signed_flip_flop_trajectories(
        num_trajectories=n_trajectories,
        num_time_steps=num_time_steps,
        n_bits=1,
        p_pulse=p_pulse,
        rng=np.random.RandomState(seed),
    )
    components = decompose_flip_flop_functional_orders(
        inputs,
        p_pulse=p_pulse,
        max_gate_order=max_gate_order,
    )[:, burn_in:, 0, :]
    target = targets[:, burn_in:, 0]
    target_variance = float(np.var(target))
    cumulative = np.cumsum(components, axis=-1)
    empirical_variances = np.var(components, axis=(0, 1))
    theoretical_variances = np.asarray(
        [
            flip_flop_order_variance(p_pulse, order)
            for order in range(max_gate_order + 1)
        ]
    )
    empirical_r_squared = np.asarray(
        [
            1.0
            - np.mean((target - cumulative[..., order]) ** 2) / target_variance
            for order in range(max_gate_order + 1)
        ]
    )
    theoretical_r_squared = np.asarray(
        [
            flip_flop_order_r_squared(p_pulse, order)
            for order in range(max_gate_order + 1)
        ]
    )
    correlation = np.corrcoef(components.reshape(-1, max_gate_order + 1), rowvar=False)
    off_diagonal = correlation - np.eye(max_gate_order + 1)
    leading_count = min(4, max_gate_order + 1)
    leading_off_diagonal = (
        correlation[:leading_count, :leading_count] - np.eye(leading_count)
    )
    return {
        "p_pulse": p_pulse,
        "polynomial_orders": [2 * order + 1 for order in range(max_gate_order + 1)],
        "empirical_component_variances": empirical_variances.tolist(),
        "theoretical_component_variances": theoretical_variances.tolist(),
        "empirical_cumulative_r_squared": empirical_r_squared.tolist(),
        "theoretical_cumulative_r_squared": theoretical_r_squared.tolist(),
        "max_abs_component_correlation_first_four": float(
            np.max(np.abs(leading_off_diagonal))
        ),
        "max_abs_component_correlation_all": float(
            np.max(np.abs(off_diagonal))
        ),
        "max_abs_variance_error": float(
            np.max(np.abs(empirical_variances - theoretical_variances))
        ),
        "max_abs_r_squared_error": float(
            np.max(np.abs(empirical_r_squared - theoretical_r_squared))
        ),
    }


def plot(results: list[dict], output_path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.0, 3.9))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(results)))
    for result, color in zip(results, colors, strict=True):
        orders = np.asarray(result["polynomial_orders"])
        axes[0].plot(
            orders,
            result["theoretical_cumulative_r_squared"],
            color=color,
            linewidth=1.5,
        )
        axes[0].scatter(
            orders,
            result["empirical_cumulative_r_squared"],
            color=color,
            s=24,
            label=f"p={result['p_pulse']:g}",
            zorder=3,
        )
        axes[1].semilogy(
            orders,
            result["theoretical_component_variances"],
            color=color,
            linewidth=1.5,
        )
        axes[1].scatter(
            orders,
            result["empirical_component_variances"],
            color=color,
            s=24,
            zorder=3,
        )
    axes[0].set_ylabel(r"$R^2$ of $\sum_{r=0}^{R} y^{(r)}$")
    axes[0].set_ylim(0.45, 1.01)
    axes[0].legend(frameon=False)
    axes[1].set_ylabel(r"$\mathrm{Var}[y^{(R)}]$ added at this order")
    for axis in axes:
        axis.set_xlabel(r"highest functional order $2R+1$")
        axis.set_xticks(results[0]["polynomial_orders"])
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].annotate(
        "Wiener predictor",
        xy=(1, results[0]["theoretical_cumulative_r_squared"][0]),
        xytext=(2.1, 0.58),
        arrowprops={"arrowstyle": "->", "linewidth": 0.8},
        fontsize=9,
    )
    figure.suptitle("Orthogonal functional expansion of signed flip-flop")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--p-values", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.1]
    )
    parser.add_argument("--n-trajectories", type=int, default=20000)
    parser.add_argument("--num-time-steps", type=int, default=500)
    parser.add_argument("--burn-in", type=int, default=200)
    parser.add_argument("--max-gate-order", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = [
        analyze_pulse_probability(
            p_pulse=p,
            n_trajectories=args.n_trajectories,
            num_time_steps=args.num_time_steps,
            burn_in=args.burn_in,
            max_gate_order=args.max_gate_order,
            seed=args.seed + index,
        )
        for index, p in enumerate(args.p_values)
    ]
    summary = {
        "theory": {
            "component_variance": "(1-p)^r/(2-p)^(r+1)",
            "cumulative_r_squared": "1-((1-p)/(2-p))^(R+1)",
        },
        "simulation": {
            "n_trajectories": args.n_trajectories,
            "num_time_steps": args.num_time_steps,
            "burn_in": args.burn_in,
            "max_gate_order": args.max_gate_order,
        },
        "results": results,
    }
    output_json = args.output_dir / "functional_order_summary.json"
    output_figure = args.output_dir / "functional_order_ladder.png"
    with output_json.open("w") as handle:
        json.dump(summary, handle, indent=2)
    plot(results, output_figure)
    print(json.dumps(summary, indent=2))
    print(f"Saved {output_json}")
    print(f"Saved {output_figure}")


if __name__ == "__main__":
    main()
