#!/usr/bin/env python3
"""Aggregate cubic training trajectories across seeds at each data size P."""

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


def summarize_trajectories(results_dir: Path) -> dict:
    condition_dir = results_dir / "sigma_1" / "init_0p1"
    curves = []
    for p_dir in sorted(condition_dir.glob("P_*")):
        paths = sorted(p_dir.glob("seed_*/trajectory.npz"))
        if not paths:
            continue
        trajectories = [np.load(path) for path in paths]
        steps = trajectories[0]["steps"]
        if not all(np.array_equal(trajectory["steps"], steps) for trajectory in trajectories):
            raise ValueError(f"metric steps differ across seeds below {p_dir}")
        row = {
            "P": int(p_dir.name.removeprefix("P_")),
            "seeds": len(trajectories),
            "steps": steps.astype(int).tolist(),
        }
        for output_name, field in (
            ("training_mse", "train_noisy_mse"),
            ("population_validation_mse", "population_total_mse"),
            ("population_excess_mse", "population_excess_mse"),
        ):
            values = np.asarray([trajectory[field] for trajectory in trajectories])
            row[output_name] = {
                "median": np.median(values, axis=0).tolist(),
                "q25": np.quantile(values, 0.25, axis=0).tolist(),
                "q75": np.quantile(values, 0.75, axis=0).tolist(),
            }
        curves.append(row)
        for trajectory in trajectories:
            trajectory.close()
    if not curves:
        raise ValueError(f"no primary-condition trajectories found below {condition_dir}")
    return {
        "task": "X~N(0,1), Y=X^3+epsilon, epsilon~N(0,1)",
        "training_loss": "empirical mean squared error over the P fixed training pairs",
        "population_validation_loss": (
            "E[(f(X)-X^3)^2] + 1, evaluated by deterministic Gaussian quadrature"
        ),
        "aggregation": "pointwise median across seeds",
        "curves": curves,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    results_dir = args.results_dir.resolve()
    output = (
        args.output.resolve()
        if args.output is not None
        else results_dir / "analysis" / "cubic_training_curves.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize_trajectories(results_dir)
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output": str(output), "n_P": len(summary["curves"])}))


if __name__ == "__main__":
    main()
