#!/usr/bin/env python3
"""Summarize the Wiener-filter ceiling experiment for signed flip-flop."""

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

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml


EXPERIMENT_RE = re.compile(r"^(linear|tanh)_p([0-9.]+)$")
COLORS = {"linear": "#4477AA", "tanh": "#CC6677"}


def load_completed_runs(sweep_dir: Path) -> list[dict]:
    runs = []
    for curve_path in sorted(sweep_dir.glob("*/seed_*/training_losses.json")):
        match = EXPERIMENT_RE.match(curve_path.parents[1].name)
        if match is None:
            continue
        result_path = curve_path.parent / "job_result.yaml"
        if not result_path.exists():
            continue
        with result_path.open() as handle:
            result = yaml.safe_load(handle)
        if not result.get("completed_at") and result.get("status") != "completed":
            continue
        with curve_path.open() as handle:
            curve = json.load(handle)
        if not curve.get("val_accuracies"):
            continue
        run = {
                "network": match.group(1),
                "p": float(match.group(2)),
                "seed": int(curve_path.parent.name.removeprefix("seed_")),
                "r_squared": float(curve["val_accuracies"][-1]),
                "path": str(curve_path),
            }
        if run["network"] == "linear":
            run["learned_pole"] = closest_linear_recurrent_pole(
                curve_path.parent, target_pole=1.0 - run["p"]
            )
        runs.append(run)
    return runs


def closest_linear_recurrent_pole(run_dir: Path, target_pole: float) -> dict:
    seed = int(run_dir.name.removeprefix("seed_"))
    state = torch.load(
        run_dir / f"final_model_seed{seed}.pth",
        map_location="cpu",
        weights_only=True,
    )
    with (run_dir / "run_config.yaml").open() as handle:
        config = yaml.safe_load(handle)
    weight = state["rnn_step.W_rec.weight"].numpy()
    alpha = state["rnn_step.alphas"].numpy()
    gain = float(config["recurrent_gain"])
    transition = np.diag(1.0 - alpha) + alpha[:, None] * gain * weight
    eigenvalues = np.linalg.eigvals(transition)
    closest = eigenvalues[np.argmin(np.abs(eigenvalues - target_pole))]
    return {
        "real": float(closest.real),
        "imag": float(closest.imag),
        "distance_to_target": float(abs(closest - target_pole)),
    }


def summarize(runs: list[dict]) -> dict:
    cells = {}
    for network in ("linear", "tanh"):
        for p in sorted({run["p"] for run in runs}):
            selected = [
                run for run in runs if run["network"] == network and run["p"] == p
            ]
            if not selected:
                continue
            values = np.asarray([run["r_squared"] for run in selected])
            cells[f"{network}_p{p:g}"] = {
                "network": network,
                "update_probability": p,
                "target_pole_radius": 1.0 - p,
                "seeds": [run["seed"] for run in selected],
                "values": values.tolist(),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "analytic_linear_r_squared": 1.0 / (2.0 - p),
            }
            if network == "linear":
                cells[f"{network}_p{p:g}"]["closest_learned_poles"] = [
                    run["learned_pole"] for run in selected
                ]
    return {
        "definitions": {
            "C_xx": "C_xx(k)=a^2 p delta_{k,0}",
            "C_yy": "C_yy(k)=(1-p)^|k|",
            "C_xy": (
                "For C_xy(k)=E[x_t y_{t+k}], C_xy(k)=a p (1-p)^k "
                "for k>=0 and 0 for k<0"
            ),
            "optimal_linear_filter": (
                "y_hat_t=(1/a) sum_{j>=0} (1-p)^j x_{t-j}"
            ),
            "linear_r_squared_ceiling": "1/(2-p)",
        },
        "cells": cells,
    }


def plot(summary: dict, output_path: Path) -> None:
    ps = sorted({cell["update_probability"] for cell in summary["cells"].values()})
    poles = np.asarray([1.0 - p for p in ps])
    figure, axis = plt.subplots(figsize=(5.3, 3.8))
    order = np.argsort(poles)
    poles = poles[order]
    ps = [ps[index] for index in order]

    theory = np.asarray([1.0 / (2.0 - p) for p in ps])
    axis.plot(
        poles,
        theory,
        color="black",
        linestyle="--",
        marker="o",
        label="analytic linear ceiling",
    )
    for network in ("linear", "tanh"):
        cells = [summary["cells"][f"{network}_p{p:g}"] for p in ps]
        means = np.asarray([cell["mean"] for cell in cells])
        stds = np.asarray([cell["std"] for cell in cells])
        axis.errorbar(
            poles,
            means,
            yerr=stds,
            marker="o",
            capsize=3,
            linewidth=1.6,
            color=COLORS[network],
            label=f"{network.capitalize()} RNN",
        )
    axis.set_xlabel("target pole radius  $1-p$")
    axis.set_ylabel("validation $R^2$")
    axis.set_ylim(0.45, 1.02)
    axis.set_xticks(poles, [f"{pole:g}" for pole in poles])
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    args = parser.parse_args()
    runs = load_completed_runs(args.sweep_dir)
    if not runs:
        raise RuntimeError(f"No completed runs found under {args.sweep_dir}")
    summary = summarize(runs)
    output_json = args.sweep_dir / "proof_of_life_summary.json"
    output_figure = args.sweep_dir / "proof_of_life_r2.png"
    with output_json.open("w") as handle:
        json.dump(summary, handle, indent=2)
    plot(summary, output_figure)
    print(json.dumps(summary, indent=2))
    print(f"Saved {output_json}")
    print(f"Saved {output_figure}")


if __name__ == "__main__":
    main()
