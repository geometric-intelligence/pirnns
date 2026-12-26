#!/usr/bin/env python3
"""Analyze matched-covariance Gaussian and signed flip-flop experiments."""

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
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from learning_dynamics.datamodules.gaussian_flip_flop_surrogate import (
    simulate_gaussian_flip_flop_surrogate,
)
from learning_dynamics.datamodules.signed_flip_flop import (
    apply_wiener_flip_flop_filter,
    simulate_signed_flip_flop_trajectories,
    wiener_flip_flop_r_squared,
)


EXPERIMENT_RE = re.compile(
    r"^(flip_flop|gaussian)_(linear|tanh|gated)_p([0-9.]+)$"
)
NETWORKS = ("linear", "tanh", "gated")
MAIN_NETWORKS = ("linear", "tanh")
LAWS = ("flip_flop", "gaussian")
COLORS = {"flip_flop": "#CC6677", "gaussian": "#4477AA"}


def _load_completed_runs(sweep_dir: Path) -> list[dict]:
    runs: list[dict] = []
    for curve_path in sorted(sweep_dir.glob("*/seed_*/training_losses.json")):
        match = EXPERIMENT_RE.match(curve_path.parents[1].name)
        if match is None:
            continue
        result_path = curve_path.parent / "job_result.yaml"
        if not result_path.exists():
            continue
        result = yaml.safe_load(result_path.read_text()) or {}
        if not result.get("completed_at"):
            continue
        curve = json.loads(curve_path.read_text())
        if not curve.get("val_accuracies"):
            continue
        law, network, p_text = match.groups()
        run = {
            "law": law,
            "network": network,
            "p_pulse": float(p_text),
            "seed": int(curve_path.parent.name.removeprefix("seed_")),
            "r_squared": float(curve["val_accuracies"][-1]),
            "path": str(curve_path.parent),
        }
        if network == "gated":
            state_path = next(curve_path.parent.glob("final_model_seed*.pth"))
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            run["gated_parameters"] = {
                name: float(state[name].reshape(-1)[0]) for name in ("a", "b", "c")
            }
        runs.append(run)
    return runs


def _kernel_estimates(inputs: np.ndarray, targets: np.ndarray, max_lag: int) -> dict:
    """Return C_xx, C_xy, C_yy with C_xy(tau)=E[x_t y_{t+tau}]."""
    x = inputs[..., 0].astype(np.float64)
    y = targets[..., 0].astype(np.float64)
    result = {"C_xx": [], "C_xy": [], "C_yy": []}
    for lag in range(max_lag + 1):
        left = slice(None) if lag == 0 else slice(None, -lag)
        right = slice(None) if lag == 0 else slice(lag, None)
        result["C_xx"].append(float(np.mean(x[:, left] * x[:, right])))
        result["C_xy"].append(float(np.mean(x[:, left] * y[:, right])))
        result["C_yy"].append(float(np.mean(y[:, left] * y[:, right])))
    return result


def _fourth_order_gate_cumulant(inputs: np.ndarray, targets: np.ndarray) -> float:
    """Estimate cum(x_t, x_t, y_{t-1}, y_t) from centered variables."""
    x_current = inputs[:, 1:, 0].astype(np.float64).reshape(-1)
    y_previous = targets[:, :-1, 0].astype(np.float64).reshape(-1)
    y_current = targets[:, 1:, 0].astype(np.float64).reshape(-1)
    x_current -= x_current.mean()
    y_previous -= y_previous.mean()
    y_current -= y_current.mean()
    fourth_moment = np.mean(x_current**2 * y_previous * y_current)
    pair_xx_y_previous_y_current = np.mean(x_current**2) * np.mean(
        y_previous * y_current
    )
    pair_crossings = 2.0 * np.mean(x_current * y_previous) * np.mean(
        x_current * y_current
    )
    return float(fourth_moment - pair_xx_y_previous_y_current - pair_crossings)


def covariance_audit(
    p_values: list[float],
    n_trajectories: int,
    num_time_steps: int,
    burn_in: int,
    max_lag: int,
    seed: int,
) -> dict:
    audit = {}
    for index, p_pulse in enumerate(p_values):
        flip_x, flip_y, _ = simulate_signed_flip_flop_trajectories(
            n_trajectories,
            num_time_steps,
            1,
            p_pulse,
            rng=np.random.RandomState(seed + 2 * index),
        )
        gaussian_x, gaussian_y, _ = simulate_gaussian_flip_flop_surrogate(
            n_trajectories,
            num_time_steps,
            1,
            p_pulse,
            rng=np.random.RandomState(seed + 2 * index + 1),
        )
        flip = _kernel_estimates(flip_x[:, burn_in:], flip_y[:, burn_in:], max_lag)
        gaussian = _kernel_estimates(
            gaussian_x[:, burn_in:], gaussian_y[:, burn_in:], max_lag
        )
        fourth_order_cumulants = {
            "flip_flop": _fourth_order_gate_cumulant(
                flip_x[:, burn_in:], flip_y[:, burn_in:]
            ),
            "gaussian": _fourth_order_gate_cumulant(
                gaussian_x[:, burn_in:], gaussian_y[:, burn_in:]
            ),
        }
        lags = np.arange(max_lag + 1)
        theory = {
            "C_xx": [p_pulse] + [0.0] * max_lag,
            "C_xy": (p_pulse * (1.0 - p_pulse) ** lags).tolist(),
            "C_yy": ((1.0 - p_pulse) ** lags).tolist(),
        }
        pairwise_errors = {
            name: float(
                np.max(np.abs(np.asarray(flip[name]) - np.asarray(gaussian[name])))
            )
            for name in theory
        }
        theory_errors = {
            law: {
                name: float(
                    np.max(
                        np.abs(np.asarray(estimate[name]) - np.asarray(theory[name]))
                    )
                )
                for name in theory
            }
            for law, estimate in (("flip_flop", flip), ("gaussian", gaussian))
        }
        audit[f"p{p_pulse:g}"] = {
            "p_pulse": p_pulse,
            "lags": lags.tolist(),
            "theory": theory,
            "flip_flop": flip,
            "gaussian": gaussian,
            "max_abs_difference_between_laws": pairwise_errors,
            "max_abs_error_from_theory": theory_errors,
            "fourth_order_gate_cumulant": {
                "definition": "cum(x_t, x_t, y_{t-1}, y_t)",
                "theory": {
                    "flip_flop": -p_pulse * (1.0 - p_pulse),
                    "gaussian": 0.0,
                },
                "empirical": fourth_order_cumulants,
            },
        }
    return audit


def finite_validation_oracles(runs: list[dict]) -> dict:
    """Evaluate the analytic Wiener filter on each fixed validation set."""
    oracles = {}
    for run in runs:
        key = f"{run['law']}_p{run['p_pulse']:g}"
        if key in oracles:
            continue
        run_dir = Path(run["path"])
        config_path = next(run_dir.glob("config_seed*.yaml"))
        config = yaml.safe_load(config_path.read_text())
        kwargs = {
            "num_trajectories": int(config["num_val_trajectories"]),
            "num_time_steps": int(config["num_time_steps"]),
            "n_bits": 1,
            "p_pulse": float(config["p_pulse"]),
            "rng": np.random.RandomState(int(config["validation_seed"])),
        }
        if run["law"] == "flip_flop":
            inputs, targets, _ = simulate_signed_flip_flop_trajectories(
                **kwargs,
                pulse_amplitude=float(config.get("pulse_amplitude", 1.0)),
            )
        else:
            inputs, targets, _ = simulate_gaussian_flip_flop_surrogate(**kwargs)
        predictions = apply_wiener_flip_flop_filter(
            inputs,
            p_pulse=float(config["p_pulse"]),
            pulse_amplitude=float(config.get("pulse_amplitude", 1.0)),
        )
        burn_in = int(config.get("loss_burn_in_steps", 0))
        error = targets[:, burn_in:] - predictions[:, burn_in:]
        oracles[key] = float(
            1.0 - np.mean(error**2) / np.var(targets[:, burn_in:])
        )
    return oracles


def summarize(runs: list[dict], covariance: dict, validation_oracles: dict) -> dict:
    cells = {}
    p_values = sorted({run["p_pulse"] for run in runs})
    for p_pulse in p_values:
        for law in LAWS:
            for network in NETWORKS:
                selected = [
                    run
                    for run in runs
                    if run["p_pulse"] == p_pulse
                    and run["law"] == law
                    and run["network"] == network
                ]
                if not selected:
                    continue
                values = np.asarray([run["r_squared"] for run in selected])
                cell = {
                    "law": law,
                    "network": network,
                    "p_pulse": p_pulse,
                    "seeds": [run["seed"] for run in selected],
                    "values": values.tolist(),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "analytic_linear_r_squared": wiener_flip_flop_r_squared(p_pulse),
                    "finite_validation_linear_oracle_r_squared": validation_oracles[
                        f"{law}_p{p_pulse:g}"
                    ],
                }
                if network == "gated":
                    cell["gated_parameters"] = [
                        run["gated_parameters"] for run in selected
                    ]
                cells[f"{law}_{network}_p{p_pulse:g}"] = cell

    contrasts = {}
    for p_pulse in p_values:
        contrast = {}
        for network in NETWORKS:
            flip_key = f"flip_flop_{network}_p{p_pulse:g}"
            gaussian_key = f"gaussian_{network}_p{p_pulse:g}"
            if flip_key in cells and gaussian_key in cells:
                contrast[network] = (
                    cells[flip_key]["mean"] - cells[gaussian_key]["mean"]
                )
        if all(
            f"{law}_{network}_p{p_pulse:g}" in cells
            for law in LAWS
            for network in ("linear", "tanh")
        ):
            contrast["nonlinear_gain_flip_flop"] = (
                cells[f"flip_flop_tanh_p{p_pulse:g}"]["mean"]
                - cells[f"flip_flop_linear_p{p_pulse:g}"]["mean"]
            )
            contrast["nonlinear_gain_gaussian"] = (
                cells[f"gaussian_tanh_p{p_pulse:g}"]["mean"]
                - cells[f"gaussian_linear_p{p_pulse:g}"]["mean"]
            )
        contrasts[f"p{p_pulse:g}"] = contrast

    return {
        "claim": (
            "The two task laws have the same C_xx, C_xy, and C_yy. Their optimal "
            "linear predictor and its R-squared are therefore identical, while a "
            "nonlinear predictor can exploit flip-flop's non-Gaussian gate, exposed "
            "by cum(x_t,x_t,y_{t-1},y_t)=-p(1-p) versus zero for the Gaussian law."
        ),
        "kernel_convention": "C_xy(tau)=E[x_t y_{t+tau}] for tau>=0",
        "covariance_audit": covariance,
        "finite_validation_linear_oracles": validation_oracles,
        "cells": cells,
        "contrasts": contrasts,
    }


def plot(summary: dict, output_path: Path, p_values: list[float]) -> None:
    figure, axes = plt.subplots(1, len(p_values), figsize=(5.0 * len(p_values), 3.9), sharey=True)
    if len(p_values) == 1:
        axes = [axes]
    x = np.arange(len(MAIN_NETWORKS))
    width = 0.34
    for axis, p_pulse in zip(axes, p_values, strict=True):
        for law_index, law in enumerate(LAWS):
            cells = [
                summary["cells"][f"{law}_{network}_p{p_pulse:g}"]
                for network in MAIN_NETWORKS
            ]
            means = np.asarray([cell["mean"] for cell in cells])
            stds = np.asarray([cell["std"] for cell in cells])
            positions = x + (law_index - 0.5) * width
            axis.bar(
                positions,
                means,
                width=width,
                color=COLORS[law],
                alpha=0.85,
                label=law.replace("_", " "),
            )
            axis.errorbar(
                positions,
                means,
                yerr=stds,
                fmt="none",
                color="black",
                linewidth=1.0,
                capsize=2.5,
            )
        ceiling = wiener_flip_flop_r_squared(p_pulse)
        axis.axhline(ceiling, color="black", linestyle="--", linewidth=1.3)
        axis.set_title(f"update probability  p={p_pulse:g}")
        axis.set_xticks(x, [name.capitalize() for name in MAIN_NETWORKS])
        axis.set_ylim(0.45, 1.02)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("validation $R^2$")
    axes[0].legend(frameon=False, loc="upper left")
    figure.suptitle("Matched second-order kernels; different nonlinear predictability")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_statistics_audit(
    summary: dict, output_path: Path, p_values: list[float]
) -> None:
    audits = [summary["covariance_audit"][f"p{p:g}"] for p in p_values]
    figure, axes = plt.subplots(1, len(audits) + 1, figsize=(4.4 * (len(audits) + 1), 3.7))
    kernel_colors = {"C_xx": "#999999", "C_xy": "#228833", "C_yy": "#AA3377"}
    kernel_labels = {"C_xx": "$C_{xx}$", "C_xy": "$C_{xy}$", "C_yy": "$C_{yy}$"}
    for axis, audit in zip(axes[:-1], audits, strict=True):
        lags = np.asarray(audit["lags"])
        for kernel in ("C_xx", "C_xy", "C_yy"):
            axis.plot(
                lags,
                audit["theory"][kernel],
                color=kernel_colors[kernel],
                linewidth=1.2,
            )
            axis.scatter(
                lags,
                audit["flip_flop"][kernel],
                color=kernel_colors[kernel],
                marker="o",
                s=18,
                label=f"{kernel_labels[kernel]}: flip-flop",
            )
            axis.scatter(
                lags,
                audit["gaussian"][kernel],
                facecolors="none",
                edgecolors=kernel_colors[kernel],
                marker="s",
                s=23,
                label=f"{kernel_labels[kernel]}: Gaussian",
            )
        axis.set_title(f"matched kernels  (p={audit['p_pulse']:g})")
        axis.set_xlabel("lag $\\tau$")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("covariance")
    axes[0].legend(frameon=False, fontsize=8, ncol=2)

    axis = axes[-1]
    p_values = [audit["p_pulse"] for audit in audits]
    x = np.arange(len(p_values))
    width = 0.34
    for law_index, law in enumerate(LAWS):
        values = [
            audit["fourth_order_gate_cumulant"]["empirical"][law]
            for audit in audits
        ]
        positions = x + (law_index - 0.5) * width
        axis.bar(
            positions,
            values,
            width=width,
            color=COLORS[law],
            alpha=0.85,
            label=law.replace("_", " "),
        )
        theory = [
            audit["fourth_order_gate_cumulant"]["theory"][law]
            for audit in audits
        ]
        axis.scatter(positions, theory, color="black", marker="x", s=28, zorder=3)
    axis.axhline(0.0, color="black", linewidth=0.7)
    axis.set_xticks(x, [f"p={p:g}" for p in p_values])
    axis.set_ylabel(r"$\mathrm{cum}(x_t,x_t,y_{t-1},y_t)$")
    axis.set_title("first discriminating joint cumulant")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--audit-trajectories", type=int, default=20000)
    parser.add_argument("--audit-time-steps", type=int, default=100)
    parser.add_argument("--audit-burn-in", type=int, default=20)
    parser.add_argument("--audit-max-lag", type=int, default=12)
    parser.add_argument("--audit-seed", type=int, default=314159)
    parser.add_argument("--plot-p-values", type=float, nargs="+", default=[0.1])
    args = parser.parse_args()

    runs = _load_completed_runs(args.sweep_dir)
    if not runs:
        raise RuntimeError(f"No completed runs found under {args.sweep_dir}")
    p_values = sorted({run["p_pulse"] for run in runs})
    covariance = covariance_audit(
        p_values=p_values,
        n_trajectories=args.audit_trajectories,
        num_time_steps=args.audit_time_steps,
        burn_in=args.audit_burn_in,
        max_lag=args.audit_max_lag,
        seed=args.audit_seed,
    )
    validation_oracles = finite_validation_oracles(runs)
    summary = summarize(runs, covariance, validation_oracles)
    output_json = args.sweep_dir / "matched_second_order_summary.json"
    output_figure = args.sweep_dir / "matched_second_order_r2.png"
    output_audit_figure = args.sweep_dir / "matched_statistics_audit.png"
    output_json.write_text(json.dumps(summary, indent=2))
    missing_plot_ps = [
        p for p in args.plot_p_values if f"p{p:g}" not in summary["covariance_audit"]
    ]
    if missing_plot_ps:
        raise ValueError(f"No completed data for plot p-values: {missing_plot_ps}")
    plot(summary, output_figure, args.plot_p_values)
    plot_statistics_audit(summary, output_audit_figure, args.plot_p_values)
    print(json.dumps(summary, indent=2))
    print(f"Saved {output_json}")
    print(f"Saved {output_figure}")
    print(f"Saved {output_audit_figure}")


if __name__ == "__main__":
    main()
