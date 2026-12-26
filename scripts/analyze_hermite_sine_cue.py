#!/usr/bin/env python3
"""Summarize the matched-pole, different-cue-order sine experiment."""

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

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml


CHANNELS_BY_ORDER = {
    "q1": ("channel_0", "channel_1"),
    "q2": ("channel_2", "channel_3"),
}
COLORS = {"q1": "#4477AA", "q2": "#CC6677"}


def load_completed_runs(sweep_dir: Path) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = {}
    for curve_path in sorted(sweep_dir.glob("*/seed_*/training_losses.json")):
        network = curve_path.parents[1].name
        if network not in ("linear", "tanh"):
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
                "seed": int(curve_path.parent.name.removeprefix("seed_")),
                "curve": curve,
                "path": str(curve_path),
            }
        if network == "linear":
            run["learned_pole"] = closest_linear_recurrent_pole(curve_path.parent)
        runs.setdefault(network, []).append(run)
    return runs


def closest_linear_recurrent_pole(run_dir: Path) -> dict:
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
    period = float(config["period"])
    transition = np.diag(1.0 - alpha) + alpha[:, None] * gain * weight
    eigenvalues = np.linalg.eigvals(transition)
    target = np.exp(2.0j * np.pi * float(config.get("dt", 1.0)) / period)
    closest = eigenvalues[np.argmin(np.abs(eigenvalues - target))]
    return {
        "real": float(closest.real),
        "imag": float(closest.imag),
        "modulus": float(abs(closest)),
        "angle": float(np.angle(closest)),
        "distance_to_target": float(abs(closest - target)),
    }


def summarize(runs: dict[str, list[dict]], period: float = 20.0) -> dict:
    omega = 2.0 * np.pi / period
    summary = {
        "shared_temporal_structure": {
            "period": period,
            "angular_frequency": float(omega),
            "complex_poles": [
                {"real": float(np.cos(omega)), "imag": float(np.sin(omega))},
                {"real": float(np.cos(omega)), "imag": float(-np.sin(omega))},
            ],
            "note": "All four target channels share this conjugate pole pair.",
        },
        "networks": {},
    }
    for network, network_runs in runs.items():
        network_summary = {
            "n_complete": len(network_runs),
            "seeds": [run["seed"] for run in network_runs],
            "overall_r_squared": {},
            "orders": {},
        }
        if network == "linear":
            network_summary["closest_learned_poles"] = [
                run["learned_pole"] for run in network_runs
            ]
        overall = np.asarray(
            [run["curve"]["val_accuracies"][-1] for run in network_runs], dtype=float
        )
        network_summary["overall_r_squared"] = {
            "values": overall.tolist(),
            "mean": float(overall.mean()),
            "std": float(overall.std(ddof=1)) if len(overall) > 1 else 0.0,
        }
        for order, channels in CHANNELS_BY_ORDER.items():
            per_run = []
            threshold_crossing_steps = []
            component_values = {channel: [] for channel in channels}
            for run in network_runs:
                values = [
                    float(run["curve"]["val_accuracies_per_bit"][channel][-1])
                    for channel in channels
                ]
                per_run.append(float(np.mean(values)))
                for channel, value in zip(channels, values, strict=True):
                    component_values[channel].append(value)
                order_curve = np.mean(
                    [
                        run["curve"]["val_accuracies_per_bit"][channel]
                        for channel in channels
                    ],
                    axis=0,
                )
                crossings = np.flatnonzero(order_curve >= 0.5)
                threshold_crossing_steps.append(
                    int(run["curve"]["steps"][crossings[0]])
                    if len(crossings)
                    else None
                )
            values = np.asarray(per_run)
            network_summary["orders"][order] = {
                "values": values.tolist(),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "component_values": component_values,
                "threshold_crossing_steps_r2_0.5": threshold_crossing_steps,
            }
        summary["networks"][network] = network_summary
    return summary


def plot(summary: dict, output_path: Path) -> None:
    networks = [name for name in ("linear", "tanh") if name in summary["networks"]]
    x = np.arange(len(networks), dtype=float)
    width = 0.34
    figure, axis = plt.subplots(figsize=(5.3, 3.8))
    for offset, order in zip((-0.5, 0.5), ("q1", "q2"), strict=True):
        means = [summary["networks"][name]["orders"][order]["mean"] for name in networks]
        stds = [summary["networks"][name]["orders"][order]["std"] for name in networks]
        axis.bar(
            x + offset * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            color=COLORS[order],
            label=f"{order} cue",
        )
    axis.axhline(0.0, color="0.55", linewidth=0.8)
    axis.set_xticks(x, [name.capitalize() for name in networks])
    axis.set_ylabel("validation $R^2$ (mean over sine/cosine)")
    axis.set_ylim(-0.08, 1.04)
    axis.set_title("Same unit-circle poles, different cue order")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_learning_curves(runs: dict[str, list[dict]], output_path: Path) -> None:
    networks = [name for name in ("linear", "tanh") if name in runs]
    figure, axes = plt.subplots(1, len(networks), figsize=(9.0, 3.7), sharey=True)
    if len(networks) == 1:
        axes = [axes]
    for axis, network in zip(axes, networks, strict=True):
        for order, channels in CHANNELS_BY_ORDER.items():
            curves = np.asarray(
                [
                    np.mean(
                        [
                            run["curve"]["val_accuracies_per_bit"][channel]
                            for channel in channels
                        ],
                        axis=0,
                    )
                    for run in runs[network]
                ]
            )
            steps = np.asarray(runs[network][0]["curve"]["steps"])
            mean = curves.mean(axis=0)
            std = curves.std(axis=0)
            axis.plot(steps, mean, color=COLORS[order], label=f"{order} cue")
            axis.fill_between(
                steps,
                mean - std,
                mean + std,
                color=COLORS[order],
                alpha=0.18,
                linewidth=0,
            )
            for curve in curves:
                axis.plot(steps, curve, color=COLORS[order], alpha=0.22, linewidth=0.7)
        axis.axhline(0.5, color="0.65", linestyle="--", linewidth=0.8)
        axis.set_title(f"{network.capitalize()} RNN")
        axis.set_xlabel("optimization step")
        axis.set_ylim(-0.08, 1.04)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("validation $R^2$ (mean over sine/cosine)")
    axes[-1].legend(frameon=False, loc="lower right")
    figure.suptitle("Functional orders are acquired at different times")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--period", type=float, default=20.0)
    args = parser.parse_args()
    runs = load_completed_runs(args.sweep_dir)
    if not runs:
        raise RuntimeError(f"No completed runs found under {args.sweep_dir}")
    summary = summarize(runs, period=args.period)
    output_json = args.sweep_dir / "proof_of_life_summary.json"
    output_figure = args.sweep_dir / "proof_of_life_r2.png"
    output_curves = args.sweep_dir / "proof_of_life_learning_curves.png"
    with output_json.open("w") as handle:
        json.dump(summary, handle, indent=2)
    plot(summary, output_figure)
    plot_learning_curves(runs, output_curves)
    print(json.dumps(summary, indent=2))
    print(f"Saved {output_json}")
    print(f"Saved {output_figure}")
    print(f"Saved {output_curves}")


if __name__ == "__main__":
    main()
