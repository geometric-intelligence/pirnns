#!/usr/bin/env python3
"""Summarize the matched-pole filtered-Hermite proof-of-life sweep."""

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


CHANNEL_LABELS = {"channel_0": "q=1 (linear)", "channel_1": "q=2 (quadratic)"}
COLORS = {"channel_0": "#4477AA", "channel_1": "#CC6677"}


def load_runs(sweep_dir: Path) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = {}
    for curve_path in sorted(sweep_dir.glob("*/seed_*/training_losses.json")):
        architecture = curve_path.parents[1].name
        seed = int(curve_path.parent.name.removeprefix("seed_"))
        with curve_path.open() as handle:
            curve = json.load(handle)
        if len(curve.get("steps", [])) == 0:
            continue
        runs.setdefault(architecture, []).append(
            {"seed": seed, "path": str(curve_path), "curve": curve}
        )
    return runs


def final_statistics(runs: dict[str, list[dict]]) -> dict:
    summary = {
        "analytic_linear_r_squared": {
            "channel_0_q1": 1.0,
            "channel_1_q2": 0.0,
        },
        "architectures": {},
    }
    for architecture, architecture_runs in runs.items():
        complete_runs = [
            run for run in architecture_runs if len(run["curve"]["steps"]) == 40
        ]
        architecture_summary = {
            "n_complete": len(complete_runs),
            "seeds": [run["seed"] for run in complete_runs],
            "channels": {},
        }
        for channel, label in CHANNEL_LABELS.items():
            values = np.asarray(
                [
                    run["curve"]["val_accuracies_per_bit"][channel][-1]
                    for run in complete_runs
                ],
                dtype=float,
            )
            architecture_summary["channels"][channel] = {
                "label": label,
                "values": values.tolist(),
                "mean": float(values.mean()) if len(values) else None,
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            }
        summary["architectures"][architecture] = architecture_summary
    return summary


def covariance_diagnostics(
    pole: float = 0.95, seed: int = 12345
) -> dict[str, float | list]:
    # A long simulation makes the finite-start transient negligible without
    # changing the training task seen by the networks.
    rng = np.random.RandomState(seed)
    n_trajectories, n_steps, discard = 20000, 120, 60
    x = rng.standard_normal((n_trajectories, n_steps))
    phi = np.stack([x, (x**2 - 1.0) / np.sqrt(2.0)], axis=-1)
    y = np.empty_like(phi)
    previous = np.zeros((n_trajectories, 2))
    scale = np.sqrt(1.0 - pole**2)
    for time_index in range(n_steps):
        previous = pole * previous + scale * phi[:, time_index, :]
        y[:, time_index, :] = previous

    flat_y = y[:, discard:, :].reshape(-1, 2)
    flat_x = x[:, discard:].reshape(-1)
    flat_phi2 = phi[:, discard:, 1].reshape(-1)
    target_covariance = np.cov(flat_y, rowvar=False)
    lag_one = [
        float(
            np.corrcoef(
                y[:, discard:-1, channel].reshape(-1),
                y[:, discard + 1 :, channel].reshape(-1),
            )[0, 1]
        )
        for channel in range(2)
    ]
    return {
        "pole_radius": pole,
        "theoretical_innovation_scale": float(scale),
        "target_covariance": target_covariance.tolist(),
        "target_lag_one_correlations": lag_one,
        "corr_x_y_q1_lag0": float(np.corrcoef(flat_x, flat_y[:, 0])[0, 1]),
        "corr_x_y_q2_lag0": float(np.corrcoef(flat_x, flat_y[:, 1])[0, 1]),
        "corr_phi2_y_q2_lag0": float(
            np.corrcoef(flat_phi2, flat_y[:, 1])[0, 1]
        ),
    }


def plot_curves(runs: dict[str, list[dict]], output_path: Path) -> None:
    architectures = [name for name in ("linear", "tanh") if name in runs]
    figure, axes = plt.subplots(1, len(architectures), figsize=(9.0, 3.7), sharey=True)
    if len(architectures) == 1:
        axes = [axes]

    for axis, architecture in zip(axes, architectures, strict=True):
        complete_runs = [
            run for run in runs[architecture] if len(run["curve"]["steps"]) == 40
        ]
        steps = np.asarray(complete_runs[0]["curve"]["steps"])
        for channel, label in CHANNEL_LABELS.items():
            values = np.asarray(
                [
                    run["curve"]["val_accuracies_per_bit"][channel]
                    for run in complete_runs
                ]
            )
            mean = values.mean(axis=0)
            standard_deviation = values.std(axis=0)
            axis.plot(steps, mean, color=COLORS[channel], label=label)
            axis.fill_between(
                steps,
                mean - standard_deviation,
                mean + standard_deviation,
                color=COLORS[channel],
                alpha=0.18,
                linewidth=0,
            )
        axis.axhline(0.0, color="0.65", linewidth=0.8, linestyle="--")
        axis.set_title(f"{architecture.capitalize()} RNN")
        axis.set_xlabel("optimization step")
        axis.set_ylim(-0.08, 1.04)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("validation $R^2$")
    axes[-1].legend(frameon=False, loc="lower right")
    figure.suptitle("Matched target pole ($r=0.95$), different input order")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    args = parser.parse_args()
    runs = load_runs(args.sweep_dir)
    if not runs:
        raise RuntimeError(f"No training curves found under {args.sweep_dir}")

    summary = final_statistics(runs)
    summary["covariance_diagnostics"] = covariance_diagnostics()
    output_json = args.sweep_dir / "proof_of_life_summary.json"
    with output_json.open("w") as handle:
        json.dump(summary, handle, indent=2)
    output_figure = args.sweep_dir / "proof_of_life_curves.png"
    plot_curves(runs, output_figure)
    print(json.dumps(summary, indent=2))
    print(f"Saved {output_json}")
    print(f"Saved {output_figure}")


if __name__ == "__main__":
    main()
