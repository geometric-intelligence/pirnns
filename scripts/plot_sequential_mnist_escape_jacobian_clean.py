#!/usr/bin/env python3
"""Clean overview and zoom figures for nonlinear escape versus origin stability."""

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
from matplotlib.lines import Line2D
import numpy as np
import torch


OPTIMAL_LINEAR_MSE = 0.03738672286272049

RUNS = {
    "ortho_g0p85_s1_b0p15_jacobian": (0.15, "#0072B2"),
    "ortho_g0p85_s1_b0p2_jacobian": (0.20, "#009E73"),
    "ortho_g0p85_s1_b0p3_jacobian": (0.30, "#E69F00"),
}


def load_loss(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    payload = json.loads((run_dir / "training_losses.json").read_text())
    latest = {
        int(step): float(loss)
        for step, loss in zip(payload["steps"], payload["val_losses"], strict=True)
    }
    steps = np.asarray(sorted(latest), dtype=int)
    return steps, np.asarray([latest[step] for step in steps])


def load_radius(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    payload = torch.load(
        run_dir / "spectral_trajectory.pt", map_location="cpu", weights_only=False
    )
    # Later validation-schedule stages restart the Trainer and emit a local
    # step-zero ``init`` record. Validation/final records retain cumulative steps.
    latest = {
        int(record["step"]): float(np.max(np.abs(record["eigvals_jacobian"])))
        for record in payload["records"]
        if record["tag"] != "init"
    }
    steps = np.asarray(sorted(latest), dtype=int)
    return steps, np.asarray([latest[step] for step in steps])


def first_step(steps: np.ndarray, values: np.ndarray, predicate) -> int:
    matches = np.flatnonzero(predicate(values))
    if not len(matches):
        raise RuntimeError("Expected event was not observed")
    return int(steps[matches[0]])


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def draw(
    curves: list[dict],
    output: Path,
    *,
    zoom: bool,
) -> None:
    figure, (loss_axis, radius_axis) = plt.subplots(
        2,
        1,
        figsize=(6.9, 5.5 if zoom else 5.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.10},
    )

    if zoom:
        x_transform = lambda values: np.asarray(values, dtype=float)
        x_ticks = np.asarray([200, 300, 400, 500, 600, 700, 800, 900, 1000])
        x_labels = [str(value) for value in x_ticks]
        x_limits = (180, 1030)
    else:
        x_transform = lambda values: np.log10(np.asarray(values, dtype=float) + 1.0)
        x_ticks_raw = np.asarray([0, 10, 50, 100, 200, 500, 1000, 3000])
        x_ticks = x_transform(x_ticks_raw)
        x_labels = [str(value) for value in x_ticks_raw]
        x_limits = (x_transform([0])[0], x_transform([3000])[0])

    for curve in curves:
        color = curve["color"]
        beta = curve["beta"]
        loss_axis.plot(
            x_transform(curve["loss_steps"]),
            curve["loss"],
            color=color,
            linewidth=2.0,
            label=fr"$\beta={beta:g}$",
        )
        radius_axis.plot(
            x_transform(curve["radius_steps"]),
            curve["radius"],
            color=color,
            linewidth=2.0,
        )

        escape_x = x_transform([curve["escape_step"]])[0]
        instability_x = x_transform([curve["instability_step"]])[0]
        escape_y = float(
            np.interp(curve["escape_step"], curve["loss_steps"], curve["loss"])
        )
        instability_y = float(
            np.interp(
                curve["instability_step"], curve["radius_steps"], curve["radius"]
            )
        )
        loss_axis.scatter(
            [escape_x], [escape_y], s=38, color=color, edgecolor="white",
            linewidth=0.9, zorder=6,
        )
        radius_axis.scatter(
            [instability_x], [instability_y], marker="D", s=34, color=color,
            edgecolor="white", linewidth=0.8, zorder=6,
        )
        if zoom:
            loss_axis.axvline(
                escape_x, color=color, linewidth=0.8,
                linestyle=(0, (2, 3)), alpha=0.48,
            )
            radius_axis.axvline(
                instability_x, color=color, linewidth=0.8,
                linestyle=(0, (2, 3)), alpha=0.48,
            )
            loss_axis.annotate(
                str(curve["escape_step"]), (escape_x, escape_y),
                xytext=(0, 8), textcoords="offset points", ha="center",
                color=color, fontsize=7.5,
            )
            radius_axis.annotate(
                str(curve["instability_step"]), (instability_x, instability_y),
                xytext=(0, -13), textcoords="offset points", ha="center",
                color=color, fontsize=7.5,
            )

    loss_axis.axhline(
        OPTIMAL_LINEAR_MSE,
        color="#CC79A7",
        linewidth=1.5,
        linestyle=(0, (6, 3)),
    )
    radius_axis.axhline(
        1.0,
        color="0.25",
        linewidth=1.25,
        linestyle=(0, (6, 3)),
    )

    loss_axis.set_yscale("log")
    loss_axis.set_ylabel("validation MSE")
    radius_axis.set_ylabel(r"origin spectral radius $\rho(J_0)$")
    radius_axis.set_xlabel("optimizer step")
    radius_axis.set_xticks(x_ticks, x_labels)
    radius_axis.set_xlim(*x_limits)
    if zoom:
        loss_axis.set_ylim(0.017, 0.061)
        radius_axis.set_ylim(0.885, 1.065)
    else:
        loss_axis.set_ylim(0.009, 1.15)
        radius_axis.set_ylim(0.872, 1.19)

    for axis in (loss_axis, radius_axis):
        axis.grid(axis="y", which="both", color="0.88", linewidth=0.55)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(length=3, width=0.7)

    beta_handles = [
        Line2D([0], [0], color=curve["color"], linewidth=2.0,
               label=fr"$\beta={curve['beta']:g}$")
        for curve in curves
    ]
    event_handles = [
        Line2D([0], [0], marker="o", color="0.35", linestyle="none",
               markerfacecolor="0.35", markersize=5.5,
               label="loss crosses linear optimum"),
        Line2D([0], [0], marker="D", color="0.35", linestyle="none",
               markerfacecolor="0.35", markersize=5,
               label=r"$\rho(J_0)$ crosses 1"),
    ]
    first_legend = loss_axis.legend(
        handles=beta_handles, frameon=False, ncol=3, loc="upper right",
        handlelength=2.3, columnspacing=1.4,
    )
    loss_axis.add_artist(first_legend)
    loss_axis.legend(
        handles=event_handles, frameon=False, ncol=2, loc="lower left",
        handletextpad=0.5, columnspacing=1.4,
    )

    loss_axis.text(
        x_limits[1], OPTIMAL_LINEAR_MSE * 1.06,
        "optimal linear MSE", color="#A65082", ha="right", va="bottom",
        fontsize=8,
    )
    radius_axis.text(
        x_limits[1], 1.004, r"$\rho(J_0)=1$", color="0.25",
        ha="right", va="bottom", fontsize=8,
    )
    title = (
        "Escape from the optimal-linear regime precedes origin instability"
        if zoom
        else "Nonlinear escape and origin stability during training"
    )
    figure.suptitle(title, y=0.995, fontsize=11)
    figure.align_ylabels([loss_axis, radius_axis])
    figure.savefig(output, bbox_inches="tight")
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    configure_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    curves = []
    for run_name, (beta, color) in RUNS.items():
        run_dir = args.run_dir / run_name / "seed_0"
        loss_steps, loss = load_loss(run_dir)
        radius_steps, radius = load_radius(run_dir)
        curves.append(
            {
                "beta": beta,
                "color": color,
                "loss_steps": loss_steps,
                "loss": loss,
                "radius_steps": radius_steps,
                "radius": radius,
                "escape_step": first_step(
                    loss_steps, loss, lambda values: values < OPTIMAL_LINEAR_MSE
                ),
                "instability_step": first_step(
                    radius_steps, radius, lambda values: values >= 1.0
                ),
            }
        )

    draw(curves, args.out_dir / "nonlinear_escape_origin_stability_overview.pdf", zoom=False)
    draw(curves, args.out_dir / "nonlinear_escape_origin_stability_zoom.pdf", zoom=True)
    print(args.out_dir)


if __name__ == "__main__":
    main()
