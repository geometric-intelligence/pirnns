#!/usr/bin/env python3
"""Build a first layout draft for redesigned Figure 1 panels A, B, and D.

Panel A shows a frozen representative sample from the three-channel signed
flip-flop task. Panel B shows the three nonzero diagonal entries of the
analytic target-input cross-covariance on the same horizontal span. Panel D
uses the MSE-trained nonlinear and matched-linear runs that underlie Figure 3.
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np


# Three evenly separated samples from Matplotlib's YlOrRd colormap, ordered
# from the shortest to the longest task timescale.
TASK_COLORS = ["#FEBA55", "#FC6430", "#CE0C22"]
DARK = "#252525"
MID = "#6B6B6B"
LIGHT = "#D9D9D9"
PALE = "#F1F1F1"


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "main-latex").is_dir() and (parent / "src").is_dir():
            return parent
    raise RuntimeError("Could not locate repository root")


def parse_args() -> argparse.Namespace:
    root = repo_root()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "output" / "pdf" / "figure1_panels_ABD_draft_v1.pdf",
    )
    parser.add_argument(
        "--preview",
        type=Path,
        default=root / "tmp" / "pdfs" / "figure1_redesign" / "figure1_panels_ABD_draft_v1.png",
    )
    parser.add_argument(
        "--svg-output",
        type=Path,
        default=root / "output" / "svg" / "figure1_panels_ABD_draft_v1.svg",
    )
    return parser.parse_args()


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.labelsize": 7.5,
            "axes.titlesize": 9,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.6,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def simulate_flip_flop(
    probabilities: np.ndarray,
    *,
    num_steps: int = 4000,
    seed: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate the forced-initial-cue signed flip-flop used in experiments."""
    rng = np.random.default_rng(seed)
    num_channels = len(probabilities)
    inputs = np.zeros((num_steps, num_channels), dtype=float)
    targets = np.zeros_like(inputs)

    # The finite-horizon experiments reveal each initial state with a cue at t=0.
    inputs[0] = rng.choice([-1.0, 1.0], size=num_channels)
    targets[0] = inputs[0]
    events = rng.random((num_steps - 1, num_channels)) < probabilities
    signs = rng.choice([-1.0, 1.0], size=(num_steps - 1, num_channels))
    inputs[1:] = events * signs
    for time in range(1, num_steps):
        targets[time] = targets[time - 1]
        active = events[time - 1]
        targets[time, active] = signs[time - 1, active]
    return inputs, targets


def clean_axis(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(direction="out", length=2.5, pad=2)


def panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.15,
        1.28,
        label,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        fontweight="bold",
    )


def build_figure(output: Path, preview: Path, svg_output: Path) -> None:
    root = repo_root()
    style()

    timescales = np.asarray([100, 200, 400], dtype=int)
    probabilities = 1.0 / timescales.astype(float)
    num_steps = 4000
    max_lag = 1000
    inputs, targets = simulate_flip_flop(probabilities, num_steps=num_steps)
    time = np.arange(num_steps)
    lags = np.arange(max_lag + 1)

    fig = plt.figure(figsize=(7.25, 5.35))
    outer = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.42, 1.0],
        left=0.12,
        right=0.975,
        bottom=0.10,
        top=0.935,
        wspace=0.30,
        hspace=0.49,
    )
    grid_a = outer[0, 0].subgridspec(3, 1, hspace=0.08)
    grid_b = outer[0, 1].subgridspec(
        3, 2, width_ratios=[0.76, 0.24], wspace=0.18, hspace=0.08
    )
    axes_a = [fig.add_subplot(grid_a[row, 0]) for row in range(3)]
    axes_b = [fig.add_subplot(grid_b[row, 0]) for row in range(3)]
    matrix_axis = fig.add_subplot(grid_b[0, 1])

    # Panel A: one representative draw from the actual three-channel process.
    for channel, (axis, tau, probability, color) in enumerate(
        zip(axes_a, timescales, probabilities, TASK_COLORS)
    ):
        axis.axhline(0, color=LIGHT, lw=0.6, zorder=0)
        axis.plot(
            time,
            inputs[:, channel],
            drawstyle="steps-post",
            color=DARK,
            lw=0.75,
            zorder=3,
        )
        axis.step(
            time,
            targets[:, channel],
            where="post",
            color=color,
            lw=1.35,
            ls=(0, (4.0, 2.2)),
            zorder=2,
        )
        axis.set_xlim(0, num_steps)
        axis.set_ylim(-1.18, 1.18)
        axis.set_yticks([-1, 0, 1])
        axis.set_ylabel(rf"$\tau={tau}$", rotation=0, ha="right", va="center", labelpad=8)
        axis.text(
            0.985,
            0.88,
            rf"$p={probability:g}$",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=6.3,
            color=MID,
        )
        clean_axis(axis)
        if channel < 2:
            axis.set_xticks([])
            axis.spines["bottom"].set_visible(False)
        else:
            axis.set_xlabel("Time (steps)")
            axis.xaxis.set_label_coords(0.43, -0.24)
            axis.set_xticks([0, 1000, 2000, 3000, 4000])

    axes_a[0].set_title(
        "Heterogeneous three-bit flip-flop task",
        loc="left",
        pad=16,
        fontweight="semibold",
    )
    panel_label(axes_a[0], "A")
    axes_a[0].legend(
        handles=[
            Line2D([], [], color=DARK, lw=0.9, label="Input"),
            Line2D([], [], color=MID, lw=1.35, ls=(0, (4.0, 2.2)), label="Target"),
        ],
        frameon=False,
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.24),
        handlelength=1.6,
        columnspacing=1.0,
        borderaxespad=0,
    )

    # Panel B: one nonzero diagonal C_yx trace per channel, aligned with A.
    for channel, (axis, tau, probability, color) in enumerate(
        zip(axes_b, timescales, probabilities, TASK_COLORS)
    ):
        covariance = probability * (1.0 - probability) ** lags
        normalized_kernel = covariance / probability
        axis.plot(lags, normalized_kernel, color=color, lw=1.7)
        axis.fill_between(
            lags, 0, normalized_kernel, color=color, alpha=0.10, linewidth=0
        )
        axis.axhline(0, color=LIGHT, lw=0.6, zorder=0)
        axis.set_xlim(0, max_lag)
        axis.set_ylim(0, 1.05)
        axis.set_yticks([0, 0.5, 1.0])
        axis.set_yticklabels(["0", "0.5", "1"])
        axis.text(
            0.96,
            0.84,
            rf"bit {channel + 1}: $[H_\ell^\star]_{{{channel + 1}{channel + 1}}}$",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=6.4,
            color=MID,
        )
        clean_axis(axis)
        if channel < 2:
            axis.set_xticks([])
            axis.spines["bottom"].set_visible(False)
        else:
            axis.set_xlabel(r"Lag $\ell$ (steps)")
            axis.xaxis.set_label_coords(0.57, -0.24)
            axis.set_xticks([0, 250, 500, 750, 1000])
    axes_b[1].set_ylabel("Normalized cross-covariance")
    axes_b[0].set_title(
        "Task statistics define timescales",
        loc="left",
        pad=16,
        fontweight="semibold",
    )
    panel_label(axes_b[0], "B")

    # Compact matrix view: for temporally white independent inputs, normalizing
    # by C_xx(0) gives the optimal linear impulse-response coefficients. The
    # lag-mean remains diagonal and increases with the task timescale.
    average_horizon = 400
    average_lags = np.arange(average_horizon + 1)
    lag_mean = np.diag(
        [
            np.mean((1.0 - probability) ** average_lags)
            for probability in probabilities
        ]
    )
    inset = matrix_axis
    inset.set_xlim(0, 3)
    inset.set_ylim(3, 0)
    inset.set_aspect("equal")
    for row in range(3):
        for column in range(3):
            diagonal = row == column
            face = TASK_COLORS[row] if diagonal else "#F7F7F7"
            inset.add_patch(
                Rectangle(
                    (column, row),
                    1,
                    1,
                    facecolor=face,
                    edgecolor="white",
                    lw=0.7,
                    alpha=0.88 if diagonal else 1.0,
                )
            )
            if diagonal:
                inset.text(
                    column + 0.5,
                    row + 0.5,
                    f"{lag_mean[row, column]:.2f}",
                    ha="center",
                    va="center",
                    color=DARK if row == 0 else "white",
                    fontsize=4.8,
                    fontweight="semibold",
                )
    inset.set_xticks([0.5, 1.5, 2.5], ["1", "2", "3"], fontsize=4.8)
    inset.set_yticks([0.5, 1.5, 2.5], ["1", "2", "3"], fontsize=4.8)
    inset.tick_params(length=0, pad=0.8)
    inset.set_title(
        r"mean $H_\ell^\star$" "\n" r"$0\leq\ell\leq400$",
        fontsize=4.8,
        pad=1.5,
        color=MID,
    )
    for spine in inset.spines.values():
        spine.set_visible(False)

    # Placeholder reserves the intended final footprint of the RNN schematic.
    axis_c = fig.add_subplot(outer[1, 0])
    axis_c.set_facecolor("#FAFAFA")
    for spine in axis_c.spines.values():
        spine.set_color(LIGHT)
        spine.set_linewidth(0.7)
    axis_c.set_xticks([])
    axis_c.set_yticks([])
    axis_c.text(
        0.5,
        0.52,
        "RNN realization schematic",
        transform=axis_c.transAxes,
        ha="center",
        va="center",
        fontsize=9,
        color=MID,
    )
    axis_c.text(
        0.5,
        0.40,
        "Panel C reserved for the next draft",
        transform=axis_c.transAxes,
        ha="center",
        va="center",
        fontsize=7,
        color="#999999",
    )
    axis_c.set_title("RNN realizes the linear predictor", loc="left", pad=10, fontweight="semibold")
    panel_label(axis_c, "C")

    # Panel D: real MSE trajectories for the representative tau=200 channel.
    results_root = root / "runs_data" / "figure3_mse_current"
    nonlinear = load_json(results_root / "data" / "rich_mse" / "training_losses.json")
    linear = load_json(results_root / "data" / "matched_linear" / "training_losses.json")
    baseline = load_json(results_root / "data" / "wiener_baseline.json")
    channel = 1
    nonlinear_steps = np.asarray(nonlinear["steps"], dtype=float)
    nonlinear_loss = np.asarray(nonlinear["val_losses_per_bit"][f"channel_{channel}"], dtype=float)
    linear_steps = np.asarray(linear["steps"], dtype=float)
    linear_loss = np.asarray(linear["val_losses_per_bit"][f"channel_{channel}"], dtype=float)
    optimal_linear = float(baseline["finite_horizon_mse_per_channel"][channel])

    axis_d = fig.add_subplot(outer[1, 1])
    axis_d.plot(
        nonlinear_steps,
        nonlinear_loss,
        color=TASK_COLORS[channel],
        lw=1.8,
        label="Nonlinear RNN",
    )
    axis_d.plot(
        linear_steps,
        linear_loss,
        color=DARK,
        lw=1.2,
        ls=(0, (5, 2.5)),
        label="Linear RNN",
    )
    axis_d.axhline(
        optimal_linear,
        color=TASK_COLORS[channel],
        lw=1.05,
        ls=(0, (1.2, 2.0)),
        label="Optimal linear loss",
    )
    branch_data = load_json(
        results_root
        / "data"
        / "rich_mse"
        / "analysis"
        / "continuous_mode_branches"
        / "branches.json"
    )
    instability_step = float(branch_data["anchors"][str(channel)]["step"])
    axis_d.axvline(
        instability_step,
        color=TASK_COLORS[channel],
        lw=1.0,
        ls=(0, (3.0, 2.2)),
        alpha=0.9,
    )
    axis_d.text(
        instability_step * 0.97,
        0.34,
        "mode instability",
        rotation=90,
        ha="right",
        va="center",
        fontsize=6.0,
        color=TASK_COLORS[channel],
    )
    below = nonlinear_loss < optimal_linear
    axis_d.fill_between(
        nonlinear_steps,
        nonlinear_loss,
        optimal_linear,
        where=below,
        color=TASK_COLORS[channel],
        alpha=0.10,
        interpolate=True,
        linewidth=0,
    )
    axis_d.annotate(
        "below linear optimum",
        xy=(2350, np.interp(2350, nonlinear_steps, nonlinear_loss)),
        xytext=(470, 0.23),
        color=TASK_COLORS[channel],
        fontsize=6.7,
        arrowprops=dict(arrowstyle="->", color=TASK_COLORS[channel], lw=0.8),
    )
    axis_d.set_xscale("log")
    axis_d.set_xlim(9, 4300)
    axis_d.set_ylim(0, 1.02)
    axis_d.set_xlabel("Optimization step")
    axis_d.set_ylabel("Validation MSE")
    axis_d.set_title(
        "Learning relative to the linear optimum",
        loc="left",
        pad=10,
        fontweight="semibold",
    )
    clean_axis(axis_d)
    axis_d.text(
        0.02,
        0.95,
        r"$\tau=200$ channel",
        transform=axis_d.transAxes,
        ha="left",
        va="top",
        fontsize=6.8,
        color=MID,
    )
    axis_d.legend(frameon=False, loc="upper right", handlelength=2.3)
    panel_label(axis_d, "D")

    fig.text(
        0.5,
        0.025,
        "Draft layout: Panels A and B share row alignment; Panel D uses the MSE runs underlying Figure 3.",
        ha="center",
        va="bottom",
        fontsize=6.2,
        color="#888888",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    preview.parent.mkdir(parents=True, exist_ok=True)
    svg_output.parent.mkdir(parents=True, exist_ok=True)
    # Preserve the intended 7.25-inch manuscript-width canvas. Tight bounding
    # boxes would expand the page around long draft titles and shrink all text
    # when the panel is included at \textwidth.
    fig.savefig(output, facecolor="white")
    fig.savefig(svg_output, facecolor="white")
    fig.savefig(preview, dpi=350, facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    build_figure(args.output, args.preview, args.svg_output)


if __name__ == "__main__":
    main()
