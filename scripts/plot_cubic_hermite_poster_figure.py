#!/usr/bin/env python3
"""Create the poster figure comparing small- and large-init tanh networks."""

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
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np


CONDITIONS = (
    ("tanh_s0p03", r"Small initialization ($s=0.03$)"),
    ("tanh_s3p0", r"Large initialization ($s=3$)"),
)
SEEDS = (0, 1, 2)

H1_COLOR = "#4477AA"
H3_COLOR = "#CC6677"
LOSS_COLOR = "#228833"
REFERENCE_COLOR = "#666666"
GRID_COLOR = "#D9D9D9"

ZERO_PREDICTOR_MSE = 15.0
BEST_AFFINE_MSE = 6.0


@dataclass(frozen=True)
class PooledTrajectory:
    steps: np.ndarray
    progress_mean: np.ndarray
    progress_sd: np.ndarray
    loss_mean: np.ndarray
    loss_sd: np.ndarray


def coefficient_progress(values: np.ndarray, target: float) -> np.ndarray:
    """Return fractional progress from the initial coefficient to its target."""
    denominator = abs(float(values[0]) - target)
    if denominator < 1e-12:
        denominator = max(abs(target), 1.0)
    return 1.0 - np.abs(values - target) / denominator


def load_and_pool(result_root: Path, condition: str) -> PooledTrajectory:
    progress_by_seed = []
    loss_by_seed = []
    reference_steps: np.ndarray | None = None

    for seed in SEEDS:
        path = (
            result_root
            / condition
            / "cubic_mixture"
            / f"seed_{seed}"
            / "trajectory.npz"
        )
        if not path.exists():
            raise FileNotFoundError(f"Missing trajectory: {path}")
        with np.load(path) as payload:
            steps = payload["steps"].astype(int)
            coefficients = payload["b_coefficients"]
            targets = payload["target_b_coefficients"]
            loss = payload["train_mse_quadrature"]

        if reference_steps is None:
            reference_steps = steps
        elif not np.array_equal(steps, reference_steps):
            raise ValueError(f"Checkpoint steps differ across seeds for {condition}")

        progress_by_seed.append(
            np.stack(
                [
                    coefficient_progress(coefficients[:, 1], float(targets[1])),
                    coefficient_progress(coefficients[:, 3], float(targets[3])),
                ],
                axis=0,
            )
        )
        loss_by_seed.append(loss)

    if reference_steps is None:
        raise RuntimeError(f"No trajectories found for {condition}")

    # Step zero cannot be displayed on a logarithmic x-axis.
    positive = reference_steps > 0
    progress = np.stack(progress_by_seed, axis=0)[:, :, positive]
    losses = np.stack(loss_by_seed, axis=0)[:, positive]
    return PooledTrajectory(
        steps=reference_steps[positive],
        progress_mean=progress.mean(axis=0),
        progress_sd=progress.std(axis=0, ddof=1),
        loss_mean=losses.mean(axis=0),
        loss_sd=losses.std(axis=0, ddof=1),
    )


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.labelcolor": "#222222",
            "axes.labelsize": 12,
            "axes.titlesize": 14,
            "axes.titleweight": "semibold",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 11,
            "legend.fontsize": 10.5,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def style_axis(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color=GRID_COLOR, linewidth=0.7, alpha=0.75)
    axis.tick_params(which="both", direction="out", length=4, width=0.8)
    axis.tick_params(which="minor", length=2.5)


def configure_log_x(axis: plt.Axes) -> None:
    ticks = np.asarray([5, 10, 30, 100, 300, 1000, 3000, 5000])
    axis.set_xscale("log")
    axis.set_xlim(5, 5000)
    axis.xaxis.set_major_locator(FixedLocator(ticks))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.xaxis.set_minor_formatter(NullFormatter())


def plot_progress(axis: plt.Axes, pooled: PooledTrajectory) -> None:
    for order_index, color, linestyle in (
        (0, H1_COLOR, "-"),
        (1, H3_COLOR, (0, (5, 2.5))),
    ):
        mean = pooled.progress_mean[order_index]
        sd = pooled.progress_sd[order_index]
        axis.fill_between(
            pooled.steps,
            mean - sd,
            mean + sd,
            color=color,
            alpha=0.16,
            linewidth=0,
        )
        axis.plot(
            pooled.steps,
            mean,
            color=color,
            linestyle=linestyle,
            linewidth=2.5,
        )

    axis.axhline(1.0, color=REFERENCE_COLOR, linestyle=(0, (1.5, 2.5)), linewidth=1.2)
    axis.set_ylim(-0.35, 1.10)
    axis.set_yticks([-0.25, 0.0, 0.25, 0.5, 0.75, 1.0])
    axis.set_ylabel("Coefficient progress")


def plot_loss(axis: plt.Axes, pooled: PooledTrajectory) -> None:
    lower = np.maximum(pooled.loss_mean - pooled.loss_sd, 0.0)
    upper = pooled.loss_mean + pooled.loss_sd
    axis.fill_between(
        pooled.steps,
        lower,
        upper,
        color=LOSS_COLOR,
        alpha=0.16,
        linewidth=0,
    )
    axis.plot(pooled.steps, pooled.loss_mean, color=LOSS_COLOR, linewidth=2.5)
    axis.axhline(
        ZERO_PREDICTOR_MSE,
        color=REFERENCE_COLOR,
        linestyle=(0, (1.5, 2.5)),
        linewidth=1.35,
    )
    axis.axhline(
        BEST_AFFINE_MSE,
        color=REFERENCE_COLOR,
        linestyle=(0, (5, 3)),
        linewidth=1.35,
    )
    axis.text(
        0.985,
        ZERO_PREDICTOR_MSE + 0.25,
        "zero predictor",
        transform=axis.get_yaxis_transform(),
        color=REFERENCE_COLOR,
        fontsize=9.5,
        ha="right",
        va="bottom",
    )
    axis.text(
        0.985,
        BEST_AFFINE_MSE + 0.25,
        "best affine",
        transform=axis.get_yaxis_transform(),
        color=REFERENCE_COLOR,
        fontsize=9.5,
        ha="right",
        va="bottom",
    )
    axis.set_ylim(0, 16)
    axis.set_yticks([0, 3, 6, 9, 12, 15])
    axis.set_ylabel("Population MSE")
    axis.set_xlabel("Optimizer step")


def make_figure(result_root: Path, output_stem: Path) -> None:
    configure_style()
    pooled = {
        condition: load_and_pool(result_root, condition)
        for condition, _ in CONDITIONS
    }

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(12.8, 7.8),
        sharex="col",
        sharey="row",
        gridspec_kw={"hspace": 0.18, "wspace": 0.16},
    )

    for column, (condition, title) in enumerate(CONDITIONS):
        axes[0, column].set_title(title, pad=12)
        plot_progress(axes[0, column], pooled[condition])
        plot_loss(axes[1, column], pooled[condition])
        for row in range(2):
            configure_log_x(axes[row, column])
            style_axis(axes[row, column])

    # Shared axes make repeated right-column labels unnecessary.
    axes[0, 1].set_ylabel("")
    axes[1, 1].set_ylabel("")

    progress_handles = [
        Line2D([0], [0], color=H1_COLOR, linewidth=2.5, label=r"$H_1$ progress"),
        Line2D(
            [0],
            [0],
            color=H3_COLOR,
            linewidth=2.5,
            linestyle=(0, (5, 2.5)),
            label=r"$H_3$ progress",
        ),
        Line2D(
            [0],
            [0],
            color=REFERENCE_COLOR,
            linewidth=1.2,
            linestyle=(0, (1.5, 2.5)),
            label="target",
        ),
    ]
    axes[0, 0].legend(
        handles=progress_handles,
        loc="lower right",
        ncol=3,
        frameon=False,
        handlelength=2.6,
        columnspacing=1.25,
        borderaxespad=0.3,
    )

    for label, axis in zip("ABCD", axes.ravel(), strict=True):
        axis.text(
            -0.13,
            1.05,
            label,
            transform=axis.transAxes,
            fontsize=14,
            fontweight="bold",
            ha="left",
            va="top",
        )

    figure.suptitle(
        "Hermite learning dynamics in tanh networks",
        fontsize=18,
        fontweight="semibold",
        y=0.985,
    )
    figure.text(
        0.5,
        0.935,
        "Learned biases  ·  mean ± 1 SD across 3 seeds  ·  identical training settings",
        ha="center",
        va="top",
        fontsize=11,
        color="#555555",
    )
    figure.subplots_adjust(left=0.09, right=0.985, bottom=0.105, top=0.865)

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), dpi=400, facecolor="white")
    figure.savefig(output_stem.with_suffix(".pdf"), facecolor="white")
    figure.savefig(output_stem.with_suffix(".svg"), facecolor="white")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result-root",
        type=Path,
        required=True,
        help="Root containing tanh_s0p03 and tanh_s3p0 condition directories.",
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        required=True,
        help="Output path without an extension; PNG, PDF, and SVG are written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    make_figure(args.result_root, args.output_stem)


if __name__ == "__main__":
    main()
