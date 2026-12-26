#!/usr/bin/env python3
"""Build the paper-ready working draft of Figure 2.

The figure uses one matched MSE-trained linear RNN throughout:

* A: per-output validation MSE;
* B: final residue-coupled modes tracked backward through training;
* C: the full recurrent spectrum with a near-real-axis inset.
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
import numpy as np


TASK_COLORS = tuple(
    plt.get_cmap("YlOrRd")(value) for value in (0.38, 0.62, 0.86)
)
GRAY = "#777777"
LIGHT_GRAY = "#C8C8C8"
DARK = "#222222"
TASK_TIMESCALES = (100, 200, 400)


def parse_args() -> argparse.Namespace:
    figure_root = Path(__file__).resolve().parents[1]
    workspace_root = Path(__file__).resolve().parents[5]
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=figure_root)
    parser.add_argument(
        "--output",
        type=Path,
        default=workspace_root / "output" / "pdf" / "figure2_paper_draft.pdf",
    )
    parser.add_argument(
        "--preview",
        type=Path,
        default=(
            workspace_root
            / "tmp"
            / "pdfs"
            / "figure2_paper_draft"
            / "figure2_paper_draft.png"
        ),
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.5,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "legend.fontsize": 7.1,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.transparent": True,
        }
    )


def simplify_axis(axis: plt.Axes, grid: bool = True) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    if grid:
        axis.grid(axis="y", color="#ECECEC", linewidth=0.6, zorder=0)
    axis.set_axisbelow(True)


def panel_label(axis: plt.Axes, label: str, x: float = -0.15, y: float = 1.10) -> None:
    axis.text(
        x,
        y,
        label,
        transform=axis.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="top",
    )


def plot_loss(axis: plt.Axes, training: dict) -> None:
    steps = np.asarray(training["steps"], dtype=float)
    for index, (timescale, color) in enumerate(zip(TASK_TIMESCALES, TASK_COLORS)):
        loss = np.asarray(
            training["val_losses_per_bit"][f"channel_{index}"], dtype=float
        )
        axis.plot(
            steps,
            loss,
            color=color,
            linewidth=1.55,
            label=rf"$\tau_{{\mathrm{{task}}}}={timescale}$",
            zorder=3,
        )

    axis.set_xscale("log")
    axis.set(
        xlim=(10, 4000),
        ylim=(0.40, 1.01),
        xlabel="Optimization step",
        ylabel="Validation MSE",
        title="Prediction error decreases sequentially",
    )
    axis.set_xticks([10, 100, 1000, 4000], labels=["10", "100", "1000", "4000"])
    axis.set_yticks([0.4, 0.6, 0.8, 1.0])
    simplify_axis(axis)
    axis.legend(
        loc="upper right",
        frameon=False,
        handlelength=2.0,
        borderaxespad=0.35,
    )
    panel_label(axis, "A")


def tracked_records(mode_data: dict) -> list[np.ndarray]:
    records: list[np.ndarray] = []
    for mode in mode_data["tracked_modes"]:
        records.append(
            np.asarray(
                [
                    [
                        row["step"],
                        row["eigenvalue_real"],
                        row["eigenvalue_imag"],
                        row["decay_timescale_steps"],
                    ]
                    for row in mode["records"]
                ],
                dtype=float,
            )
        )
    return records


def plot_mode_timescales(axis: plt.Axes, mode_data: dict) -> None:
    for target, color, records in zip(
        TASK_TIMESCALES, TASK_COLORS, tracked_records(mode_data)
    ):
        axis.axhline(
            target,
            color=color,
            linewidth=0.8,
            linestyle=(0, (2, 2)),
            alpha=0.80,
            zorder=1,
        )
        positive_steps = records[:, 0] > 0
        axis.plot(
            records[positive_steps, 0],
            records[positive_steps, 3],
            color=color,
            linewidth=1.55,
            zorder=3,
        )

    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set(
        xlim=(50, 4000),
        ylim=(8, 700),
        xlabel="Optimization step",
        ylabel="Mode decay timescale (steps)",
        title="Task-aligned timescales emerge",
    )
    axis.set_xticks([50, 100, 1000, 4000], labels=["50", "100", "1000", "4000"])
    axis.set_yticks([10, 30, 100, 300])
    axis.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    simplify_axis(axis)
    panel_label(axis, "B", x=-0.06)


def spectrum_arrays(mode_data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = mode_data["bulk_eigenvalues"]
    steps = np.asarray([row["step"] for row in rows], dtype=float)
    spectra = np.asarray([row["eigenvalues"] for row in rows], dtype=float)
    return steps, spectra[:, :, 0], spectra[:, :, 1]


def draw_spectrum(
    axis: plt.Axes,
    mode_data: dict,
    *,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    show_labels: bool,
    point_size: float,
) -> None:
    _, real, imag = spectrum_arrays(mode_data)
    n_checkpoints = real.shape[0]

    if n_checkpoints > 2:
        axis.scatter(
            real[1:-1].ravel(),
            imag[1:-1].ravel(),
            s=point_size,
            color=LIGHT_GRAY,
            alpha=0.045,
            linewidths=0,
            rasterized=True,
            zorder=1,
        )
    axis.scatter(
        real[0],
        imag[0],
        s=point_size * 1.2,
        facecolors="none",
        edgecolors=GRAY,
        alpha=0.32,
        linewidths=0.32,
        rasterized=True,
        zorder=2,
    )
    axis.scatter(
        real[-1],
        imag[-1],
        s=point_size * 1.15,
        color=DARK,
        alpha=0.25,
        linewidths=0,
        rasterized=True,
        zorder=2,
    )

    for target, color, records in zip(
        TASK_TIMESCALES, TASK_COLORS, tracked_records(mode_data)
    ):
        axis.plot(
            records[:, 1],
            records[:, 2],
            color=color,
            linewidth=1.45,
            zorder=4,
        )
        axis.scatter(
            records[0, 1],
            records[0, 2],
            s=23,
            marker="o",
            facecolor="white",
            edgecolor=color,
            linewidth=1.0,
            zorder=5,
        )
        axis.scatter(
            records[-1, 1],
            records[-1, 2],
            s=26,
            marker="D",
            color=color,
            edgecolor="white",
            linewidth=0.35,
            zorder=6,
        )
        task_pole = np.exp(-1.0 / target)
        axis.scatter(
            task_pole,
            0.0,
            s=28,
            marker="x",
            color=color,
            linewidth=1.1,
            zorder=6,
        )

    axis.axvline(1.0, color=GRAY, linewidth=0.75, linestyle=(0, (3, 2)), zorder=0)
    axis.axhline(0.0, color="#E5E5E5", linewidth=0.55, zorder=0)
    axis.set_xlim(*xlim)
    axis.set_ylim(*ylim)
    axis.ticklabel_format(axis="both", style="plain", useOffset=False)
    if show_labels:
        axis.set_xlabel(r"$\mathrm{Re}(\lambda)$")
        axis.set_ylabel(r"$\mathrm{Im}(\lambda)$")
    axis.grid(False)


def plot_spectrum_panel(axis: plt.Axes, mode_data: dict) -> None:
    draw_spectrum(
        axis,
        mode_data,
        xlim=(0.889, 1.002),
        ylim=(-0.0047, 0.0047),
        show_labels=True,
        point_size=4.2,
    )
    axis.set_title("Tracked modes separate from the spectral bulk")
    panel_label(axis, "C", x=-0.075, y=1.08)

    bulk_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            markersize=4.0,
            linestyle="none",
            markerfacecolor="none",
            markeredgecolor=GRAY,
            markeredgewidth=0.7,
            label="initial bulk",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            markersize=4.0,
            linestyle="none",
            markerfacecolor=DARK,
            markeredgecolor="none",
            alpha=0.35,
            label="final bulk",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="D",
            markersize=4.3,
            linestyle="none",
            markerfacecolor=GRAY,
            markeredgecolor="white",
            markeredgewidth=0.3,
            label="tracked final mode",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="x",
            markersize=5.0,
            linestyle="none",
            color=GRAY,
            label="task pole",
        ),
    ]
    axis.legend(
        handles=bulk_handles,
        loc="lower left",
        frameon=False,
        ncol=2,
        columnspacing=0.9,
        handletextpad=0.35,
        borderaxespad=0.4,
        fontsize=6.8,
    )


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    preview = args.preview.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    preview.parent.mkdir(parents=True, exist_ok=True)

    training = load_json(root / "data" / "mse_linear_training_losses.json")
    mode_data = load_json(root / "data" / "mse_linear_mode_trajectories.json")

    apply_style()
    figure = plt.figure(figsize=(7.15, 5.35))
    grid = figure.add_gridspec(
        2,
        2,
        height_ratios=(0.86, 1.18),
        left=0.085,
        right=0.985,
        bottom=0.095,
        top=0.925,
        wspace=0.34,
        hspace=0.52,
    )
    axis_a = figure.add_subplot(grid[0, 0])
    axis_b = figure.add_subplot(grid[0, 1])
    axis_c = figure.add_subplot(grid[1, :])

    plot_loss(axis_a, training)
    plot_mode_timescales(axis_b, mode_data)
    plot_spectrum_panel(axis_c, mode_data)
    figure.savefig(output, bbox_inches="tight")
    figure.savefig(preview, dpi=350, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(output)
    print(preview)


if __name__ == "__main__":
    main()
