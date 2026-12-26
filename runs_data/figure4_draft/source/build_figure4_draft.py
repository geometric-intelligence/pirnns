#!/usr/bin/env python3
"""Build the first paper-style Figure 4 draft from completed experiments."""

from __future__ import annotations

# Resolve this checkout before any environment-installed package.
from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '__notebook__.py')).resolve()
_layout_root = next((p for p in _layout_file.parents if (p / 'pyproject.toml').is_file()), None)
if _layout_root is not None:
    _layout_sys.path.insert(0, str(_layout_root))
    _layout_sys.path.insert(0, str(_layout_root / 'src'))


import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


HERE = Path(__file__).resolve()
DRAFT = HERE.parents[1]
RESULTS = HERE.parents[2]
EXPLORATION = RESULTS / "figure4_exploration"
STAR_DATA = EXPLORATION / "data" / "filtered_cubic_s05_8k"
CONDITIONS_CSV = EXPLORATION / "data" / "corrected_conditions.csv"
RUNS_CSV = EXPLORATION / "data" / "corrected_runs.csv"
OUT = DRAFT / "plots"

COLORS = {
    "he1": "#E68632",
    "he3": "#C85B6B",
    "loss": "#287D46",
    "zero": "#686868",
    "linear": "#287D9B",
    "minimum": "#6F4A8E",
    "success": "#079E77",
    "trap": "#D95F02",
    "other": "#C77AAF",
    "failed": "#8A8A8A",
    "grid": "#DADADA",
    "ink": "#202020",
}


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.4,
            "axes.labelsize": 7.7,
            "axes.titlesize": 8.3,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 6.7,
            "legend.fontsize": 6.7,
            "axes.linewidth": 0.65,
            "lines.linewidth": 1.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_letter(ax: plt.Axes, letter: str, x: float = -0.11, y: float = 1.06) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        ha="left",
    )


def load_star() -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
    run_path = STAR_DATA / "init0.5_beta0.5" / "seed_2" / "training_losses.json"
    with run_path.open() as handle:
        run = json.load(handle)
    with (STAR_DATA / "reference_losses.json").open() as handle:
        refs = json.load(handle)
    gram = np.asarray(refs["component_gram_matrix"], dtype=float)
    raw = np.asarray(
        [
            run["val_component_recoveries"]["order_1"],
            run["val_component_recoveries"]["order_3"],
        ],
        dtype=float,
    )
    demixed = np.linalg.solve(gram, np.diag(gram)[:, None] * raw)
    return (
        np.asarray(run["steps"], dtype=float),
        {
            "he1": demixed[0],
            "he3": demixed[1],
            "loss": np.asarray(run["val_losses"], dtype=float),
        },
        refs,
    )


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def task_schematic(ax: plt.Axes) -> None:
    ax.set_axis_off()
    panel_letter(ax, "A", x=-0.08, y=1.04)
    ax.set_title(r"Filtered $x^3$ separates functional orders", pad=5, fontweight="bold")

    ax.text(0.02, 0.91, r"$x_t\overset{\mathrm{iid}}{\sim}\mathcal{N}(0,1)$", fontsize=8.5)
    ax.text(
        0.02,
        0.79,
        r"$x_t^3/\sqrt{15}=\sqrt{3/5}\,\phi_1(x_t)+\sqrt{2/5}\,\phi_3(x_t)$",
        fontsize=8.1,
    )

    ax.text(0.04, 0.66, r"shared pole $\rho=.9$; task timescale $\tau=9.5$ steps", fontsize=7.0, fontweight="bold")

    branch_x = 0.04
    box_w, box_h = 0.88, 0.18
    boxes = [
        (0.40, COLORS["he1"], r"linear branch", r"$\phi_1(x)=x$", r"energy $=0.6$"),
        (0.15, COLORS["he3"], r"nonlinear branch", r"$\phi_3(x)=(x^3-3x)/\sqrt{6}$", r"energy $=0.4$"),
    ]
    for y, color, title, formula, energy in boxes:
        patch = FancyBboxPatch(
            (branch_x, y),
            box_w,
            box_h,
            boxstyle="round,pad=0.014,rounding_size=0.02",
            edgecolor=color,
            facecolor=mcolors.to_rgba(color, 0.08),
            linewidth=1.2,
        )
        ax.add_patch(patch)
        ax.text(branch_x + 0.03, y + 0.128, title, color=color, fontweight="bold")
        ax.text(branch_x + 0.03, y + 0.075, formula + ";  " + energy, fontsize=6.9)
        ax.text(
            branch_x + 0.03,
            y + 0.025,
            r"$z_t^{(q)}=.9z_{t-1}^{(q)}+\sqrt{1-.9^2}\,\phi_q(x_t)$",
            ha="left",
            va="bottom",
            fontsize=6.6,
        )
    ax.text(
        0.02,
        0.01,
        r"$y_t=\sqrt{3/5}\,z_t^{(1)}+\sqrt{2/5}\,z_t^{(3)}$"
        "\n"
        r"best linear predictor: $\widehat y_t^{\mathrm{lin}}=\sqrt{3/5}\,z_t^{(1)}$; "
        r"population MSE $=0.4$",
        fontsize=7.3,
        linespacing=1.45,
        va="bottom",
    )


def setup_training_x(ax: plt.Axes) -> None:
    ax.set_xscale("symlog", linthresh=50, linscale=1.0)
    ax.set_xlim(0, 8000)
    ticks = [0, 10, 20, 50, 100, 300, 1000, 3000, 8000]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0", "10", "20", "50", "100", "300", "1k", "3k", "8k"])


def star_trajectory(top: plt.Axes, bottom: plt.Axes) -> None:
    steps, values, refs = load_star()
    panel_letter(top, "B", x=-0.13, y=1.15)
    top.set_title(
        r"Seed 2 passes through the optimal linear predictor",
        pad=8,
        fontweight="bold",
        fontsize=7.9,
    )
    top.text(0.98, 0.965, r"$s=.5,\ \beta=.5$", transform=top.transAxes, ha="right", va="top", fontsize=6.5)
    top.plot(steps, values["he1"], color=COLORS["he1"], label=r"$\mathrm{He}_1$", zorder=3)
    top.plot(steps, values["he3"], color=COLORS["he3"], label=r"$\mathrm{He}_3$", zorder=3)
    top.axhline(1, color=COLORS["zero"], lw=0.75, ls=(0, (2, 2)))
    top.set_ylabel("Component\ncoefficient")
    top.set_ylim(-0.12, 1.18)
    top.legend(frameon=False, loc="center left", ncol=2, handlelength=2.2)

    bottom.plot(steps, values["loss"], color=COLORS["loss"], zorder=3)
    bottom.axhline(refs["zero"], color=COLORS["zero"], lw=0.9, ls=(0, (2, 2)))
    bottom.axhline(refs["through_he1"], color=COLORS["linear"], lw=1.0, ls=(0, (5, 3)))
    bottom.axhline(0, color=COLORS["minimum"], lw=0.9, ls=(0, (1, 3)))
    bottom.text(0.012, 0.93, "zero predictor", color=COLORS["zero"], transform=bottom.transAxes, fontsize=6.2)
    bottom.text(0.41, 0.38, "optimal linear", color=COLORS["linear"], transform=bottom.transAxes, fontsize=6.2)
    bottom.text(0.80, 0.035, "minimum = 0", color=COLORS["minimum"], transform=bottom.transAxes, fontsize=6.2)
    bottom.set_ylim(-0.035, 1.06)
    bottom.set_ylabel("Validation MSE")
    bottom.set_xlabel("Optimizer step (symmetric-log scale)")

    for ax in (top, bottom):
        setup_training_x(ax)
        ax.grid(axis="y", color=COLORS["grid"], lw=0.55, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)

    top.annotate(
        "linear component acquired",
        xy=(20, 0.88),
        xytext=(70, 0.58),
        arrowprops=dict(arrowstyle="->", lw=0.8, color=COLORS["he1"]),
        color=COLORS["he1"],
        fontsize=6.3,
    )
    top.annotate(
        "cubic component acquired",
        xy=(5100, 0.62),
        xytext=(220, 0.26),
        arrowprops=dict(arrowstyle="->", lw=0.8, color=COLORS["he3"]),
        color=COLORS["he3"],
        fontsize=6.3,
    )


def condition_matrix(rows: list[dict], field: str) -> tuple[np.ndarray, list[float], list[float]]:
    scales = [0.03, 0.1, 0.3, 1.0, 3.0]
    betas = [0.0, 0.25, 0.5, 1.0, 2.0]
    lookup = {(float(row["init_scale"]), float(row["beta"])): row for row in rows}
    matrix = np.asarray(
        [[float(lookup[(scale, beta)][field]) for scale in scales] for beta in betas],
        dtype=float,
    )
    return matrix, scales, betas


def draw_heatmap(ax: plt.Axes, matrix: np.ndarray, scales: list[float], betas: list[float], *, title: str, cmap: str) -> None:
    ax.imshow(matrix, origin="lower", aspect="auto", vmin=0, vmax=1, cmap=cmap)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            text_color = "white" if value >= 0.64 else COLORS["ink"]
            ax.text(col, row, f"{value:.2f}", ha="center", va="center", color=text_color, fontsize=6.2)
    ax.set_xticks(range(len(scales)), [".03", ".1", ".3", "1", "3"])
    ax.set_yticks(range(len(betas)), ["0", ".25", ".5", "1", "2"])
    ax.set_title(title, pad=4)
    ax.set_xlabel(r"Initialization scale $s$")
    ax.tick_params(length=2)


def regime_maps(left: plt.Axes, right: plt.Axes) -> None:
    rows = load_csv(CONDITIONS_CSV)
    success, scales, betas = condition_matrix(rows, "success_fraction")
    trap, _, _ = condition_matrix(rows, "trap_fraction")
    panel_letter(left, "C", x=-0.30, y=1.20)
    draw_heatmap(left, success, scales, betas, title="Linear-first\nfraction", cmap="YlGn")
    draw_heatmap(right, trap, scales, betas, title="Linear-trap\nfraction", cmap="Oranges")
    left.set_ylabel(r"Nonlinearity scale $\beta$")
    right.set_yticklabels([])
    left.text(
        0.0,
        1.14,
        r"Learning regimes across $s$ and $\beta$",
        transform=left.transAxes,
        fontsize=8.3,
        fontweight="bold",
    )
    left.text(
        0.0,
        -0.28,
        "cell values: fraction of 3 pilot seeds",
        transform=left.transAxes,
        color=COLORS["zero"],
        fontsize=6.2,
    )


def outcome_grid(ax: plt.Axes) -> None:
    rows = load_csv(RUNS_CSV)
    scales = [0.03, 0.1, 0.3, 1.0, 3.0]
    betas = [0.0, 0.25, 0.5, 1.0, 2.0]
    scale_i = {value: i for i, value in enumerate(scales)}
    beta_i = {value: i for i, value in enumerate(betas)}
    outcome_color = {
        "successful linear-first": COLORS["success"],
        "linear trap": COLORS["trap"],
        "other/partial": COLORS["other"],
        "failed": COLORS["failed"],
    }
    for row in rows:
        x = scale_i[float(row["init_scale"])] + (int(row["seed"]) - 1) * 0.19
        y = beta_i[float(row["beta"])]
        ax.scatter(
            x,
            y,
            s=25,
            marker="s",
            color=outcome_color[row["outcome"]],
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )
    ax.set_xlim(-0.48, 4.48)
    ax.set_ylim(-0.48, 4.48)
    ax.set_xticks(range(5), [".03", ".1", ".3", "1", "3"])
    ax.set_yticks(range(5), ["0", ".25", ".5", "1", "2"])
    ax.set_xlabel(r"Initialization scale $s$")
    ax.set_ylabel(r"Nonlinearity scale $\beta$")
    ax.set_title("The regime boundary is stochastic", pad=5, fontweight="bold")
    panel_letter(ax, "D", x=-0.18, y=1.08)
    ax.grid(color=COLORS["grid"], lw=0.5, zorder=0)
    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=color, markeredgecolor="none", markersize=5, label=label)
        for label, color in [
            ("linear-first", COLORS["success"]),
            ("linear trap", COLORS["trap"]),
            ("other/partial", COLORS["other"]),
            ("failed", COLORS["failed"]),
        ]
    ]
    ax.legend(handles=handles, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.22), columnspacing=0.55, handletextpad=0.18, fontsize=5.8)
    ax.text(
        0.98,
        0.02,
        "three squares per cell = seeds 0–2",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.1,
        color=COLORS["zero"],
    )


def build() -> None:
    set_style()
    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7.15, 7.55), constrained_layout=False)
    outer = fig.add_gridspec(
        2,
        2,
        width_ratios=[0.43, 0.57],
        height_ratios=[0.55, 0.45],
        left=0.075,
        right=0.985,
        bottom=0.11,
        top=0.97,
        wspace=0.30,
        hspace=0.34,
    )

    ax_a = fig.add_subplot(outer[0, 0])
    task_schematic(ax_a)

    b_grid = outer[0, 1].subgridspec(2, 1, height_ratios=[0.50, 0.50], hspace=0.08)
    ax_b1 = fig.add_subplot(b_grid[0, 0])
    ax_b2 = fig.add_subplot(b_grid[1, 0], sharex=ax_b1)
    plt.setp(ax_b1.get_xticklabels(), visible=False)
    star_trajectory(ax_b1, ax_b2)

    c_grid = outer[1, 0].subgridspec(1, 2, wspace=0.20)
    ax_c1 = fig.add_subplot(c_grid[0, 0])
    ax_c2 = fig.add_subplot(c_grid[0, 1])
    regime_maps(ax_c1, ax_c2)

    ax_d = fig.add_subplot(outer[1, 1])
    outcome_grid(ax_d)

    png = OUT / "figure4_draft_v1.png"
    pdf = OUT / "figure4_draft_v1.pdf"
    svg = OUT / "figure4_draft_v1.svg"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    fig.savefig(svg, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    build()
