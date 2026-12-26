#!/usr/bin/env python3
"""Build Figure 4 v2: resolved plateau, rapid passage, and censoring."""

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
from matplotlib.patches import FancyBboxPatch
import numpy as np


HERE = Path(__file__).resolve()
DRAFT = HERE.parents[1]
RESULTS = HERE.parents[2]
DATA = RESULTS / "figure4_exploration" / "data"
LONG = DATA / "filtered_cubic_s05_8k" / "init0.5_beta0.5"
RAPID = DATA / "filtered_cubic_direct_dense" / "init3_beta2"
CONDITIONS = DATA / "corrected_conditions.csv"
REFS_PATH = DATA / "filtered_cubic_s05_8k" / "reference_losses.json"
OUT = DRAFT / "plots"

C = {
    "he1": "#E68632",
    "he3": "#C85B6B",
    "loss": "#287D46",
    "zero": "#676767",
    "linear": "#257C9B",
    "minimum": "#75518A",
    "grid": "#DCDCDC",
    "ink": "#202020",
}


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.2,
        "axes.labelsize": 7.4, "axes.titlesize": 8.0,
        "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
        "legend.fontsize": 6.4, "axes.linewidth": .65,
        "lines.linewidth": 1.55, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def letter(ax, label, x=-.13, y=1.15):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", va="top", ha="left")


def load_refs():
    return json.load(open(REFS_PATH))


def load_run(path: Path):
    run = json.load(open(path / "training_losses.json"))
    refs = load_refs()
    gram = np.asarray(refs["component_gram_matrix"], float)
    raw = np.asarray([
        run["val_component_recoveries"]["order_1"],
        run["val_component_recoveries"]["order_3"],
    ], float)
    demixed = np.linalg.solve(gram, np.diag(gram)[:, None] * raw)
    return np.asarray(run["steps"], float), demixed, np.asarray(run["val_losses"], float)


def task_panel(ax):
    ax.set_axis_off(); letter(ax, "A", -.035, 1.02)
    ax.text(.035, .88, r"Filtered cubic task", fontsize=8.5, fontweight="bold", va="top")
    ax.text(.035, .61, r"$x_t\sim\mathcal{N}(0,1)$", fontsize=8.0)
    ax.text(.215, .61,
            r"$x_t^3/\sqrt{15}=\sqrt{3/5}\,\phi_1(x_t)+\sqrt{2/5}\,\phi_3(x_t)$",
            fontsize=8.0)
    ax.text(.035, .31,
            r"$z_t^{(q)}=.9z_{t-1}^{(q)}+\sqrt{1-.9^2}\,\phi_q(x_t)$",
            fontsize=7.5)
    ax.text(.47, .31,
            r"$y_t=\sqrt{3/5}\,z_t^{(1)}+\sqrt{2/5}\,z_t^{(3)}$",
            fontsize=7.5)
    box = FancyBboxPatch((.76, .17), .22, .64, boxstyle="round,pad=.012",
                         edgecolor=C["linear"], facecolor=mcolors.to_rgba(C["linear"], .08), lw=1)
    ax.add_patch(box)
    ax.text(.87, .62, "Known reference losses", ha="center", fontweight="bold", fontsize=6.8)
    ax.text(.87, .42, "zero predictor: 1.0", ha="center", fontsize=6.7)
    ax.text(.87, .25, "optimal linear: 0.4", ha="center", fontsize=6.7, color=C["linear"])


def setup_x(ax, xmax, rapid=False):
    # A log-like time coordinate that includes the initialization checkpoint.
    ax.set_xscale(
        "function",
        functions=(lambda t: np.log10(np.asarray(t) + 1),
                   lambda u: np.power(10.0, np.asarray(u)) - 1),
    )
    ax.set_xlim(0, xmax)
    ticks = [0, 5, 10, 20, 50, 100, 300, 1000] if rapid else [0, 10, 20, 50, 100, 300, 1000, 3000, 8000]
    ticks = [t for t in ticks if t <= xmax]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t//1000}k" if t >= 1000 else str(t) for t in ticks])


def trajectory(top, bottom, path, title, subtitle, label, xmax, rapid=False, annotation=None):
    steps, comp, loss = load_run(path)
    letter(top, label)
    top.set_title(title, fontweight="bold", pad=7)
    top.text(.98, .98, subtitle, transform=top.transAxes, ha="right", va="top", fontsize=6.1)
    top.plot(steps, comp[0], color=C["he1"], label=r"$\mathrm{He}_1$")
    top.plot(steps, comp[1], color=C["he3"], label=r"$\mathrm{He}_3$")
    top.axhline(1, color=C["zero"], lw=.7, ls=(0, (2, 2)))
    top.set_ylim(-.16, 1.18); top.set_ylabel("Component\ncoefficient")
    top.legend(frameon=False, ncol=2, loc="upper left", handlelength=1.8,
               bbox_to_anchor=(0, .96), borderaxespad=0)

    refs = load_refs()
    bottom.plot(steps, loss, color=C["loss"])
    bottom.axhline(refs["zero"], color=C["zero"], lw=.85, ls=(0, (2, 2)))
    bottom.axhline(refs["through_he1"], color=C["linear"], lw=.95, ls=(0, (5, 3)))
    bottom.axhline(0, color=C["minimum"], lw=.8, ls=(0, (1, 3)))
    bottom.set_ylim(-.04, 1.52); bottom.set_ylabel("Validation MSE")
    bottom.set_xlabel("Optimizer step")
    if annotation:
        bottom.text(.04, .06, annotation, transform=bottom.transAxes, fontsize=6.15,
                    va="bottom", color=C["ink"],
                    bbox=dict(boxstyle="round,pad=.22", fc="white", ec="#BBBBBB", lw=.6, alpha=.92))
    for ax in (top, bottom):
        setup_x(ax, xmax, rapid)
        ax.grid(axis="y", color=C["grid"], lw=.5)
        ax.spines[["top", "right"]].set_visible(False)


def condition_matrix(rows, field):
    scales = [.03, .1, .3, 1, 3]; betas = [0, .25, .5, 1, 2]
    lookup = {(float(r["init_scale"]), float(r["beta"])): r for r in rows}
    out = np.full((len(betas), len(scales)), np.nan)
    for i, beta in enumerate(betas):
        for j, scale in enumerate(scales):
            value = lookup[(scale, beta)][field]
            if value != "": out[i, j] = float(value)
    return out, scales, betas


def heatmap(ax, matrix, scales, betas, title, cmap, vmax, fmt, show_y=False):
    masked = np.ma.masked_invalid(matrix)
    cm = plt.get_cmap(cmap).copy(); cm.set_bad("#EEEEEE")
    ax.imshow(masked, origin="lower", aspect="auto", vmin=0, vmax=vmax, cmap=cm)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            text = "--" if np.isnan(v) else fmt(v)
            color = "white" if np.isfinite(v) and v > .62 * vmax else C["ink"]
            ax.text(j, i, text, ha="center", va="center", fontsize=5.7, color=color)
    ax.set_xticks(range(5), [".03", ".1", ".3", "1", "3"])
    ax.set_yticks(range(5), ["0", ".25", ".5", "1", "2"] if show_y else [""] * 5)
    ax.set_title(title, fontweight="bold", pad=4)
    ax.set_xlabel(r"Initialization scale $s$")
    if show_y: ax.set_ylabel(r"Nonlinearity $\beta$")
    ax.tick_params(length=2)


def main():
    style(); OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7.15, 7.65), constrained_layout=False)
    outer = fig.add_gridspec(3, 1, height_ratios=[.7, 3.35, 1.75], hspace=.40,
                             left=.075, right=.985, bottom=.065, top=.985)
    task_panel(fig.add_subplot(outer[0]))

    mid = outer[1].subgridspec(2, 3, height_ratios=[1, 1.15], hspace=.10, wspace=.43)
    trajectory(fig.add_subplot(mid[0, 0]), fig.add_subplot(mid[1, 0]),
               LONG / "seed_2", "Resolved linear plateau", r"$s=.5,\ \beta=.5$, seed 2",
               "B", 8000, annotation="plateau, then escape")
    trajectory(fig.add_subplot(mid[0, 1]), fig.add_subplot(mid[1, 1]),
               RAPID / "seed_0", "Rapid passage", r"$s=3,\ \beta=2$, seed 0",
               "C", 1000, rapid=True, annotation="overlapping acquisition")
    trajectory(fig.add_subplot(mid[0, 2]), fig.add_subplot(mid[1, 2]),
               LONG / "seed_0", "Persistent linear solution", r"$s=.5,\ \beta=.5$, seed 0",
               "D", 8000, annotation="right-censored at 8k")

    rows = list(csv.DictReader(open(CONDITIONS)))
    escaped, scales, betas = condition_matrix(rows, "success_fraction")
    persistent, _, _ = condition_matrix(rows, "trap_fraction")
    dwell, _, _ = condition_matrix(rows, "median_successful_plateau")
    low = outer[2].subgridspec(1, 3, wspace=.34)
    axes = [fig.add_subplot(low[i]) for i in range(3)]
    letter(axes[0], "E", -.22, 1.16)
    heatmap(axes[0], escaped, scales, betas, "Escaped by step 5k", "YlGn", 1,
            lambda v: f"{v:.2f}", True)
    heatmap(axes[1], persistent, scales, betas, "Linear at step 5k\n(right-censored)", "Blues", 1,
            lambda v: f"{v:.2f}")
    heatmap(axes[2], dwell, scales, betas, "Median acquisition gap\n(escaped runs only)", "magma_r", 3200,
            lambda v: f"{v/1000:.1f}k" if v >= 1000 else f"{v:.0f}")
    fig.text(.5, .012,
             r"Trajectory x-axes use $\log_{10}(t+1)$ spacing. Pilot sweep: 3 seeds/cell; gray cells have no escaped runs.",
             ha="center", fontsize=6.4, color="#555555")

    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"figure4_draft_v2_log1p.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)


if __name__ == "__main__":
    main()
