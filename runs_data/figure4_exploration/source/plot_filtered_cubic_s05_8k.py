#!/usr/bin/env python3
"""Plot seed-resolved filtered-x^3 trajectories at s=0.5, beta=0.5."""

from __future__ import annotations

# Resolve this checkout before any environment-installed package.
from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '__notebook__.py')).resolve()
_layout_root = next((p for p in _layout_file.parents if (p / 'pyproject.toml').is_file()), None)
if _layout_root is not None:
    _layout_sys.path.insert(0, str(_layout_root))
    _layout_sys.path.insert(0, str(_layout_root / 'src'))


import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "filtered_cubic_s05_8k"
PLOTS = ROOT / "plots"
with (DATA / "reference_losses.json").open() as handle:
    REFERENCE = json.load(handle)
GRAM = np.asarray(REFERENCE["component_gram_matrix"], dtype=float)

COLORS = {
    "he1": "#ED8936",
    "he3": "#C75D6D",
    "loss": "#287D46",
    "zero": "#777777",
    "linear": "#3B82A0",
    "grid": "#DDDDDD",
}


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 8,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_seed(seed: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    path = DATA / "init0.5_beta0.5" / f"seed_{seed}" / "training_losses.json"
    with path.open() as handle:
        record = json.load(handle)
    steps = np.asarray(record["steps"], dtype=float)
    raw = np.asarray(
        [
            record["val_component_recoveries"]["order_1"],
            record["val_component_recoveries"]["order_3"],
        ],
        dtype=float,
    )
    demixed = np.linalg.solve(GRAM, np.diag(GRAM)[:, None] * raw)
    return steps, {
        "he1": demixed[0],
        "he3": demixed[1],
        "loss": np.asarray(record["val_losses"], dtype=float),
    }


def configure_full_x(axis: plt.Axes) -> None:
    axis.set_xscale("symlog", linthresh=50, linscale=1.0)
    axis.set_xlim(0, 8000)
    ticks = [0, 10, 20, 50, 100, 300, 1000, 3000, 8000]
    axis.set_xticks(ticks)
    axis.set_xticklabels([str(value) for value in ticks])


def plot_full() -> None:
    headings = ["Seed 0: linear trap", "Seed 1: linear trap", "Seed 2: late escape"]
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 5.6), sharex="col", sharey="row")
    for col, heading in enumerate(headings):
        steps, values = load_seed(col)
        top, bottom = axes[0, col], axes[1, col]
        top.plot(steps, values["he1"], color=COLORS["he1"], lw=1.9, label=r"$\mathrm{He}_1$")
        top.plot(steps, values["he3"], color=COLORS["he3"], lw=1.9, label=r"$\mathrm{He}_3$")
        top.axhline(1.0, color=COLORS["zero"], lw=0.8, ls=(0, (2, 2)))
        top.axhline(0.0, color=COLORS["grid"], lw=0.6)
        top.set_ylim(-0.14, 1.18)
        top.set_title(heading, fontweight="bold")

        bottom.plot(steps, values["loss"], color=COLORS["loss"], lw=1.9)
        bottom.axhline(REFERENCE["zero"], color=COLORS["zero"], lw=1.0, ls=(0, (2, 2)))
        bottom.axhline(REFERENCE["through_he1"], color=COLORS["linear"], lw=1.1, ls=(0, (5, 3)))
        bottom.set_yscale("log")
        bottom.set_ylim(0.018, 1.08)
        bottom.set_xlabel("Optimizer step")

        for axis in (top, bottom):
            configure_full_x(axis)
            axis.grid(axis="y", color=COLORS["grid"], lw=0.55)
            axis.spines[["top", "right"]].set_visible(False)

    axes[0, 0].set_ylabel("Hermite coefficient\n(empirically de-mixed)")
    axes[1, 0].set_ylabel("Validation MSE")
    axes[0, 0].legend(frameon=False, loc="lower right")
    axes[1, 0].text(1.5, REFERENCE["zero"] * 1.02, "zero predictor", color=COLORS["zero"], fontsize=6.8)
    axes[1, 0].text(1.5, REFERENCE["through_he1"] * 1.035, "optimal linear predictor", color=COLORS["linear"], fontsize=6.8)
    fig.suptitle(
        r"Filtered $x^3$: stochastic escape from the optimal linear predictor"
        "\n"
        "s = 0.5, β = 0.5",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(PLOTS / "filtered_cubic_s05_8k_seed_trajectories.png", dpi=300, bbox_inches="tight")
    fig.savefig(PLOTS / "filtered_cubic_s05_8k_seed_trajectories.pdf", bbox_inches="tight", transparent=True)
    plt.close(fig)


def plot_early() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 5.3), sharex="col", sharey="row")
    for col in range(3):
        steps, values = load_seed(col)
        mask = steps <= 100
        top, bottom = axes[0, col], axes[1, col]
        top.plot(steps[mask], values["he1"][mask], color=COLORS["he1"], lw=1.9)
        top.axhline(1.0, color=COLORS["zero"], lw=0.8, ls=(0, (2, 2)))
        top.set_ylim(-0.03, 1.18)
        top.set_title(f"Seed {col}", fontweight="bold")
        bottom.plot(steps[mask], values["loss"][mask], color=COLORS["loss"], lw=1.9)
        bottom.axhline(REFERENCE["zero"], color=COLORS["zero"], lw=1.0, ls=(0, (2, 2)))
        bottom.axhline(REFERENCE["through_he1"], color=COLORS["linear"], lw=1.1, ls=(0, (5, 3)))
        bottom.set_ylim(0.35, 1.03)
        bottom.set_xlabel("Optimizer step")
        ticks = [0, 10, 20, 30, 40, 50, 75, 100]
        for axis in (top, bottom):
            axis.set_xlim(0, 100)
            axis.set_xticks(ticks)
            axis.grid(axis="y", color=COLORS["grid"], lw=0.55)
            axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel(r"$\mathrm{He}_1$ recovery")
    axes[1, 0].set_ylabel("Validation MSE")
    axes[1, 0].text(2, REFERENCE["zero"] - 0.035, "zero predictor", color=COLORS["zero"], fontsize=6.8)
    axes[1, 0].text(2, REFERENCE["through_he1"] + 0.018, "optimal linear predictor", color=COLORS["linear"], fontsize=6.8)
    fig.suptitle(r"All seeds acquire the optimal linear predictor within about 20 steps", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS / "filtered_cubic_s05_8k_early_transition.png", dpi=300, bbox_inches="tight")
    fig.savefig(PLOTS / "filtered_cubic_s05_8k_early_transition.pdf", bbox_inches="tight", transparent=True)
    plt.close(fig)


def plot_late_escape() -> None:
    steps, values = load_seed(2)
    mask = steps >= 4000
    fig, axes = plt.subplots(2, 1, figsize=(6.7, 5.3), sharex=True)
    axes[0].plot(steps[mask], values["he1"][mask], color=COLORS["he1"], lw=2.0, label=r"$\mathrm{He}_1$")
    axes[0].plot(steps[mask], values["he3"][mask], color=COLORS["he3"], lw=2.0, label=r"$\mathrm{He}_3$")
    axes[0].axhline(1.0, color=COLORS["zero"], lw=0.8, ls=(0, (2, 2)))
    axes[0].set_ylim(-0.08, 1.12)
    axes[0].set_ylabel("Hermite coefficient\n(empirically de-mixed)")
    axes[0].legend(frameon=False, loc="center left")

    axes[1].plot(steps[mask], values["loss"][mask], color=COLORS["loss"], lw=2.0)
    axes[1].axhline(REFERENCE["through_he1"], color=COLORS["linear"], lw=1.1, ls=(0, (5, 3)))
    axes[1].set_yscale("log")
    axes[1].set_ylim(0.018, 0.48)
    axes[1].set_ylabel("Validation MSE")
    axes[1].set_xlabel("Optimizer step")
    axes[1].text(4050, REFERENCE["through_he1"] * 1.035, "optimal linear predictor", color=COLORS["linear"], fontsize=7)
    for axis in axes:
        axis.set_xlim(4000, 8000)
        axis.grid(axis="y", color=COLORS["grid"], lw=0.55)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Seed 2: late escape from the linear plateau", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PLOTS / "filtered_cubic_s05_8k_late_escape.png", dpi=300, bbox_inches="tight")
    fig.savefig(PLOTS / "filtered_cubic_s05_8k_late_escape.pdf", bbox_inches="tight", transparent=True)
    plt.close(fig)


def main() -> None:
    style()
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_full()
    plot_early()
    plot_late_escape()


if __name__ == "__main__":
    main()
