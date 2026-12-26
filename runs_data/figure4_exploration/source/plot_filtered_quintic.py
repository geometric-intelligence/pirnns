#!/usr/bin/env python3
"""Plot the focused filtered-x^5 learning trajectories."""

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
DATA = ROOT / "data" / "filtered_quintic_focused"
PLOTS = ROOT / "plots"
with (DATA / "reference_losses.json").open() as _reference_handle:
    REFERENCE = json.load(_reference_handle)
GRAM = np.asarray(REFERENCE["component_gram_matrix"], dtype=float)

COLORS = {
    "he1": "#ED8936",
    "he3": "#C75D6D",
    "he5": "#7560A8",
    "loss": "#287D46",
    "zero": "#777777",
    "linear": "#3B82A0",
    "cubic": "#9C6A35",
    "grid": "#DDDDDD",
}

CONDITIONS = [
    ("init0.1_beta0.5", r"Small initialization: $s=0.1$", "First-order trap"),
    ("init1_beta0.5", r"Larger initialization: $s=1$", "Learns through third order"),
]


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8.5,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_condition(directory: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    records = []
    for seed in range(3):
        path = DATA / directory / f"seed_{seed}" / "training_losses.json"
        with path.open() as handle:
            records.append(json.load(handle))
    steps = np.asarray(records[0]["steps"], dtype=float)
    raw_recovery = np.asarray(
        [
            [
                record["val_component_recoveries"][f"order_{order}"]
                for order in (1, 3, 5)
            ]
            for record in records
        ],
        dtype=float,
    )
    # Logged recoveries are marginal projections E[p c_i]/E[c_i^2]. The
    # finite x^5 validation set has noticeable cross-correlations between its
    # heavy-tailed Hermite components. Solve the empirical Gram system to show
    # jointly de-mixed coefficients instead of attributing that crosstalk to
    # acquisition of another order.
    demixed = np.asarray(
        [np.linalg.solve(GRAM, np.diag(GRAM)[:, None] * seed) for seed in raw_recovery]
    )
    values = {
        "loss": np.asarray([record["val_losses"] for record in records]),
        "he1": demixed[:, 0, :],
        "he3": demixed[:, 1, :],
        "he5": demixed[:, 2, :],
    }
    return steps, values


def draw_family(axis: plt.Axes, steps: np.ndarray, values: np.ndarray, color: str) -> None:
    for seed_values in values:
        axis.plot(steps, seed_values, color=color, alpha=0.25, lw=0.9)
    axis.plot(steps, np.median(values, axis=0), color=color, lw=2.2)


def configure_time_axis(axis: plt.Axes, full: bool = True) -> None:
    if full:
        axis.set_xscale("symlog", linthresh=50, linscale=1.0)
        axis.set_xlim(0, 5000)
        ticks = [0, 10, 20, 50, 100, 300, 1000, 3000, 5000]
    else:
        axis.set_xlim(0, 100)
        ticks = [0, 10, 20, 30, 40, 50, 75, 100]
    axis.set_xticks(ticks)
    axis.set_xticklabels([str(value) for value in ticks])


def add_reference_lines(axis: plt.Axes, reference: dict, labels: bool) -> None:
    specs = [
        (reference["zero"], "zero predictor", COLORS["zero"], (0, (2, 2))),
        (reference["through_he1"], r"through $\mathrm{He}_1$", COLORS["linear"], (0, (5, 3))),
        (reference["through_he3"], r"through $\mathrm{He}_3$", COLORS["cubic"], (0, (5, 2, 1, 2))),
    ]
    for value, label, color, linestyle in specs:
        axis.axhline(value, color=color, lw=1.05, ls=linestyle)
        if labels:
            axis.text(1.5, value * 1.035, label, color=color, fontsize=7.2, va="bottom")


def plot_full(reference: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.6), sharex="col", sharey="row")
    for col, (directory, title, conclusion) in enumerate(CONDITIONS):
        steps, values = load_condition(directory)
        top, bottom = axes[0, col], axes[1, col]

        for key in ("he1", "he3", "he5"):
            draw_family(top, steps, values[key], COLORS[key])
        top.axhline(1.0, color=COLORS["zero"], lw=0.8, ls=(0, (2, 2)))
        top.axhline(0.0, color=COLORS["grid"], lw=0.6)
        top.set_ylim(-0.42, 2.05)
        top.set_title(title, fontweight="bold")

        draw_family(bottom, steps, values["loss"], COLORS["loss"])
        add_reference_lines(bottom, reference, labels=(col == 0))
        bottom.set_yscale("log")
        bottom.set_ylim(0.055, 1.02)
        bottom.set_xlabel("Optimizer step")
        bottom.text(
            0.5,
            -0.28,
            conclusion,
            transform=bottom.transAxes,
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
        )

        for axis in (top, bottom):
            configure_time_axis(axis, full=True)
            axis.grid(axis="y", color=COLORS["grid"], lw=0.55)
            axis.spines[["top", "right"]].set_visible(False)

    axes[0, 0].set_ylabel("Hermite coefficient\n(empirically de-mixed)")
    axes[1, 0].set_ylabel("Validation MSE")
    for key, label in (("he1", r"$\mathrm{He}_1$"), ("he3", r"$\mathrm{He}_3$"), ("he5", r"$\mathrm{He}_5$")):
        axes[0, 0].plot([], [], color=COLORS[key], lw=2.2, label=label)
    axes[0, 0].legend(frameon=False, loc="lower right", ncol=3)
    fig.suptitle(
        r"Filtered $x^5$: ordered acquisition stops at different functional orders"
        "\n"
        "β = 0.5; thin lines are seeds, thick lines are medians",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.93])
    fig.savefig(PLOTS / "filtered_quintic_full_trajectories.png", dpi=300, bbox_inches="tight")
    fig.savefig(PLOTS / "filtered_quintic_full_trajectories.pdf", bbox_inches="tight", transparent=True)
    plt.close(fig)


def plot_early(reference: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.7), sharex="col", sharey="row")
    for col, (directory, title, _) in enumerate(CONDITIONS):
        steps, values = load_condition(directory)
        mask = steps <= 100
        top, bottom = axes[0, col], axes[1, col]
        draw_family(top, steps[mask], values["he1"][:, mask], COLORS["he1"])
        top.axhline(1.0, color=COLORS["zero"], lw=0.8, ls=(0, (2, 2)))
        top.set_ylim(-0.03, 1.2)
        top.set_title(title, fontweight="bold")
        draw_family(bottom, steps[mask], values["loss"][:, mask], COLORS["loss"])
        bottom.axhline(reference["zero"], color=COLORS["zero"], lw=1.0, ls=(0, (2, 2)))
        bottom.axhline(reference["through_he1"], color=COLORS["linear"], lw=1.1, ls=(0, (5, 3)))
        bottom.set_ylim(0.62, 0.94)
        bottom.set_xlabel("Optimizer step")
        for axis in (top, bottom):
            configure_time_axis(axis, full=False)
            axis.grid(axis="y", color=COLORS["grid"], lw=0.55)
            axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel(r"$\mathrm{He}_1$ recovery")
    axes[1, 0].set_ylabel("Validation MSE")
    axes[1, 0].text(2, reference["zero"] + 0.008, "zero predictor", color=COLORS["zero"], fontsize=7.2)
    axes[1, 0].text(2, reference["through_he1"] + 0.008, "optimal linear predictor", color=COLORS["linear"], fontsize=7.2)
    fig.suptitle(r"The dense early measurements resolve the first learning transition", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS / "filtered_quintic_early_transition.png", dpi=300, bbox_inches="tight")
    fig.savefig(PLOTS / "filtered_quintic_early_transition.pdf", bbox_inches="tight", transparent=True)
    plt.close(fig)


def main() -> None:
    style()
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_full(REFERENCE)
    plot_early(REFERENCE)


if __name__ == "__main__":
    main()
