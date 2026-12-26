#!/usr/bin/env python3
"""Curve-first view of the filtered-cubic initialization/nonlinearity sweep."""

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
DATA = ROOT / "data" / "all_curves"
PLOTS = ROOT / "plots"

BETAS = [0.0, 0.25, 0.5, 1.0, 2.0]
COLORS = {
    "linear": "#ED8936",
    "cubic": "#C75D6D",
    "loss": "#287D46",
    "reference": "#666666",
    "grid": "#DDDDDD",
    "seed": "#999999",
}


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 8,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def label_number(value: float) -> str:
    return f"{value:g}"


def condition_dir(init_scale: float, beta: float) -> Path:
    return DATA / f"init{label_number(init_scale)}_beta{label_number(beta)}"


def load_condition(init_scale: float, beta: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    records = []
    for seed in range(3):
        path = condition_dir(init_scale, beta) / f"seed_{seed}" / "training_losses.json"
        if path.exists():
            with path.open() as handle:
                records.append(json.load(handle))
    if not records:
        raise FileNotFoundError(f"No curves for s={init_scale}, beta={beta}")
    steps = np.asarray(records[0]["steps"], dtype=float)
    arrays = {
        "linear": np.asarray(
            [record["val_component_recoveries"]["order_1"] for record in records],
            dtype=float,
        ),
        "cubic": np.asarray(
            [record["val_component_recoveries"]["order_3"] for record in records],
            dtype=float,
        ),
        "loss": np.asarray([record["val_losses"] for record in records], dtype=float),
    }
    return steps, arrays


def draw_seed_family(axis: plt.Axes, steps: np.ndarray, values: np.ndarray, color: str) -> None:
    for seed_values in values:
        axis.plot(steps, seed_values, color=color, lw=0.8, alpha=0.25)
    axis.plot(steps, np.nanmedian(values, axis=0), color=color, lw=1.8)


def plot_fixed_initialization(init_scale: float) -> None:
    fig, axes = plt.subplots(2, len(BETAS), figsize=(12.0, 5.3), sharex="col", sharey="row")
    for col, beta in enumerate(BETAS):
        steps, values = load_condition(init_scale, beta)
        top = axes[0, col]
        bottom = axes[1, col]

        draw_seed_family(top, steps, values["linear"], COLORS["linear"])
        draw_seed_family(top, steps, values["cubic"], COLORS["cubic"])
        top.axhline(1.0, color=COLORS["reference"], lw=0.8, ls=(0, (2, 2)))
        top.axhline(0.0, color=COLORS["grid"], lw=0.6)
        top.set_ylim(-0.12, 1.18)
        top.set_title(rf"$\beta={beta:g}$")

        draw_seed_family(bottom, steps, values["loss"], COLORS["loss"])
        bottom.axhline(1.0, color=COLORS["reference"], lw=0.8, ls=(0, (2, 2)))
        bottom.axhline(0.4, color=COLORS["reference"], lw=1.0, ls=(0, (5, 3)))
        bottom.set_ylim(0.008, 1.25)
        bottom.set_yscale("log")
        bottom.set_xscale("log")
        bottom.set_xlim(50, 5000)
        bottom.set_xticks([50, 100, 300, 1000, 3000, 5000])
        bottom.set_xticklabels(["50", "100", "300", "1000", "3000", "5000"], rotation=35)
        bottom.set_xlabel("Optimizer step")

        for axis in (top, bottom):
            axis.grid(axis="y", color=COLORS["grid"], lw=0.55)
            axis.spines[["top", "right"]].set_visible(False)

    axes[0, 0].set_ylabel("Hermite-component\nrecovery")
    axes[1, 0].set_ylabel("Validation MSE")
    axes[0, 0].plot([], [], color=COLORS["linear"], lw=1.8, label=r"$\mathrm{He}_1$")
    axes[0, 0].plot([], [], color=COLORS["cubic"], lw=1.8, label=r"$\mathrm{He}_3$")
    axes[0, 0].plot([], [], color=COLORS["seed"], lw=0.8, alpha=0.4, label="individual seed")
    axes[0, 0].legend(frameon=False, loc="lower right")
    axes[1, 0].text(54, 0.425, "optimal linear predictor", color=COLORS["reference"], fontsize=6.5)
    axes[1, 0].text(54, 1.04, "zero predictor", color=COLORS["reference"], fontsize=6.5)
    fig.suptitle(
        rf"Filtered $x^3$: varying nonlinearity at fixed initialization $s={init_scale:g}$"
        "\n"
        r"thin lines: individual seeds; thick lines: median",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    stem = f"curvature_learning_curves_s{label_number(init_scale)}"
    fig.savefig(PLOTS / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(PLOTS / f"{stem}.pdf", bbox_inches="tight", transparent=True)
    plt.close(fig)


def activation(beta: float, z: np.ndarray) -> np.ndarray:
    if beta == 0.0:
        return z
    return np.tanh(beta * z) / beta


def plot_activation_family() -> None:
    z = np.linspace(-3.0, 3.0, 600)
    fig, axis = plt.subplots(figsize=(6.0, 3.7))
    palette = plt.cm.viridis(np.linspace(0.08, 0.92, len(BETAS)))
    for beta, color in zip(BETAS, palette):
        axis.plot(z, activation(beta, z), lw=1.8, color=color, label=rf"$\beta={beta:g}$")
    axis.axline((0, 0), slope=1, color=COLORS["reference"], lw=0.7, ls=(0, (3, 2)))
    axis.axvline(0, color=COLORS["grid"], lw=0.6)
    axis.axhline(0, color=COLORS["grid"], lw=0.6)
    axis.set(
        xlim=(-3, 3),
        ylim=(-3, 3),
        xlabel="Preactivation $z$",
        ylabel=r"Activation $\phi_\beta(z)$",
        title=r"Normalized tanh family: $\phi_\beta(z)=\tanh(\beta z)/\beta$",
    )
    axis.text(
        -2.9,
        2.55,
        r"All curves have $\phi_\beta'(0)=1$; larger $\beta$ bends away from linearity sooner.",
        fontsize=8,
    )
    axis.legend(frameon=False, ncol=3, loc="lower right")
    axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PLOTS / "normalized_tanh_family.png", dpi=300, bbox_inches="tight")
    fig.savefig(PLOTS / "normalized_tanh_family.pdf", bbox_inches="tight", transparent=True)
    plt.close(fig)


def plot_weak_strong_comparison() -> None:
    init_scale = 1.0
    selected = [
        (0.25, "Weak nonlinearity", "Long linear-first plateau"),
        (2.0, "Strong nonlinearity", "Short or absent plateau"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2), sharex="col", sharey="row")
    for col, (beta, heading, conclusion) in enumerate(selected):
        steps, values = load_condition(init_scale, beta)
        top, bottom = axes[0, col], axes[1, col]
        draw_seed_family(top, steps, values["linear"], COLORS["linear"])
        draw_seed_family(top, steps, values["cubic"], COLORS["cubic"])
        top.axhline(1.0, color=COLORS["reference"], lw=0.8, ls=(0, (2, 2)))
        top.set_ylim(-0.12, 1.18)
        top.set_title(heading + "\n" + rf"$\beta={beta:g}$", fontweight="bold")

        draw_seed_family(bottom, steps, values["loss"], COLORS["loss"])
        bottom.axhline(1.0, color=COLORS["reference"], lw=0.8, ls=(0, (2, 2)))
        bottom.axhline(0.4, color=COLORS["reference"], lw=1.0, ls=(0, (5, 3)))
        bottom.set_yscale("log")
        bottom.set_ylim(0.008, 1.25)
        bottom.set_xscale("log")
        bottom.set_xlim(50, 5000)
        bottom.set_xticks([50, 100, 300, 1000, 3000, 5000])
        bottom.set_xticklabels(["50", "100", "300", "1000", "3000", "5000"])
        bottom.set_xlabel("Optimizer step")
        bottom.text(
            0.5,
            -0.34,
            conclusion,
            transform=bottom.transAxes,
            ha="center",
            va="top",
            fontsize=10,
            fontweight="bold",
        )
        for axis in (top, bottom):
            axis.grid(axis="y", color=COLORS["grid"], lw=0.55)
            axis.spines[["top", "right"]].set_visible(False)

    axes[0, 0].set_ylabel("Hermite-component\nrecovery")
    axes[1, 0].set_ylabel("Validation MSE")
    axes[0, 0].plot([], [], color=COLORS["linear"], lw=1.8, label=r"$\mathrm{He}_1$")
    axes[0, 0].plot([], [], color=COLORS["cubic"], lw=1.8, label=r"$\mathrm{He}_3$")
    axes[0, 0].legend(frameon=False, loc="lower right")
    axes[1, 0].text(54, 0.425, "optimal linear predictor", color=COLORS["reference"], fontsize=7)
    axes[1, 0].text(54, 1.04, "zero predictor", color=COLORS["reference"], fontsize=7)
    fig.suptitle(
        r"Filtered $x^3$ at fixed initialization $s=1$: changing only $\beta$",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0.07, 1, 0.95])
    fig.savefig(PLOTS / "weak_vs_strong_curvature_s1.png", dpi=300, bbox_inches="tight")
    fig.savefig(PLOTS / "weak_vs_strong_curvature_s1.pdf", bbox_inches="tight", transparent=True)
    plt.close(fig)


def main() -> None:
    style()
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_activation_family()
    plot_weak_strong_comparison()
    plot_fixed_initialization(0.03)
    plot_fixed_initialization(1.0)


if __name__ == "__main__":
    main()
