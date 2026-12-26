#!/usr/bin/env python3
"""Build an expanded Figure 4 emphasizing normalized-tanh curvature."""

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
from matplotlib.lines import Line2D
import numpy as np


HERE = Path(__file__).resolve()
RESULTS = HERE.parents[2]
EXPLORATION = RESULTS / "figure4_exploration" / "data"
ALL_CURVES = EXPLORATION / "all_curves"
EARLY_DENSE = HERE.parents[1] / "data" / "filtered_cubic_s1_early_dense"
LONG = EXPLORATION / "filtered_cubic_s05_8k" / "init0.5_beta0.5" / "seed_2"
RAPID = EXPLORATION / "filtered_cubic_direct_dense" / "init3_beta2" / "seed_0"
REFS_PATH = EXPLORATION / "filtered_cubic_s05_8k" / "reference_losses.json"
PREVIEW_DIR = HERE.parents[1] / "plots"
PDF_DIR = HERE.parents[3] / "output" / "pdf"

BETAS = [0.0, 0.25, 0.5, 1.0, 2.0]
BETA_COLORS = {
    0.0: "#777777",
    0.25: "#3B4CC0",
    0.5: "#2586AB",
    1.0: "#45A778",
    2.0: "#D66B36",
}
C = {
    "he1": "#E68632",
    "he3": "#C85B6B",
    "loss": "#287D46",
    "zero": "#666666",
    "linear": "#257C9B",
    "minimum": "#75518A",
    "grid": "#DDDDDD",
    "ink": "#202020",
    "escape": "#2D7A9B",
    "cubic50": "#C85B6B",
}


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.2,
            "axes.labelsize": 7.4,
            "axes.titlesize": 8.0,
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.4,
            "legend.fontsize": 6.3,
            "axes.linewidth": 0.65,
            "lines.linewidth": 1.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_letter(ax: plt.Axes, label: str, x: float = -0.14, y: float = 1.14) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=10.8,
        fontweight="bold",
        va="top",
        ha="left",
    )


def refs() -> dict:
    with REFS_PATH.open() as handle:
        return json.load(handle)


def demix(run: dict) -> np.ndarray:
    reference = refs()
    gram = np.asarray(reference["component_gram_matrix"], dtype=float)
    raw = np.asarray(
        [
            run["val_component_recoveries"]["order_1"],
            run["val_component_recoveries"]["order_3"],
        ],
        dtype=float,
    )
    return np.linalg.solve(gram, np.diag(gram)[:, None] * raw)


def load_run(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with (path / "training_losses.json").open() as handle:
        run = json.load(handle)
    return (
        np.asarray(run["steps"], dtype=float),
        demix(run),
        np.asarray(run["val_losses"], dtype=float),
    )


def setup_log1p_x(ax: plt.Axes, xmax: int, compact: bool = False) -> None:
    ax.set_xscale(
        "function",
        functions=(
            lambda t: np.log10(np.asarray(t) + 1),
            lambda u: np.power(10.0, np.asarray(u)) - 1,
        ),
    )
    ax.set_xlim(0, xmax)
    if compact:
        candidates = [0, 10, 50, 100, 300, 1000]
    else:
        candidates = [0, 10, 50, 100, 300, 1000, 3000, 8000]
    ticks = [tick for tick in candidates if tick <= xmax]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{tick // 1000}k" if tick >= 1000 else str(tick) for tick in ticks])


def clean_axis(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=C["grid"], lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def trajectory(
    top: plt.Axes,
    bottom: plt.Axes,
    path: Path,
    title: str,
    subtitle: str,
    label: str,
    xmax: int,
    note: str,
) -> None:
    steps, components, loss = load_run(path)
    panel_letter(top, label)
    top.set_title(title, fontweight="bold", pad=6)
    top.text(0.98, 0.98, subtitle, transform=top.transAxes, ha="right", va="top", fontsize=6.0)
    top.plot(steps, components[0], color=C["he1"], label=r"$\mathrm{He}_1$")
    top.plot(steps, components[1], color=C["he3"], label=r"$\mathrm{He}_3$")
    top.axhline(1.0, color=C["zero"], lw=0.7, ls=(0, (2, 2)))
    top.set_ylim(-0.16, 1.18)
    top.set_ylabel("Component\ncoefficient")
    top.legend(frameon=False, ncol=2, loc="upper left", handlelength=1.8, borderaxespad=0)

    reference = refs()
    bottom.plot(steps, loss, color=C["loss"])
    bottom.axhline(reference["zero"], color=C["zero"], lw=0.85, ls=(0, (2, 2)))
    bottom.axhline(reference["through_he1"], color=C["linear"], lw=1.0, ls=(0, (5, 3)))
    bottom.axhline(0.0, color=C["minimum"], lw=0.8, ls=(0, (1, 3)))
    bottom.set_ylim(-0.04, 1.52)
    bottom.set_ylabel("Validation MSE")
    bottom.set_xlabel("Optimizer step")
    bottom.text(
        0.04,
        0.06,
        note,
        transform=bottom.transAxes,
        fontsize=6.1,
        va="bottom",
        color=C["ink"],
        bbox=dict(boxstyle="round,pad=.20", fc="white", ec="#BBBBBB", lw=0.55, alpha=0.92),
    )
    for ax in (top, bottom):
        setup_log1p_x(ax, xmax, compact=xmax <= 1000)
        clean_axis(ax)
    top.tick_params(axis="x", labelbottom=False)


def load_beta_family(init_scale: float = 1.0) -> dict[float, dict[str, np.ndarray]]:
    family: dict[float, dict[str, np.ndarray]] = {}
    for beta in BETAS:
        records = []
        for seed in range(3):
            path = ALL_CURVES / f"init{init_scale:g}_beta{beta:g}" / f"seed_{seed}"
            steps, components, loss = load_run(path)
            early_path = EARLY_DENSE / f"init{init_scale:g}_beta{beta:g}" / f"seed_{seed}"
            early_steps, early_components, early_loss = load_run(early_path)
            # The dense reconstruction matches every archived metric exactly at
            # step 50. Use only the missing pre-50 samples, retaining the
            # original trajectory from step 50 onward.
            prefix = early_steps < steps[0]
            steps = np.concatenate([early_steps[prefix], steps])
            components = np.concatenate([early_components[:, prefix], components], axis=1)
            loss = np.concatenate([early_loss[prefix], loss])
            records.append((components, loss))
        family[beta] = {
            "steps": steps,
            "he1": np.stack([record[0][0] for record in records]),
            "he3": np.stack([record[0][1] for record in records]),
            "loss": np.stack([record[1] for record in records]),
        }
    return family


def median_band(
    ax: plt.Axes,
    x: np.ndarray,
    values: np.ndarray,
    color: str,
    label: str,
    lw: float = 1.45,
) -> None:
    lo = np.nanmin(values, axis=0)
    hi = np.nanmax(values, axis=0)
    med = np.nanmedian(values, axis=0)
    ax.fill_between(x, lo, hi, color=color, alpha=0.12, lw=0)
    ax.plot(x, med, color=color, lw=lw, label=label)


def curvature_sweep(top: plt.Axes, bottom: plt.Axes, family: dict) -> None:
    panel_letter(top, "C")
    top.set_title(r"Curvature compresses the linear-first phase ($s=1$)", fontweight="bold", pad=6)
    for beta in BETAS:
        values = family[beta]
        label = r"$\beta=0$ (linear)" if beta == 0 else rf"$\beta={beta:g}$"
        median_band(top, values["steps"], values["he3"], BETA_COLORS[beta], label)
        median_band(bottom, values["steps"], values["loss"], BETA_COLORS[beta], label)

    top.axhline(0.5, color=C["zero"], lw=0.7, ls=(0, (2, 2)))
    top.set_ylim(-0.12, 1.08)
    top.set_ylabel(r"Cubic coefficient $\mathrm{He}_3$")
    top.legend(
        frameon=False,
        ncol=3,
        loc="upper left",
        columnspacing=1.1,
        handlelength=1.6,
        borderaxespad=0,
    )

    reference_values = refs()
    bottom.axhline(reference_values["zero"], color=C["zero"], lw=0.85, ls=(0, (2, 2)))
    reference = reference_values["through_he1"]
    bottom.axhline(reference, color=C["linear"], lw=1.0, ls=(0, (5, 3)))
    bottom.text(55, reference * 1.09, "optimal linear", color=C["linear"], fontsize=6.0)
    bottom.set_yscale("log")
    bottom.set_ylim(8e-3, 1.18)
    bottom.set_ylabel("Validation MSE")
    bottom.set_xlabel("Optimizer step")
    for ax in (top, bottom):
        setup_log1p_x(ax, 5000)
        clean_axis(ax)
    top.tick_params(axis="x", labelbottom=False)


def first_sustained(steps: np.ndarray, mask: np.ndarray, count: int = 3) -> float:
    for index in range(len(mask) - count + 1):
        if np.all(mask[index : index + count]):
            return float(steps[index])
    return np.nan


def event_times(family: dict) -> dict[str, np.ndarray]:
    escape = np.full((len(BETAS), 3), np.nan)
    cubic = np.full_like(escape, np.nan)
    linear = np.full_like(escape, np.nan)
    for beta_index, beta in enumerate(BETAS):
        values = family[beta]
        steps = values["steps"]
        for seed in range(3):
            linear[beta_index, seed] = first_sustained(steps, values["he1"][seed] >= 0.9)
            cubic[beta_index, seed] = first_sustained(steps, values["he3"][seed] >= 0.5)
            escape[beta_index, seed] = first_sustained(steps, values["loss"][seed] <= 0.36)
    return {"linear": linear, "escape": escape, "cubic": cubic}


def timing_panel(ax: plt.Axes, family: dict) -> None:
    panel_letter(ax, "D", x=-0.20, y=1.08)
    ax.set_title("Curvature advances\nnonlinear acquisition", fontweight="bold", pad=6)
    timing = event_times(family)
    x = np.arange(len(BETAS), dtype=float)
    jitter = np.asarray([-0.045, 0.0, 0.045])
    series = [
        ("linear", C["zero"], "o", r"$\mathrm{He}_1\geq0.9$"),
        ("escape", C["escape"], "s", "MSE below 0.36"),
        ("cubic", C["cubic50"], "D", r"$\mathrm{He}_3\geq0.5$"),
    ]
    offsets = {"linear": -0.10, "escape": 0.0, "cubic": 0.10}
    for key, color, marker, label in series:
        values = timing[key]
        for beta_index in range(len(BETAS)):
            finite = np.isfinite(values[beta_index])
            if np.any(finite):
                ax.scatter(
                    x[beta_index] + offsets[key] + jitter[finite],
                    values[beta_index, finite],
                    s=12,
                    marker=marker,
                    facecolor="white",
                    edgecolor=color,
                    linewidth=0.7,
                    alpha=0.9,
                    zorder=3,
                )
        medians = np.asarray(
            [np.nanmedian(row) if np.any(np.isfinite(row)) else np.nan for row in values]
        )
        valid = np.isfinite(medians)
        ax.plot(
            x[valid] + offsets[key],
            medians[valid],
            color=color,
            marker=marker,
            ms=4.0,
            lw=1.35,
            label=label,
            zorder=4,
        )

    # beta=0 never acquires the cubic component or beats the linear baseline.
    for offset, color in [(offsets["escape"], C["escape"]), (offsets["cubic"], C["cubic50"])]:
        ax.scatter(x[0] + offset, 5000, marker="^", s=22, facecolor="white", edgecolor=color, lw=0.9)
    ax.text(x[0] + 0.13, 3550, "not observed\nby step 5k", ha="left", va="top", fontsize=5.8)

    ax.set_yscale("log")
    ax.set_ylim(8, 7200)
    ax.set_xlim(-0.42, len(BETAS) - 0.58)
    ax.set_xticks(x, ["0", ".25", ".5", "1", "2"])
    ax.set_xlabel(r"Normalized-tanh curvature $\beta$")
    ax.set_ylabel("First sustained event (step)")
    ax.legend(
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(1.0, 0.78),
        handlelength=1.5,
        borderaxespad=0.2,
    )
    clean_axis(ax)


def main() -> None:
    style()
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    family = load_beta_family(init_scale=1.0)

    fig = plt.figure(figsize=(7.15, 7.15), constrained_layout=False)
    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=[1.0, 1.02],
        left=0.085,
        right=0.985,
        bottom=0.105,
        top=0.975,
        hspace=0.30,
    )

    top_grid = outer[0].subgridspec(2, 2, height_ratios=[1.0, 1.12], hspace=0.10, wspace=0.34)
    trajectory(
        fig.add_subplot(top_grid[0, 0]),
        fig.add_subplot(top_grid[1, 0]),
        LONG,
        "Resolved optimal-linear plateau",
        r"$s=0.5,\ \beta=0.5$, seed 2",
        "A",
        8000,
        "plateau, then nonlinear acquisition",
    )
    trajectory(
        fig.add_subplot(top_grid[0, 1]),
        fig.add_subplot(top_grid[1, 1]),
        RAPID,
        "Overlapping acquisition",
        r"$s=3,\ \beta=2$, seed 0",
        "B",
        1000,
        "no resolved linear plateau",
    )

    lower = outer[1].subgridspec(2, 2, width_ratios=[1.45, 1.08], height_ratios=[1.0, 1.08], hspace=0.10, wspace=0.42)
    sweep_top = fig.add_subplot(lower[0, 0])
    sweep_bottom = fig.add_subplot(lower[1, 0])
    curvature_sweep(sweep_top, sweep_bottom, family)
    timing_panel(fig.add_subplot(lower[:, 1]), family)

    reference_handles = [
        Line2D([0], [0], color=C["zero"], lw=1.0, ls=(0, (2, 2)), label="zero predictor"),
        Line2D([0], [0], color=C["linear"], lw=1.1, ls=(0, (5, 3)), label="optimal linear predictor"),
        Line2D([0], [0], color=C["minimum"], lw=1.0, ls=(0, (1, 3)), label="Bayes minimum"),
    ]
    fig.legend(
        handles=reference_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.037),
        ncol=3,
        frameon=False,
        handlelength=3.0,
        columnspacing=2.1,
    )
    fig.text(
        0.5,
        0.012,
        "Bands span three seeds; open symbols are seeds and lines are medians. Timing events require three consecutive checkpoints.",
        ha="center",
        fontsize=5.9,
        color="#555555",
    )

    preview_stem = PREVIEW_DIR / "figure4_curvature_v1"
    fig.savefig(preview_stem.with_suffix(".png"), dpi=300)
    fig.savefig(preview_stem.with_suffix(".svg"))
    fig.savefig(PDF_DIR / "figure4_curvature_v1.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
