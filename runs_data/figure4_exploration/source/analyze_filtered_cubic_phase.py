#!/usr/bin/env python3
"""Corrected exploratory analysis of the filtered-cubic phase pilot."""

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
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd


COLORS = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "yellow": "#E69F00",
    "gray": "#7F7F7F",
    "light_gray": "#D9D9D9",
    "dark": "#222222",
    "red": "#B2182B",
}
OUTCOME_COLORS = {
    "successful linear-first": COLORS["green"],
    "linear trap": COLORS["orange"],
    "other/partial": COLORS["purple"],
    "failed": COLORS["gray"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    return parser.parse_args()


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save(fig: plt.Figure, root: Path, stem: str) -> None:
    out = root / "plots"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", transparent=True)
    fig.savefig(out / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def classify(row: pd.Series) -> str:
    if not np.isfinite(row.final_val_r2):
        return "failed"
    successful = (
        row.final_val_r2 >= 0.90
        and row.final_cubic_recovery >= 0.75
        and np.isfinite(row.cubic_50_step)
    )
    if successful:
        return "successful linear-first"
    trapped = (
        row.final_linear_recovery >= 0.80
        and not np.isfinite(row.cubic_50_step)
        and row.final_val_r2 >= 0.50
    )
    if trapped:
        return "linear trap"
    return "other/partial"


def load_runs(root: Path) -> pd.DataFrame:
    path = root / "data" / "phase_analysis" / "runs.csv"
    data = pd.read_csv(path)
    data["outcome"] = data.apply(classify, axis=1)
    data["plateau_gap"] = data.cubic_50_step - data.linear_90_step
    return data


def aggregate(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scale, beta), cell in data.groupby(["init_scale", "beta"], sort=True):
        successful = cell[cell.outcome == "successful linear-first"]
        successful_gaps = successful.plateau_gap.dropna()
        rows.append(
            {
                "init_scale": scale,
                "beta": beta,
                "n": len(cell),
                "success_fraction": np.mean(cell.outcome == "successful linear-first"),
                "trap_fraction": np.mean(cell.outcome == "linear trap"),
                "other_fraction": np.mean(cell.outcome == "other/partial"),
                "failed_fraction": np.mean(cell.outcome == "failed"),
                "median_successful_plateau": (
                    float(successful_gaps.median()) if len(successful_gaps) else np.nan
                ),
                "median_final_r2": float(cell.final_val_r2.median()),
                "median_final_loss": float(cell.final_val_loss.median()),
                "median_initial_spectral_radius": float(cell.initial_spectral_radius.median()),
                "median_max_spectral_radius": float(cell.max_spectral_radius.median()),
            }
        )
    return pd.DataFrame(rows)


def matrix(frame: pd.DataFrame, value: str, scales: list[float], betas: list[float]):
    result = np.full((len(betas), len(scales)), np.nan)
    for _, row in frame.iterrows():
        result[betas.index(row.beta), scales.index(row.init_scale)] = row[value]
    return result


def heatmap(
    axis: plt.Axes,
    values: np.ndarray,
    scales: list[float],
    betas: list[float],
    title: str,
    cmap: str,
    vmin: float | None = None,
    vmax: float | None = None,
    value_format: str = ".2f",
    missing_text: str = "—",
) -> None:
    image = axis.imshow(
        values,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    axis.set_xticks(np.arange(len(scales)), [f"{x:g}" for x in scales])
    axis.set_yticks(np.arange(len(betas)), [f"{x:g}" for x in betas])
    axis.set(xlabel="Initialization scale $s$", ylabel=r"Tanh curvature $\beta$", title=title)
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            text = format(value, value_format) if np.isfinite(value) else missing_text
            axis.text(
                col,
                row,
                text,
                ha="center",
                va="center",
                fontsize=7,
                color="white" if np.isfinite(value) and value > (np.nanmin(values) + np.nanmax(values)) / 2 else COLORS["dark"],
            )
    colorbar = axis.figure.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
    return colorbar


def plot_corrected_atlas(root: Path, summary: pd.DataFrame) -> None:
    scales = sorted(summary.init_scale.unique())
    betas = sorted(summary.beta.unique())
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.2))
    cb = heatmap(
        axes[0, 0],
        matrix(summary, "success_fraction", scales, betas),
        scales,
        betas,
        "Successful linear-first fraction",
        "YlGn",
        0,
        1,
        ".2f",
    )
    cb.set_label("Fraction of 3 seeds")
    cb = heatmap(
        axes[0, 1],
        matrix(summary, "trap_fraction", scales, betas),
        scales,
        betas,
        "Persistent linear-trap fraction (5k-step horizon)",
        "Oranges",
        0,
        1,
        ".2f",
    )
    cb.set_label("Fraction of 3 seeds")
    cb = heatmap(
        axes[1, 0],
        matrix(summary, "median_successful_plateau", scales, betas),
        scales,
        betas,
        "Median clean plateau among successful runs",
        "viridis",
        0,
        None,
        ".0f",
    )
    cb.set_label(r"$t_{50}^{(3)}-t_{90}^{(1)}$ (steps)")
    cb = heatmap(
        axes[1, 1],
        matrix(summary, "median_final_r2", scales, betas),
        scales,
        betas,
        "Median final held-out $R^2$",
        "magma",
        0.55,
        1.0,
        ".2f",
    )
    cb.set_label("Final $R^2$")
    fig.suptitle("Filtered $x^3$ phase pilot: corrected regime atlas", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save(fig, root, "corrected_regime_atlas")


def plot_seed_outcomes(root: Path, data: pd.DataFrame) -> None:
    scales = sorted(data.init_scale.unique())
    betas = sorted(data.beta.unique())
    fig, axis = plt.subplots(figsize=(6.4, 4.5))
    axis.set_xlim(-0.5, len(scales) - 0.5)
    axis.set_ylim(-0.5, len(betas) - 0.5)
    for yi, beta in enumerate(betas):
        for xi, scale in enumerate(scales):
            cell = data[(data.init_scale == scale) & (data.beta == beta)].sort_values("seed")
            for position, (_, row) in enumerate(cell.iterrows()):
                width = 0.24
                x0 = xi - 0.39 + position * 0.27
                axis.add_patch(
                    Rectangle(
                        (x0, yi - 0.34),
                        width,
                        0.68,
                        facecolor=OUTCOME_COLORS[row.outcome],
                        edgecolor="white",
                        linewidth=0.7,
                    )
                )
                axis.text(x0 + width / 2, yi, str(int(row.seed)), ha="center", va="center", fontsize=6.5, color="white" if row.outcome != "linear trap" else COLORS["dark"])
    axis.set_xticks(np.arange(len(scales)), [f"{x:g}" for x in scales])
    axis.set_yticks(np.arange(len(betas)), [f"{x:g}" for x in betas])
    axis.set(xlabel="Initialization scale $s$", ylabel=r"Tanh curvature $\beta$", title="Seed-level outcomes reveal a broad stochastic boundary")
    axis.grid(color=COLORS["light_gray"], lw=0.6)
    axis.set_axisbelow(True)
    axis.legend(
        handles=[Patch(facecolor=color, label=label) for label, color in OUTCOME_COLORS.items()],
        frameon=False,
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(0.0, -0.18),
    )
    fig.tight_layout()
    save(fig, root, "seed_level_outcomes")


REPRESENTATIVES = [
    (
        "long_plateau_s0.03_beta0.25_seed0.json",
        "Long successful plateau",
        r"$s=.03,\ \beta=.25$, seed 0",
    ),
    (
        "boundary_success_s0.1_beta1_seed0.json",
        "Boundary: success",
        r"$s=.1,\ \beta=1$, seed 0",
    ),
    (
        "boundary_trap_s0.1_beta1_seed1.json",
        "Boundary: linear trap",
        r"$s=.1,\ \beta=1$, seed 1",
    ),
    (
        "simultaneous_s1_beta2_seed1.json",
        "Nearly simultaneous",
        r"$s=1,\ \beta=2$, seed 1",
    ),
]


def load_curve(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def plot_representatives(root: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(11.0, 5.0), sharex="col")
    for col, (filename, heading, subtitle) in enumerate(REPRESENTATIVES):
        data = load_curve(root / "data" / "representatives" / filename)
        steps = np.asarray(data["steps"], dtype=float)
        order1 = np.asarray(data["val_component_recoveries"]["order_1"], dtype=float)
        order3 = np.asarray(data["val_component_recoveries"]["order_3"], dtype=float)
        loss = np.asarray(data["val_losses"], dtype=float)
        axes[0, col].plot(steps, order1, color=COLORS["blue"], lw=1.4, label=r"$\mathrm{He}_1$")
        axes[0, col].plot(steps, order3, color=COLORS["orange"], lw=1.4, label=r"$\mathrm{He}_3$")
        axes[0, col].axhline(0.5, color=COLORS["gray"], lw=0.6, ls=":")
        axes[0, col].axhline(0.9, color=COLORS["gray"], lw=0.6, ls="--")
        axes[0, col].set_ylim(-0.10, 1.20)
        axes[0, col].set_title(heading + "\n" + subtitle)
        axes[0, col].spines[["top", "right"]].set_visible(False)
        axes[1, col].plot(steps, loss, color=COLORS["dark"], lw=1.3)
        axes[1, col].axhline(0.4, color=COLORS["purple"], lw=0.9, ls="--")
        axes[1, col].set_yscale("log")
        axes[1, col].set_ylim(0.008, 0.60)
        axes[1, col].set_xlabel("Optimization step")
        axes[1, col].spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Target-component recovery")
    axes[1, 0].set_ylabel("Validation MSE")
    axes[0, 0].legend(frameon=False, loc="lower right")
    axes[1, 0].text(80, 0.43, "optimal linear MSE", color=COLORS["purple"], fontsize=6.5)
    fig.suptitle("Representative filtered $x^3$ learning trajectories", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save(fig, root, "representative_trajectories")


def plot_spectral_relationships(root: Path, data: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.2))
    successful = data[data.outcome == "successful linear-first"]
    scatter = axes[0].scatter(
        successful.initial_spectral_radius,
        successful.plateau_gap,
        c=successful.beta,
        cmap="viridis",
        s=28,
        edgecolors="white",
        linewidths=0.45,
    )
    axes[0].axvline(1.0, color=COLORS["gray"], lw=0.8, ls="--")
    axes[0].set(
        xlabel="Initial origin spectral radius",
        ylabel="Successful plateau (steps)",
        title="Long plateaus favor weak curvature\nand initially stable dynamics",
    )
    axes[0].spines[["top", "right"]].set_visible(False)
    cb = fig.colorbar(scatter, ax=axes[0], fraction=0.047, pad=0.03)
    cb.set_label(r"Curvature $\beta$")

    for outcome in OUTCOME_COLORS:
        subset = data[data.outcome == outcome]
        axes[1].scatter(
            subset.max_spectral_radius,
            subset.final_val_r2,
            s=28,
            color=OUTCOME_COLORS[outcome],
            alpha=0.85,
            edgecolors="white",
            linewidths=0.4,
            label=outcome,
        )
    axes[1].axvline(1.0, color=COLORS["gray"], lw=0.8, ls="--")
    axes[1].set(
        xlabel="Maximum origin spectral radius",
        ylabel="Final held-out $R^2$",
        title="Origin stability does not uniquely\nidentify the learning outcome",
    )
    axes[1].spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, loc="lower right", fontsize=6.5)
    fig.tight_layout()
    save(fig, root, "spectral_relationships")


def save_summaries(root: Path, data: pd.DataFrame, summary: pd.DataFrame) -> None:
    data.to_csv(root / "data" / "corrected_runs.csv", index=False)
    summary.to_csv(root / "data" / "corrected_conditions.csv", index=False)
    payload = {
        "classification": {
            "successful linear-first": "final R2 >= 0.90, final cubic recovery >= 0.75, and finite cubic t50",
            "linear trap": "linear recovery >= 0.80, no cubic t50, and final R2 >= 0.50",
            "failed": "missing final held-out R2",
            "other/partial": "all other completed runs",
        },
        "counts": data.outcome.value_counts().to_dict(),
        "n_runs": int(len(data)),
        "n_conditions": int(len(summary)),
        "dominant_observations": {
            "mixed_outcome_conditions": int(
                summary.query("success_fraction > 0 and success_fraction < 1").shape[0]
            ),
            "fully_successful_conditions": int(
                summary.query("success_fraction == 1").shape[0]
            ),
            "fully_trapped_conditions": int(
                summary.query("trap_fraction == 1").shape[0]
            ),
        },
    }
    with (root / "data" / "corrected_summary.json").open("w") as handle:
        json.dump(payload, handle, indent=2)


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    style()
    data = load_runs(root)
    summary = aggregate(data)
    save_summaries(root, data, summary)
    plot_corrected_atlas(root, summary)
    plot_seed_outcomes(root, data)
    plot_representatives(root)
    plot_spectral_relationships(root, data)
    print(root / "plots")


if __name__ == "__main__":
    main()
