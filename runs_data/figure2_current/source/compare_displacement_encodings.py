#!/usr/bin/env python3
"""Compare alternative encodings of the five-seed displacement distributions."""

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

import analyze_n512_spectral_extra_seeds as analysis


LABELS = ("Remaining\nbulk", "Nearest 5%\nof bulk", "Task\nmodes")
COLORS = ("#B8B8B8", "#4C78A8", "#7A5195")


def get_groups(original_root: Path, extra_root: Path) -> list[list[dict]]:
    original_tracked = analysis.load(original_root / "spectral_clearance_tracked.json")
    extra_tracked = analysis.load(extra_root / "n512_extra_spectral_clearance_tracked.json")
    rows = original_tracked["rows"] + extra_tracked["rows"]
    spectra = analysis.load(original_root / "highg_endpoint_spectra_all_seeds.json")
    spectra.update(analysis.load(extra_root / "n512_extra_highg_endpoint_spectra.json"))
    targets = analysis.complex_array(original_tracked["targets"])
    bulk, task = analysis.analyze(rows, spectra, targets)
    return [
        [row for row in bulk if not row["near"]],
        [row for row in bulk if row["near"]],
        task,
    ]


def decorate_category_axis(axis: plt.Axes, limit: float) -> None:
    axis.axhline(0, color="#777777", lw=0.7, ls="--", zorder=0)
    axis.set_xlim(-0.48, 2.48)
    axis.set_ylim(-limit, limit)
    axis.set_xticks(range(3), LABELS)
    axis.set_ylabel("Change in distance to nearest task pole", fontsize=8.5)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("original_root", type=Path)
    parser.add_argument("extra_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    groups = get_groups(args.original_root, args.extra_root)
    values = [np.asarray([row["radial"] for row in rows]) for rows in groups]
    limit = 1.08 * max(np.max(np.abs(group)) for group in values)
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.25))

    # Exact categorical positions: honest but heavily overplotted.
    for index, (group, color) in enumerate(zip(values, COLORS)):
        axes[0].scatter(np.full(len(group), index), group, s=8 if index < 2 else 22,
                        color=color, alpha=0.10 if index == 0 else 0.35 if index == 1 else 0.85,
                        linewidths=0, rasterized=index < 2)
        q1, median, q3 = np.quantile(group, [0.25, 0.5, 0.75])
        axes[0].vlines(index, q1, q3, color="#222222", lw=3.0, zorder=5)
        axes[0].hlines(median, index - 0.15, index + 0.15, color="#222222", lw=1.5, zorder=6)
    decorate_category_axis(axes[0], limit)
    axes[0].set_title("Points centered exactly", fontsize=10)

    # Violin width has an explicit interpretation: estimated mode density.
    parts = axes[1].violinplot(values, positions=np.arange(3), widths=0.62,
                               showmeans=False, showmedians=False, showextrema=False,
                               bw_method=0.28)
    for body, color in zip(parts["bodies"], COLORS):
        body.set_facecolor(color)
        body.set_edgecolor("none")
        body.set_alpha(0.42)
    for index, (rows, group) in enumerate(zip(groups, values)):
        q1, median, q3 = np.quantile(group, [0.25, 0.5, 0.75])
        axes[1].vlines(index, q1, q3, color="#222222", lw=3.0, zorder=5)
        axes[1].hlines(median, index - 0.15, index + 0.15, color="#222222", lw=1.5, zorder=6)
        seed_medians = [np.median([row["radial"] for row in rows if row["seed"] == seed]) for seed in range(5)]
        axes[1].scatter(np.full(5, index), seed_medians, s=22, marker="o",
                        facecolor="white", edgecolor=color, linewidth=1.0, zorder=7)
    decorate_category_axis(axes[1], limit)
    axes[1].set_title("Violin width = mode density", fontsize=10)

    # Overlaid normalized histograms make the distributional comparison direct.
    bins = np.linspace(-limit, limit, 37)
    for group, color, label in zip(values, COLORS, ("Remaining bulk", "Nearest 5%", "Task modes")):
        weights = np.ones(len(group)) / len(group)
        axes[2].hist(group, bins=bins, weights=weights, histtype="step", linewidth=1.5,
                     color=color, label=label)
    axes[2].axvline(0, color="#777777", lw=0.7, ls="--")
    axes[2].set_xlim(-limit, limit)
    axes[2].set_xlabel("Change in distance to nearest task pole", fontsize=8.5)
    axes[2].set_ylabel("Fraction of modes per bin", fontsize=8.5)
    axes[2].set_title("Normalized histograms", fontsize=10)
    axes[2].legend(frameon=False, fontsize=7)
    axes[2].spines[["top", "right"]].set_visible(False)
    axes[2].tick_params(labelsize=8)

    fig.tight_layout(w_pad=2.3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
