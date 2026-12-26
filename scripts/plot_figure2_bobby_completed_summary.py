#!/usr/bin/env python3
"""Plot compact diagnostics from the completed Bobby N=512 runs."""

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

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def mean_sem(values):
    values = np.asarray(values, dtype=float)
    sem = values.std(ddof=1) / np.sqrt(values.size) if values.size > 1 else 0.0
    return values.mean(), sem


def main():
    args = parse_args()
    records = json.loads(args.summary.read_text())["records"]
    gains = [0.3, 0.5, 0.7, 0.9, 0.99]
    cmap = plt.get_cmap("YlOrRd")
    colors = [cmap(value) for value in np.linspace(0.3, 0.9, len(gains))]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.25), constrained_layout=True)

    standard = {
        gain: [r for r in records if r["condition"] == f"s1_g{gain}"]
        for gain in gains
    }
    fixed = {}
    for gain in gains:
        condition = "s1_g0.5" if gain == 0.5 else f"fixedprod_g{gain}"
        fixed[gain] = [r for r in records if r["condition"] == condition]

    for collection, label, marker, linestyle in (
        (standard, r"$s=1$", "o", "-"),
        (fixed, r"$g s=0.5$", "s", "--"),
    ):
        means, sems = zip(
            *(mean_sem([row["final_val_loss"] for row in collection[g]]) for g in gains)
        )
        axes[0].errorbar(
            gains, means, yerr=sems, marker=marker, linestyle=linestyle,
            color="#8c2d04" if label == r"$s=1$" else "#636363",
            linewidth=1.8, markersize=5, capsize=2.5, label=label,
        )
    axes[0].set(xlabel="Recurrent gain $g$", ylabel="Final validation MSE")
    axes[0].legend(frameon=False, fontsize=8)

    for tag, marker, linestyle, alpha in (
        ("init", "o", "--", 0.75),
        ("final", "o", "-", 1.0),
    ):
        means, sems = zip(
            *(
                mean_sem([
                    row["spectral"][tag]["bulk_max_real_excluding_residue_modes"]
                    for row in standard[g]
                ])
                for g in gains
            )
        )
        axes[1].errorbar(
            gains, means, yerr=sems, marker=marker, linestyle=linestyle,
            color="#d7301f" if tag == "final" else "#737373",
            alpha=alpha, linewidth=1.8, markersize=5, capsize=2.5,
            label=tag.capitalize(),
        )
    for pole, color in zip((0.99, 0.995, 0.9975), colors[2:]):
        axes[1].axhline(pole, color=color, linewidth=0.9, alpha=0.65)
    axes[1].set(xlabel="Recurrent gain $g$", ylabel="Bulk maximum $\mathrm{Re}(\lambda)$")
    axes[1].legend(frameon=False, fontsize=8)

    width = 0.035
    initial_means = [
        np.mean([r["spectral"]["init"]["n_unused_modes_in_target_region"] for r in standard[g]])
        for g in gains
    ]
    final_means = [
        np.mean([r["spectral"]["final"]["n_unused_modes_in_target_region"] for r in standard[g]])
        for g in gains
    ]
    axes[2].bar(np.asarray(gains) - width / 2, initial_means, width=width,
                color="#bdbdbd", label="Init")
    axes[2].bar(np.asarray(gains) + width / 2, final_means, width=width,
                color="#d7301f", label="Final")
    axes[2].set(
        xlabel="Recurrent gain $g$",
        ylabel=r"Unused modes with $\mathrm{Re}(\lambda)\geq0.99$",
        xticks=gains,
    )
    axes[2].legend(frameon=False, fontsize=8)

    for label, axis in zip("ABC", axes):
        axis.text(-0.17, 1.05, label, transform=axis.transAxes,
                  fontsize=13, fontweight="bold", va="top")
        axis.spines[["top", "right"]].set_visible(False)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220, bbox_inches="tight")
    print(args.out)


if __name__ == "__main__":
    main()
