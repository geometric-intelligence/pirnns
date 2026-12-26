#!/usr/bin/env python3
"""Render the enlarged latent-geometry triptych proposed for Figure 3C."""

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
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plot_figure3_mse_draft as base
from plot_figure3_reduced_scaffold_draft import (
    _geometry_triptych,
    _state_legend_handles,
)


def parse_args() -> argparse.Namespace:
    source_dir = Path(__file__).resolve().parent
    figure_dir = source_dir.parent
    repo_root = source_dir.parents[4]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rich-dir", type=Path, default=figure_dir / "data" / "rich_mse"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "output" / "pdf" / "figure3_panel_c_geometry_triptych.pdf",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base.style()
    fig = plt.figure(figsize=(9.6, 3.15))
    grid = fig.add_gridspec(
        1, 3, left=0.005, right=0.995, bottom=0.12, top=0.81, wspace=-0.20
    )
    axes = [fig.add_subplot(grid[0, index], projection="3d") for index in range(3)]
    rich_dir = args.rich_dir.resolve()
    explained = _geometry_triptych(axes, rich_dir)
    n_trajectories, cloud_points = base.geometry_sampling(rich_dir)

    fig.text(
        0.025,
        0.955,
        "C  Latent-state geometry",
        ha="left",
        va="top",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.text(
        0.025,
        0.895,
        "analytic linear scaffold  →  post-BCL network  →  nonlinear memory attractors",
        ha="left",
        va="top",
        fontsize=7.0,
        color=base.COLORS["gray"],
    )
    for left_axis, right_axis in zip(axes[:-1], axes[1:]):
        left_box = left_axis.get_position()
        right_box = right_axis.get_position()
        fig.text(
            0.5 * (left_box.x1 + right_box.x0),
            0.5 * (left_box.y0 + left_box.y1),
            "→",
            fontsize=12,
            color=base.COLORS["gray"],
            ha="center",
            va="center",
        )
    fig.text(
        0.245,
        0.092,
        r"memory state $(y_{100},y_{200},y_{400})$:",
        fontsize=6.2,
        color=base.COLORS["gray"],
        ha="right",
        va="center",
    )
    fig.legend(
        handles=_state_legend_handles(),
        loc="lower left",
        bbox_to_anchor=(0.25, 0.075),
        ncol=8,
        frameon=False,
        fontsize=6.2,
        handletextpad=0.25,
        columnspacing=0.85,
        borderaxespad=0,
    )
    fig.text(
        0.025,
        0.012,
        f"C2–C3: shared PCA basis ({100 * explained:.1f}% variance), independently scaled views. "
        f"{n_trajectories:,} matched inference sequences; {cloud_points:,} sampled states per view. "
        "Bullseye: stable origin; red X: unstable origin.\n"
        "Filled circles are centroids; diamonds are stable fixed points; views are independently scaled.",
        ha="left",
        va="bottom",
        fontsize=5.8,
        color=base.COLORS["gray"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, facecolor="white", dpi=600)
    fig.savefig(args.output.with_suffix(".png"), facecolor="white", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
