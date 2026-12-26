#!/usr/bin/env python3
"""Build the reduced Figure 4: two contrasting learning trajectories."""

# Resolve this checkout before any environment-installed package.
from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '__notebook__.py')).resolve()
_layout_root = next((p for p in _layout_file.parents if (p / 'pyproject.toml').is_file()), None)
if _layout_root is not None:
    _layout_sys.path.insert(0, str(_layout_root))
    _layout_sys.path.insert(0, str(_layout_root / 'src'))


from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

from build_figure4_draft_v2 import C, LONG, OUT, RAPID, style, trajectory


def main():
    style()
    OUT.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(7.15, 4.15), constrained_layout=False)
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[1, 1.12],
        left=0.085,
        right=0.985,
        bottom=0.19,
        top=0.91,
        hspace=0.10,
        wspace=0.34,
    )

    a_top, a_bottom = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])
    b_top, b_bottom = fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])

    trajectory(
        a_top,
        a_bottom,
        LONG / "seed_2",
        "Resolved optimal-linear plateau",
        r"$s=0.5, \beta=0.5$, seed 2",
        "A",
        8000,
        annotation="plateau, then nonlinear acquisition",
    )
    trajectory(
        b_top,
        b_bottom,
        RAPID / "seed_0",
        "Overlapping acquisition",
        r"$s=3, \beta=2$, seed 0",
        "B",
        1000,
        rapid=True,
        annotation="no resolved linear plateau",
    )
    for ax in (a_top, b_top):
        ax.tick_params(axis="x", labelbottom=False)

    reference_handles = [
        Line2D([0], [0], color=C["zero"], lw=1.0, ls=(0, (2, 2)), label="zero predictor"),
        Line2D([0], [0], color=C["linear"], lw=1.1, ls=(0, (5, 3)), label="optimal linear predictor"),
        Line2D([0], [0], color=C["minimum"], lw=1.0, ls=(0, (1, 3)), label="Bayes minimum"),
    ]
    fig.legend(
        handles=reference_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.075),
        ncol=3,
        frameon=False,
        handlelength=3.0,
        columnspacing=2.2,
    )
    fig.text(
        0.5,
        0.025,
        r"Trajectory x-axes use $\log_{10}(t+1)$ spacing; tick labels show optimizer steps.",
        ha="center",
        fontsize=6.5,
        color="#555555",
    )

    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"figure4_reduced_v1.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)


if __name__ == "__main__":
    main()
