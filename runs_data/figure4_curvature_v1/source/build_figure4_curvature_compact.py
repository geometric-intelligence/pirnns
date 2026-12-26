#!/usr/bin/env python3
"""Build a compact two-panel Figure 4: exemplar plus curvature sweep."""

from __future__ import annotations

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

from build_figure4_curvature_v1 import (
    BETAS,
    BETA_COLORS,
    C,
    LONG,
    PDF_DIR,
    PREVIEW_DIR,
    clean_axis,
    load_beta_family,
    median_band,
    panel_letter,
    refs,
    setup_log1p_x,
    style,
    trajectory,
)


def curvature_panel(top: plt.Axes, bottom: plt.Axes) -> None:
    family = load_beta_family(init_scale=1.0)
    panel_letter(top, "B")
    top.set_title("Curvature compresses the linear-first phase", fontweight="bold", pad=6)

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
        columnspacing=1.0,
        handlelength=1.5,
        borderaxespad=0,
    )

    reference_values = refs()
    bottom.axhline(reference_values["zero"], color=C["zero"], lw=0.85, ls=(0, (2, 2)))
    bottom.axhline(
        reference_values["through_he1"],
        color=C["linear"],
        lw=1.0,
        ls=(0, (5, 3)),
    )
    bottom.axhline(0.0, color=C["minimum"], lw=0.8, ls=(0, (1, 3)))
    bottom.text(
        55,
        reference_values["through_he1"] * 1.09,
        "optimal linear",
        color=C["linear"],
        fontsize=6.0,
    )
    bottom.set_yscale("log")
    bottom.set_ylim(8e-3, 1.18)
    bottom.set_ylabel("Validation MSE")
    bottom.set_xlabel("Optimizer step")

    for axis in (top, bottom):
        setup_log1p_x(axis, 5000)
        clean_axis(axis)
    top.tick_params(axis="x", labelbottom=False)


def main() -> None:
    style()
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(7.15, 4.35), constrained_layout=False)
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.0, 1.12],
        left=0.085,
        right=0.985,
        bottom=0.20,
        top=0.93,
        hspace=0.10,
        wspace=0.34,
    )

    trajectory(
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[1, 0]),
        LONG,
        "Resolved optimal-linear plateau",
        r"$s=0.5,\ \beta=0.5$, seed 2",
        "A",
        8000,
        "plateau, then nonlinear acquisition",
    )
    curvature_panel(fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1]))

    reference_handles = [
        Line2D([0], [0], color=C["zero"], lw=1.0, ls=(0, (2, 2)), label="zero predictor"),
        Line2D(
            [0],
            [0],
            color=C["linear"],
            lw=1.1,
            ls=(0, (5, 3)),
            label="optimal linear predictor",
        ),
        Line2D([0], [0], color=C["minimum"], lw=1.0, ls=(0, (1, 3)), label="Bayes minimum"),
    ]
    fig.legend(
        handles=reference_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.075),
        ncol=3,
        frameon=False,
        handlelength=3.0,
        columnspacing=2.1,
    )
    fig.text(
        0.5,
        0.025,
        r"Panel B: $s=1$; bands span three seeds. Trajectory axes use $\log_{10}(t+1)$ spacing.",
        ha="center",
        fontsize=6.2,
        color="#555555",
    )

    preview = PREVIEW_DIR / "figure4_curvature_compact_v1"
    fig.savefig(preview.with_suffix(".png"), dpi=300)
    fig.savefig(preview.with_suffix(".svg"))
    fig.savefig(PDF_DIR / "figure4_curvature_compact_v1.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
