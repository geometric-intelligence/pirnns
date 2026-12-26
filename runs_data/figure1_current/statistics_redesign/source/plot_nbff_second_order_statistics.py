#!/usr/bin/env python3
"""Draft Figure 1 visualization of NBFF second-order statistics."""

from __future__ import annotations

# Resolve this checkout before any environment-installed package.
from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '__notebook__.py')).resolve()
_layout_root = next((p for p in _layout_file.parents if (p / 'pyproject.toml').is_file()), None)
if _layout_root is not None:
    _layout_sys.path.insert(0, str(_layout_root))
    _layout_sys.path.insert(0, str(_layout_root / 'src'))


from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


TASK_COLORS = ["#3B6FB6", "#B34C8C", "#2A9D78"]
NEUTRAL = "#5F6368"
LIGHT = "#D8DADD"


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def finish_axis(axis: plt.Axes) -> None:
    axis.axvline(0, color=LIGHT, lw=0.65, zorder=0)
    axis.axhline(0, color=LIGHT, lw=0.65, zorder=0)
    axis.set_xlim(-450, 450)
    axis.set_xticks([-400, 0, 400])
    axis.set_xlabel(r"Lag $\ell$ (steps)")
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(direction="out", length=3)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    panel_dir = root / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)

    style()
    timescales = np.asarray([100, 200, 400], dtype=float)
    probabilities = 1.0 / timescales
    retention = 1.0 - probabilities
    amplitude = 1.0
    lags = np.arange(-450, 451)

    c_yx = np.zeros((timescales.size, lags.size))
    causal = lags >= 0
    for index, (probability, keep) in enumerate(zip(probabilities, retention)):
        c_yx[index, causal] = amplitude * probability * keep ** lags[causal]
    c_yy = retention[:, None] ** np.abs(lags[None, :])

    fig, axes = plt.subplots(1, 3, figsize=(7.25, 3.85))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.68, bottom=0.34, wspace=0.36)

    # C_xx: temporally white input, with channel-dependent variance a^2 p_i.
    axis = axes[0]
    for probability, color in zip(probabilities, TASK_COLORS):
        value = amplitude**2 * probability
        axis.vlines(0, 0, value, color=color, lw=1.2, alpha=0.9)
        axis.scatter([0], [value], color=color, s=23, zorder=3)
    finish_axis(axis)
    axis.set_ylim(-0.0005, 0.011)
    axis.set_ylabel("Covariance")
    axis.set_title(r"Input autocovariance $C_{xx}(\ell)$", loc="left", fontweight="semibold")
    axis.text(
        0.03, 0.91, r"$C_{xx}(\ell)=a^2P\,\delta_{\ell0}$",
        transform=axis.transAxes, fontsize=8,
    )
    axis.text(
        0.97, 0.77, "off-diagonal\nentries = 0",
        transform=axis.transAxes, ha="right", va="top", color=NEUTRAL, fontsize=7,
    )

    # C_yx: the causal statistic that exposes each predictive timescale.
    axis = axes[1]
    for index, color in enumerate(TASK_COLORS):
        axis.plot(lags, c_yx[index], color=color, lw=1.8)
    finish_axis(axis)
    axis.set_ylim(-0.0005, 0.011)
    axis.set_title(r"Cross-covariance $C_{yx}(\ell)$", loc="left", fontweight="semibold")
    axis.text(
        0.03, 0.91,
        r"$C_{yx}(\ell)=aQ^\ell P\,\mathbf{1}_{\ell\geq0}$",
        transform=axis.transAxes, fontsize=8,
    )
    axis.text(
        0.97, 0.77, "causal, one-sided\ndecay",
        transform=axis.transAxes, ha="right", va="top", color=NEUTRAL, fontsize=7,
    )

    # C_yy: symmetric target autocovariance.
    axis = axes[2]
    for index, color in enumerate(TASK_COLORS):
        axis.plot(lags, c_yy[index], color=color, lw=1.8)
    finish_axis(axis)
    axis.set_ylim(-0.04, 1.06)
    axis.set_title(r"Target autocovariance $C_{yy}(\ell)$", loc="left", fontweight="semibold")
    axis.text(
        0.03, 0.91, r"$C_{yy}(\ell)=Q^{|\ell|}$",
        transform=axis.transAxes, fontsize=8,
    )
    axis.text(
        0.97, 0.77, "symmetric target\nvariability",
        transform=axis.transAxes, ha="right", va="top", color=NEUTRAL, fontsize=7,
    )

    fig.suptitle(
        "Second-order task statistics determine the optimal causal linear predictor",
        x=0.075, y=0.97, ha="left", fontsize=10.5, fontweight="semibold",
    )
    fig.text(
        0.075, 0.88,
        r"$P=\mathrm{diag}(p_1,p_2,p_3)$, $Q=I-P$; each covariance is a matrix-valued sequence in $\ell$.",
        ha="left", va="center", fontsize=8, color=NEUTRAL,
    )

    legend = [
        Line2D([], [], color=color, lw=2,
               label=rf"$\tau={int(tau)}$ ($p={1/tau:g}$)")
        for tau, color in zip(timescales, TASK_COLORS)
    ]
    fig.legend(
        handles=legend, loc="upper right", bbox_to_anchor=(0.985, 0.845),
        ncol=3, frameon=False, columnspacing=1.0, handlelength=1.7,
    )

    fig.text(
        0.08, 0.105,
        r"$\mathbf{C}_{xx},\ \mathbf{C}_{yx}$",
        ha="left", va="center", fontsize=9.2, fontweight="semibold",
    )
    fig.text(0.23, 0.105, r"$\longrightarrow$",
             ha="center", va="center", fontsize=13)
    fig.text(0.23, 0.14, "causal Wiener-Hopf",
             ha="center", va="center", fontsize=7.2, color=NEUTRAL)
    fig.text(
        0.45, 0.105,
        r"$C_{yx}(\ell)=\sum_{k\geq0}H_k^\star C_{xx}(\ell-k)$",
        ha="center", va="center", fontsize=9,
    )
    fig.text(0.68, 0.105, r"$\Longrightarrow$", ha="center", va="center", fontsize=11)
    fig.text(
        0.80, 0.105,
        r"$H_k^\star=a^{-1}Q^k$",
        ha="center", va="center", fontsize=10, fontweight="semibold",
    )
    stem = panel_dir / "fig1_nbff_second_order_statistics_v2"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", transparent=True)
    fig.savefig(stem.with_suffix(".png"), dpi=350, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
