#!/usr/bin/env python3
"""Render signed displacement distributions as tilted 3D histogram curtains."""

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
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.stats import gaussian_kde

import compare_displacement_encodings as encodings


LABELS = ("Remaining\nbulk", "Nearest 5%\nof bulk", "Task\nmodes")
COLORS = ("#AFAFAF", "#4C78A8", "#7A5195")


def clean_3d_axis(axis, z_limit: float, y_limit: float, y_label: str) -> None:
    axis.set_xlim(-0.45, 2.45)
    axis.set_ylim(-0.015 * y_limit, 1.06 * y_limit)
    axis.set_zlim(-z_limit, z_limit)
    axis.set_xticks(range(3), LABELS)
    axis.set_yticks([0, 0.5 * y_limit, y_limit])
    axis.set_yticklabels(["0", f"{0.5 * y_limit:.2f}", f"{y_limit:.2f}"])
    axis.set_xlabel("")
    axis.set_ylabel(y_label, labelpad=5)
    axis.set_zlabel("")
    axis.tick_params(labelsize=8, pad=1)
    axis.view_init(elev=9, azim=-68)
    axis.set_box_aspect((2.35, 1.15, 1.65))
    axis.xaxis.pane.set_alpha(0)
    axis.yaxis.pane.set_alpha(0)
    axis.zaxis.pane.set_alpha(0)
    for current in (axis.xaxis, axis.yaxis, axis.zaxis):
        current._axinfo["grid"]["color"] = (0.78, 0.78, 0.78, 0.35)
        current._axinfo["grid"]["linewidth"] = 0.45


def add_zero_plane(axis, y_limit: float) -> None:
    xx, yy = np.meshgrid(np.linspace(-0.42, 2.42, 2), np.linspace(0, y_limit, 2))
    zz = np.zeros_like(xx)
    axis.plot_surface(xx, yy, zz, color="#777777", alpha=0.07, shade=False, linewidth=0)
    axis.plot([-0.42, 2.42], [0, 0], [0, 0], color="#444444", lw=1.3, ls="--")
    for x in range(3):
        axis.plot([x, x], [0, y_limit], [0, 0], color="#666666", lw=0.65, ls="--", alpha=0.8)


def add_points(axis, groups: list[np.ndarray], y_offset: float) -> None:
    rng = np.random.default_rng(17)
    for index, (values, color) in enumerate(zip(groups, COLORS)):
        shown = values if len(values) <= 180 else rng.choice(values, 180, replace=False)
        axis.scatter(np.full(len(shown), index), np.full(len(shown), y_offset), shown,
                     s=7 if index < 2 else 18, color=color,
                     alpha=0.18 if index == 0 else 0.45 if index == 1 else 0.9,
                     depthshade=False, linewidths=0)


def histogram_figure(groups: list[np.ndarray], output: Path) -> None:
    z_limit = 1.08 * max(np.max(np.abs(group)) for group in groups)
    bins = np.linspace(-z_limit, z_limit, 29)
    histograms = [np.histogram(group, bins=bins, weights=np.ones(len(group)) / len(group))[0] for group in groups]
    y_limit = 1.10 * max(np.max(histogram) for histogram in histograms)

    figure = plt.figure(figsize=(7.8, 4.9))
    axis = figure.add_subplot(111, projection="3d")
    for x, (histogram, color) in enumerate(zip(histograms, COLORS)):
        rectangles = []
        for low, high, height in zip(bins[:-1], bins[1:], histogram):
            rectangles.append([(x, 0, low), (x, height, low), (x, height, high), (x, 0, high)])
        collection = Poly3DCollection(rectangles, facecolor=color, edgecolor=color,
                                      linewidth=0.45, alpha=0.42)
        axis.add_collection3d(collection)
        centers = 0.5 * (bins[:-1] + bins[1:])
        axis.plot(np.full(len(centers), x), histogram, centers, color=color, lw=1.6)

    add_zero_plane(axis, y_limit)
    add_points(axis, groups, -0.010 * y_limit)
    clean_3d_axis(axis, z_limit, y_limit, "Mode fraction")
    axis.set_title("Histogram curtains", pad=8, fontsize=11)
    figure.text(0.018, 0.50, "Change in distance to nearest task pole", rotation=90,
                ha="center", va="center", fontsize=9)
    figure.text(0.055, 0.79, "away", rotation=90, ha="center", va="center", fontsize=8, color="#555555")
    figure.text(0.055, 0.25, "toward", rotation=90, ha="center", va="center", fontsize=8, color="#555555")
    figure.subplots_adjust(left=0.07, right=0.97, bottom=0.06, top=0.92)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=320, bbox_inches="tight", facecolor="white")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def density_figure(groups: list[np.ndarray], output: Path) -> None:
    z_limit = 1.08 * max(np.max(np.abs(group)) for group in groups)
    z_grid = np.linspace(-z_limit, z_limit, 300)
    bin_width = 2 * z_limit / 28
    densities = [gaussian_kde(group, bw_method=0.28)(z_grid) * bin_width for group in groups]
    y_limit = 1.08 * max(np.max(density) for density in densities)

    figure = plt.figure(figsize=(7.8, 4.9))
    axis = figure.add_subplot(111, projection="3d")
    for x, (density, color) in enumerate(zip(densities, COLORS)):
        vertices = [(x, 0, z_grid[0])]
        vertices.extend((x, float(value), float(z)) for value, z in zip(density, z_grid))
        vertices.append((x, 0, z_grid[-1]))
        axis.add_collection3d(Poly3DCollection([vertices], facecolor=color, edgecolor="none", alpha=0.34))
        axis.plot(np.full(len(z_grid), x), density, z_grid, color=color, lw=1.8)

    add_zero_plane(axis, y_limit)
    add_points(axis, groups, -0.010 * y_limit)
    clean_3d_axis(axis, z_limit, y_limit, "Mode density")
    axis.set_title("Smoothed density curtains", pad=8, fontsize=11)
    figure.text(0.018, 0.50, "Change in distance to nearest task pole", rotation=90,
                ha="center", va="center", fontsize=9)
    figure.text(0.055, 0.79, "away", rotation=90, ha="center", va="center", fontsize=8, color="#555555")
    figure.text(0.055, 0.25, "toward", rotation=90, ha="center", va="center", fontsize=8, color="#555555")
    figure.subplots_adjust(left=0.07, right=0.97, bottom=0.06, top=0.92)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=320, bbox_inches="tight", facecolor="white")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def oblique_figure(groups: list[np.ndarray], output: Path, direction: int = 1) -> None:
    """A paper-oriented axonometric projection without 3D-axis clutter."""
    z_limit = 1.08 * max(np.max(np.abs(group)) for group in groups)
    bins = np.linspace(-z_limit, z_limit, 29)
    histograms = [np.histogram(group, bins=bins, weights=np.ones(len(group)) / len(group))[0] for group in groups]
    y_limit = 1.10 * max(np.max(histogram) for histogram in histograms)
    bases = np.asarray([0.0, 1.28, 2.56])
    depth_width = direction * 0.48
    depth_rise = direction * 0.00145

    figure, axis = plt.subplots(figsize=(7.7, 3.75))
    zero_plane = np.asarray([
        [-0.25, 0], [2.82, 0], [2.82 + depth_width, depth_rise], [-0.25 + depth_width, depth_rise]
    ])
    axis.fill(zero_plane[:, 0], zero_plane[:, 1], color="#777777", alpha=0.07, linewidth=0, zorder=0)
    axis.plot([-0.25, 2.82], [0, 0], color="#444444", lw=1.1, ls="--", zorder=1)
    axis.plot([-0.25 + depth_width, 2.82 + depth_width], [depth_rise, depth_rise],
              color="#888888", lw=0.65, ls="--", zorder=1)

    rng = np.random.default_rng(17)
    for base, values, histogram, color in zip(bases, groups, histograms, COLORS):
        for low, high, height in zip(bins[:-1], bins[1:], histogram):
            depth = height / y_limit
            polygon = np.asarray([
                [base, low],
                [base + depth_width * depth, low + depth_rise * depth],
                [base + depth_width * depth, high + depth_rise * depth],
                [base, high],
            ])
            axis.fill(polygon[:, 0], polygon[:, 1], facecolor=color, edgecolor=color,
                      alpha=0.34, linewidth=0.45, zorder=2)
        axis.plot([base, base + depth_width], [0, depth_rise], color="#777777",
                  lw=0.6, ls="--", zorder=1)
        shown = values if len(values) <= 180 else rng.choice(values, 180, replace=False)
        axis.scatter(np.full(len(shown), base), shown, s=7 if len(values) > 20 else 18,
                     color=color, alpha=0.18 if len(values) > 500 else 0.45 if len(values) > 20 else 0.9,
                     linewidths=0, zorder=4)
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        axis.vlines(base, q1, q3, color="#222222", lw=2.4, zorder=5)
        axis.hlines(median, base - 0.08, base + 0.08, color="#222222", lw=1.3, zorder=6)

    if direction > 0:
        axis.annotate("mode fraction", xy=(3.24, -0.0112), xytext=(2.83, -0.0126),
                      arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.9},
                      color="#555555", fontsize=8, ha="left", va="center", rotation=10)
        axis.set_xlim(-0.32, 3.34)
        axis.set_ylim(-z_limit, z_limit + abs(depth_rise) * 1.08)
        title = "Oblique histogram curtains"
    else:
        axis.annotate("mode fraction", xy=(1.98, -0.0130), xytext=(2.43, -0.0113),
                      arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.9},
                      color="#555555", fontsize=8, ha="right", va="center", rotation=-10)
        axis.set_xlim(-0.80, 2.90)
        axis.set_ylim(-z_limit - abs(depth_rise) * 1.08, z_limit)
        title = "Outward histogram curtains"
    axis.text(2.82, 0.00015, "zero", color="#555555", fontsize=8, ha="right", va="bottom")
    axis.set_xticks(bases, LABELS)
    axis.set_ylabel("Change in distance to nearest task pole")
    axis.set_title(title, fontsize=11)
    axis.spines[["top", "right", "bottom"]].set_visible(False)
    axis.tick_params(axis="x", length=0, pad=7)
    axis.tick_params(labelsize=8)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=320, bbox_inches="tight", facecolor="white")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("original_root", type=Path)
    parser.add_argument("extra_root", type=Path)
    parser.add_argument("output_stem", type=Path)
    args = parser.parse_args()
    rows = encodings.get_groups(args.original_root, args.extra_root)
    groups = [np.asarray([row["radial"] for row in group]) for group in rows]
    histogram_figure(groups, args.output_stem.with_name(args.output_stem.name + "_histogram.png"))
    density_figure(groups, args.output_stem.with_name(args.output_stem.name + "_density.png"))
    oblique_figure(groups, args.output_stem.with_name(args.output_stem.name + "_oblique.png"))
    oblique_figure(groups, args.output_stem.with_name(args.output_stem.name + "_oblique_outward.png"), direction=-1)


if __name__ == "__main__":
    main()
