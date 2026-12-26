#!/usr/bin/env python3
"""Build a color-semantics variant of the six-panel Figure 2 draft."""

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
import plot_figure2_six_panel_draft as base


GAIN_TREND_COLORS = tuple(plt.get_cmap("viridis")(value) for value in (0.18, 0.38, 0.58, 0.78))
GAIN_EXCEPTION_COLOR = "#CC79A7"
TOWARD_COLOR = "#3B6FB6"
AWAY_COLOR = "#E67E22"
NEAR_BULK_COLOR = "#4C78A8"
TASK_CATEGORY_COLOR = "#7A5195"


def parse_args() -> argparse.Namespace:
    figure_root = Path(__file__).resolve().parents[1]
    workspace_root = Path(__file__).resolve().parents[5]
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=figure_root)
    parser.add_argument("--gain-root", type=Path, default=figure_root.parent / "figure2_bobby_n512_completed")
    parser.add_argument("--output", type=Path, default=workspace_root / "output" / "pdf" / "figure2_six_panel_categorical_e.pdf")
    parser.add_argument("--preview", type=Path, default=workspace_root / "tmp" / "pdfs" / "figure2_six_panel_categorical_e" / "figure2_six_panel_categorical_e.png")
    return parser.parse_args()


def plot_c_high_gain(axis: plt.Axes, gain_root: Path) -> None:
    tracked = base.load_json(gain_root / "spectral_clearance_tracked.json")
    spectra = base.load_json(gain_root / "highg_endpoint_spectra_all_seeds.json")["0.99_0"]
    initial = np.asarray(spectra["initial"], dtype=float)
    final = np.asarray(spectra["final"], dtype=float)
    rows = sorted(
        [row for row in tracked["rows"] if row["gain"] == 0.99 and row["seed"] == 0],
        key=lambda row: row["step"],
    )
    matched = np.asarray([row["matched"] for row in rows], dtype=float)
    targets = np.asarray(tracked["targets"], dtype=float)

    axis.scatter(initial[:, 0], initial[:, 1], s=3.4, facecolors="none", edgecolors=base.GRAY, alpha=0.28, linewidths=0.3, rasterized=True)
    axis.scatter(final[:, 0], final[:, 1], s=3.2, color=base.DARK, alpha=0.20, linewidths=0, rasterized=True)
    for index, color in enumerate(base.TASK_COLORS):
        axis.plot(matched[:, index, 0], matched[:, index, 1], color=color, linewidth=1.25, zorder=4)
        axis.scatter(matched[0, index, 0], matched[0, index, 1], s=16, marker="o", facecolor="white", edgecolor=color, linewidth=0.8, zorder=5)
        axis.scatter(matched[-1, index, 0], matched[-1, index, 1], s=18, marker="D", color=color, edgecolor="white", linewidth=0.25, zorder=6)
        axis.scatter(targets[index, 0], targets[index, 1], s=20, marker="x", color=color, linewidth=0.9, zorder=6)

    x_min = targets[:, 0].min() - 0.015
    x_max = 1.002
    half_span = 0.5 * (x_max - x_min)
    axis.set_xlim(x_min, x_max)
    axis.set_ylim(-half_span, half_span)
    axis.set_aspect("equal", adjustable="box")
    axis.axhline(0, color="#E5E5E5", linewidth=0.5, zorder=0)
    axis.set(xlabel=r"$\mathrm{Re}(\lambda)$", ylabel=r"$\mathrm{Im}(\lambda)$", title=r"Near-pole spectrum at $g=0.99$")
    axis.ticklabel_format(axis="both", style="plain", useOffset=False)
    handles = [
        plt.Line2D([0], [0], marker="o", markersize=3.5, linestyle="none", markerfacecolor="none", markeredgecolor=base.GRAY, label="initial bulk"),
        plt.Line2D([0], [0], marker="o", markersize=3.5, linestyle="none", markerfacecolor=base.DARK, markeredgecolor="none", alpha=0.35, label="final bulk"),
        plt.Line2D([0], [0], marker="D", markersize=3.5, linestyle="none", markerfacecolor=base.GRAY, markeredgecolor="white", label="tracked mode"),
        plt.Line2D([0], [0], marker="x", markersize=4.0, linestyle="none", color=base.GRAY, label="task pole"),
    ]
    axis.legend(handles=handles, loc="lower left", frameon=False, ncol=2, columnspacing=0.65, handletextpad=0.25, borderaxespad=0.25, fontsize=5.7)
    base.panel_label(axis, "C")


def plot_d_semantic(axis: plt.Axes, gain_root: Path) -> None:
    colors = GAIN_TREND_COLORS + (GAIN_EXCEPTION_COLOR,)
    for gain, color in zip(base.GAIN_VALUES, colors):
        directory = gain_root / "runs" / f"s1_g{gain}"
        if not directory.exists():
            directory = gain_root / "runs" / f"g{gain}"
        runs = [base.load_json(path) for path in sorted(directory.glob("seed_*/training_losses.json"))]
        steps = np.asarray(runs[0]["steps"], dtype=float)
        values = np.asarray([run["val_losses"] for run in runs], dtype=float)
        mean = values.mean(axis=0)
        sem = values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
        is_exception = gain == 0.99
        axis.fill_between(steps, mean - sem, mean + sem, color=color, alpha=0.11 if not is_exception else 0.17, linewidth=0)
        axis.plot(steps, mean, color=color, linewidth=1.15 if not is_exception else 1.65, linestyle="--" if is_exception else "-", label=rf"$g={gain}$")
    axis.set_xscale("log")
    axis.set_yscale("log")
    title = "Gain controls learning speed"
    if "n128" in gain_root.name.lower():
        title += r" ($N=128$)"
    axis.set(xlim=(10, 4000), ylim=(0.45, 1.03), xlabel="Optimization step", ylabel="Validation MSE", title=title)
    axis.set_xticks([10, 100, 1000, 4000], labels=["10", "100", "1000", "4000"])
    axis.set_yticks([0.5, 0.6, 0.8, 1.0])
    axis.get_yaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}"))
    axis.get_yaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    base.simplify_axis(axis)
    axis.legend(loc="upper right", frameon=False, ncol=2, columnspacing=0.7, handlelength=1.6, borderaxespad=0.25, fontsize=5.7)
    base.panel_label(axis, "D")


def plot_e_semantic(axis: plt.Axes, bulk: list[dict], task: list[dict]) -> None:
    groups = [
        ("Remaining\nbulk", [row for row in bulk if not row["near"]], "#B8B8B8"),
        ("Nearest 5%\nof bulk", [row for row in bulk if row["near"]], NEAR_BULK_COLOR),
        ("Task\nmodes", task, TASK_CATEGORY_COLOR),
    ]
    radial_max = 1.08 * max(abs(row["radial"]) for _, rows, _ in groups for row in rows)
    for group_index, (_, rows, color) in enumerate(groups):
        values = np.asarray([row["radial"] for row in rows])
        shown = rows[:: max(1, int(np.ceil(len(rows) / 500)))]
        jitter = np.asarray([(((index * 37) % 101) / 100 - 0.5) * 0.30 for index in range(len(shown))])
        axis.scatter(group_index + jitter, [row["radial"] for row in shown], s=4 if group_index < 2 else 12, color=color, alpha=0.25 if group_index < 2 else 0.88, linewidths=0, rasterized=group_index < 2)
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        axis.plot([group_index, group_index], [q1, q3], color=color, linewidth=4.0, solid_capstyle="butt")
        axis.plot([group_index - 0.12, group_index + 0.12], [median, median], color=base.DARK, linewidth=1.5)
        axis.text(group_index + 0.14, median, f"{median:+.4f}", va="center", fontsize=5.8)
    axis.axhline(0, color=base.GRAY, linewidth=0.65, linestyle=(0, (3, 2)))
    axis.set(xlim=(-0.48, 2.48), ylim=(-radial_max, radial_max), xticks=range(3), xticklabels=[group[0] for group in groups], ylabel="Change in distance to nearest task pole", title="Selective movement around task poles")
    axis.text(0.02, 0.98, "away", transform=axis.transAxes, va="top", fontsize=5.8, color=base.GRAY)
    axis.text(0.02, 0.02, "toward", transform=axis.transAxes, va="bottom", fontsize=5.8, color=base.GRAY)
    base.simplify_axis(axis)
    base.panel_label(axis, "E")


def plot_f_before_after(axis: plt.Axes, bulk: list[dict], task: list[dict], targets: np.ndarray) -> None:
    selected_bulk = []
    for seed in sorted({row["seed"] for row in bulk}):
        seed_rows = [row for row in bulk if row["seed"] == seed]
        count = max(1, round(0.01 * len(seed_rows)))
        selected_bulk.extend(
            sorted(seed_rows, key=lambda row: min(abs(row["z0"] - target) for target in targets))[:count]
        )
    rows = selected_bulk + task
    task_colors = dict(zip(base.TASK_TIMESCALES, base.TASK_COLORS))
    coordinates = [row["z0"] for row in rows] + [row["z1"] for row in rows] + list(targets)
    real = np.asarray([value.real for value in coordinates])
    imag = np.asarray([value.imag for value in coordinates])
    x_pad = 0.06 * np.ptp(real)
    y_pad = 0.08 * np.ptp(imag)
    xlim = (real.min() - x_pad, real.max() + x_pad)
    ylim = (imag.min() - y_pad, imag.max() + y_pad)
    axis.set_axis_off()
    before = axis.inset_axes([0.00, 0.08, 0.47, 0.66])
    after = axis.inset_axes([0.53, 0.08, 0.47, 0.66])
    for child, key, title in ((before, "z0", "Before training"), (after, "z1", "After training")):
        for row in rows:
            is_task = "tau" in row
            color = task_colors[row["tau"]] if is_task else base.GRAY
            child.scatter(
                row[key].real,
                row[key].imag,
                s=18 if is_task else 9,
                marker="o",
                facecolor=color,
                edgecolor="white" if is_task else color,
                linewidth=0.35,
                alpha=0.95 if is_task else 0.58,
                zorder=4 if is_task else 2,
            )
        child.scatter(targets.real, targets.imag, s=19, marker="d", facecolor="black", edgecolor="white", linewidth=0.3, zorder=6)
        child.axhline(0, color="#E5E5E5", linewidth=0.5, zorder=0)
        child.set(xlim=xlim, ylim=ylim, title=title)
        child.ticklabel_format(axis="both", style="plain", useOffset=False)
        child.set_aspect("equal", adjustable="datalim")
        child.tick_params(labelsize=5.6, pad=1.5)
    after.tick_params(labelleft=False)
    axis.text(0.50, 1.03, "Spectrum near task poles", transform=axis.transAxes, ha="center", va="bottom", fontsize=8.8)
    axis.text(0.50, -0.02, r"$\mathrm{Re}(\lambda)$", transform=axis.transAxes, ha="center", va="top", fontsize=7.3)
    axis.text(-0.10, 0.46, r"$\mathrm{Im}(\lambda)$", transform=axis.transAxes, ha="center", va="center", rotation=90, fontsize=7.3)
    handles = [
        plt.Line2D([0], [0], marker="o", markersize=3.5, linestyle="none", color=base.GRAY, alpha=0.65, label="nearest 1% bulk"),
        *[
            plt.Line2D([0], [0], marker="o", markersize=3.8, linestyle="none", markerfacecolor=color, markeredgecolor="white", label=rf"$\tau={tau:g}$")
            for tau, color in zip(base.TASK_TIMESCALES, base.TASK_COLORS)
        ],
        plt.Line2D([0], [0], marker="d", markersize=3.6, linestyle="none", markerfacecolor="black", markeredgecolor="white", label="task pole"),
    ]
    axis.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.91), frameon=False, ncol=5, columnspacing=0.45, handlelength=0.65, handletextpad=0.18, borderaxespad=0.0, fontsize=4.6)
    base.panel_label(axis, "F")


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    gain_root = args.gain_root.resolve()
    output = args.output.resolve()
    preview = args.preview.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    preview.parent.mkdir(parents=True, exist_ok=True)
    training = base.load_json(root / "data" / "mse_linear_training_losses.json")
    mode_data = base.load_json(root / "data" / "mse_linear_mode_trajectories.json")
    bulk, task, targets = base.endpoint_displacements(gain_root)

    base.apply_style()
    figure, axes = plt.subplots(3, 2, figsize=(7.2, 8.0))
    base.plot_a(axes[0, 0], training)
    base.plot_b(axes[0, 1], mode_data)
    base.plot_c(axes[1, 0], mode_data)
    plot_d_semantic(axes[1, 1], gain_root)
    plot_e_semantic(axes[2, 0], bulk, task)
    plot_f_before_after(axes[2, 1], bulk, task, targets)
    figure.subplots_adjust(left=0.085, right=0.985, bottom=0.065, top=0.97, wspace=0.40, hspace=0.54)
    figure.savefig(output, bbox_inches="tight")
    figure.savefig(preview, dpi=350, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(output)
    print(preview)


if __name__ == "__main__":
    main()
