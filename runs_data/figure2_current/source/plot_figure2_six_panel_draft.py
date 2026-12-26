#!/usr/bin/env python3
"""Build a six-panel working draft of Figure 2.

Panels A--C retain the previous paper draft. Panels D--F add the controlled
gain sweep, selective pole-relative displacement, and unsmoothed endpoint
spectral flow for the high-gain networks.
"""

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
from scipy.optimize import linear_sum_assignment


TASK_TIMESCALES = (100, 200, 400)
TASK_COLORS = tuple(plt.get_cmap("YlOrRd")(value) for value in (0.38, 0.62, 0.86))
GAIN_VALUES = (0.3, 0.5, 0.7, 0.9, 0.99)
GAIN_COLORS = tuple(plt.get_cmap("YlOrRd")(value) for value in np.linspace(0.18, 0.90, 5))
GRAY = "#777777"
LIGHT_GRAY = "#C8C8C8"
DARK = "#222222"


def parse_args() -> argparse.Namespace:
    figure_root = Path(__file__).resolve().parents[1]
    workspace_root = Path(__file__).resolve().parents[5]
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=figure_root)
    parser.add_argument(
        "--gain-root",
        type=Path,
        default=figure_root.parent / "figure2_bobby_n512_completed",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=workspace_root / "output" / "pdf" / "figure2_six_panel_draft.pdf",
    )
    parser.add_argument(
        "--preview",
        type=Path,
        default=workspace_root / "tmp" / "pdfs" / "figure2_six_panel_draft" / "figure2_six_panel_draft.png",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.2,
            "axes.labelsize": 7.8,
            "axes.titlesize": 8.7,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 6.7,
            "legend.fontsize": 6.2,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 2.7,
            "ytick.major.size": 2.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.transparent": True,
        }
    )


def simplify_axis(axis: plt.Axes, grid: bool = True) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    if grid:
        axis.grid(axis="y", color="#ECECEC", linewidth=0.55, zorder=0)
    axis.set_axisbelow(True)


def panel_label(axis: plt.Axes, label: str, x: float = -0.18, y: float = 1.12) -> None:
    axis.text(
        x,
        y,
        label,
        transform=axis.transAxes,
        fontsize=11,
        fontweight="bold",
        ha="left",
        va="top",
    )


def tracked_records(mode_data: dict) -> list[np.ndarray]:
    return [
        np.asarray(
            [
                [row["step"], row["eigenvalue_real"], row["eigenvalue_imag"], row["decay_timescale_steps"]]
                for row in mode["records"]
            ],
            dtype=float,
        )
        for mode in mode_data["tracked_modes"]
    ]


def plot_a(axis: plt.Axes, training: dict) -> None:
    steps = np.asarray(training["steps"], dtype=float)
    for index, (timescale, color) in enumerate(zip(TASK_TIMESCALES, TASK_COLORS)):
        loss = np.asarray(training["val_losses_per_bit"][f"channel_{index}"], dtype=float)
        axis.plot(steps, loss, color=color, linewidth=1.35, label=rf"$\tau={timescale}$")
    axis.set_xscale("log")
    axis.set(xlim=(10, 4000), ylim=(0.40, 1.01), xlabel="Optimization step", ylabel="Validation MSE", title="Task components are learned sequentially")
    axis.set_xticks([10, 100, 1000, 4000], labels=["10", "100", "1000", "4000"])
    axis.set_yticks([0.4, 0.6, 0.8, 1.0])
    simplify_axis(axis)
    axis.legend(loc="upper right", frameon=False, handlelength=1.7, borderaxespad=0.25)
    panel_label(axis, "A")


def plot_b(axis: plt.Axes, mode_data: dict) -> None:
    for target, color, records in zip(TASK_TIMESCALES, TASK_COLORS, tracked_records(mode_data)):
        axis.axhline(target, color=color, linewidth=0.75, linestyle=(0, (2, 2)), alpha=0.80)
        keep = records[:, 0] > 0
        axis.plot(records[keep, 0], records[keep, 3], color=color, linewidth=1.35)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set(xlim=(50, 4000), ylim=(8, 700), xlabel="Optimization step", ylabel="Mode decay timescale", title="Task-aligned timescales emerge")
    axis.set_xticks([50, 100, 1000, 4000], labels=["50", "100", "1000", "4000"])
    axis.set_yticks([10, 30, 100, 300])
    axis.get_yaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}"))
    simplify_axis(axis)
    panel_label(axis, "B")


def spectrum_arrays(mode_data: dict) -> tuple[np.ndarray, np.ndarray]:
    spectra = np.asarray([row["eigenvalues"] for row in mode_data["bulk_eigenvalues"]], dtype=float)
    return spectra[:, :, 0], spectra[:, :, 1]


def plot_c(axis: plt.Axes, mode_data: dict) -> None:
    real, imag = spectrum_arrays(mode_data)
    if real.shape[0] > 2:
        axis.scatter(real[1:-1].ravel(), imag[1:-1].ravel(), s=2.0, color=LIGHT_GRAY, alpha=0.035, linewidths=0, rasterized=True)
    axis.scatter(real[0], imag[0], s=2.8, facecolors="none", edgecolors=GRAY, alpha=0.28, linewidths=0.25, rasterized=True)
    axis.scatter(real[-1], imag[-1], s=2.7, color=DARK, alpha=0.22, linewidths=0, rasterized=True)
    for target, color, records in zip(TASK_TIMESCALES, TASK_COLORS, tracked_records(mode_data)):
        axis.plot(records[:, 1], records[:, 2], color=color, linewidth=1.2)
        axis.scatter(records[0, 1], records[0, 2], s=15, marker="o", facecolor="white", edgecolor=color, linewidth=0.8, zorder=4)
        axis.scatter(records[-1, 1], records[-1, 2], s=18, marker="D", color=color, edgecolor="white", linewidth=0.25, zorder=5)
        axis.scatter(np.exp(-1.0 / target), 0.0, s=20, marker="x", color=color, linewidth=0.9, zorder=5)
    axis.axvline(1.0, color=GRAY, linewidth=0.65, linestyle=(0, (3, 2)))
    axis.axhline(0.0, color="#E5E5E5", linewidth=0.5)
    axis.set(xlim=(0.889, 1.002), ylim=(-0.0047, 0.0047), xlabel=r"$\mathrm{Re}(\lambda)$", ylabel=r"$\mathrm{Im}(\lambda)$", title="Tracked modes separate from the bulk")
    axis.ticklabel_format(axis="both", style="plain", useOffset=False)
    handles = [
        plt.Line2D([0], [0], marker="o", markersize=3.5, linestyle="none", markerfacecolor="none", markeredgecolor=GRAY, label="initial bulk"),
        plt.Line2D([0], [0], marker="o", markersize=3.5, linestyle="none", markerfacecolor=DARK, markeredgecolor="none", alpha=0.35, label="final bulk"),
        plt.Line2D([0], [0], marker="D", markersize=3.5, linestyle="none", markerfacecolor=GRAY, markeredgecolor="white", label="tracked mode"),
        plt.Line2D([0], [0], marker="x", markersize=4.0, linestyle="none", color=GRAY, label="task pole"),
    ]
    axis.legend(handles=handles, loc="lower left", frameon=False, ncol=2, columnspacing=0.65, handletextpad=0.25, borderaxespad=0.25, fontsize=5.7)
    panel_label(axis, "C")


def gain_runs(gain_root: Path, gain: float) -> list[dict]:
    directory = gain_root / "runs" / f"s1_g{gain}"
    return [load_json(path) for path in sorted(directory.glob("seed_*/training_losses.json"))]


def plot_d(axis: plt.Axes, gain_root: Path) -> None:
    for gain, color in zip(GAIN_VALUES, GAIN_COLORS):
        runs = gain_runs(gain_root, gain)
        steps = np.asarray(runs[0]["steps"], dtype=float)
        values = np.asarray([run["val_losses"] for run in runs], dtype=float)
        mean = values.mean(axis=0)
        sem = values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
        axis.fill_between(steps, mean - sem, mean + sem, color=color, alpha=0.13, linewidth=0)
        axis.plot(steps, mean, color=color, linewidth=1.2, label=rf"$g={gain}$")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set(xlim=(10, 4000), ylim=(0.45, 1.03), xlabel="Optimization step", ylabel="Validation MSE", title="Gain controls learning speed non-monotonically")
    axis.set_xticks([10, 100, 1000, 4000], labels=["10", "100", "1000", "4000"])
    axis.set_yticks([0.5, 0.6, 0.8, 1.0])
    axis.get_yaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}"))
    axis.get_yaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    simplify_axis(axis)
    axis.legend(loc="upper right", frameon=False, ncol=2, columnspacing=0.7, handlelength=1.4, borderaxespad=0.25, fontsize=5.7)
    panel_label(axis, "D")


def complex_array(values: list[list[float]]) -> np.ndarray:
    return np.asarray([complex(*value) for value in values])


def remove_modes(eigenvalues: np.ndarray, modes: np.ndarray) -> np.ndarray:
    keep = np.ones(len(eigenvalues), dtype=bool)
    for mode in modes:
        available = np.flatnonzero(keep)
        keep[available[np.argmin(np.abs(eigenvalues[available] - mode))]] = False
    return eigenvalues[keep]


def endpoint_displacements(gain_root: Path) -> tuple[list[dict], list[dict], np.ndarray]:
    tracked = load_json(gain_root / "spectral_clearance_tracked.json")
    spectra = load_json(gain_root / "highg_endpoint_spectra_all_seeds.json")
    targets = complex_array(tracked["targets"])
    bulk_rows: list[dict] = []
    task_rows: list[dict] = []
    for seed in range(3):
        rows = [row for row in tracked["rows"] if row["gain"] == 0.99 and row["seed"] == seed]
        initial_modes = complex_array(next(row for row in rows if row["step"] == 0)["matched"])
        final_modes = complex_array(next(row for row in rows if row["step"] == 4000)["matched"])
        initial_bulk = remove_modes(complex_array(spectra[f"0.99_{seed}"]["initial"]), initial_modes)
        final_bulk = remove_modes(complex_array(spectra[f"0.99_{seed}"]["final"]), final_modes)
        row_indices, column_indices = linear_sum_assignment(np.abs(initial_bulk[:, None] - final_bulk[None, :]))
        start = initial_bulk[row_indices]
        end = final_bulk[column_indices]
        d0 = np.min(np.abs(start[:, None] - targets[None, :]), axis=1)
        df = np.min(np.abs(end[:, None] - targets[None, :]), axis=1)
        threshold = np.quantile(d0, 0.05)
        for index, (z0, z1) in enumerate(zip(start, end)):
            bulk_rows.append({"seed": seed, "near": bool(d0[index] <= threshold), "z0": z0, "z1": z1, "radial": float(df[index] - d0[index])})
        for tau, z0, z1, target in zip(tracked["taus"], initial_modes, final_modes, targets):
            task_rows.append({"seed": seed, "tau": tau, "z0": z0, "z1": z1, "radial": float(abs(z1 - target) - abs(z0 - target))})
    return bulk_rows, task_rows, targets


def plot_e(axis: plt.Axes, bulk: list[dict], task: list[dict]) -> None:
    groups = [
        ("Remaining\nbulk", [row for row in bulk if not row["near"]], GAIN_COLORS[1]),
        ("Nearest 5%\nof bulk", [row for row in bulk if row["near"]], GAIN_COLORS[2]),
        ("Task\nmodes", task, GAIN_COLORS[4]),
    ]
    radial_max = 1.08 * max(abs(row["radial"]) for _, rows, _ in groups for row in rows)
    for group_index, (_, rows, color) in enumerate(groups):
        values = np.asarray([row["radial"] for row in rows])
        shown = rows[:: max(1, int(np.ceil(len(rows) / 500)))]
        jitter = np.asarray([(((index * 37) % 101) / 100 - 0.5) * 0.30 for index in range(len(shown))])
        axis.scatter(group_index + jitter, [row["radial"] for row in shown], s=4 if group_index < 2 else 12, color=color, alpha=0.25 if group_index < 2 else 0.88, linewidths=0, rasterized=group_index < 2)
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        axis.plot([group_index, group_index], [q1, q3], color=color, linewidth=4.0, solid_capstyle="butt")
        axis.plot([group_index - 0.12, group_index + 0.12], [median, median], color=GAIN_COLORS[4], linewidth=1.5)
        axis.text(group_index + 0.14, median, f"{median:+.4f}", va="center", fontsize=5.8)
    axis.axhline(0, color=GRAY, linewidth=0.65, linestyle=(0, (3, 2)))
    axis.set(xlim=(-0.48, 2.48), ylim=(-radial_max, radial_max), xticks=range(3), xticklabels=[group[0] for group in groups], ylabel="Change in distance to nearest task pole", title="Selective movement around task poles")
    axis.text(0.02, 0.98, "away", transform=axis.transAxes, va="top", fontsize=5.8, color=GRAY)
    axis.text(0.02, 0.02, "toward", transform=axis.transAxes, va="bottom", fontsize=5.8, color=GRAY)
    simplify_axis(axis)
    panel_label(axis, "E")


def plot_f(axis: plt.Axes, bulk: list[dict], task: list[dict], targets: np.ndarray) -> None:
    selected_bulk = [row for row in bulk if row["near"]]
    coords = [row["z0"] for row in selected_bulk + task] + [row["z1"] for row in selected_bulk + task] + list(targets)
    real = np.asarray([value.real for value in coords])
    imag = np.asarray([value.imag for value in coords])
    x_extent = (real.min(), real.max())
    y_extent = (imag.min(), imag.max())
    x_pad = 0.06 * (x_extent[1] - x_extent[0])
    y_pad = 0.08 * (y_extent[1] - y_extent[0])
    for row in selected_bulk:
        axis.annotate("", xy=(row["z1"].real, row["z1"].imag), xytext=(row["z0"].real, row["z0"].imag), arrowprops={"arrowstyle": "->", "color": GAIN_COLORS[2], "lw": 0.55, "alpha": 0.35, "mutation_scale": 5})
        axis.scatter(row["z0"].real, row["z0"].imag, s=5, facecolor="white", edgecolor=GAIN_COLORS[2], linewidth=0.45, alpha=0.65)
    for row in task:
        axis.plot([row["z0"].real, row["z1"].real], [row["z0"].imag, row["z1"].imag], color=GAIN_COLORS[4], linewidth=0.85, alpha=0.65)
        axis.scatter(row["z0"].real, row["z0"].imag, s=9, facecolor="white", edgecolor=GAIN_COLORS[4], linewidth=0.65, zorder=4)
        axis.scatter(row["z1"].real, row["z1"].imag, s=10, color=GAIN_COLORS[4], edgecolor="white", linewidth=0.25, zorder=5)
    axis.scatter(targets.real, targets.imag, s=22, marker="d", facecolor="black", edgecolor="white", linewidth=0.3, zorder=6, label="task pole")
    axis.set(xlim=(x_extent[0] - x_pad, x_extent[1] + x_pad), ylim=(y_extent[0] - y_pad, y_extent[1] + y_pad), xlabel=r"$\mathrm{Re}(\lambda)$", ylabel=r"$\mathrm{Im}(\lambda)$", title="Spectral flow near task poles")
    axis.axhline(0, color="#E5E5E5", linewidth=0.5, zorder=0)
    axis.ticklabel_format(axis="both", style="plain", useOffset=False)
    axis.set_aspect("equal", adjustable="datalim")
    handles = [
        plt.Line2D([0], [0], marker="o", markersize=3.3, linestyle="none", markerfacecolor="white", markeredgecolor=GAIN_COLORS[2], label="initialization"),
        plt.Line2D([0], [0], color=GAIN_COLORS[2], linewidth=0.8, label="trained"),
        plt.Line2D([0], [0], marker="d", markersize=3.6, linestyle="none", markerfacecolor="black", markeredgecolor="white", label="task pole"),
    ]
    axis.legend(handles=handles, loc="upper left", frameon=False, ncol=3, columnspacing=0.55, handlelength=1.1, handletextpad=0.25, borderaxespad=0.25, fontsize=5.5)
    panel_label(axis, "F")


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    gain_root = args.gain_root.resolve()
    output = args.output.resolve()
    preview = args.preview.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    preview.parent.mkdir(parents=True, exist_ok=True)

    training = load_json(root / "data" / "mse_linear_training_losses.json")
    mode_data = load_json(root / "data" / "mse_linear_mode_trajectories.json")
    bulk, task, targets = endpoint_displacements(gain_root)

    apply_style()
    figure, axes = plt.subplots(3, 2, figsize=(7.2, 8.0))
    plot_a(axes[0, 0], training)
    plot_b(axes[0, 1], mode_data)
    plot_c(axes[1, 0], mode_data)
    plot_d(axes[1, 1], gain_root)
    plot_e(axes[2, 0], bulk, task)
    plot_f(axes[2, 1], bulk, task, targets)
    figure.subplots_adjust(left=0.085, right=0.985, bottom=0.065, top=0.97, wspace=0.40, hspace=0.54)
    figure.savefig(output, bbox_inches="tight")
    figure.savefig(preview, dpi=350, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(output)
    print(preview)


if __name__ == "__main__":
    main()
