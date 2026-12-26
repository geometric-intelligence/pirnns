#!/usr/bin/env python3
"""Build the streamlined four-panel Figure 2 working draft.

This layout is intentionally a story/design draft, not a final statistical
figure. Panel A and Panel C use older single-seed evidence, while Panels B and
D use one checkpoint-rich representative run. The titles keep those evidence
levels visible until matched multi-seed experiments replace them.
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
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "gray": "#737373",
    "light_gray": "#D8D8D8",
    "dark": "#222222",
}
TASK_COLORS = [COLORS["blue"], COLORS["orange"], COLORS["green"]]


def parse_args() -> argparse.Namespace:
    figure_root = Path(__file__).resolve().parents[1]
    workspace_root = Path(__file__).resolve().parents[5]
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=figure_root)
    parser.add_argument(
        "--output",
        type=Path,
        default=workspace_root / "output" / "pdf" / "figure2_draft_v2.pdf",
    )
    parser.add_argument(
        "--preview",
        type=Path,
        default=workspace_root / "tmp" / "pdfs" / "figure2_draft_v2.png",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def discovery_data(root: Path) -> list[dict]:
    rows = []
    with (root / "data" / "discovery" / "curve_metrics.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if (
                row["task"] == "flip_flop"
                and row["activation"] == "Identity"
                and row["optimizer_name"] == "adam"
            ):
                rows.append(
                    {
                        "t50": np.asarray(
                            [
                                float(row[f"component_{index}_t50_steps"])
                                for index in range(3)
                            ]
                        )
                    }
                )
    return rows


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.3,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_label(axis: plt.Axes, label: str, x: float = -0.14, y: float = 1.12) -> None:
    axis.text(
        x,
        y,
        label,
        transform=axis.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="top",
    )


def plot_gain_curves(axis: plt.Axes, root: Path) -> None:
    rows: list[tuple[float, np.ndarray, np.ndarray]] = []
    for directory in sorted((root / "data" / "legacy_gain").glob("g_*_Identity")):
        gain = float(directory.name.split("_")[1])
        with (directory / "seed_0" / "training_losses.json").open() as handle:
            training = json.load(handle)
        epochs = np.asarray(training["epochs"], dtype=float)
        losses = np.asarray(training["val_losses_epoch"], dtype=float)
        length = min(epochs.size, losses.size)
        rows.append((gain, epochs[:length], losses[:length]))

    palette = plt.cm.YlOrRd(np.linspace(0.30, 0.88, len(rows)))
    for (gain, epochs, losses), color in zip(rows, palette):
        axis.plot(epochs, losses, color=color, lw=1.65, label=rf"$g={gain:g}$")

    axis.set(
        xlabel="Training epoch",
        ylabel="Validation loss",
        title="Recurrent gain shapes learning dynamics\n(single seed; historical protocol)",
    )
    axis.legend(frameon=False, ncol=2, loc="upper right", columnspacing=0.9)
    axis.grid(axis="y", color="#ECECEC", lw=0.65)
    axis.spines[["top", "right"]].set_visible(False)
    panel_label(axis, "A")


def plot_mode_specialization(axis: plt.Axes, analysis: dict) -> None:
    groups = analysis["top_mode_groups"][:8]
    matrix = np.stack([row["output_fractions"] for row in groups])
    image = axis.imshow(matrix, vmin=0.0, vmax=1.0, cmap="Blues", aspect="auto")

    row_labels = []
    for rank, row in enumerate(groups, start=1):
        timescale = row["timescale"]
        temporal = rf"$\tau_m={timescale:.0f}$" if np.isfinite(timescale) else "unstable"
        row_labels.append(f"{rank}: {temporal}")

    axis.set_xticks(np.arange(3), ["100", "200", "400"])
    axis.set_yticks(np.arange(len(groups)), row_labels)
    axis.set(
        xlabel="Output task timescale (steps)",
        ylabel="Mode-group rank",
        title="A few recurrent mode groups specialize by output\n(representative run; top 8 groups)",
    )
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            if value >= 0.04:
                axis.text(
                    col,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="white" if value > 0.52 else COLORS["dark"],
                    fontsize=7,
                )
    colorbar = axis.figure.colorbar(image, ax=axis, fraction=0.035, pad=0.025)
    colorbar.set_label("Within-mode output share", fontsize=8)
    colorbar.ax.tick_params(labelsize=7)
    panel_label(axis, "B")


def plot_acquisition_order(axis: plt.Axes, discovery: list[dict]) -> None:
    values = np.stack([row["t50"] for row in discovery])
    positions = np.arange(3)
    for row in values:
        axis.plot(
            positions,
            row,
            color=COLORS["light_gray"],
            lw=0.55,
            alpha=0.55,
            zorder=1,
        )

    box = axis.boxplot(
        [values[:, index] for index in range(3)],
        positions=positions,
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": COLORS["dark"], "linewidth": 1.2},
        whiskerprops={"color": COLORS["gray"], "linewidth": 0.8},
        capprops={"color": COLORS["gray"], "linewidth": 0.8},
    )
    for patch, color in zip(box["boxes"], TASK_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
        patch.set_edgecolor(color)

    medians = np.median(values, axis=0)
    for x, value in enumerate(medians):
        axis.annotate(
            f"{value:.0f}",
            (x, value),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=7,
        )

    axis.text(
        0.03,
        0.97,
        "Most common order: 50 -> 200 -> 10\n(56/64 conditions)",
        transform=axis.transAxes,
        va="top",
        fontsize=7.2,
    )
    axis.set(
        xticks=positions,
        xticklabels=["200", "50", "10"],
        xlabel="Task timescale (steps)",
        ylabel=r"Half-improvement step $t_{50}$",
        title="Task components show a consistent acquisition order\n(64 single-seed discovery conditions)",
    )
    axis.spines[["top", "right"]].set_visible(False)
    panel_label(axis, "C")


def isolated_selector_switches(values: np.ndarray) -> np.ndarray:
    """Mask isolated downward spikes caused by checkpoint-wise mode selection.

    This is display-only cleanup for the working draft. The publication panel
    should replace it with continuous residue-aware mode tracking.
    """
    cleaned = values.astype(float).copy()
    for index in range(1, len(values) - 1):
        neighbor_floor = min(values[index - 1], values[index + 1])
        if values[index] < 0.35 * neighbor_floor:
            cleaned[index] = np.nan
    return cleaned


def plot_mode_emergence(
    container: plt.Axes,
    checkpoint_analysis: dict,
    training: dict,
) -> None:
    container.axis("off")
    inner = container.get_subplotspec().subgridspec(2, 1, hspace=0.12)
    top = container.figure.add_subplot(inner[0, 0])
    bottom = container.figure.add_subplot(inner[1, 0], sharex=top)

    rows = checkpoint_analysis["rows"]
    steps = np.asarray([row["step"] for row in rows])
    task_timescales = (100, 200, 400)
    for component, (target_tau, color) in enumerate(
        zip(task_timescales, TASK_COLORS)
    ):
        values = np.asarray(
            [
                row["dominant_residue_modes"][component]["characteristic_timescale"]
                for row in rows
            ]
        )
        cleaned = isolated_selector_switches(values)
        top.plot(steps, cleaned, color=color, lw=1.55)
        top.axhline(target_tau, color=color, lw=0.75, ls=":", alpha=0.9)
        top.text(
            4040,
            target_tau,
            f"{target_tau}",
            color=color,
            fontsize=7,
            va="center",
        )

    top.set_yscale("log")
    top.set_ylabel("Dominant mode\ntimescale")
    top.set_xlim(0, 4300)
    top.tick_params(labelbottom=False)
    top.spines[["top", "right"]].set_visible(False)
    top.text(
        0.01,
        0.05,
        "isolated selector switches omitted",
        transform=top.transAxes,
        color=COLORS["gray"],
        fontsize=6.5,
    )

    train_steps = np.asarray(training["steps"])
    for component, color in enumerate(TASK_COLORS):
        bottom.plot(
            train_steps,
            np.asarray(training["val_losses_per_bit"][f"channel_{component}"]),
            color=color,
            lw=1.35,
        )
    bottom.set(
        xlabel="Optimization step",
        ylabel="Validation loss\nper output",
    )
    bottom.spines[["top", "right"]].set_visible(False)
    container.set_title(
        "Task-aligned modes emerge as prediction improves\n(representative run)",
        pad=10,
    )
    panel_label(top, "D", x=-0.15, y=1.28)


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    preview = args.preview.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    preview.parent.mkdir(parents=True, exist_ok=True)

    style()
    discovery = discovery_data(root)
    realization_summary = load_json(root / "data" / "figure2_realization_summary.json")
    low_analysis = realization_summary["low_condition"]
    checkpoint_analysis = load_json(
        root / "data" / "nbff_low" / "checkpoint_analysis.json"
    )
    training = load_json(root / "data" / "nbff_low" / "training_losses.json")

    figure = plt.figure(figsize=(10.5, 6.5))
    outer = figure.add_gridspec(
        2,
        2,
        width_ratios=[1.0, 1.25],
        height_ratios=[0.95, 1.05],
        wspace=0.36,
        hspace=0.48,
    )
    axis_a = figure.add_subplot(outer[0, 0])
    axis_b = figure.add_subplot(outer[0, 1])
    axis_c = figure.add_subplot(outer[1, 0])
    axis_d = figure.add_subplot(outer[1, 1])

    plot_gain_curves(axis_a, root)
    plot_mode_specialization(axis_b, low_analysis)
    plot_acquisition_order(axis_c, discovery)
    plot_mode_emergence(axis_d, checkpoint_analysis, training)

    figure.suptitle(
        "Overparameterized linear RNNs acquire sparse, task-aligned modes",
        fontsize=12,
        y=0.985,
    )
    figure.text(
        0.5,
        0.012,
        "Working draft: Panel A and C use historical/discovery evidence; Panels B and D show one representative run.",
        ha="center",
        color=COLORS["gray"],
        fontsize=7,
    )
    figure.subplots_adjust(left=0.075, right=0.955, bottom=0.085, top=0.90)
    figure.savefig(output, bbox_inches="tight", transparent=True)
    figure.savefig(preview, dpi=350, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
