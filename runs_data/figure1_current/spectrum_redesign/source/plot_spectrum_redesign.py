#!/usr/bin/env python3
"""Redesign the Figure 1 NBFF spectrum panel.

The panel overlays the spectra at initialization and after training, then uses
an edge zoom to expose the few task-coupled modes near the stability boundary.
Colored rings denote the unique conjugate-mode groups with the largest
diagonal residue energy for each NBFF output; crosses denote the corresponding
task poles.  Time constants are fixed in this experiment.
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
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle
import numpy as np
from scipy.linalg import eig
from scipy.optimize import linear_sum_assignment
import torch
import yaml


INITIAL = "#55A7C4"
TRAINED = "#E46C3A"
NEUTRAL = "#616161"
LIGHT = "#D4D4D4"
TASK_COLORS = ["#3B6FB6", "#B34C8C", "#2A9D78"]


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--condition", default="s1_gamma1")
    parser.add_argument("--stem", default="fig1_spectrum_overlay_v1")
    parser.add_argument(
        "--layout",
        choices=(
            "overview",
            "equal-windows",
            "context-lenses",
            "log-cayley",
            "broken-inset",
        ),
        default="overview",
    )
    return parser.parse_args()


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_config(path: Path) -> dict:
    with path.open() as handle:
        return yaml.safe_load(handle)


def reconstruct_system(config: dict, checkpoint: Path) -> dict[str, np.ndarray]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["state_dict"]
    n = int(config["hidden_size"])
    alpha = state["model.rnn_step.alphas"].double().numpy().reshape(-1)
    if alpha.size == 1:
        alpha = np.repeat(alpha, n)
    raw_recurrent = state["model.rnn_step.W_rec.weight"].double().numpy()
    recurrent_scale = float(config["recurrent_gain"])
    if config.get("recurrent_parameterization") == "clark":
        recurrent_scale /= np.sqrt(n)
    recurrent = recurrent_scale * raw_recurrent
    transition = np.diag(1.0 - alpha) + alpha[:, None] * recurrent
    input_map = alpha[:, None] * state["model.rnn_step.W_in.weight"].double().numpy()
    readout = state["model.W_out.weight"].double().numpy()
    gamma_out = config.get("output_coupling_gamma")
    if gamma_out is not None:
        readout = readout / (n * float(gamma_out))
    return {"J": transition, "B": input_map, "C": readout}


def modal_decomposition(system: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    values, left, right = eig(system["J"], left=True, right=True, check_finite=False)
    residues = np.zeros(
        (values.size, system["C"].shape[0], system["B"].shape[1]),
        dtype=np.complex128,
    )
    for index in range(values.size):
        overlap = np.vdot(left[:, index], right[:, index])
        if abs(overlap) <= 1e-14:
            continue
        output_factor = system["C"] @ right[:, index]
        input_factor = np.conjugate(left[:, index]) @ system["B"] / overlap
        residues[index] = np.outer(output_factor, input_factor)
    return values, residues


def conjugate_groups(values: np.ndarray) -> list[list[int]]:
    used = np.zeros(values.size, dtype=bool)
    groups: list[list[int]] = []
    for index, value in enumerate(values):
        if used[index]:
            continue
        indices = [index]
        if abs(value.imag) > 1e-10:
            candidates = np.flatnonzero(~used & (np.arange(values.size) != index))
            if candidates.size:
                errors = np.abs(values[candidates] - np.conjugate(value))
                partner = int(candidates[np.argmin(errors)])
                if float(errors.min()) < 1e-7:
                    indices.append(partner)
        used[indices] = True
        groups.append(indices)
    return groups


def task_coupled_groups(
    values: np.ndarray, residues: np.ndarray
) -> tuple[list[list[int]], np.ndarray]:
    """Assign one unique mode group to each output using diagonal residues."""
    groups = conjugate_groups(values)
    n_outputs = residues.shape[1]
    scores = np.zeros((n_outputs, len(groups)))
    for output in range(n_outputs):
        for group_index, indices in enumerate(groups):
            scores[output, group_index] = float(
                np.sum(np.abs(residues[indices, output, output]) ** 2)
            )
    output_rows, group_cols = linear_sum_assignment(-scores)
    assigned: list[list[int] | None] = [None] * n_outputs
    assigned_scores = np.zeros(n_outputs)
    for output, group_index in zip(output_rows, group_cols, strict=True):
        assigned[int(output)] = groups[int(group_index)]
        assigned_scores[int(output)] = scores[int(output), int(group_index)]
    return [group for group in assigned if group is not None], assigned_scores


def add_stability_boundary(axis: plt.Axes, xlim: tuple[float, float]) -> None:
    x = np.linspace(max(-1.0, xlim[0]), min(1.0, xlim[1]), 1000)
    y = np.sqrt(np.maximum(0.0, 1.0 - x**2))
    axis.plot(x, y, color=NEUTRAL, lw=0.9, ls=(0, (3, 2)), zorder=0)
    axis.plot(x, -y, color=NEUTRAL, lw=0.9, ls=(0, (3, 2)), zorder=0)


def draw_spectrum(
    axis: plt.Axes,
    initial_values: np.ndarray,
    final_values: np.ndarray,
    assigned_groups: list[list[int]],
    task_poles: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    title: str,
    annotate: bool,
) -> None:
    add_stability_boundary(axis, xlim)
    axis.axhline(0.0, color=LIGHT, lw=0.65, zorder=0)
    axis.scatter(
        initial_values.real,
        initial_values.imag,
        s=8,
        color=INITIAL,
        alpha=0.58,
        linewidths=0,
        rasterized=True,
        zorder=1,
    )
    axis.scatter(
        final_values.real,
        final_values.imag,
        s=8,
        color=TRAINED,
        alpha=0.58,
        linewidths=0,
        rasterized=True,
        zorder=2,
    )
    for output, indices in enumerate(assigned_groups):
        values = final_values[indices]
        axis.scatter(
            values.real,
            values.imag,
            s=76,
            facecolors="none",
            edgecolors=TASK_COLORS[output],
            linewidths=1.8,
            zorder=4,
        )
        axis.scatter(
            [task_poles[output]],
            [0.0],
            marker="x",
            s=62,
            color=TASK_COLORS[output],
            linewidths=1.8,
            zorder=5,
        )
        if annotate:
            representative = values[np.argmax(values.imag)]
            offset_y = [11, -17, 12][output]
            axis.annotate(
                rf"$\tau={int(round(1/(1-task_poles[output])))}$",
                xy=(representative.real, representative.imag),
                xytext=(5, offset_y),
                textcoords="offset points",
                color=TASK_COLORS[output],
                fontsize=8,
                arrowprops={
                    "arrowstyle": "-",
                    "color": TASK_COLORS[output],
                    "lw": 0.7,
                    "shrinkA": 1,
                    "shrinkB": 4,
                },
                zorder=6,
            )
    axis.set_xlim(*xlim)
    axis.set_ylim(*ylim)
    # Equal data-unit scaling is essential: a circular random-matrix bulk must
    # appear circular rather than being stretched by the subplot rectangle.
    axis.set_aspect("equal", adjustable="box")
    axis.set_title(title, loc="left", fontweight="semibold", pad=6)
    axis.set_xlabel(r"Re$(\lambda)$")
    axis.set_ylabel(r"Im$(\lambda)$")
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(direction="out", length=3)


def save_mode_table(
    path: Path,
    values: np.ndarray,
    assigned_groups: list[list[int]],
    assigned_scores: np.ndarray,
    task_poles: np.ndarray,
) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "output",
                "task_timescale",
                "task_pole",
                "group_indices",
                "eigenvalue_real",
                "eigenvalue_imag_abs",
                "eigenvalue_magnitude",
                "mode_timescale",
                "diagonal_residue_energy",
            ],
        )
        writer.writeheader()
        for output, indices in enumerate(assigned_groups):
            representative = values[indices[0]]
            magnitude = float(abs(representative))
            mode_timescale = -1.0 / np.log(magnitude) if 0 < magnitude < 1 else np.inf
            writer.writerow(
                {
                    "output": output,
                    "task_timescale": int(round(1 / (1 - task_poles[output]))),
                    "task_pole": float(task_poles[output]),
                    "group_indices": ";".join(str(i) for i in indices),
                    "eigenvalue_real": float(representative.real),
                    "eigenvalue_imag_abs": float(abs(representative.imag)),
                    "eigenvalue_magnitude": magnitude,
                    "mode_timescale": float(mode_timescale),
                    "diagonal_residue_energy": float(assigned_scores[output]),
                }
            )


def make_equal_windows_figure(
    initial_values: np.ndarray,
    final_values: np.ndarray,
    assigned_groups: list[list[int]],
    task_poles: np.ndarray,
) -> plt.Figure:
    """Show two equal-scale windows while omitting the empty spectral gap."""
    fig = plt.figure(figsize=(6.9, 3.0))
    grid = fig.add_gridspec(1, 2, width_ratios=(1.0, 1.0), wspace=0.30)
    bulk = fig.add_subplot(grid[0, 0])
    edge = fig.add_subplot(grid[0, 1])
    y_limits = (-0.0085, 0.0085)
    draw_spectrum(
        bulk,
        initial_values,
        final_values,
        assigned_groups,
        task_poles,
        xlim=(0.895, 0.912),
        ylim=y_limits,
        title="Recurrent bulk",
        annotate=False,
    )
    draw_spectrum(
        edge,
        initial_values,
        final_values,
        assigned_groups,
        task_poles,
        xlim=(0.986, 1.003),
        ylim=y_limits,
        title="Task-aligned modes at the stability edge",
        annotate=True,
    )
    edge.set_ylabel("")
    fig.suptitle(
        "MSE-trained linear RNN: task-aligned modes separate from the recurrent bulk",
        x=0.09,
        y=0.975,
        ha="left",
        fontsize=10.5,
        fontweight="semibold",
    )
    fig.text(
        0.505,
        0.49,
        "//",
        ha="center",
        va="center",
        rotation=-12,
        color=NEUTRAL,
        fontsize=13,
    )
    legend = [
        Line2D([], [], marker="o", linestyle="none", color=INITIAL, alpha=0.75,
               markersize=4.5, label="Initialization"),
        Line2D([], [], marker="o", linestyle="none", color=TRAINED, alpha=0.75,
               markersize=4.5, label="After training"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="none",
               markeredgecolor=NEUTRAL, markeredgewidth=1.4, markersize=7,
               label="Output-matched residue mode"),
        Line2D([], [], marker="x", linestyle="none", color=NEUTRAL,
               markeredgewidth=1.5, markersize=6, label="Task pole"),
        Line2D([], [], color=NEUTRAL, lw=0.9, ls=(0, (3, 2)),
               label=r"Stability boundary $|\lambda|=1$"),
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.51, -0.035),
        ncol=3,
        frameon=False,
        columnspacing=1.25,
        handletextpad=0.45,
    )
    fig.subplots_adjust(bottom=0.23, left=0.09, right=0.98, top=0.86)
    return fig


def spectrum_legend() -> list[Line2D]:
    return [
        Line2D([], [], marker="o", linestyle="none", color=INITIAL, alpha=0.75,
               markersize=4.5, label="Initialization"),
        Line2D([], [], marker="o", linestyle="none", color=TRAINED, alpha=0.75,
               markersize=4.5, label="After training"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="none",
               markeredgecolor=NEUTRAL, markeredgewidth=1.4, markersize=7,
               label="Output-matched residue mode"),
        Line2D([], [], marker="x", linestyle="none", color=NEUTRAL,
               markeredgewidth=1.5, markersize=6, label="Task pole"),
        Line2D([], [], color=NEUTRAL, lw=0.9, ls=(0, (3, 2)),
               label=r"Stability boundary $|\lambda|=1$"),
    ]


def make_context_lenses_figure(
    initial_values: np.ndarray,
    final_values: np.ndarray,
    assigned_groups: list[list[int]],
    task_poles: np.ndarray,
) -> plt.Figure:
    """Ordinary complex plane plus two explicit magnifying lenses."""
    fig = plt.figure(figsize=(7.35, 2.85))
    grid = fig.add_gridspec(1, 3, width_ratios=(0.78, 1.0, 1.0), wspace=0.34)
    context = fig.add_subplot(grid[0, 0])
    bulk = fig.add_subplot(grid[0, 1])
    edge = fig.add_subplot(grid[0, 2])

    draw_spectrum(
        context,
        initial_values,
        final_values,
        assigned_groups,
        task_poles,
        xlim=(0.892, 1.003),
        ylim=(-0.0555, 0.0555),
        title="Full spectrum",
        annotate=False,
    )
    draw_spectrum(
        bulk,
        initial_values,
        final_values,
        assigned_groups,
        task_poles,
        xlim=(0.895, 0.912),
        ylim=(-0.0085, 0.0085),
        title="Recurrent bulk",
        annotate=False,
    )
    draw_spectrum(
        edge,
        initial_values,
        final_values,
        assigned_groups,
        task_poles,
        xlim=(0.986, 1.003),
        ylim=(-0.0085, 0.0085),
        title="Task-aligned slow modes",
        annotate=True,
    )
    bulk.set_ylabel("")
    edge.set_ylabel("")

    lens_colors = ("#6B7280", "#8B5E83")
    context.add_patch(
        Rectangle(
            (0.895, -0.0085), 0.017, 0.017,
            fill=False, ec=lens_colors[0], lw=1.15, zorder=7,
        )
    )
    context.add_patch(
        Rectangle(
            (0.986, -0.0085), 0.017, 0.017,
            fill=False, ec=lens_colors[1], lw=1.15, zorder=7,
        )
    )
    for axis, color in ((bulk, lens_colors[0]), (edge, lens_colors[1])):
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color(color)
            spine.set_linewidth(1.0)

    fig.suptitle(
        "Ordinary complex plane with magnified regions",
        x=0.075,
        y=0.98,
        ha="left",
        fontsize=10.5,
        fontweight="semibold",
    )
    fig.legend(
        handles=spectrum_legend(),
        loc="lower center",
        bbox_to_anchor=(0.51, -0.035),
        ncol=3,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.45,
    )
    fig.subplots_adjust(bottom=0.24, left=0.075, right=0.985, top=0.84)
    return fig


def log_cayley(values: np.ndarray) -> np.ndarray:
    """Map the unit disk conformally to a horizontal strip."""
    return np.log((1.0 + values) / (1.0 - values))


def make_log_cayley_figure(
    initial_values: np.ndarray,
    final_values: np.ndarray,
    assigned_groups: list[list[int]],
    task_poles: np.ndarray,
) -> plt.Figure:
    """Plot the same eigenvalues in log-Cayley coordinates."""
    initial_z = log_cayley(initial_values)
    final_z = log_cayley(final_values)
    pole_z = log_cayley(task_poles.astype(np.complex128))

    fig, axis = plt.subplots(figsize=(7.2, 2.55))
    axis.axhline(0.0, color=LIGHT, lw=0.7, zorder=0)
    axis.scatter(
        initial_z.real, initial_z.imag, s=8, color=INITIAL, alpha=0.58,
        linewidths=0, rasterized=True, zorder=1,
    )
    axis.scatter(
        final_z.real, final_z.imag, s=8, color=TRAINED, alpha=0.58,
        linewidths=0, rasterized=True, zorder=2,
    )
    for output, indices in enumerate(assigned_groups):
        values = final_z[indices]
        axis.scatter(
            values.real, values.imag, s=76, facecolors="none",
            edgecolors=TASK_COLORS[output], linewidths=1.8, zorder=4,
        )
        axis.scatter(
            [pole_z[output].real], [pole_z[output].imag], marker="x", s=62,
            color=TASK_COLORS[output], linewidths=1.8, zorder=5,
        )
        representative = values[np.argmax(values.imag)]
        offset_y = [12, -18, 12][output]
        axis.annotate(
            rf"$\tau={int(round(1/(1-task_poles[output])))}$",
            xy=(representative.real, representative.imag),
            xytext=(6, offset_y), textcoords="offset points",
            color=TASK_COLORS[output], fontsize=8,
            arrowprops={"arrowstyle": "-", "color": TASK_COLORS[output],
                        "lw": 0.7, "shrinkA": 1, "shrinkB": 4},
            zorder=6,
        )

    axis.set_xlim(2.82, 6.86)
    axis.set_ylim(-0.22, 0.22)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel(r"Re$\,\log\!\left[(1+\lambda)/(1-\lambda)\right]$")
    axis.set_ylabel(r"Im$\,\log\!\left[(1+\lambda)/(1-\lambda)\right]$")
    axis.set_title(
        "Log-Cayley coordinates expand slow modes near the stability edge",
        loc="left", fontweight="semibold", pad=7,
    )
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(direction="out", length=3)
    axis.annotate(
        r"slower modes; $\lambda\rightarrow1$",
        xy=(6.82, 0.145), xytext=(6.05, 0.145),
        ha="left", va="center", fontsize=8, color=NEUTRAL,
        arrowprops={"arrowstyle": "->", "color": NEUTRAL, "lw": 0.8},
    )

    # For real modes, lambda = tanh(Re(zeta)/2).  A sparse secondary scale
    # keeps the transformed coordinate tied to the original spectrum.
    top = axis.secondary_xaxis(
        "top",
        functions=(
            lambda z: np.tanh(np.asarray(z) / 2.0),
            lambda lam: np.log((1.0 + np.asarray(lam)) / (1.0 - np.asarray(lam))),
        ),
    )
    top.set_xlabel(r"corresponding real $\lambda$")
    top.set_xticks([0.90, 0.99, 0.995, 0.9975])
    top.set_xticklabels(["0.90", "0.990", "0.995", "0.9975"])

    handles = spectrum_legend()[:4]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=4,
        frameon=False,
        columnspacing=1.3,
        handletextpad=0.45,
    )
    fig.subplots_adjust(bottom=0.29, left=0.09, right=0.985, top=0.79)
    return fig


def make_broken_inset_figure(
    initial_values: np.ndarray,
    final_values: np.ndarray,
    assigned_groups: list[list[int]],
    task_poles: np.ndarray,
) -> plt.Figure:
    """Broken-axis detail with a full-spectrum context inset."""
    fig = plt.figure(figsize=(7.15, 3.0))
    grid = fig.add_gridspec(1, 2, width_ratios=(1.0, 1.0), wspace=0.075)
    bulk = fig.add_subplot(grid[0, 0])
    edge = fig.add_subplot(grid[0, 1])
    y_limits = (-0.0085, 0.0085)
    draw_spectrum(
        bulk,
        initial_values,
        final_values,
        assigned_groups,
        task_poles,
        xlim=(0.895, 0.912),
        ylim=y_limits,
        title="Recurrent bulk",
        annotate=False,
    )
    draw_spectrum(
        edge,
        initial_values,
        final_values,
        assigned_groups,
        task_poles,
        xlim=(0.986, 1.003),
        ylim=y_limits,
        title="Task-aligned slow modes",
        annotate=True,
    )
    edge.set_ylabel("")

    # Treat the two axes as one broken x axis.
    bulk.spines["right"].set_visible(False)
    edge.spines["left"].set_visible(False)
    edge.tick_params(axis="y", left=False, labelleft=False)
    diagonal = 0.012
    break_kw = {"color": NEUTRAL, "clip_on": False, "lw": 0.9}
    bulk.plot(
        (1 - diagonal, 1 + diagonal), (-diagonal, +diagonal),
        transform=bulk.transAxes, **break_kw,
    )
    edge.plot(
        (-diagonal, +diagonal), (-diagonal, +diagonal),
        transform=edge.transAxes, **break_kw,
    )

    # A compact full-spectrum inset supplies the missing global geometry.
    inset = fig.add_axes([0.421, 0.665, 0.158, 0.185], zorder=10)
    add_stability_boundary(inset, (0.892, 1.003))
    inset.axhline(0.0, color=LIGHT, lw=0.45, zorder=0)
    inset.scatter(
        initial_values.real, initial_values.imag, s=2.2, color=INITIAL,
        alpha=0.62, linewidths=0, rasterized=True, zorder=1,
    )
    inset.scatter(
        final_values.real, final_values.imag, s=2.2, color=TRAINED,
        alpha=0.62, linewidths=0, rasterized=True, zorder=2,
    )
    for output, indices in enumerate(assigned_groups):
        values = final_values[indices]
        inset.scatter(
            values.real, values.imag, s=22, facecolors="none",
            edgecolors=TASK_COLORS[output], linewidths=0.9, zorder=4,
        )
        inset.scatter(
            [task_poles[output]], [0.0], marker="x", s=18,
            color=TASK_COLORS[output], linewidths=0.9, zorder=5,
        )
    inset.set_xlim(0.892, 1.003)
    inset.set_ylim(-0.0555, 0.0555)
    inset.set_aspect("equal", adjustable="box")
    inset.set_xticks([])
    inset.set_yticks([])
    inset.set_title("Full spectrum (context)", fontsize=7.0, fontweight="semibold", pad=2)
    for spine in inset.spines.values():
        spine.set_color(NEUTRAL)
        spine.set_linewidth(0.75)

    lens_colors = ("#6B7280", "#8B5E83")
    bulk_box = Rectangle(
        (0.895, -0.0085), 0.017, 0.017,
        fill=False, ec=lens_colors[0], lw=0.9, zorder=7,
    )
    edge_box = Rectangle(
        (0.986, -0.0085), 0.017, 0.017,
        fill=False, ec=lens_colors[1], lw=0.9, zorder=7,
    )
    inset.add_patch(bulk_box)
    inset.add_patch(edge_box)
    fig.add_artist(
        ConnectionPatch(
            xyA=(0.895, -0.0085), coordsA=inset.transData,
            xyB=(0.12, 0.99), coordsB=bulk.transAxes,
            color=lens_colors[0], lw=0.75, alpha=0.85, zorder=8,
        )
    )
    fig.add_artist(
        ConnectionPatch(
            xyA=(1.003, -0.0085), coordsA=inset.transData,
            xyB=(0.88, 0.99), coordsB=edge.transAxes,
            color=lens_colors[1], lw=0.75, alpha=0.85, zorder=8,
        )
    )

    fig.legend(
        handles=spectrum_legend(),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.03),
        ncol=3,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.45,
    )
    fig.subplots_adjust(bottom=0.23, left=0.085, right=0.985, top=0.86)
    return fig


def main() -> None:
    args = parse_args()
    style()
    data_dir = args.root / "data" / args.condition
    panel_dir = args.root / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)

    config = load_config(data_dir / "run_config.yaml")
    initial_system = reconstruct_system(config, data_dir / "untrained.ckpt")
    final_system = reconstruct_system(config, data_dir / "final.ckpt")
    initial_values, _ = modal_decomposition(initial_system)
    final_values, final_residues = modal_decomposition(final_system)
    task_poles = 1.0 - np.asarray(config["p_pulse"], dtype=float)
    assigned_groups, assigned_scores = task_coupled_groups(
        final_values, final_residues
    )

    if args.layout == "equal-windows":
        fig = make_equal_windows_figure(
            initial_values, final_values, assigned_groups, task_poles
        )
    elif args.layout == "context-lenses":
        fig = make_context_lenses_figure(
            initial_values, final_values, assigned_groups, task_poles
        )
    elif args.layout == "log-cayley":
        fig = make_log_cayley_figure(
            initial_values, final_values, assigned_groups, task_poles
        )
    elif args.layout == "broken-inset":
        fig = make_broken_inset_figure(
            initial_values, final_values, assigned_groups, task_poles
        )
    else:
        fig = plt.figure(figsize=(7.15, 3.05))
        grid = fig.add_gridspec(1, 2, width_ratios=(1.18, 1.0), wspace=0.34)
        full = fig.add_subplot(grid[0, 0])
        edge = fig.add_subplot(grid[0, 1])
        draw_spectrum(
            full,
            initial_values,
            final_values,
            assigned_groups,
            task_poles,
            xlim=(0.835, 1.004),
            ylim=(-0.085, 0.085),
            title="Spectrum before and after training",
            annotate=False,
        )
        draw_spectrum(
            edge,
            initial_values,
            final_values,
            assigned_groups,
            task_poles,
            xlim=(0.975, 1.0005),
            ylim=(-0.009, 0.009),
            title="Task-coupled modes near the stability edge",
            annotate=True,
        )
        edge.set_ylabel("")
        legend = [
            Line2D([], [], marker="o", linestyle="none", color=INITIAL, alpha=0.75,
                   markersize=4.5, label="Initialization"),
            Line2D([], [], marker="o", linestyle="none", color=TRAINED, alpha=0.75,
                   markersize=4.5, label="After training"),
            Line2D([], [], color=NEUTRAL, lw=0.9, ls=(0, (3, 2)), label=r"Stability boundary $|\lambda|=1$"),
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="none",
                   markeredgecolor=NEUTRAL, markeredgewidth=1.4, markersize=7,
                   label="Output-matched residue mode"),
            Line2D([], [], marker="x", linestyle="none", color=NEUTRAL,
                   markeredgewidth=1.5, markersize=6, label="Task pole"),
        ]
        fig.legend(
            handles=legend,
            loc="lower center",
            bbox_to_anchor=(0.51, -0.04),
            ncol=3,
            frameon=False,
            columnspacing=1.4,
            handletextpad=0.5,
        )
        fig.subplots_adjust(bottom=0.24, left=0.09, right=0.985, top=0.9)

    stem = panel_dir / args.stem
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", transparent=True)
    fig.savefig(stem.with_suffix(".png"), dpi=350, bbox_inches="tight")
    plt.close(fig)
    save_mode_table(
        args.root / "data" / f"{args.condition}_task_coupled_modes.csv",
        final_values,
        assigned_groups,
        assigned_scores,
        task_poles,
    )


if __name__ == "__main__":
    main()
