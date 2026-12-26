#!/usr/bin/env python3
"""Build first-pass Figure 1 checkpoint panels for the linear NBFF run.

The script is intentionally self-contained around one completed run.  It loads
the untrained model and the dense checkpoint sequence, computes input-output
modal residues, and writes both reusable analysis data and publication-format
plots.

For the N-bit flip-flop, the centered target's optimal causal linear kernel is

    H_k^* = diag((1 - p_i)^k).

The trained model used BCE on logits, so the absolute output scale is not the
MSE-Wiener scale.  The reported Markov-kernel error therefore projects each
output's impulse response onto its task kernel and measures the unexplained
fraction of finite-horizon input-output energy.  Pole-distance diagnostics do
not require this scale alignment.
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
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from scipy.linalg import eig
from scipy.stats import pearsonr, spearmanr
import torch
import yaml


def _configure_import_path() -> None:
    script = Path(__file__).resolve()
    for candidate in (Path.cwd().resolve(), script.parents[2], script.parents[3]):
        value = str(candidate)
        if value not in sys.path:
            sys.path.insert(0, value)


_configure_import_path()

from analyze_forced_pulse_checkpoints import (  # noqa: E402
    _checkpoint_path,
    _load_model,
    _model_linearization,
)


COLORS = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#E69F00",
    "gray": "#8A8A8A",
    "light_gray": "#D5D5D5",
    "dark": "#222222",
}
COMPONENT_COLORS = [COLORS["blue"], COLORS["orange"], COLORS["green"]]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-stride", type=int, default=100)
    parser.add_argument("--markov-horizon", type=int, default=800)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--cached-analysis",
        type=Path,
        default=None,
        help="Optional prior fig1_checkpoint_analysis.json providing dense rows.",
    )
    return parser.parse_args()


def _load_config(run_dir: Path) -> dict:
    with (run_dir / "run_config.yaml").open() as handle:
        config = yaml.safe_load(handle)
    if config.get("task") != "flip_flop":
        raise ValueError("This Figure 1 script expects task=flip_flop")
    if config.get("activation") != "Identity":
        raise ValueError("This Figure 1 script expects a linear/Identity RNN")
    config.setdefault("input_size", int(config["n_bits"]))
    config.setdefault("output_size", int(config["n_bits"]))
    return config


def _system_from_checkpoint(
    config: dict, checkpoint: Path, device: torch.device
) -> dict[str, np.ndarray]:
    model = _load_model(config, checkpoint, device)
    linearization = _model_linearization(model)
    transition = np.asarray(linearization["discrete_jacobian"], dtype=np.float64)
    rates = np.asarray(linearization["alpha"], dtype=np.float64).reshape(-1)
    input_weight = model.rnn_step.W_in.weight.detach().cpu().double().numpy()
    input_map = rates[:, None] * input_weight
    readout = np.asarray(linearization["readout"], dtype=np.float64)
    return {"J": transition, "B": input_map, "C": readout}


def _modal_decomposition(system: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    transition, input_map, readout = system["J"], system["B"], system["C"]
    eigenvalues, left_vectors, right_vectors = eig(
        transition, left=True, right=True, check_finite=False
    )
    residues = np.empty(
        (eigenvalues.size, readout.shape[0], input_map.shape[1]),
        dtype=np.complex128,
    )
    for index in range(eigenvalues.size):
        right = right_vectors[:, index]
        left = left_vectors[:, index]
        overlap = np.vdot(left, right)
        if abs(overlap) <= 1e-14:
            residues[index] = 0.0
            continue
        output_factor = readout @ right
        input_factor = np.conjugate(left) @ input_map / overlap
        residues[index] = np.outer(output_factor, input_factor)
    return {
        "eigenvalues": eigenvalues,
        "residues": residues,
        "eigenvector_condition_number": np.asarray(
            np.linalg.cond(right_vectors), dtype=np.float64
        ),
    }


def _group_conjugate_modes(
    eigenvalues: np.ndarray, residues: np.ndarray
) -> list[dict]:
    used = np.zeros(eigenvalues.size, dtype=bool)
    groups: list[dict] = []
    for index, value in enumerate(eigenvalues):
        if used[index]:
            continue
        partner = None
        if abs(value.imag) > 1e-9:
            candidates = np.flatnonzero(~used & (np.arange(eigenvalues.size) != index))
            if candidates.size:
                errors = np.abs(eigenvalues[candidates] - np.conjugate(value))
                selected = int(candidates[int(np.argmin(errors))])
                if float(errors.min()) <= 1e-7 * max(1.0, abs(value)):
                    partner = selected
        indices = [index] if partner is None else [index, partner]
        used[indices] = True
        energy = float(np.sum(np.abs(residues[indices]) ** 2))
        component_energy = np.sum(np.abs(residues[indices]) ** 2, axis=(0, 2))
        groups.append(
            {
                "indices": indices,
                "eigenvalue": complex(value.real, abs(value.imag)),
                "energy": energy,
                "component_energy": component_energy,
            }
        )
    return groups


def _participation_ratio(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    denominator = float(np.sum(values**2))
    return float(np.sum(values) ** 2 / denominator) if denominator > 0 else 0.0


def _markov_projection_metrics(
    eigenvalues: np.ndarray,
    residues: np.ndarray,
    task_poles: np.ndarray,
    horizon: int,
) -> dict:
    lags = np.arange(horizon, dtype=np.int64)
    powers = eigenvalues[None, :] ** lags[:, None]
    model_kernel = np.einsum("ki,iab->kab", powers, residues, optimize=True).real
    target_kernel = np.zeros_like(model_kernel)
    scales = []
    for component, pole in enumerate(task_poles):
        basis = pole**lags
        row = model_kernel[:, component, :]
        numerator = float(np.dot(row[:, component], basis))
        denominator = float(np.dot(basis, basis))
        scale = numerator / denominator if denominator > 0 else 0.0
        scales.append(scale)
        target_kernel[:, component, component] = scale * basis
    residual = model_kernel - target_kernel
    total_energy = float(np.sum(model_kernel**2))
    projection_error = (
        float(np.sqrt(np.sum(residual**2) / total_energy))
        if total_energy > 0
        else float("nan")
    )
    diagonal = np.zeros_like(model_kernel, dtype=bool)
    for component in range(task_poles.size):
        diagonal[:, component, component] = True
    cross_talk_fraction = (
        float(np.sum(model_kernel[~diagonal] ** 2) / total_energy)
        if total_energy > 0
        else float("nan")
    )
    return {
        "projection_error": projection_error,
        "cross_talk_fraction": cross_talk_fraction,
        "fitted_output_scales": scales,
    }


def _snapshot_metrics(
    step: int,
    checkpoint: Path,
    system: dict[str, np.ndarray],
    task_poles: np.ndarray,
    markov_horizon: int,
) -> tuple[dict, dict]:
    modal = _modal_decomposition(system)
    eigenvalues = modal["eigenvalues"]
    residues = modal["residues"]
    residue_energy = np.sum(np.abs(residues) ** 2, axis=(1, 2))
    component_energy = np.sum(np.abs(residues) ** 2, axis=2).T

    nearest = []
    dominant = []
    weighted = []
    dominant_modes = []
    for component, target in enumerate(task_poles):
        distances = np.abs(eigenvalues - target)
        nearest.append(float(np.min(distances)))
        weights = component_energy[component]
        dominant_index = int(np.argmax(weights))
        dominant.append(float(distances[dominant_index]))
        dominant_value = eigenvalues[dominant_index]
        magnitude = float(abs(dominant_value))
        timescale = (
            float(-1.0 / np.log(magnitude))
            if magnitude > 0 and not np.isclose(magnitude, 1.0)
            else float("inf")
        )
        dominant_modes.append(
            {
                "component": component,
                "eigenvalue_real": float(dominant_value.real),
                "eigenvalue_imag": float(dominant_value.imag),
                "eigenvalue_magnitude": magnitude,
                "characteristic_timescale": timescale,
            }
        )
        total = float(np.sum(weights))
        weighted.append(
            float(np.dot(weights, distances) / total) if total > 0 else float("nan")
        )

    groups = _group_conjugate_modes(eigenvalues, residues)
    grouped_energy = np.asarray([row["energy"] for row in groups], dtype=float)
    markov = _markov_projection_metrics(
        eigenvalues, residues, task_poles, horizon=markov_horizon
    )
    metrics = {
        "step": int(step),
        "checkpoint": checkpoint.name,
        "spectral_radius": float(np.max(np.abs(eigenvalues))),
        "nearest_pole_error": float(np.mean(nearest)),
        "dominant_residue_pole_error": float(np.mean(dominant)),
        "residue_weighted_pole_error": float(np.mean(weighted)),
        "residue_effective_rank": _participation_ratio(grouped_energy),
        "markov_projection_error": markov["projection_error"],
        "markov_cross_talk_fraction": markov["cross_talk_fraction"],
        "markov_fitted_output_scales": markov["fitted_output_scales"],
        "dominant_residue_modes": dominant_modes,
        "eigenvector_condition_number": float(
            modal["eigenvector_condition_number"]
        ),
    }
    details = {
        "system": system,
        "eigenvalues": eigenvalues,
        "residues": residues,
        "groups": groups,
        "residue_energy": residue_energy,
        "component_energy": component_energy,
    }
    return metrics, details


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value)!r}")


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", transparent=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _mode_display_data(details: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eigvals = details["eigenvalues"]
    energy = details["residue_energy"]
    component = np.argmax(details["component_energy"], axis=0)
    energy_fraction = energy / max(float(energy.sum()), np.finfo(float).tiny)
    return eigvals, energy_fraction, component


def _plot_spectra(
    initial: dict,
    final: dict,
    task_poles: np.ndarray,
    labels: list[str],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.65), sharex=True, sharey=True)
    all_values = np.concatenate([initial["eigenvalues"], final["eigenvalues"]])
    x_pad = 0.04 * max(float(np.ptp(all_values.real)), 0.05)
    y_pad = 0.10 * max(float(np.ptp(all_values.imag)), 0.01)
    xlim = (float(all_values.real.min() - x_pad), 1.005)
    ylim = (
        float(min(all_values.imag.min() - y_pad, -0.005)),
        float(max(all_values.imag.max() + y_pad, 0.005)),
    )
    for axis, details, title in zip(
        axes, (initial, final), ("Initialization", "After training"), strict=True
    ):
        eigvals, energy, component = _mode_display_data(details)
        axis.scatter(
            eigvals.real,
            eigvals.imag,
            s=7,
            color=COLORS["light_gray"],
            edgecolors="none",
            alpha=0.75,
            zorder=1,
        )
        order = np.argsort(energy)[-12:]
        sizes = 16 + 150 * np.sqrt(energy[order] / max(float(energy.max()), 1e-16))
        for output_index, color in enumerate(COMPONENT_COLORS):
            mask = component[order] == output_index
            axis.scatter(
                eigvals[order][mask].real,
                eigvals[order][mask].imag,
                s=sizes[mask],
                color=color,
                edgecolors="white",
                linewidths=0.45,
                alpha=0.92,
                zorder=3,
            )
        for output_index, (pole, label) in enumerate(zip(task_poles, labels)):
            axis.scatter(
                [pole],
                [0.0],
                marker="x",
                s=38,
                linewidths=1.4,
                color=COMPONENT_COLORS[output_index],
                zorder=5,
                label=label if title == "After training" else None,
            )
        axis.axvline(1.0, color=COLORS["dark"], lw=0.75, ls="--", alpha=0.7)
        axis.axhline(0.0, color=COLORS["gray"], lw=0.5, zorder=0)
        axis.set(xlim=xlim, ylim=ylim, xlabel=r"Re$(\lambda)$", title=title)
        axis.set_aspect("equal", adjustable="box")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"Im$(\lambda)$")
    axes[1].legend(
        title="Task pole",
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        handletextpad=0.3,
        borderaxespad=0.2,
    )
    fig.suptitle("Task-relevant modes leave the recurrent bulk", y=1.02, fontsize=10)
    fig.tight_layout(w_pad=1.3)
    _save(fig, out_dir, "fig1c_spectra")


def _groups_through_energy(details: dict, threshold: float = 0.90) -> list[dict]:
    """Return the highest-energy conjugate-pair groups through a threshold."""
    groups = sorted(details["groups"], key=lambda row: row["energy"], reverse=True)
    total = max(sum(row["energy"] for row in groups), np.finfo(float).tiny)
    selected = []
    cumulative = 0.0
    for row in groups:
        selected.append(row)
        cumulative += row["energy"] / total
        if cumulative >= threshold:
            break
    return selected


def _scatter_spectrum(
    axis: plt.Axes,
    details: dict,
    *,
    highlight: bool,
    xlim: tuple[float, float],
) -> None:
    eigvals = details["eigenvalues"]
    axis.scatter(
        eigvals.real,
        eigvals.imag,
        s=7,
        color=COLORS["light_gray"],
        edgecolors="none",
        alpha=0.72,
        zorder=1,
    )
    if highlight:
        selected = _groups_through_energy(details)
        total = max(
            sum(row["energy"] for row in details["groups"]),
            np.finfo(float).tiny,
        )
        for row in selected:
            indices = np.asarray(row["indices"], dtype=int)
            output = int(np.argmax(row["component_energy"]))
            fraction = row["energy"] / total
            axis.scatter(
                eigvals[indices].real,
                eigvals[indices].imag,
                s=23 + 145 * np.sqrt(fraction),
                color=COMPONENT_COLORS[output],
                edgecolors="white",
                linewidths=0.6,
                alpha=0.96,
                zorder=4,
            )
    axis.axhline(0.0, color=COLORS["gray"], lw=0.5, zorder=0)
    axis.set_xlim(*xlim)
    axis.spines[["top", "right"]].set_visible(False)


def _plot_spectra_broken(
    initial: dict,
    final: dict,
    task_poles: np.ndarray,
    labels: list[str],
    out_dir: Path,
) -> None:
    """Complex-plane spectra with separate windows for the bulk and slow edge."""
    all_eigs = np.concatenate([initial["eigenvalues"], final["eigenvalues"]])
    bulk_values = all_eigs[all_eigs.real < 0.96]
    bulk_pad = 0.08 * max(float(np.ptp(bulk_values.real)), 0.01)
    bulk_xlim = (
        float(bulk_values.real.min() - bulk_pad),
        float(bulk_values.real.max() + bulk_pad),
    )
    edge_xlim = (0.978, 1.001)
    ymax = max(0.032, 1.12 * float(np.max(np.abs(all_eigs.imag))))

    fig = plt.figure(figsize=(7.1, 2.75))
    grid = fig.add_gridspec(1, 5, width_ratios=[1.45, 1.0, 0.16, 1.45, 1.0], wspace=0.14)
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[0, 3]),
        fig.add_subplot(grid[0, 4]),
    ]
    for index, (bulk_axis, edge_axis, details, title) in enumerate(
        (
            (axes[0], axes[1], initial, "Initialization"),
            (axes[2], axes[3], final, "After training"),
        )
    ):
        _scatter_spectrum(bulk_axis, details, highlight=index == 1, xlim=bulk_xlim)
        _scatter_spectrum(edge_axis, details, highlight=index == 1, xlim=edge_xlim)
        for output, (pole, label) in enumerate(zip(task_poles, labels, strict=True)):
            edge_axis.scatter(
                [pole],
                [0.0],
                marker="x",
                s=42,
                linewidths=1.45,
                color=COMPONENT_COLORS[output],
                zorder=6,
                label=label if index == 1 else None,
            )
        edge_axis.axvline(1.0, color=COLORS["dark"], lw=0.75, ls="--", alpha=0.7)
        for axis in (bulk_axis, edge_axis):
            axis.set_ylim(-ymax, ymax)
            axis.set_xlabel(r"Re$(\lambda)$")
        bulk_axis.set_xticks([0.87, 0.90])
        edge_axis.set_xticks([0.98, 1.00])
        edge_axis.tick_params(labelleft=False)
        bulk_axis.spines["right"].set_visible(False)
        edge_axis.spines["left"].set_visible(False)
        edge_axis.tick_params(left=False)
        d = 0.018
        kwargs = dict(color=COLORS["dark"], clip_on=False, lw=0.75)
        bulk_axis.plot((1 - d, 1 + d), (-d, +d), transform=bulk_axis.transAxes, **kwargs)
        bulk_axis.plot((1 - d, 1 + d), (1 - d, 1 + d), transform=bulk_axis.transAxes, **kwargs)
        edge_axis.plot((-d, +d), (-d, +d), transform=edge_axis.transAxes, **kwargs)
        edge_axis.plot((-d, +d), (1 - d, 1 + d), transform=edge_axis.transAxes, **kwargs)
        left = bulk_axis.get_position().x0
        right = edge_axis.get_position().x1
        fig.text((left + right) / 2, 0.955, title, ha="center", va="bottom", fontsize=9)

    axes[0].set_ylabel(r"Im$(\lambda)$")
    axes[2].set_ylabel(r"Im$(\lambda)$")
    axes[3].legend(
        title="Task timescale",
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.03, 1.01),
        handletextpad=0.25,
        borderaxespad=0.0,
    )
    fig.suptitle(
        "A few high-residue modes move from the recurrent bulk to the slow edge",
        y=1.08,
        fontsize=10,
    )
    fig.subplots_adjust(left=0.08, right=0.84, bottom=0.20, top=0.83)
    _save(fig, out_dir, "fig1c_spectra_broken_v2")


def _plot_spectra_timescale(
    initial: dict,
    final: dict,
    task_poles: np.ndarray,
    labels: list[str],
    out_dir: Path,
) -> None:
    """Spectrum in coordinates that separate memory duration and oscillation."""
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.65), sharex=True, sharey=True)
    for panel, (axis, details, title) in enumerate(
        zip(axes, (initial, final), ("Initialization", "After training"), strict=True)
    ):
        eigvals = details["eigenvalues"]
        magnitude = np.clip(np.abs(eigvals), 1e-12, 1 - 1e-12)
        timescale = -1.0 / np.log(magnitude)
        frequency = np.abs(np.angle(eigvals)) / (2.0 * np.pi)
        axis.scatter(timescale, frequency, s=7, color=COLORS["light_gray"], alpha=0.72)
        if panel == 1:
            total = max(
                sum(row["energy"] for row in details["groups"]),
                np.finfo(float).tiny,
            )
            for row in _groups_through_energy(details):
                indices = np.asarray(row["indices"], dtype=int)
                output = int(np.argmax(row["component_energy"]))
                fraction = row["energy"] / total
                axis.scatter(
                    timescale[indices],
                    frequency[indices],
                    s=23 + 145 * np.sqrt(fraction),
                    color=COMPONENT_COLORS[output],
                    edgecolors="white",
                    linewidths=0.6,
                    zorder=4,
                )
        task_timescale = -1.0 / np.log(task_poles)
        for output, (value, label) in enumerate(zip(task_timescale, labels, strict=True)):
            axis.scatter(
                [value],
                [0.0],
                marker="x",
                s=42,
                linewidths=1.45,
                color=COMPONENT_COLORS[output],
                zorder=6,
                label=label if panel == 1 else None,
            )
        axis.set(xscale="log", xlabel="Characteristic timescale (steps)", title=title)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Frequency (cycles / step)")
    axes[1].legend(
        title="Task timescale",
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        handletextpad=0.25,
        borderaxespad=0.0,
    )
    fig.suptitle("The trained high-residue modes separate by memory duration", y=1.02, fontsize=10)
    fig.tight_layout(w_pad=1.2)
    _save(fig, out_dir, "fig1c_spectra_timescale_v2")


def _plot_residue_rank(final: dict, out_dir: Path) -> None:
    groups = sorted(final["groups"], key=lambda row: row["energy"], reverse=True)
    energy = np.asarray([row["energy"] for row in groups], dtype=float)
    fractions = energy / max(float(energy.sum()), np.finfo(float).tiny)
    cumulative = np.cumsum(fractions)
    ranks = np.arange(1, fractions.size + 1)

    fig, axis = plt.subplots(figsize=(3.35, 2.65))
    axis.semilogy(
        ranks,
        fractions,
        marker="o",
        markersize=2.2,
        markevery=max(1, fractions.size // 30),
        lw=1.25,
        color=COLORS["blue"],
        label="Residue-energy fraction",
    )
    axis.set(
        xlabel="Mode rank",
        ylabel="Residue-energy fraction",
        xlim=(1, fractions.size),
    )
    axis.yaxis.label.set_color(COLORS["blue"])
    axis.tick_params(axis="y", colors=COLORS["blue"])
    axis.spines[["top"]].set_visible(False)
    twin = axis.twinx()
    twin.plot(ranks, cumulative, lw=1.2, color=COLORS["orange"], label="Cumulative")
    twin.set(ylabel="Cumulative fraction", ylim=(0.0, 1.03))
    twin.yaxis.label.set_color(COLORS["orange"])
    twin.tick_params(axis="y", colors=COLORS["orange"])
    twin.spines[["top"]].set_visible(False)
    effective_rank = _participation_ratio(energy)
    for threshold, linestyle in ((0.9, ":"), (0.99, "--")):
        count = int(np.searchsorted(cumulative, threshold) + 1)
        twin.axhline(threshold, color=COLORS["gray"], lw=0.6, ls=linestyle)
        twin.annotate(
            f"{count} modes: {int(threshold * 100)}%",
            xy=(count, threshold),
            xytext=(7, -13 if threshold > 0.95 else 5),
            textcoords="offset points",
            fontsize=7,
            color=COLORS["dark"],
        )
    axis.set_title(rf"Sparse input–output realization ($r_{{\rm eff}}={effective_rank:.1f}$)")
    fig.tight_layout()
    _save(fig, out_dir, "fig1c_residue_rank")


def _plot_residue_structure(final: dict, labels: list[str], out_dir: Path) -> None:
    groups = sorted(final["groups"], key=lambda row: row["energy"], reverse=True)[:10]
    weights = np.stack([row["component_energy"] for row in groups])
    row_totals = weights.sum(axis=1, keepdims=True)
    normalized = np.divide(weights, row_totals, out=np.zeros_like(weights), where=row_totals > 0)
    eig_labels = []
    for rank, row in enumerate(groups, start=1):
        value = row["eigenvalue"]
        if abs(value.imag) < 5e-5:
            eig_labels.append(rf"{rank}: {value.real:.4f}")
        else:
            eig_labels.append(rf"{rank}: {value.real:.3f}$\pm${value.imag:.3f}i")

    fig, axis = plt.subplots(figsize=(3.8, 3.0))
    image = axis.imshow(normalized, aspect="auto", vmin=0.0, vmax=1.0, cmap="Blues")
    numeric_labels = [label.replace("$", "").replace("\\tau=", "") for label in labels]
    axis.set_xticks(np.arange(len(labels)), numeric_labels)
    axis.set_yticks(np.arange(len(eig_labels)), eig_labels)
    axis.set_xlabel(r"Output timescale $\tau$ (steps)")
    axis.set_ylabel(r"Residue rank; pole $\lambda_i$")
    axis.set_title("Dominant modes specialize by output")
    for row in range(normalized.shape[0]):
        for col in range(normalized.shape[1]):
            value = normalized[row, col]
            axis.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if value > 0.52 else COLORS["dark"],
            )
    colorbar = fig.colorbar(image, ax=axis, fraction=0.045, pad=0.03)
    colorbar.set_label("Within-mode output fraction")
    fig.tight_layout()
    _save(fig, out_dir, "fig1c_residue_structure")


def _safe_correlation(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 3:
        return float("nan"), float("nan")
    return float(pearsonr(x[mask], y[mask]).statistic), float(
        spearmanr(x[mask], y[mask]).statistic
    )


def _plot_learning(
    rows: list[dict], training: dict, out_dir: Path
) -> dict[str, dict[str, float]]:
    steps = np.asarray([row["step"] for row in rows], dtype=float)
    val_steps = np.asarray(training["steps"], dtype=float)
    val_loss = np.asarray(training["val_losses"], dtype=float)
    val_accuracy = np.asarray(training["val_accuracies"], dtype=float)
    loss_at_checkpoint = np.interp(steps, val_steps, val_loss, left=val_loss[0])

    series = {
        "Nearest pole": np.asarray([row["nearest_pole_error"] for row in rows]),
        "Residue-weighted pole": np.asarray(
            [row["residue_weighted_pole_error"] for row in rows]
        ),
        "Task-kernel residual": np.asarray(
            [row["markov_projection_error"] for row in rows]
        ),
    }
    correlations = {}
    for name, values in series.items():
        pearson, spearman = _safe_correlation(values[1:], loss_at_checkpoint[1:])
        correlations[name] = {"pearson_r": pearson, "spearman_rho": spearman}

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.65))
    loss_axis = axes[0]
    accuracy_axis = loss_axis.twinx()
    loss_axis.plot(val_steps, val_loss, color=COLORS["dark"], lw=1.4, label="Validation BCE")
    accuracy_axis.plot(
        val_steps,
        val_accuracy,
        color=COLORS["sky"],
        lw=1.0,
        alpha=0.9,
        label="Validation accuracy",
    )
    loss_axis.set(xlabel="Optimization step", ylabel="Validation BCE", title="Task performance")
    accuracy_axis.set_ylabel("Validation accuracy", color=COLORS["sky"])
    accuracy_axis.tick_params(axis="y", colors=COLORS["sky"])
    loss_axis.spines[["top"]].set_visible(False)
    accuracy_axis.spines[["top"]].set_visible(False)

    distance_axis = axes[1]
    plot_specs = [
        ("Nearest pole", COLORS["gray"], "--"),
        ("Residue-weighted pole", COLORS["orange"], "-"),
        ("Task-kernel residual", COLORS["blue"], "-"),
    ]
    for name, color, linestyle in plot_specs:
        values = series[name]
        reference = values[0] if abs(values[0]) > 1e-14 else 1.0
        normalized = values / reference
        label = rf"{name} ($r={correlations[name]['pearson_r']:.2f}$)"
        distance_axis.plot(
            steps,
            normalized,
            color=color,
            ls=linestyle,
            lw=1.35,
            marker="o",
            ms=2.1,
            label=label,
        )
    distance_axis.set(
        xlabel="Optimization step",
        ylabel="Error / initial error",
        title="Realization distances through learning",
    )
    distance_axis.axhline(0.0, color=COLORS["light_gray"], lw=0.6)
    distance_axis.spines[["top", "right"]].set_visible(False)
    distance_axis.legend(frameon=False, loc="upper right", fontsize=6.5)
    fig.tight_layout(w_pad=2.0)
    _save(fig, out_dir, "fig1c_learning_diagnostics")
    return correlations


def _plot_learning_structure(
    rows: list[dict], training: dict, out_dir: Path
) -> None:
    steps = np.asarray([row["step"] for row in rows], dtype=float)
    val_steps = np.asarray(training["steps"], dtype=float)
    val_loss = np.asarray(training["val_losses"], dtype=float)
    rank = np.asarray([row["residue_effective_rank"] for row in rows], dtype=float)
    cross_talk = np.asarray(
        [row["markov_cross_talk_fraction"] for row in rows], dtype=float
    )
    loss_at_checkpoint = np.interp(steps, val_steps, val_loss, left=val_loss[0])
    rank_pearson, _ = _safe_correlation(rank[1:], loss_at_checkpoint[1:])
    cross_pearson, _ = _safe_correlation(cross_talk[1:], loss_at_checkpoint[1:])

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.65))
    loss_axis = axes[0]
    rank_axis = loss_axis.twinx()
    loss_axis.plot(val_steps, val_loss, color=COLORS["dark"], lw=1.4)
    rank_axis.plot(steps, rank, color=COLORS["purple"], marker="o", ms=2.1, lw=1.2)
    loss_axis.set(
        xlabel="Optimization step",
        ylabel="Validation BCE",
        title=rf"Loss and effective residue rank ($r={rank_pearson:.2f}$)",
    )
    rank_axis.set_ylabel("Effective residue rank", color=COLORS["purple"])
    rank_axis.tick_params(axis="y", colors=COLORS["purple"])
    loss_axis.spines[["top"]].set_visible(False)
    rank_axis.spines[["top"]].set_visible(False)

    cross_axis = axes[1]
    cross_axis.semilogy(
        steps,
        cross_talk,
        color=COLORS["green"],
        marker="o",
        ms=2.1,
        lw=1.25,
    )
    cross_axis.set(
        xlabel="Optimization step",
        ylabel="Off-diagonal Markov-energy fraction",
        title=rf"Input–output cross-talk ($r={cross_pearson:.2f}$)",
    )
    cross_axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=2.1)
    _save(fig, out_dir, "fig1c_learning_structure")


def _plot_dominant_mode_timescales(
    rows: list[dict], task_timescales: np.ndarray, out_dir: Path
) -> None:
    steps = np.asarray([row["step"] for row in rows], dtype=float)
    fig, axis = plt.subplots(figsize=(3.35, 2.65))
    for component, (target, color) in enumerate(
        zip(task_timescales, COMPONENT_COLORS, strict=True)
    ):
        timescales = np.asarray(
            [
                row["dominant_residue_modes"][component]["characteristic_timescale"]
                for row in rows
            ],
            dtype=float,
        )
        axis.plot(
            steps,
            timescales,
            color=color,
            lw=1.25,
            marker="o",
            ms=2.0,
            label=rf"output $\tau={target:g}$",
        )
        axis.axhline(target, color=color, lw=0.7, ls="--", alpha=0.65)
    axis.set(
        xlabel="Optimization step",
        ylabel="Dominant-mode timescale (steps)",
        yscale="log",
        title="Residue-dominant mode timescales",
    )
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    _save(fig, out_dir, "fig1c_dominant_mode_timescales")


def _plot_combined(
    initial: dict,
    final: dict,
    task_poles: np.ndarray,
    labels: list[str],
    rows: list[dict],
    training: dict,
    out_dir: Path,
) -> None:
    fig = plt.figure(figsize=(7.0, 5.25))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.0], hspace=0.52, wspace=1.05)
    spectrum_axes = [fig.add_subplot(grid[0, 0:2]), fig.add_subplot(grid[0, 2:4])]
    all_values = np.concatenate([initial["eigenvalues"], final["eigenvalues"]])
    x_pad = 0.04 * max(float(np.ptp(all_values.real)), 0.05)
    y_pad = 0.10 * max(float(np.ptp(all_values.imag)), 0.01)
    xlim = (float(all_values.real.min() - x_pad), 1.005)
    ylim = (
        float(min(all_values.imag.min() - y_pad, -0.005)),
        float(max(all_values.imag.max() + y_pad, 0.005)),
    )
    for axis, details, title in zip(
        spectrum_axes,
        (initial, final),
        ("Untrained spectrum", "Trained spectrum"),
        strict=True,
    ):
        eigvals, energy, component = _mode_display_data(details)
        axis.scatter(eigvals.real, eigvals.imag, s=5, c=COLORS["light_gray"], alpha=0.75)
        order = np.argsort(energy)[-12:]
        sizes = 11 + 95 * np.sqrt(energy[order] / max(float(energy.max()), 1e-16))
        for output_index, color in enumerate(COMPONENT_COLORS):
            mask = component[order] == output_index
            axis.scatter(
                eigvals[order][mask].real,
                eigvals[order][mask].imag,
                s=sizes[mask],
                c=color,
                edgecolors="white",
                linewidths=0.35,
                zorder=3,
            )
        for output_index, pole in enumerate(task_poles):
            axis.scatter(
                [pole], [0], marker="x", s=28, lw=1.2, c=COMPONENT_COLORS[output_index], zorder=5
            )
        axis.axvline(1.0, c=COLORS["dark"], lw=0.65, ls="--")
        axis.axhline(0.0, c=COLORS["gray"], lw=0.45)
        axis.set(xlim=xlim, ylim=ylim, xlabel=r"Re$(\lambda)$", title=title)
        axis.set_aspect("equal", adjustable="box")
        axis.spines[["top", "right"]].set_visible(False)
    spectrum_axes[0].set_ylabel(r"Im$(\lambda)$")

    residue_axis = fig.add_subplot(grid[1, 0:2])
    groups = sorted(final["groups"], key=lambda row: row["energy"], reverse=True)
    energy = np.asarray([row["energy"] for row in groups], dtype=float)
    fractions = energy / max(float(energy.sum()), np.finfo(float).tiny)
    cumulative = np.cumsum(fractions)
    ranks = np.arange(1, fractions.size + 1)
    residue_axis.semilogy(ranks, fractions, c=COLORS["blue"], lw=1.2)
    residue_axis.set(xlabel="Mode rank", ylabel="Residue-energy fraction", title="Sparse realization")
    residue_axis.spines[["top"]].set_visible(False)
    cumulative_axis = residue_axis.twinx()
    cumulative_axis.plot(ranks, cumulative, c=COLORS["orange"], lw=1.1)
    cumulative_axis.set(ylim=(0.0, 1.03))
    cumulative_axis.set_yticks([])
    cumulative_axis.spines[["top"]].set_visible(False)

    distance_axis = fig.add_subplot(grid[1, 2:4])
    checkpoint_steps = np.asarray([row["step"] for row in rows], dtype=float)
    val_steps = np.asarray(training["steps"], dtype=float)
    val_loss = np.asarray(training["val_losses"], dtype=float)
    loss_reference = float(val_loss[0])
    distance_axis.plot(
        val_steps,
        val_loss / loss_reference,
        c=COLORS["dark"],
        lw=1.4,
        label="Validation BCE",
    )
    for key, label, color, linestyle in (
        ("residue_effective_rank", "Effective residue rank", COLORS["purple"], "-"),
        ("markov_cross_talk_fraction", "Input–output cross-talk", COLORS["green"], "-"),
    ):
        values = np.asarray([row[key] for row in rows], dtype=float)
        distance_axis.plot(
            checkpoint_steps,
            values / values[0],
            c=color,
            ls=linestyle,
            lw=1.15,
            marker="o",
            ms=1.7,
            label=label,
        )
    distance_axis.set(
        xlabel="Optimization step",
        ylabel="Relative value",
        title="Task-relevant structure",
    )
    distance_axis.set_yscale("log")
    distance_axis.spines[["top", "right"]].set_visible(False)
    distance_axis.legend(frameon=False, fontsize=6.5)

    for label, axis in zip("abcd", spectrum_axes + [residue_axis, distance_axis]):
        axis.text(-0.15, 1.12, label, transform=axis.transAxes, fontsize=10, fontweight="bold")
    fig.suptitle("NBFF task structure is embedded in a small set of recurrent modes", fontsize=10.5, y=0.995)
    _save(fig, out_dir, "fig1_checkpoint_panels_v1")


def _plot_combined_v2(
    initial: dict,
    final: dict,
    task_poles: np.ndarray,
    labels: list[str],
    rows: list[dict],
    training: dict,
    config: dict,
    out_dir: Path,
) -> None:
    """Assemble the data-driven panels intended to follow an Illustrator schematic."""
    fig = plt.figure(figsize=(10.2, 6.35))
    outer = fig.add_gridspec(
        2,
        3,
        height_ratios=[1.0, 1.05],
        left=0.07,
        right=0.965,
        bottom=0.095,
        top=0.90,
        hspace=0.48,
        wspace=0.43,
    )

    spectrum_grid = outer[0, 0:2].subgridspec(1, 2, wspace=0.22)
    spectrum_axes = [
        fig.add_subplot(spectrum_grid[0, 0]),
        fig.add_subplot(spectrum_grid[0, 1]),
    ]
    task_timescales = -1.0 / np.log(task_poles)
    for panel, (axis, details, title) in enumerate(
        zip(
            spectrum_axes,
            (initial, final),
            ("Initialization", "After training"),
            strict=True,
        )
    ):
        eigvals = details["eigenvalues"]
        magnitude = np.clip(np.abs(eigvals), 1e-12, 1 - 1e-12)
        timescale = -1.0 / np.log(magnitude)
        frequency = np.abs(np.angle(eigvals)) / (2.0 * np.pi)
        axis.scatter(
            timescale,
            frequency,
            s=6,
            color=COLORS["light_gray"],
            edgecolors="none",
            alpha=0.72,
        )
        if panel == 1:
            total = max(
                sum(row["energy"] for row in details["groups"]),
                np.finfo(float).tiny,
            )
            for group in _groups_through_energy(details):
                indices = np.asarray(group["indices"], dtype=int)
                output = int(np.argmax(group["component_energy"]))
                fraction = group["energy"] / total
                axis.scatter(
                    timescale[indices],
                    frequency[indices],
                    s=20 + 105 * np.sqrt(fraction),
                    color=COMPONENT_COLORS[output],
                    edgecolors="white",
                    linewidths=0.5,
                    zorder=4,
                )
        for output, (target, label) in enumerate(
            zip(task_timescales, labels, strict=True)
        ):
            axis.scatter(
                [target],
                [0.0],
                marker="x",
                s=34,
                linewidths=1.35,
                color=COMPONENT_COLORS[output],
                label=label if panel == 1 else None,
                zorder=5,
            )
        axis.set_xscale("log")
        axis.set(
            xlim=(5.0, 500.0),
            ylim=(-2e-4, 1.2e-2),
            xlabel="Characteristic timescale (steps)",
        )
        axis.set_title(title)
        axis.spines[["top", "right"]].set_visible(False)
    spectrum_axes[0].set_ylabel("Frequency (cycles / step)")
    spectrum_axes[1].legend(
        title="Task timescale",
        frameon=False,
        fontsize=6.3,
        title_fontsize=6.7,
        loc="upper right",
    )

    rank_axis = fig.add_subplot(outer[0, 2])
    groups = sorted(final["groups"], key=lambda row: row["energy"], reverse=True)
    group_energy = np.asarray([row["energy"] for row in groups], dtype=float)
    fractions = group_energy / max(float(group_energy.sum()), np.finfo(float).tiny)
    cumulative = np.cumsum(fractions)
    ranks = np.arange(1, fractions.size + 1)
    rank_axis.loglog(
        ranks,
        fractions,
        color=COLORS["blue"],
        marker="o",
        markersize=2.0,
        markevery=max(1, fractions.size // 35),
        lw=1.2,
    )
    rank_axis.set(
        xlabel="Mode-group rank",
        ylabel="Residue-norm fraction",
        title="Sparse realization",
        xlim=(1.0, 300.0),
        ylim=(1e-6, 0.6),
    )
    rank_axis.spines[["top"]].set_visible(False)
    cumulative_axis = rank_axis.twinx()
    cumulative_axis.semilogx(ranks, cumulative, color=COLORS["orange"], lw=1.1)
    cumulative_axis.set_ylabel("Cumulative fraction", color=COLORS["orange"])
    cumulative_axis.tick_params(axis="y", colors=COLORS["orange"])
    cumulative_axis.set_ylim(0.0, 1.03)
    cumulative_axis.spines[["top"]].set_visible(False)
    n90 = int(np.searchsorted(cumulative, 0.90) + 1)
    cumulative_axis.axhline(0.90, color=COLORS["gray"], ls=":", lw=0.7)
    cumulative_axis.annotate(
        f"{n90} groups = 90%",
        xy=(n90, 0.90),
        xytext=(5, -13),
        textcoords="offset points",
        fontsize=6.5,
    )

    structure_axis = fig.add_subplot(outer[1, 0])
    shown_groups = groups[:8]
    within_output = np.stack([row["component_energy"] for row in shown_groups])
    totals = within_output.sum(axis=1, keepdims=True)
    within_output = np.divide(
        within_output,
        totals,
        out=np.zeros_like(within_output),
        where=totals > 0,
    )
    ylabels = []
    for rank, (group, fraction) in enumerate(
        zip(shown_groups, fractions[: len(shown_groups)], strict=True), 1
    ):
        pole = group["eigenvalue"]
        magnitude = abs(pole)
        tau = -1.0 / np.log(magnitude) if 0.0 < magnitude < 1.0 else np.inf
        ylabels.append(f"{rank}: {fraction:.1%}; τ={tau:.0f}")
    image = structure_axis.imshow(
        within_output,
        aspect="auto",
        vmin=0.0,
        vmax=1.0,
        cmap="Blues",
    )
    output_labels = [label.replace("$", "").replace("\\tau=", "") for label in labels]
    structure_axis.set_xticks(np.arange(len(labels)), output_labels)
    structure_axis.set_yticks(np.arange(len(ylabels)), ylabels)
    structure_axis.set_xlabel(r"Output timescale $\tau$ (steps)")
    structure_axis.set_ylabel("")
    structure_axis.set_title("Output specialization")
    for row_index in range(within_output.shape[0]):
        for column in range(within_output.shape[1]):
            value = within_output[row_index, column]
            structure_axis.text(
                column,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=5.8,
                color="white" if value > 0.52 else COLORS["dark"],
            )
    colorbar = fig.colorbar(image, ax=structure_axis, fraction=0.046, pad=0.025)
    colorbar.set_label("Within-mode output fraction", fontsize=6.5)
    colorbar.ax.tick_params(labelsize=6)

    performance_axis = fig.add_subplot(outer[1, 1])
    accuracy_axis = performance_axis.twinx()
    val_steps = np.asarray(training["steps"], dtype=float)
    val_loss = np.asarray(training["val_losses"], dtype=float)
    val_accuracy = np.asarray(training["val_accuracies"], dtype=float)
    loss_line = performance_axis.plot(
        val_steps,
        val_loss,
        color=COLORS["dark"],
        lw=1.35,
        label="Validation BCE",
    )[0]
    accuracy_line = accuracy_axis.plot(
        val_steps,
        val_accuracy,
        color=COLORS["sky"],
        lw=1.05,
        label="Validation accuracy",
    )[0]
    performance_axis.set(
        xlabel="Optimization step",
        ylabel="Validation BCE",
        title="Task performance",
        ylim=(0.18, 0.71),
    )
    accuracy_axis.set_ylim(0.60, 0.98)
    accuracy_axis.set_ylabel("")
    accuracy_axis.tick_params(axis="y", colors=COLORS["sky"])
    performance_axis.spines[["top"]].set_visible(False)
    accuracy_axis.spines[["top"]].set_visible(False)
    performance_axis.legend(
        [loss_line, accuracy_line],
        [loss_line.get_label(), accuracy_line.get_label()],
        frameon=False,
        fontsize=6.2,
        loc="upper right",
    )

    distance_axis = fig.add_subplot(outer[1, 2])
    checkpoint_steps = np.asarray([row["step"] for row in rows], dtype=float)
    distance_specs = (
        ("nearest_pole_error", "Nearest pole", COLORS["gray"], "--"),
        (
            "residue_weighted_pole_error",
            "Residue-weighted pole",
            COLORS["orange"],
            "-",
        ),
        ("markov_projection_error", "Task-kernel residual", COLORS["blue"], "-"),
    )
    for key, label, color, linestyle in distance_specs:
        values = np.asarray([row[key] for row in rows], dtype=float)
        reference = values[0] if abs(values[0]) > 1e-14 else 1.0
        distance_axis.plot(
            checkpoint_steps,
            values / reference,
            label=label,
            color=color,
            ls=linestyle,
            lw=1.2,
            marker="o",
            ms=1.7,
        )
    distance_axis.set(
        xlabel="Optimization step",
        ylabel="Error / initial error",
        title="Realization through learning",
        yscale="log",
        ylim=(0.01, 1.12),
    )
    distance_axis.spines[["top", "right"]].set_visible(False)
    distance_axis.legend(frameon=False, fontsize=6.2, loc="upper right")

    panel_axes = [spectrum_axes[0], rank_axis, structure_axis, performance_axis, distance_axis]
    for label, axis in zip("bcdef", panel_axes, strict=True):
        axis.text(
            -0.16,
            1.10,
            label,
            transform=axis.transAxes,
            fontsize=10,
            fontweight="bold",
            va="top",
        )
    spectrum_axes[0].text(
        0.0,
        1.16,
        "Recurrent spectrum",
        transform=spectrum_axes[0].transAxes,
        fontsize=9,
        fontweight="semibold",
    )
    fig.suptitle(
        rf"Linear NBFF realization: $s={config.get('wrec_init_scale', np.nan):g}$, "
        rf"$\gamma_{{\rm out}}={config.get('output_coupling_gamma', np.nan):g}$, "
        rf"$g={config.get('recurrent_gain', np.nan):g}$",
        fontsize=11,
        y=0.975,
    )
    _save(fig, out_dir, "fig1_data_panels_v2")


def main() -> None:
    args = _parse_args()
    run_dir = args.run_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    config = _load_config(run_dir)
    probabilities = np.broadcast_to(
        np.asarray(config["p_pulse"], dtype=float), (int(config["n_bits"]),)
    )
    task_poles = 1.0 - probabilities
    labels = [rf"$\tau={1.0 / value:g}$" for value in probabilities]
    requested_device = args.device
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        requested_device = "cpu"
    device = torch.device(requested_device)

    steps = list(range(0, int(config["max_steps"]) + 1, args.checkpoint_stride))
    val_every = int(config.get("val_every_n_steps", 10))
    checkpoints = [run_dir / "checkpoints" / "untrained.ckpt"] + [
        _checkpoint_path(run_dir, step, val_every=val_every) for step in steps[1:]
    ]

    rows = []
    endpoint_details = {}
    for index, (step, checkpoint) in enumerate(zip(steps, checkpoints), start=1):
        print(f"[{index}/{len(steps)}] step={step}: {checkpoint.name}", flush=True)
        system = _system_from_checkpoint(config, checkpoint, device)
        metrics, details = _snapshot_metrics(
            step,
            checkpoint,
            system,
            task_poles,
            markov_horizon=args.markov_horizon,
        )
        rows.append(metrics)
        if step in {0, int(config["max_steps"])}:
            endpoint_details[step] = details

    if args.cached_analysis is not None:
        with args.cached_analysis.open() as handle:
            cached = json.load(handle)
        cached_rows = cached.get("rows", cached)
        if cached_rows[0]["step"] != 0 or cached_rows[-1]["step"] != int(
            config["max_steps"]
        ):
            raise ValueError("Cached analysis does not span this run's training range")
        rows = cached_rows

    with (run_dir / "training_losses.json").open() as handle:
        training = json.load(handle)
    correlations = _plot_learning(rows, training, out_dir)
    initial = endpoint_details[0]
    final = endpoint_details[int(config["max_steps"])]
    _plot_spectra(initial, final, task_poles, labels, out_dir)
    _plot_spectra_broken(initial, final, task_poles, labels, out_dir)
    _plot_spectra_timescale(initial, final, task_poles, labels, out_dir)
    _plot_residue_rank(final, out_dir)
    _plot_residue_structure(final, labels, out_dir)
    _plot_learning_structure(rows, training, out_dir)
    _plot_dominant_mode_timescales(rows, 1.0 / probabilities, out_dir)
    _plot_combined(initial, final, task_poles, labels, rows, training, out_dir)
    _plot_combined_v2(
        initial,
        final,
        task_poles,
        labels,
        rows,
        training,
        config,
        out_dir,
    )

    result = {
        "run_dir": str(run_dir),
        "definitions": {
            "task_poles": "z_i = 1 - p_i for the centered NBFF target",
            "residue": "R_i = (C v_i)(w_i^H B)/(w_i^H v_i)",
            "nearest_pole_error": "Mean over task components of the distance to the closest recurrent eigenvalue; residues ignored.",
            "residue_weighted_pole_error": "Mean over outputs of pole distance averaged with squared row-wise modal-residue norm.",
            "markov_projection_error": "Fraction of finite-horizon model impulse-response energy unexplained after fitting each output to its task-optimal diagonal exponential template; output scale is fitted because training used BCE logits. Displayed as task-kernel residual.",
        },
        "task_probabilities": probabilities.tolist(),
        "task_poles": task_poles.tolist(),
        "markov_horizon": args.markov_horizon,
        "correlations_with_validation_bce": correlations,
        "rows": rows,
    }
    with (out_dir / "fig1_checkpoint_analysis.json").open("w") as handle:
        json.dump(result, handle, indent=2, default=_json_safe)
    scalar_keys = [
        key
        for key in rows[0]
        if key not in {"markov_fitted_output_scales", "dominant_residue_modes"}
    ]
    with (out_dir / "fig1_checkpoint_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=scalar_keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in scalar_keys})

    grouped = sorted(final["groups"], key=lambda row: row["energy"], reverse=True)
    total_energy = max(sum(row["energy"] for row in grouped), np.finfo(float).tiny)
    residue_rows = []
    cumulative = 0.0
    for rank, row in enumerate(grouped, start=1):
        fraction = row["energy"] / total_energy
        cumulative += fraction
        residue_rows.append(
            {
                "rank": rank,
                "eigenvalue_real": row["eigenvalue"].real,
                "eigenvalue_imag_abs": abs(row["eigenvalue"].imag),
                "residue_energy_fraction": fraction,
                "cumulative_residue_energy": cumulative,
                **{
                    f"component_{index}_fraction": float(value / row["energy"])
                    if row["energy"] > 0
                    else 0.0
                    for index, value in enumerate(row["component_energy"])
                },
            }
        )
    with (out_dir / "fig1_residue_modes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(residue_rows[0]))
        writer.writeheader()
        writer.writerows(residue_rows)

    print(f"saved plots and analysis to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
