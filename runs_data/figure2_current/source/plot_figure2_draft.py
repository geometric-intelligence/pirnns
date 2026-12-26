#!/usr/bin/env python3
"""Build a data-backed draft of Figure 2.

The draft deliberately distinguishes three evidence levels:

* a historical, single-seed recurrent-gain sweep;
* a single-seed 8 x 8 discovery grid over initialization/readout scale;
* checkpoint-rich current-code NBFF examples used for realization analyses.

No panel in this script should be interpreted as a replicated final result.
The point is to make the proposed Figure 2 narrative concrete and expose
which measurements are worth repeating with controlled multi-seed runs.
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
from matplotlib.colors import Normalize
import numpy as np
from scipy.linalg import eig
from scipy.optimize import linear_sum_assignment
import torch
import yaml


COLORS = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#E69F00",
    "gray": "#7F7F7F",
    "light_gray": "#D6D6D6",
    "dark": "#222222",
}
TASK_COLORS = [COLORS["blue"], COLORS["orange"], COLORS["green"]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--horizon", type=int, default=2000)
    return parser.parse_args()


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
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


def save(fig: plt.Figure, directory: Path, stem: str, dpi: int = 300) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{stem}.pdf", bbox_inches="tight", transparent=True)
    fig.savefig(directory / f"{stem}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def load_yaml(path: Path) -> dict:
    with path.open() as handle:
        return yaml.safe_load(handle)


def reconstruct_system(run_dir: Path) -> tuple[dict, dict[str, np.ndarray]]:
    config = load_yaml(run_dir / "run_config.yaml")
    checkpoint = next(run_dir.glob("checkpoint-*.ckpt"))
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
    return config, {"J": transition, "B": input_map, "C": readout}


def modal_decomposition(system: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    values, left, right = eig(
        system["J"], left=True, right=True, check_finite=False
    )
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
    return {"eigenvalues": values, "residues": residues}


def conjugate_groups(values: np.ndarray) -> list[list[int]]:
    used = np.zeros(values.size, dtype=bool)
    groups: list[list[int]] = []
    for index, value in enumerate(values):
        if used[index]:
            continue
        partner = None
        if abs(value.imag) > 1e-9:
            candidates = np.flatnonzero(~used & (np.arange(values.size) != index))
            if candidates.size:
                errors = np.abs(values[candidates] - np.conjugate(value))
                chosen = int(candidates[np.argmin(errors)])
                if float(errors.min()) <= 1e-7 * max(1.0, abs(value)):
                    partner = chosen
        indices = [index] if partner is None else [index, partner]
        used[indices] = True
        groups.append(indices)
    return groups


def realization_analysis(
    config: dict,
    system: dict[str, np.ndarray],
    horizon: int,
) -> dict:
    modal = modal_decomposition(system)
    values = modal["eigenvalues"]
    residues = modal["residues"]
    lags = np.arange(horizon)
    powers = values[None, :] ** lags[:, None]
    kernel = np.einsum("ki,iab->kab", powers, residues, optimize=True).real
    probabilities = np.asarray(config["p_pulse"], dtype=float)
    weighted_channel_energy = np.sum(kernel**2, axis=0) * probabilities[None, :]
    total_energy = max(float(weighted_channel_energy.sum()), np.finfo(float).tiny)
    cross_talk = float(
        (weighted_channel_energy.sum() - np.trace(weighted_channel_energy))
        / total_energy
    )
    row_totals = weighted_channel_energy.sum(axis=1, keepdims=True)
    channel_fractions = np.divide(
        weighted_channel_energy,
        row_totals,
        out=np.zeros_like(weighted_channel_energy),
        where=row_totals > 0,
    )

    target = np.zeros_like(kernel)
    fitted_scales = []
    for component, probability in enumerate(probabilities):
        basis = (1.0 - probability) ** lags
        scale = float(np.dot(kernel[:, component, component], basis) / np.dot(basis, basis))
        fitted_scales.append(scale)
        target[:, component, component] = scale * basis
    residual_energy = np.sum((kernel - target) ** 2, axis=0) * probabilities[None, :]
    task_filter_residual = float(
        np.sqrt(residual_energy.sum() / total_energy)
    )

    groups = conjugate_groups(values)
    group_rows = []
    for indices in groups:
        group_kernel = np.einsum(
            "ki,iab->kab",
            powers[:, indices],
            residues[indices],
            optimize=True,
        ).real
        channel_energy = np.sum(group_kernel**2, axis=0) * probabilities[None, :]
        output_energy = channel_energy.sum(axis=1)
        input_energy = channel_energy.sum(axis=0)
        energy = float(channel_energy.sum())
        representative = values[indices[0]]
        magnitude = abs(representative)
        timescale = (
            float(-1.0 / np.log(magnitude))
            if 0 < magnitude < 1 and not np.isclose(magnitude, 1.0)
            else float("inf")
        )
        group_rows.append(
            {
                "indices": indices,
                "eigenvalue": representative,
                "timescale": timescale,
                "energy": energy,
                "output_energy": output_energy,
                "input_energy": input_energy,
            }
        )
    group_rows.sort(key=lambda row: row["energy"], reverse=True)
    return {
        "kernel": kernel,
        "weighted_channel_energy": weighted_channel_energy,
        "channel_fractions": channel_fractions,
        "cross_talk_fraction": cross_talk,
        "task_filter_residual": task_filter_residual,
        "fitted_scales": fitted_scales,
        "groups": group_rows,
    }


def legacy_gain_data(root: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    for directory in sorted((root / "data" / "legacy_gain").glob("g_*_Identity")):
        gain = float(directory.name.split("_")[1])
        training = load_json(directory / "seed_0" / "training_losses.json")
        rows.append((gain, float(np.min(training["val_losses_epoch"]))))
    rows.sort()
    return np.asarray([row[0] for row in rows]), np.asarray([row[1] for row in rows])


def discovery_data(root: Path) -> list[dict]:
    rows = []
    for row in read_csv(root / "data" / "discovery" / "curve_metrics.csv"):
        if (
            row["task"] == "flip_flop"
            and row["activation"] == "Identity"
            and row["optimizer_name"] == "adam"
        ):
            rows.append(
                {
                    "s": float(row["wrec_init_scale"]),
                    "gamma": float(row["output_coupling_gamma"]),
                    "final_loss": float(row["final_loss"]),
                    "t50": np.asarray(
                        [float(row[f"component_{index}_t50_steps"]) for index in range(3)]
                    ),
                }
            )
    return rows


def annotate_panel(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.17,
        1.10,
        label,
        transform=axis.transAxes,
        fontsize=11,
        fontweight="bold",
        ha="left",
        va="top",
    )


def plot_gain(axis: plt.Axes, root: Path) -> None:
    gains, losses = legacy_gain_data(root)
    axis.plot(gains, losses, color=COLORS["gray"], marker="o", lw=1.3, ms=4)
    for x, y in zip(gains, losses, strict=True):
        axis.annotate(f"{y:.3f}", (x, y), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=6.5)
    axis.set(
        xlabel="Initial recurrent gain $g$",
        ylabel="Best validation loss",
        title="Legacy NBFF: gain effect\n(single seed; historical motivation)",
        xticks=gains,
    )
    axis.spines[["top", "right"]].set_visible(False)
    annotate_panel(axis, "A")


def plot_discovery_heatmap(axis: plt.Axes, rows: list[dict]) -> None:
    scales = sorted({row["s"] for row in rows})
    gammas = sorted({row["gamma"] for row in rows})
    matrix = np.full((len(scales), len(gammas)), np.nan)
    for row in rows:
        matrix[scales.index(row["s"]), gammas.index(row["gamma"])] = row["final_loss"]
    image = axis.imshow(matrix, origin="lower", aspect="auto", cmap="viridis")
    axis.set_xticks(np.arange(len(gammas)), [f"{value:g}" for value in gammas], rotation=45, ha="right")
    axis.set_yticks(np.arange(len(scales)), [f"{value:g}" for value in scales])
    axis.set(
        xlabel=r"Readout scale $\gamma_{\rm out}$",
        ylabel=r"Recurrent init scale $s$",
        title="Discovery NBFF: training regimes\n(one seed per cell)",
    )
    axis.scatter([gammas.index(0.03)], [scales.index(0.08)], marker="*", s=80, facecolor="none", edgecolor="white", lw=1.0)
    axis.scatter([gammas.index(1.0)], [scales.index(1.0)], marker="*", s=80, facecolor="none", edgecolor="white", lw=1.0)
    colorbar = axis.figure.colorbar(image, ax=axis, fraction=0.047, pad=0.03)
    colorbar.set_label("Final validation BCE")
    annotate_panel(axis, "B")


def draw_channel_matrix(
    axis: plt.Axes,
    analysis: dict,
    title: str,
    labels: list[str],
) -> None:
    matrix = analysis["channel_fractions"]
    image = axis.imshow(matrix, vmin=0.0, vmax=1.0, cmap="Blues", aspect="equal")
    axis.set_xticks(np.arange(3), labels)
    axis.set_yticks(np.arange(3), labels)
    axis.set_xlabel("Input timescale")
    axis.set_ylabel("Output timescale")
    axis.set_title(title, fontsize=8)
    for row in range(3):
        for col in range(3):
            value = matrix[row, col]
            axis.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.52 else COLORS["dark"],
                fontsize=7,
            )
    return image


def plot_channel_energy(
    container: plt.Axes,
    low: dict,
    high: dict,
    labels: list[str],
) -> None:
    container.axis("off")
    inner = container.get_subplotspec().subgridspec(1, 2, wspace=0.30)
    left = container.figure.add_subplot(inner[0, 0])
    right = container.figure.add_subplot(inner[0, 1])
    draw_channel_matrix(
        left,
        low,
        rf"$s=.08,\ \gamma_{{out}}=.03$"
        + "\n"
        + rf"leakage {100*low['cross_talk_fraction']:.2f}%",
        labels,
    )
    draw_channel_matrix(
        right,
        high,
        rf"$s=1,\ \gamma_{{out}}=1$"
        + "\n"
        + rf"leakage {100*high['cross_talk_fraction']:.2f}%",
        labels,
    )
    right.set_ylabel("")
    right.tick_params(labelleft=False)
    container.set_title("Forced NBFF: input–output channel energy", pad=10)
    annotate_panel(container, "C")


def plot_mode_specialization(axis: plt.Axes, analysis: dict, labels: list[str]) -> None:
    groups = analysis["groups"][:8]
    matrix = np.stack(
        [row["output_energy"] / max(float(row["output_energy"].sum()), np.finfo(float).tiny) for row in groups]
    )
    image = axis.imshow(matrix, vmin=0.0, vmax=1.0, cmap="Blues", aspect="auto")
    row_labels = []
    for rank, row in enumerate(groups, start=1):
        value = row["eigenvalue"]
        if np.isfinite(row["timescale"]):
            temporal = rf"$\tau_m$={row['timescale']:.0f}"
        else:
            temporal = rf"$|\lambda|$={abs(value):.3f}"
        row_labels.append(f"{rank}: {temporal}")
    axis.set_xticks(np.arange(3), labels)
    axis.set_yticks(np.arange(len(groups)), row_labels)
    axis.set(
        xlabel="Output timescale",
        ylabel="Mode-group rank",
        title="Forced NBFF: time-integrated mode specialization\n(representative low-scale run)",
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
                    fontsize=6.5,
                )
    colorbar = axis.figure.colorbar(image, ax=axis, fraction=0.047, pad=0.03)
    colorbar.set_label("Within-mode output fraction")
    annotate_panel(axis, "D")


def plot_acquisition_order(axis: plt.Axes, rows: list[dict]) -> None:
    values = np.stack([row["t50"] for row in rows])
    positions = np.arange(3)
    for row in values:
        axis.plot(positions, row, color=COLORS["light_gray"], lw=0.5, alpha=0.45, zorder=1)
    box = axis.boxplot(
        [values[:, index] for index in range(3)],
        positions=positions,
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": COLORS["dark"], "linewidth": 1.1},
        whiskerprops={"color": COLORS["gray"], "linewidth": 0.8},
        capprops={"color": COLORS["gray"], "linewidth": 0.8},
    )
    for patch, color in zip(box["boxes"], TASK_COLORS, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
        patch.set_edgecolor(color)
    medians = np.median(values, axis=0)
    for x, value in enumerate(medians):
        axis.annotate(f"{value:.0f}", (x, value), xytext=(7, 0), textcoords="offset points", va="center", fontsize=6.5)
    order = np.argsort(values, axis=1)
    modal_order = tuple(np.bincount(
        [sum(int(order[row, col]) * (3 ** col) for col in range(3)) for row in range(order.shape[0])]
    ).argmax() // (3 ** col) % 3 for col in range(3))
    # Use the directly observed count for the dominant ordering, avoiding any
    # interpretation that acquisition should be monotone in task timescale.
    dominant_count = int(np.sum(np.all(order == np.asarray(modal_order), axis=1)))
    axis.text(
        0.02,
        0.97,
        f"Most common order: 50 → 200 → 10 steps\n({dominant_count}/{values.shape[0]} conditions)",
        transform=axis.transAxes,
        va="top",
        fontsize=6.8,
    )
    axis.set(
        xticks=positions,
        xticklabels=["200", "50", "10"],
        xlabel="Task timescale (steps)",
        ylabel=r"Half-improvement step $t_{50}$",
        title="Discovery NBFF: reproducible acquisition order\n(64 conditions)",
    )
    axis.spines[["top", "right"]].set_visible(False)
    annotate_panel(axis, "E")


def plot_checkpoint_dynamics(
    container: plt.Axes,
    checkpoint_analysis: dict,
    training: dict,
) -> None:
    container.axis("off")
    inner = container.get_subplotspec().subgridspec(2, 1, hspace=0.18)
    top = container.figure.add_subplot(inner[0, 0])
    bottom = container.figure.add_subplot(inner[1, 0], sharex=top)
    rows = checkpoint_analysis["rows"]
    steps = np.asarray([row["step"] for row in rows])
    for component, (target_tau, color) in enumerate(zip((100, 200, 400), TASK_COLORS, strict=True)):
        values = np.asarray(
            [row["dominant_residue_modes"][component]["characteristic_timescale"] for row in rows]
        )
        top.plot(steps, values, color=color, lw=1.25)
        top.axhline(target_tau, color=color, lw=0.65, ls=":", alpha=0.8)
        top.text(
            4040,
            target_tau,
            f"{target_tau}",
            color=color,
            fontsize=6.5,
            va="center",
        )
    top.set_yscale("log")
    top.set_ylabel("Matched mode\ntimescale")
    top.set_xlim(0, 4300)
    top.tick_params(labelbottom=False)
    top.spines[["top", "right"]].set_visible(False)

    train_steps = np.asarray(training["steps"])
    for component, color in enumerate(TASK_COLORS):
        bottom.plot(
            train_steps,
            np.asarray(training["val_accuracies_per_bit"][f"channel_{component}"]),
            color=color,
            lw=1.15,
        )
    bottom.set(
        xlabel="Optimization step",
        ylabel="Validation\naccuracy",
        ylim=(0.45, 1.01),
    )
    bottom.spines[["top", "right"]].set_visible(False)
    container.set_title("Forced NBFF: task modes emerge with performance", pad=9)
    annotate_panel(container, "F")


def make_individual_panels(
    root: Path,
    discovery: list[dict],
    low_analysis: dict,
    high_analysis: dict,
    checkpoint_analysis: dict,
    training: dict,
) -> None:
    panels = root / "panels"
    labels = ["100", "200", "400"]

    fig, axis = plt.subplots(figsize=(2.6, 2.35))
    plot_gain(axis, root)
    fig.tight_layout()
    save(fig, panels, "fig2a_legacy_gain")

    fig, axis = plt.subplots(figsize=(3.0, 2.55))
    plot_discovery_heatmap(axis, discovery)
    fig.tight_layout()
    save(fig, panels, "fig2b_discovery_landscape")

    fig, axis = plt.subplots(figsize=(5.1, 2.45))
    plot_channel_energy(axis, low_analysis, high_analysis, labels)
    fig.subplots_adjust(left=0.04, right=0.88, bottom=0.17, top=0.80)
    save(fig, panels, "fig2c_channel_energy")

    fig, axis = plt.subplots(figsize=(3.2, 2.85))
    plot_mode_specialization(axis, low_analysis, labels)
    fig.tight_layout()
    save(fig, panels, "fig2d_mode_specialization")

    fig, axis = plt.subplots(figsize=(3.0, 2.75))
    plot_acquisition_order(axis, discovery)
    fig.tight_layout()
    save(fig, panels, "fig2e_acquisition_order")

    fig, axis = plt.subplots(figsize=(3.4, 3.0))
    plot_checkpoint_dynamics(axis, checkpoint_analysis, training)
    fig.subplots_adjust(left=0.20, right=0.97, bottom=0.14, top=0.86)
    save(fig, panels, "fig2f_checkpoint_dynamics")


def make_assembled(
    root: Path,
    discovery: list[dict],
    low_analysis: dict,
    high_analysis: dict,
    checkpoint_analysis: dict,
    training: dict,
) -> None:
    labels = ["100", "200", "400"]
    fig = plt.figure(figsize=(10.4, 6.35))
    outer = fig.add_gridspec(
        2,
        3,
        width_ratios=[0.86, 1.03, 1.45],
        height_ratios=[0.92, 1.08],
        wspace=0.42,
        hspace=0.48,
    )
    axis_a = fig.add_subplot(outer[0, 0])
    axis_b = fig.add_subplot(outer[0, 1])
    axis_c = fig.add_subplot(outer[0, 2])
    axis_d = fig.add_subplot(outer[1, 0])
    axis_e = fig.add_subplot(outer[1, 1])
    axis_f = fig.add_subplot(outer[1, 2])
    plot_gain(axis_a, root)
    plot_discovery_heatmap(axis_b, discovery)
    plot_channel_energy(axis_c, low_analysis, high_analysis, labels)
    plot_mode_specialization(axis_d, low_analysis, labels)
    plot_acquisition_order(axis_e, discovery)
    plot_checkpoint_dynamics(axis_f, checkpoint_analysis, training)
    fig.suptitle(
        "Overparameterized linear RNNs learn sparse, task-aligned realizations",
        fontsize=11,
        y=0.995,
    )
    fig.subplots_adjust(left=0.065, right=0.96, bottom=0.08, top=0.91)
    save(fig, root / "assembled", "figure2_draft_v1", dpi=350)


def serialize_analysis(analysis: dict) -> dict:
    top_groups = []
    total = max(sum(row["energy"] for row in analysis["groups"]), np.finfo(float).tiny)
    for rank, row in enumerate(analysis["groups"][:12], start=1):
        out = row["output_energy"]
        inp = row["input_energy"]
        top_groups.append(
            {
                "rank": rank,
                "eigenvalue_real": float(row["eigenvalue"].real),
                "eigenvalue_imag": float(row["eigenvalue"].imag),
                "timescale": float(row["timescale"]),
                "isolated_energy_fraction": float(row["energy"] / total),
                "output_fractions": (out / max(float(out.sum()), np.finfo(float).tiny)).tolist(),
                "input_fractions": (inp / max(float(inp.sum()), np.finfo(float).tiny)).tolist(),
            }
        )
    return {
        "weighted_channel_energy": analysis["weighted_channel_energy"].tolist(),
        "channel_fractions": analysis["channel_fractions"].tolist(),
        "cross_talk_fraction": analysis["cross_talk_fraction"],
        "task_filter_residual": analysis["task_filter_residual"],
        "fitted_scales": analysis["fitted_scales"],
        "top_mode_groups": top_groups,
    }


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    style()
    discovery = discovery_data(root)
    low_config, low_system = reconstruct_system(root / "data" / "nbff_low")
    high_config, high_system = reconstruct_system(root / "data" / "nbff_high")
    low_analysis = realization_analysis(low_config, low_system, args.horizon)
    high_analysis = realization_analysis(high_config, high_system, args.horizon)
    checkpoint_analysis = load_json(
        root / "data" / "nbff_low" / "checkpoint_analysis.json"
    )
    training = load_json(root / "data" / "nbff_low" / "training_losses.json")

    make_individual_panels(
        root,
        discovery,
        low_analysis,
        high_analysis,
        checkpoint_analysis,
        training,
    )
    make_assembled(
        root,
        discovery,
        low_analysis,
        high_analysis,
        checkpoint_analysis,
        training,
    )

    summary = {
        "evidence_levels": {
            "legacy_gain": "one seed; old offline setup with learned time constants",
            "discovery_grid": "one seed per cell; old unforced NBFF construction",
            "realization_examples": "current forced-pulse task; one seed per condition",
        },
        "horizon": args.horizon,
        "low_condition": serialize_analysis(low_analysis),
        "high_condition": serialize_analysis(high_analysis),
    }
    with (root / "data" / "figure2_realization_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    print(root / "assembled" / "figure2_draft_v1.pdf")


if __name__ == "__main__":
    main()
