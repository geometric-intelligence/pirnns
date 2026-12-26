#!/usr/bin/env python3
"""Build the MSE-consistent, data-backed draft of Figure 3.

The figure combines two complementary flip-flop experiments:

1. A 64-unit, one-bit signed Wiener flip-flop sweep (four pulse rates,
   three seeds), used to measure functional-order acquisition and the
   empirical best linear approximation (BLA).
2. A 512-unit, three-bit forced-pulse NBFF run, used for the aligned
   loss/stability trajectory and shared-basis hidden-state geometry.

The final-state panel uses numerically solved, locally stable zero-input fixed
points. The intermediate panel retains state-conditioned activity centroids.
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
from matplotlib.lines import Line2D
import numpy as np


COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "gray": "#7A7A7A",
    "light_gray": "#C8C8C8",
    "dark": "#222222",
}

STATE_COLORS = [
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#F0E442",
    "#4D4D4D",
]

# Shared fast-to-slow bit/mode convention used throughout the manuscript:
# tau = 100, 200, 400 progress from yellow through orange to red.
COMPONENT_COLORS = tuple(
    plt.get_cmap("YlOrRd")(value) for value in (0.38, 0.62, 0.86)
)


def parse_args() -> argparse.Namespace:
    default_out = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--functional-summary",
        type=Path,
        default=default_out
        / "data"
        / "functional_order"
        / "unified_linearity_summary.json",
    )
    parser.add_argument(
        "--dense-functional-summary",
        type=Path,
        default=default_out
        / "data"
        / "functional_order_dense"
        / "dense_functional_acquisition_summary.json",
        help="Dense early-checkpoint summary used only for Panel C.",
    )
    parser.add_argument(
        "--rich-dir",
        type=Path,
        default=default_out / "data" / "rich_mse",
    )
    parser.add_argument(
        "--linear-training",
        type=Path,
        default=default_out
        / "data"
        / "matched_linear"
        / "training_losses.json",
    )
    parser.add_argument(
        "--wiener-baseline",
        type=Path,
        default=default_out / "data" / "wiener_baseline.json",
    )
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument("--representative-p", type=float, default=0.05)
    parser.add_argument(
        "--mode-smoothing-window",
        type=int,
        default=0,
        help="Odd rolling-median window applied to log mode timescales; 0 disables.",
    )
    return parser.parse_args()


def style() -> None:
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


def save(fig: plt.Figure, directory: Path, stem: str, *, dpi: int = 300) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{stem}.pdf", bbox_inches="tight", transparent=True)
    fig.savefig(directory / f"{stem}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def load_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def aggregate_records(runs: list[dict], p_pulse: float, key: str):
    selected = [run for run in runs if np.isclose(run["p_pulse"], p_pulse)]
    if not selected:
        raise ValueError(f"No records for p={p_pulse}")
    common = sorted(set.intersection(*[{r["step"] for r in run["records"]} for run in selected]))
    values = np.asarray(
        [
            [next(r[key] for r in run["records"] if r["step"] == step) for step in common]
            for run in selected
        ],
        dtype=float,
    )
    return np.asarray(common, dtype=float), np.median(values, axis=0), np.min(values, axis=0), np.max(values, axis=0)


def first_crossing(records: list[dict], key: str, threshold: float) -> float:
    for row in records:
        if float(row[key]) >= threshold:
            return float(row["step"])
    return float("nan")


def panel_functional_acquisition(axis: plt.Axes, summary: dict, p_pulse: float) -> None:
    runs = summary["runs"]
    specs = [
        ("wiener_component_acquisition", "Wiener component", COLORS["blue"]),
        ("higher_order_energy_acquisition", "Higher-order component", COLORS["red"]),
    ]
    for key, label, color in specs:
        steps, median, lower, upper = aggregate_records(runs, p_pulse, key)
        keep = steps > 0
        steps, median, lower, upper = steps[keep], median[keep], lower[keep], upper[keep]
        axis.fill_between(steps, lower, upper, color=color, alpha=0.16, linewidth=0)
        axis.plot(steps, median, color=color, lw=1.7, label=label)
    instability = [
        first_crossing(run["records"], "spectral_radius", 1.0)
        for run in runs
        if np.isclose(run["p_pulse"], p_pulse)
    ]
    median_instability = float(np.nanmedian(instability))
    axis.axvline(median_instability, color=COLORS["gray"], lw=0.9, ls=":")
    axis.text(
        median_instability + 25,
        0.08,
        "origin first\nbecomes unstable",
        color=COLORS["gray"],
        fontsize=6.8,
        va="bottom",
    )
    axis.axhline(1.0, color=COLORS["light_gray"], lw=0.7, ls="--")
    axis.set(
        xscale="log",
        xlabel="Optimization step",
        ylabel="Fraction acquired",
        ylim=(-0.03, 1.14),
        xlim=(1, 1600),
        title="At fixed $p$, Wiener order precedes higher orders",
    )
    axis.text(
        0.02,
        0.94,
        rf"$p_{{\rm pulse}}={p_pulse:g}$ ($\tau=1/p=20$ steps)",
        transform=axis.transAxes,
        fontsize=6.8,
        color=COLORS["gray"],
        va="top",
    )
    axis.legend(
        frameon=False,
        loc="center right",
        bbox_to_anchor=(1.0, 0.37),
    )
    axis.spines[["top", "right"]].set_visible(False)


def panel_transition_timing(axis: plt.Axes, summary: dict) -> None:
    pulse_rates = sorted(
        {float(run["p_pulse"]) for run in summary["runs"]},
        key=lambda value: 1.0 / value,
    )
    lanes = np.arange(len(pulse_rates), dtype=float)
    event_specs = [
        ("Wiener 90%", COLORS["blue"]),
        ("Origin unstable", COLORS["gray"]),
        ("Higher order 90%", COLORS["red"]),
    ]
    for lane, p_pulse in zip(lanes, pulse_rates):
        runs = [r for r in summary["runs"] if np.isclose(r["p_pulse"], p_pulse)]
        per_seed = np.asarray(
            [
                [
                    first_crossing(run["records"], "wiener_component_acquisition", 0.9),
                    first_crossing(run["records"], "spectral_radius", 1.0),
                    first_crossing(run["records"], "higher_order_energy_acquisition", 0.9),
                ]
                for run in runs
            ],
            dtype=float,
        )
        median = np.nanmedian(per_seed, axis=0)
        for seed_index, values in enumerate(per_seed):
            jitter = (seed_index - (len(per_seed) - 1) / 2.0) * 0.055
            axis.plot(
                values,
                np.full(3, lane + jitter),
                color=COLORS["light_gray"],
                lw=0.7,
                zorder=1,
            )
            for event_index, (_, color) in enumerate(event_specs):
                axis.scatter(
                    values[event_index],
                    lane + jitter,
                    s=11,
                    color=color,
                    alpha=0.35,
                    edgecolors="none",
                    zorder=2,
                )
        axis.plot(median, np.full(3, lane), color=COLORS["dark"], lw=1.0, zorder=3)
        for event_index, (label, color) in enumerate(event_specs):
            axis.scatter(
                median[event_index],
                lane,
                s=34,
                color=color,
                edgecolors="white",
                linewidths=0.5,
                zorder=4,
            )
    axis.set_yticks(
        lanes,
        [rf"$\tau={1.0 / value:g}$" for value in pulse_rates],
    )
    axis.set(
        xscale="log",
        xlabel="Optimization step",
        ylabel=r"Mean pulse interval $\tau=1/p_{\rm pulse}$",
        title="Linear-first sequence replicates across $p$",
        xlim=(40, 850),
        ylim=(-0.5, len(pulse_rates) - 0.2),
    )
    label_positions = [50, 150, 620]
    for xpos, (label, color) in zip(label_positions, event_specs):
        axis.text(
            xpos,
            len(pulse_rates) - 0.38,
            label,
            color=color,
            fontsize=6.5,
            ha="center",
            va="top",
        )
    axis.spines[["top", "right"]].set_visible(False)


def panel_bla_vs_origin(axis: plt.Axes, summary: dict, p_pulse: float) -> None:
    specs = [
        (
            "bla_to_wiener_distance",
            "Best linear fit to network behavior",
            COLORS["green"],
        ),
        (
            "origin_to_wiener_distance",
            r"Local linearization at $h=0$",
            COLORS["purple"],
        ),
    ]
    for key, label, color in specs:
        steps, median, lower, upper = aggregate_records(summary["runs"], p_pulse, key)
        keep = steps > 0
        steps, median, lower, upper = steps[keep], median[keep], lower[keep], upper[keep]
        lower = np.maximum(lower, np.finfo(float).tiny)
        upper = np.maximum(upper, np.finfo(float).tiny)
        axis.fill_between(steps, lower, upper, color=color, alpha=0.15, linewidth=0)
        axis.plot(steps, np.maximum(median, np.finfo(float).tiny), color=color, lw=1.6, label=label)
    instability = [
        first_crossing(run["records"], "spectral_radius", 1.0)
        for run in summary["runs"]
        if np.isclose(run["p_pulse"], p_pulse)
    ]
    median_instability = float(np.nanmedian(instability))
    axis.axvline(median_instability, color=COLORS["gray"], lw=0.9, ls=":")
    axis.text(
        median_instability * 1.08,
        3e2,
        "origin unstable",
        rotation=90,
        color=COLORS["gray"],
        fontsize=6.5,
        va="top",
    )
    axis.set(
        yscale="log",
        xscale="log",
        xlabel="Optimization step",
        ylabel="Distance to optimal linear predictor",
        title="Global linear component survives local instability",
        xlim=(45, 1600),
    )
    axis.legend(frameon=False, loc="center right")
    axis.spines[["top", "right"]].set_visible(False)


def panel_rich_loss(
    axes: list[plt.Axes],
    rich_dir: Path,
    linear_training_path: Path | None,
    wiener_baseline_path: Path,
) -> None:
    training = load_json(rich_dir / "training_losses.json")
    steps = np.asarray(training["steps"], dtype=float)
    component_colors = COMPONENT_COLORS
    component_labels = [r"$\tau=100$", r"$\tau=200$", r"$\tau=400$"]
    baseline = load_json(wiener_baseline_path)
    baseline_values = baseline["finite_horizon_mse_per_channel"]
    branch_path = rich_dir / "analysis" / "continuous_mode_branches" / "branches.json"
    instability_steps = {}
    if branch_path.exists():
        branch_data = load_json(branch_path)
        instability_steps = {
            int(output): float(values["step"])
            for output, values in branch_data["anchors"].items()
        }
    linear = None
    if linear_training_path is not None and linear_training_path.exists():
        linear = load_json(linear_training_path)
    for component, (axis, label, color) in enumerate(
        zip(axes, component_labels, component_colors)
    ):
        values = np.asarray(
            training["val_losses_per_bit"][f"channel_{component}"], dtype=float
        )
        axis.plot(steps, values, color=color, lw=1.35)
        if linear is not None:
            linear_steps = np.asarray(linear["steps"], dtype=float)
            linear_values = np.asarray(
                linear["val_losses_per_bit"][f"channel_{component}"], dtype=float
            )
            axis.plot(linear_steps, linear_values, color=color, lw=1.0, ls="--", alpha=0.9)
        axis.axhline(
            baseline_values[component], color=color, lw=0.75, ls=":", alpha=0.72
        )
        if component in instability_steps:
            instability_step = instability_steps[component]
            axis.axvline(
                instability_step,
                color=color,
                lw=0.9,
                ls=(0, (2.0, 1.6)),
                alpha=0.9,
            )
        axis.set(
            xscale="log",
            xlim=(9, 4300),
            ylim=(0.0, 1.02),
            title=label,
        )
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes[:-1]:
        axis.tick_params(labelbottom=False)
    axes[-1].set_xlabel("Optimization step")
    axes[len(axes) // 2].set_ylabel("Validation MSE")
    style_handles = [
        Line2D([0], [0], color=COLORS["dark"], lw=1.3, ls="-", label="Tanh RNN"),
        Line2D(
            [0],
            [0],
            color=COLORS["dark"],
            lw=0.9,
            ls="--",
            label="Linear RNN",
        ),
        Line2D(
            [0],
            [0],
            color=COLORS["dark"],
            lw=0.8,
            ls=":",
            label="Optimal causal linear filter",
        ),
    ]
    axes[0].legend(
        handles=style_handles,
        frameon=False,
        ncol=1,
        loc="upper right",
        handlelength=2.1,
        fontsize=5.7,
    )


def rolling_median_log(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or values.size < 3:
        return values
    if window % 2 == 0:
        raise ValueError("mode smoothing window must be odd")
    radius = window // 2
    logs = np.log(np.maximum(values, np.finfo(float).tiny))
    smoothed = np.empty_like(logs)
    for index in range(logs.size):
        left = max(0, index - radius)
        right = min(logs.size, index + radius + 1)
        smoothed[index] = np.median(logs[left:right])
    return np.exp(smoothed)


def panel_mode_timescales(
    axis: plt.Axes,
    rich_dir: Path,
    smoothing_window: int = 0,
) -> None:
    bcl_anchored_path = (
        rich_dir / "analysis" / "bcl_anchored_mode_trajectories" / "branches.json"
    )
    bcl_anchored = load_json(bcl_anchored_path) if bcl_anchored_path.exists() else None
    continuous_path = (
        rich_dir / "analysis" / "continuous_mode_branches" / "branches.json"
    )
    continuous = (
        load_json(continuous_path)
        if bcl_anchored is None and continuous_path.exists()
        else None
    )
    mode_data = None
    if continuous is None:
        mode_data = load_json(
            rich_dir / "analysis" / "mode_relevance_comparison" / "comparison.json"
        )
    relevance_key = "matched_channel_residue"
    # Keep a finite display ceiling for the unit-circle singularity, but leave
    # enough headroom to show the pre-crossing divergence of every branch.
    timescale_cap = 3e4
    component_colors = COMPONENT_COLORS
    for component, (target_tau, color) in enumerate(
        zip((100.0, 200.0, 400.0), component_colors)
    ):
        anchor_step = None
        first_origin_instability = None
        if bcl_anchored is not None:
            branch = next(
                item
                for item in bcl_anchored["branches"]
                if int(item["output"]) == component
            )
            entries = branch["records"]
            mode_steps = np.asarray([item["step"] for item in entries], dtype=float)
            crossing_step = float(branch["first_unit_circle_crossing_step"])
            anchor_step = float(branch["anchor"]["step"])
            first_origin_instability = float(bcl_anchored["first_unstable_step"])
        elif continuous is not None:
            branch = next(
                item
                for item in continuous["branches"]
                if int(item["output"]) == component
            )
            entries = branch["records"]
            mode_steps = np.asarray([item["step"] for item in entries], dtype=float)
            crossing_step = float(continuous["anchors"][str(component)]["step"])
        else:
            mode_steps = np.asarray(
                [row["step"] for row in mode_data["rows"]], dtype=float
            )
            entries = [
                next(item for item in row[relevance_key] if item["output"] == component)
                for row in mode_data["rows"]
            ]
            candidate_crossings = [
                mode_steps[index]
                for index, item in enumerate(entries)
                if float(item["eigenvalue_magnitude"]) >= 1.0
            ]
            crossing_step = (
                float(candidate_crossings[0]) if candidate_crossings else float("inf")
            )
        values = np.asarray(
            [item["characteristic_timescale_steps"] for item in entries], dtype=float
        )
        magnitudes = np.asarray([item["eigenvalue_magnitude"] for item in entries])
        keep = (mode_steps > 0) & (mode_steps < crossing_step) & (magnitudes < 1.0)
        plot_x = mode_steps[keep]
        raw_y = np.minimum(values[keep], timescale_cap)
        plot_y = np.minimum(
            rolling_median_log(values[keep], smoothing_window), timescale_cap
        )
        axis.scatter(
            plot_x,
            raw_y,
            s=5,
            color=color,
            alpha=0.18,
            linewidths=0,
            rasterized=True,
        )
        if first_origin_instability is not None:
            continued = plot_x >= first_origin_instability
            before_anchor = plot_x <= anchor_step
            if np.any(before_anchor):
                stop_pre = int(np.flatnonzero(before_anchor)[-1]) + 1
                axis.plot(
                    plot_x[:stop_pre],
                    plot_y[:stop_pre],
                    color=color,
                    lw=1.15,
                    ls=":",
                    alpha=0.82,
                )
            stable_after_anchor = (plot_x >= anchor_step) & (
                plot_x <= first_origin_instability
            )
            stable_indices = np.flatnonzero(stable_after_anchor)
            axis.plot(
                plot_x[stable_indices],
                plot_y[stable_indices],
                color=color,
                lw=1.45,
                label=rf"$\tau={target_tau:g}$",
            )
            if np.any(continued):
                start = max(0, int(np.flatnonzero(continued)[0]) - 1)
                axis.plot(
                    plot_x[start:],
                    plot_y[start:],
                    color=color,
                    lw=1.45,
                    ls="--",
                )
        else:
            axis.plot(
                plot_x,
                plot_y,
                color=color,
                lw=1.45,
                label=rf"$\tau={target_tau:g}$",
            )
        if anchor_step is not None:
            anchor_index = int(np.argmin(np.abs(plot_x - anchor_step)))
            axis.scatter(
                plot_x[anchor_index],
                raw_y[anchor_index],
                s=22,
                marker="o",
                facecolors="white",
                edgecolors=color,
                linewidths=0.9,
                zorder=6,
            )
        if np.isfinite(crossing_step):
            axis.axvline(crossing_step, color=color, lw=0.8, ls=":", alpha=0.8)
            axis.scatter(
                crossing_step, timescale_cap,
                s=19,
                marker="^",
                color=color,
                edgecolors="white",
                linewidths=0.35,
                zorder=5,
            )
        axis.axhline(target_tau, color=color, lw=0.55, ls="--", alpha=0.55)
    axis.set(
        xscale="log",
        yscale="log",
        xlabel="Optimization step",
        ylabel=r"Mode timescale $1/|\log|\lambda||$",
        title="Residue-coupled modes approach origin instability",
        xlim=(90, 4300),
        ylim=(8, 1.08 * timescale_cap),
    )
    axis.text(
        0.02,
        0.95,
        (
            rf"bit-specific BCL anchors; raw + {smoothing_window}-checkpoint median; cap $10^3$"
            if bcl_anchored is not None and smoothing_window > 1
            else (
                "dotted: pre-BCL backtrack\n"
                "dashed: post-instability continuation"
                if bcl_anchored is not None
                else r"capped at $10^3$; stops when $|\lambda|\geq 1$"
            )
        ),
        transform=axis.transAxes,
        fontsize=6.2,
        color=COLORS["gray"],
        va="top",
    )
    axis.legend(frameon=False, loc="lower right")
    axis.spines[["top", "right"]].set_visible(False)


def state_label(code: int) -> str:
    return format(code, "03b")


def add_geometry_panel(
    axis,
    cloud: np.ndarray,
    codes: np.ndarray,
    title: str,
    limits: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    eigenvector_data: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    rng = np.random.default_rng(1729)
    selected = np.sort(rng.choice(cloud.shape[0], size=min(4000, cloud.shape[0]), replace=False))
    for code in range(8):
        mask = codes[selected] == code
        values = cloud[selected][mask]
        axis.scatter(
            values[:, 0],
            values[:, 1],
            values[:, 2],
            s=2.0,
            alpha=0.075,
            color=STATE_COLORS[code],
            edgecolors="none",
            rasterized=True,
        )
    centroids = np.stack([cloud[codes == code].mean(axis=0) for code in range(8)])
    for left in range(8):
        for right in range(left + 1, 8):
            if bin(left ^ right).count("1") == 1:
                axis.plot(
                    [centroids[left, 0], centroids[right, 0]],
                    [centroids[left, 1], centroids[right, 1]],
                    [centroids[left, 2], centroids[right, 2]],
                    color=COLORS["light_gray"],
                    lw=0.8,
                    alpha=0.8,
                    zorder=2,
                )
    for code, center in enumerate(centroids):
        axis.scatter(
            [center[0]], [center[1]], [center[2]],
            s=26,
            color=STATE_COLORS[code],
            edgecolors="white",
            linewidths=0.45,
            zorder=5,
        )
        axis.text(center[0], center[1], center[2], state_label(code), fontsize=6.0, zorder=6)
    if eigenvector_data is not None:
        vector_center, directions = eigenvector_data
        arrow_length = 0.32 * min(high - low for low, high in limits)
        for component, (direction, color, label) in enumerate(
            zip(
                directions,
                COMPONENT_COLORS,
                [r"$v_{100}$", r"$v_{200}$", r"$v_{400}$"],
            )
        ):
            delta = arrow_length * direction
            axis.quiver(
                vector_center[0],
                vector_center[1],
                vector_center[2],
                delta[0],
                delta[1],
                delta[2],
                color=color,
                linewidth=1.2,
                arrow_length_ratio=0.13,
                alpha=0.9,
                zorder=7,
            )
            endpoint = vector_center + 1.12 * arrow_length * direction
            axis.text(
                endpoint[0], endpoint[1], endpoint[2], label,
                color=color, fontsize=6.2, fontweight="bold", zorder=8,
            )
    axis.set_xlim(*limits[0])
    axis.set_ylim(*limits[1])
    axis.set_zlim(*limits[2])
    axis.set_xlabel("PC1", labelpad=-2)
    axis.set_ylabel("PC2", labelpad=-2)
    axis.set_zlabel("PC3", labelpad=-2)
    axis.set_title(title, pad=2)
    axis.view_init(elev=22, azim=-52)
    axis.tick_params(pad=-1, labelsize=6)
    axis.grid(False)
    axis.xaxis.pane.fill = False
    axis.yaxis.pane.fill = False
    axis.zaxis.pane.fill = False


def add_fixed_point_panel(
    axis,
    cloud: np.ndarray,
    codes: np.ndarray,
    fixed_point_pca: np.ndarray,
    limits: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
) -> None:
    rng = np.random.default_rng(1729)
    selected = np.sort(
        rng.choice(cloud.shape[0], size=min(4000, cloud.shape[0]), replace=False)
    )
    for code in range(8):
        mask = codes[selected] == code
        values = cloud[selected][mask]
        axis.scatter(
            values[:, 0],
            values[:, 1],
            values[:, 2],
            s=2.2,
            alpha=0.11,
            color=STATE_COLORS[code],
            edgecolors="none",
            rasterized=True,
        )
    for left in range(8):
        for right in range(left + 1, 8):
            if bin(left ^ right).count("1") == 1:
                axis.plot(
                    [fixed_point_pca[left, 0], fixed_point_pca[right, 0]],
                    [fixed_point_pca[left, 1], fixed_point_pca[right, 1]],
                    [fixed_point_pca[left, 2], fixed_point_pca[right, 2]],
                    color=COLORS["gray"],
                    lw=0.85,
                    alpha=0.75,
                    zorder=3,
                )
    for code, point in enumerate(fixed_point_pca):
        axis.scatter(
            [point[0]],
            [point[1]],
            [point[2]],
            s=38,
            marker="D",
            color=STATE_COLORS[code],
            edgecolors="white",
            linewidths=0.55,
            zorder=5,
        )
        axis.text(point[0], point[1], point[2], state_label(code), fontsize=6.2, zorder=6)
    axis.set_xlim(*limits[0])
    axis.set_ylim(*limits[1])
    axis.set_zlim(*limits[2])
    axis.set_xlabel("PC1", labelpad=-2)
    axis.set_ylabel("PC2", labelpad=-2)
    axis.set_zlabel("PC3", labelpad=-2)
    axis.set_title("Eight stable zero-input fixed points\n(step 4000)", pad=2)
    axis.view_init(elev=22, azim=-52)
    axis.tick_params(pad=-1, labelsize=6)
    axis.grid(False)
    axis.xaxis.pane.fill = False
    axis.yaxis.pane.fill = False
    axis.zaxis.pane.fill = False


def padded_limits(points: np.ndarray, fraction: float = 0.12):
    limits = []
    for dim in range(3):
        low, high = float(points[:, dim].min()), float(points[:, dim].max())
        pad = fraction * max(high - low, 1e-6)
        limits.append((low - pad, high + pad))
    return tuple(limits)


def geometry_data(rich_dir: Path):
    path = preferred_geometry_path(rich_dir)
    with np.load(path) as data:
        codes = data["sample_state_codes"].astype(int)
        step = data["cloud_pca_step_500"].astype(float)
        final = data["cloud_pca_final"].astype(float)
        explained = float(data["pca_explained_variance_ratio"][:3].sum())
    step_centroids = np.stack([step[codes == code].mean(axis=0) for code in range(8)])
    final_centroids = np.stack([final[codes == code].mean(axis=0) for code in range(8)])
    return step, final, codes, step_centroids, final_centroids, explained


def fixed_point_data(rich_dir: Path) -> np.ndarray:
    path = rich_dir / "analysis" / "fixed_points_final" / "fixed_points.npz"
    with np.load(path) as data:
        codes = data["state_codes"].astype(int)
        if not np.array_equal(codes, np.arange(8)):
            raise ValueError(f"Unexpected fixed-point state-code order: {codes}")
        if np.any(data["spectral_radius"] >= 1.0):
            raise ValueError("Panel F requires locally stable fixed points")
        hidden = data["hidden"].astype(float)
        stored_pca = data["pca"].astype(float)
    geometry_path = preferred_geometry_path(rich_dir)
    if geometry_path.parent.name.endswith("_640traj"):
        with np.load(geometry_path) as geometry:
            components = geometry["pca_components"].astype(float)[:3]
            mean = geometry["pca_mean"].astype(float)
        return (hidden - mean) @ components.T
    return stored_pca


def preferred_geometry_path(rich_dir: Path) -> Path:
    expanded = (
        rich_dir
        / "analysis"
        / "checkpoint_500_vs_final_640traj"
        / "geometry.npz"
    )
    if expanded.exists():
        return expanded
    return rich_dir / "analysis" / "checkpoint_500_vs_final" / "geometry.npz"


def geometry_sampling(rich_dir: Path) -> tuple[int, int]:
    path = preferred_geometry_path(rich_dir).parent / "summary.json"
    if path.exists():
        sampling = load_json(path)["sampling"]
        return int(sampling["n_trajectories"]), int(sampling["cloud_points"])
    return 64, 8000


def output_coupled_eigenvector_data(rich_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    expanded = rich_dir / "analysis" / "mode_relevance_eigenvectors_step500_640traj"
    directory = expanded if (expanded / "eigenvectors.npz").exists() else (
        rich_dir / "analysis" / "mode_relevance_eigenvectors_step500"
    )
    path = directory / "eigenvectors.npz"
    with np.load(path) as data:
        return data["pca_center"].astype(float), data["pca_direction"].astype(float)


def add_panel_label(axis, label: str, *, x: float = -0.14, y: float = 1.08) -> None:
    text_method = axis.text2D if hasattr(axis, "text2D") else axis.text
    text_method(
        x,
        y,
        label,
        transform=axis.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        ha="left",
    )


def build_composite(
    args: argparse.Namespace, summary: dict, dense_summary: dict
) -> None:
    rich_dir = args.rich_dir.resolve()
    step_cloud, final_cloud, codes, step_centroids, _, explained = geometry_data(rich_dir)
    fixed_points = fixed_point_data(rich_dir)
    step_limits = padded_limits(step_centroids, 0.12)
    fixed_limits = padded_limits(fixed_points, 0.16)
    eigenvector_data = output_coupled_eigenvector_data(rich_dir)
    fig = plt.figure(figsize=(10.6, 6.5))
    grid = fig.add_gridspec(
        2,
        3,
        height_ratios=[1.0, 1.06],
        width_ratios=[1.08, 0.92, 1.0],
        hspace=0.42,
        wspace=0.38,
    )
    panel_a_grid = grid[0, 0].subgridspec(3, 1, hspace=0.08)
    axes_a = []
    for index in range(3):
        axes_a.append(
            fig.add_subplot(
                panel_a_grid[index, 0],
                sharex=axes_a[0] if axes_a else None,
                sharey=axes_a[0] if axes_a else None,
            )
        )
    axis_b = fig.add_subplot(grid[0, 1])
    axis_c = fig.add_subplot(grid[0, 2])
    axis_d = fig.add_subplot(grid[1, 0])
    axis_e = fig.add_subplot(grid[1, 1], projection="3d")
    axis_f = fig.add_subplot(grid[1, 2], projection="3d")
    panel_rich_loss(
        axes_a,
        rich_dir,
        args.linear_training.resolve(),
        args.wiener_baseline.resolve(),
    )
    panel_mode_timescales(axis_b, rich_dir, args.mode_smoothing_window)
    panel_functional_acquisition(axis_c, dense_summary, args.representative_p)
    panel_bla_vs_origin(axis_d, summary, args.representative_p)
    add_geometry_panel(
        axis_e,
        step_cloud,
        codes,
        f"Early state scaffold and coupled modes\nstep 500; PCA, {100 * explained:.1f}% variance",
        step_limits,
        eigenvector_data,
    )
    add_fixed_point_panel(
        axis_f,
        final_cloud,
        codes,
        fixed_points,
        fixed_limits,
    )
    panel_axes = [axes_a[0], axis_b, axis_c, axis_d, axis_e, axis_f]
    for axis, label in zip(panel_axes, "ABCDEF"):
        label_x = -0.18
        if label == "B":
            label_x = -0.23
        elif label in "EF":
            label_x = -0.12
        add_panel_label(
            axis,
            label,
            x=label_x,
            y=1.10,
        )
    fig.suptitle(
        "Nonlinear RNNs acquire the Wiener component before memory states separate",
        fontsize=11,
        y=0.985,
    )
    fig.subplots_adjust(left=0.065, right=0.95, bottom=0.075, top=0.91)
    stem = "figure3_mse_draft_v5_instability_markers"
    save(fig, args.out_dir.resolve() / "assembled", stem)


def build_individual_panels(
    args: argparse.Namespace, summary: dict, dense_summary: dict
) -> None:
    out_dir = args.out_dir.resolve() / "panels"
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.45), sharex=True, sharey=True)
    panel_rich_loss(
        list(axes),
        args.rich_dir.resolve(),
        args.linear_training.resolve(),
        args.wiener_baseline.resolve(),
    )
    fig.suptitle("Nonlinear learning passes through the Wiener solution", fontsize=9)
    fig.tight_layout()
    save(fig, out_dir, "figure3a_mse_nonlinear_vs_linear_loss_faceted")

    specs = [
        (
            (
                "figure3b_mse_continuously_tracked_timescales"
                if args.mode_smoothing_window > 1
                else "figure3b_mse_output_coupled_timescales"
            ),
            panel_mode_timescales,
            (args.rich_dir.resolve(), args.mode_smoothing_window),
        ),
        ("figure3c_mse_functional_acquisition_dense", panel_functional_acquisition, (dense_summary, args.representative_p)),
        ("figure3d_mse_bla_vs_origin", panel_bla_vs_origin, (summary, args.representative_p)),
    ]
    for stem, function, values in specs:
        fig, axis = plt.subplots(figsize=(3.35, 2.65))
        function(axis, *values)
        fig.tight_layout()
        save(fig, out_dir, stem)

    step, final, codes, step_centroids, _, explained = geometry_data(args.rich_dir.resolve())
    fixed_points = fixed_point_data(args.rich_dir.resolve())
    fig = plt.figure(figsize=(3.25, 2.85))
    axis = fig.add_subplot(111, projection="3d")
    add_geometry_panel(
        axis,
        step,
        codes,
        f"Early state scaffold and coupled modes\nstep 500; PCA, {100 * explained:.1f}% variance",
        padded_limits(step_centroids, 0.12),
        output_coupled_eigenvector_data(args.rich_dir.resolve()),
    )
    fig.subplots_adjust(left=0.0, right=0.96, bottom=0.0, top=0.90)
    save(fig, out_dir, "figure3e_mse_geometry_step500")

    fig = plt.figure(figsize=(3.25, 2.85))
    axis = fig.add_subplot(111, projection="3d")
    add_fixed_point_panel(
        axis,
        final,
        codes,
        fixed_points,
        padded_limits(fixed_points, 0.16),
    )
    fig.subplots_adjust(left=0.0, right=0.96, bottom=0.0, top=0.90)
    save(fig, out_dir, "figure3f_mse_fixed_points_final")


def write_summary(args: argparse.Namespace, summary: dict) -> None:
    rows = []
    for p_pulse in sorted({float(run["p_pulse"]) for run in summary["runs"]}):
        runs = [run for run in summary["runs"] if np.isclose(run["p_pulse"], p_pulse)]
        for run in runs:
            rows.append(
                {
                    "p_pulse": p_pulse,
                    "seed": int(run["seed"]),
                    "wiener_90_step": first_crossing(
                        run["records"], "wiener_component_acquisition", 0.9
                    ),
                    "first_unstable_step": first_crossing(
                        run["records"], "spectral_radius", 1.0
                    ),
                    "higher_order_90_step": first_crossing(
                        run["records"], "higher_order_energy_acquisition", 0.9
                    ),
                }
            )
    rich_stability = load_json(
        args.rich_dir.resolve()
        / "analysis"
        / "origin_stability_over_training.json"
    )["rows"]
    first_rich_unstable = next(
        int(row["step"])
        for row in rich_stability
        if row["n_eigenvalues_at_or_outside_unit_circle"] > 0
    )
    result = {
        "functional_order_source": str(args.functional_summary.resolve()),
        "dense_functional_acquisition_source": str(
            args.dense_functional_summary.resolve()
        ),
        "rich_mse_source": str(args.rich_dir.resolve()),
        "event_thresholds": {
            "wiener_component": 0.9,
            "higher_order_component": 0.9,
            "origin_instability": "spectral radius >= 1",
        },
        "event_rows": rows,
        "rich_mse_first_unstable_step": first_rich_unstable,
        "geometry_note": "Panel E shows activity and state-conditioned centroids; Panel F shows eight solved, stable zero-input fixed points in the same pooled PCA basis.",
        "claim_boundary": "The figure supports ordered linear-to-nonlinear acquisition, local origin instabilities, and eight stable final fixed points. Fixed-point continuation is still required to establish pitchfork bifurcations.",
    }
    with (args.out_dir.resolve() / "data" / "figure3_mse_draft_summary.json").open("w") as handle:
        json.dump(result, handle, indent=2)


def main() -> None:
    args = parse_args()
    style()
    args.out_dir.resolve().mkdir(parents=True, exist_ok=True)
    summary = load_json(args.functional_summary.resolve())
    dense_summary = load_json(args.dense_functional_summary.resolve())
    build_individual_panels(args, summary, dense_summary)
    build_composite(args, summary, dense_summary)
    write_summary(args, summary)
    stem = "figure3_mse_draft_v5_instability_markers"
    print(args.out_dir.resolve() / "assembled" / f"{stem}.png")


if __name__ == "__main__":
    main()
