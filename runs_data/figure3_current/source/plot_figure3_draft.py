#!/usr/bin/env python3
"""Build a data-backed draft of Figure 3.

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
        "--rich-dir",
        type=Path,
        default=default_out / "data" / "rich_nbff",
    )
    parser.add_argument(
        "--linear-training",
        type=Path,
        default=default_out
        / "data"
        / "matched_linear"
        / "training_losses.json",
    )
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument("--representative-p", type=float, default=0.05)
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
        xlim=(45, 1600),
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
    axis.annotate(
        "first saved checkpoint",
        xy=(50, 1.09),
        xytext=(72, 1.105),
        fontsize=6.4,
        color=COLORS["gray"],
        arrowprops={"arrowstyle": "-", "color": COLORS["gray"], "lw": 0.6},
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
    for lane, p_pulse in zip(lanes, pulse_rates, strict=True):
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
    for xpos, (label, color) in zip(label_positions, event_specs, strict=True):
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
    axis: plt.Axes,
    rich_dir: Path,
    linear_training_path: Path | None,
) -> None:
    training = load_json(rich_dir / "training_losses.json")
    steps = np.asarray(training["steps"], dtype=float)
    component_colors = [COLORS["blue"], COLORS["orange"], COLORS["green"]]
    component_labels = [r"$\tau=100$", r"$\tau=200$", r"$\tau=400$"]
    for component, (label, color) in enumerate(
        zip(component_labels, component_colors, strict=True)
    ):
        values = np.asarray(
            training["val_losses_per_bit"][f"channel_{component}"], dtype=float
        )
        axis.plot(steps, values, color=color, lw=1.35, label=label)
    if linear_training_path is not None and linear_training_path.exists():
        linear = load_json(linear_training_path)
        linear_steps = np.asarray(linear["steps"], dtype=float)
        for component, color in enumerate(component_colors):
            linear_values = np.asarray(
                linear["val_losses_per_bit"][f"channel_{component}"], dtype=float
            )
            axis.plot(
                linear_steps,
                linear_values,
                color=color,
                lw=1.0,
                ls="--",
                alpha=0.9,
            )
    axis.set(
        xscale="log",
        xlim=(9, 4300),
        xlabel="Optimization step",
        ylabel="Validation BCE",
        title="Nonlinear vs. matched linear learning",
        ylim=(0.0, 0.72),
    )
    axis.spines[["top", "right"]].set_visible(False)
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
    ]
    component_handles = [
        Line2D([0], [0], color=color, lw=1.4, label=label)
        for label, color in zip(component_labels, component_colors, strict=True)
    ]
    axis.legend(
        handles=component_handles + style_handles,
        frameon=False,
        ncol=2,
        loc="upper right",
        columnspacing=0.8,
        handlelength=2.1,
    )


def panel_mode_timescales(axis: plt.Axes, rich_dir: Path) -> None:
    mode_data = load_json(
        rich_dir / "analysis" / "mode_relevance_comparison" / "comparison.json"
    )
    relevance_key = "matched_channel_residue"
    timescale_cap = 1e3
    cap_magnitude = float(np.exp(-1.0 / timescale_cap))
    component_colors = [COLORS["blue"], COLORS["orange"], COLORS["green"]]
    mode_steps = np.asarray([row["step"] for row in mode_data["rows"]], dtype=float)
    positive = mode_steps > 0
    for component, (target_tau, color) in enumerate(
        zip((100.0, 200.0, 400.0), component_colors, strict=True)
    ):
        entries = [
            next(item for item in row[relevance_key] if item["output"] == component)
            for row in mode_data["rows"]
        ]
        values = np.asarray(
            [item["characteristic_timescale_steps"] for item in entries], dtype=float
        )
        magnitudes = np.asarray([item["eigenvalue_magnitude"] for item in entries])
        crossing = np.flatnonzero((magnitudes >= 1.0) & positive)
        stop = int(crossing[0]) if crossing.size else len(mode_steps)
        below_cap = positive & (np.arange(len(mode_steps)) < stop) & (magnitudes < cap_magnitude)
        plot_x = mode_steps[below_cap].tolist()
        plot_y = values[below_cap].tolist()

        # Checkpoints are 100 steps apart. Interpolate in |lambda| so the
        # displayed stable branch reaches the finite plotting cap instead of
        # visually terminating at the last coarse checkpoint.
        candidate = np.flatnonzero(
            positive & (np.arange(len(mode_steps)) <= stop) & (magnitudes >= cap_magnitude)
        )
        if candidate.size:
            right = int(candidate[0])
            left = right - 1
            if left >= 0 and magnitudes[left] < cap_magnitude:
                fraction = (cap_magnitude - magnitudes[left]) / (
                    magnitudes[right] - magnitudes[left]
                )
                cap_step = mode_steps[left] + fraction * (
                    mode_steps[right] - mode_steps[left]
                )
                plot_x.append(float(cap_step))
                plot_y.append(timescale_cap)
        axis.plot(
            plot_x,
            plot_y,
            color=color,
            lw=1.45,
            label=rf"$\tau={target_tau:g}$",
        )
        if crossing.size:
            index = int(crossing[0])
            axis.axvline(mode_steps[index], color=color, lw=0.8, ls=":", alpha=0.8)
            axis.scatter(
                mode_steps[index], timescale_cap,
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
        title="Residue-coupled modes diverge at bifurcations",
        xlim=(90, 4300),
        ylim=(8, 1.05 * timescale_cap),
    )
    axis.text(
        0.02,
        0.95,
        r"capped at $10^3$; stops when $|\lambda|\geq 1$",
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
                [COLORS["blue"], COLORS["orange"], COLORS["green"]],
                [r"$v_{100}$", r"$v_{200}$", r"$v_{400}$"],
                strict=True,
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
            s=1.7,
            alpha=0.045,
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
    path = rich_dir / "analysis" / "checkpoint_500_vs_final" / "geometry.npz"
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
        return data["pca"].astype(float)


def output_coupled_eigenvector_data(rich_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    path = (
        rich_dir
        / "analysis"
        / "mode_relevance_eigenvectors_step500"
        / "eigenvectors.npz"
    )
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


def build_composite(args: argparse.Namespace, summary: dict) -> None:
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
    axis_a = fig.add_subplot(grid[0, 0])
    axis_b = fig.add_subplot(grid[0, 1])
    axis_c = fig.add_subplot(grid[0, 2])
    axis_d = fig.add_subplot(grid[1, 0])
    axis_e = fig.add_subplot(grid[1, 1], projection="3d")
    axis_f = fig.add_subplot(grid[1, 2], projection="3d")
    panel_rich_loss(axis_a, rich_dir, args.linear_training.resolve())
    panel_mode_timescales(axis_b, rich_dir)
    panel_functional_acquisition(axis_c, summary, args.representative_p)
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
    panel_axes = [axis_a, axis_b, axis_c, axis_d, axis_e, axis_f]
    for axis, label in zip(panel_axes, "ABCDEF", strict=True):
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
    save(fig, args.out_dir.resolve() / "assembled", "figure3_draft_v1")


def build_individual_panels(args: argparse.Namespace, summary: dict) -> None:
    out_dir = args.out_dir.resolve() / "panels"
    specs = [
        ("figure3a_nonlinear_vs_linear_loss", panel_rich_loss, (args.rich_dir.resolve(), args.linear_training.resolve())),
        ("figure3b_output_coupled_timescales", panel_mode_timescales, (args.rich_dir.resolve(),)),
        ("figure3c_functional_acquisition", panel_functional_acquisition, (summary, args.representative_p)),
        ("figure3d_bla_vs_origin", panel_bla_vs_origin, (summary, args.representative_p)),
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
    save(fig, out_dir, "figure3e_geometry_step500")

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
    save(fig, out_dir, "figure3f_fixed_points_final")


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
        "rich_nbff_source": str(args.rich_dir.resolve()),
        "event_thresholds": {
            "wiener_component": 0.9,
            "higher_order_component": 0.9,
            "origin_instability": "spectral radius >= 1",
        },
        "event_rows": rows,
        "rich_nbff_first_unstable_step": first_rich_unstable,
        "geometry_note": "Panel E shows activity and state-conditioned centroids; Panel F shows eight solved, stable zero-input fixed points in the same pooled PCA basis.",
        "claim_boundary": "The figure supports ordered linear-to-nonlinear acquisition, local origin instabilities, and eight stable final fixed points. Fixed-point continuation is still required to establish pitchfork bifurcations.",
    }
    with (args.out_dir.resolve() / "data" / "figure3_draft_summary.json").open("w") as handle:
        json.dump(result, handle, indent=2)


def main() -> None:
    args = parse_args()
    style()
    args.out_dir.resolve().mkdir(parents=True, exist_ok=True)
    summary = load_json(args.functional_summary.resolve())
    build_individual_panels(args, summary)
    build_composite(args, summary)
    write_summary(args, summary)
    print(args.out_dir.resolve() / "assembled" / "figure3_draft_v1.png")


if __name__ == "__main__":
    main()
