#!/usr/bin/env python3
"""Build a reduced three-panel Figure 3 scaffold draft.

All panels use the same representative three-channel MSE-trained run:

* functional behavior relative to the BCL loss;
* residue-coupled origin-Jacobian mode timescales;
* an analytic minimal BCL realization, a post-BCL network checkpoint, and the
  final nonlinear attractor geometry.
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
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import plot_figure3_mse_draft as base


def _cube_edges(axis, points: np.ndarray, *, color: str, lw: float, ls: str, alpha: float) -> None:
    for left in range(8):
        for right in range(left + 1, 8):
            if bin(left ^ right).count("1") != 1:
                continue
            axis.plot(
                [points[left, 0], points[right, 0]],
                [points[left, 1], points[right, 1]],
                [points[left, 2], points[right, 2]],
                color=color,
                lw=lw,
                ls=ls,
                alpha=alpha,
                zorder=1,
            )


def _sign_label(code: int) -> str:
    return "".join("+" if code & (1 << bit) else "−" for bit in range(3))


def _robust_limits(*point_sets: np.ndarray, fraction: float = 0.08):
    points = np.concatenate([values.reshape(-1, 3) for values in point_sets], axis=0)
    limits = []
    for dimension in range(3):
        low, high = np.percentile(points[:, dimension], [0.5, 99.5])
        pad = fraction * max(high - low, 1e-6)
        limits.append((float(low - pad), float(high + pad)))
    return tuple(limits)


def _style_geometry_axis(
    axis,
    limits,
    labels: tuple[str, str, str],
    *,
    bcl_rotated_about_middle_axis: bool = False,
) -> None:
    axis.set_xlim(*limits[0])
    axis.set_ylim(*limits[1])
    axis.set_zlim(*limits[2])
    axis.set_box_aspect([high - low for low, high in limits], zoom=3.87)
    axis.view_init(elev=23, azim=-52)
    axis.set_axis_off()

    # Compact projected coordinate triad: retain orientation information without
    # surrounding the trajectories with a large 3D box.
    origin = (0.115, 0.090)
    if bcl_rotated_about_middle_axis:
        # The BCL realization is rotated -90 degrees about z_200. Thus +z_100
        # points upward, +z_200 up-right, and +z_400 up-left in the inset.
        endpoints = [(0.115, 0.235), (0.215, 0.165), (0.025, 0.145)]
        label_positions = [(0.108, 0.258), (0.232, 0.177), (0.013, 0.157)]
        alignments = [("center", "bottom"), ("left", "center"), ("right", "center")]
    else:
        endpoints = [(0.245, 0.060), (0.215, 0.165), (0.115, 0.235)]
        label_positions = [(0.263, 0.050), (0.232, 0.177), (0.108, 0.258)]
        alignments = [("left", "center"), ("left", "center"), ("center", "bottom")]
    for endpoint, position, label, (horizontal, vertical) in zip(
        endpoints, label_positions, labels, alignments
    ):
        axis.annotate(
            "",
            xy=endpoint,
            xytext=origin,
            xycoords=axis.transAxes,
            textcoords=axis.transAxes,
            arrowprops={
                "arrowstyle": "-|>",
                "color": base.COLORS["dark"],
                "lw": 0.75,
                "mutation_scale": 7,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=20,
        )
        axis.text2D(
            position[0],
            position[1],
            label,
            transform=axis.transAxes,
            ha=horizontal,
            va=vertical,
            fontsize=6.2,
            color=base.COLORS["dark"],
            zorder=21,
        )


def _add_mode_projection_inset(axis, directions: np.ndarray) -> None:
    """Show the three bit-coupled eigenvectors in the displayed 3D basis."""
    parent = axis.get_position()
    inset = axis.figure.add_axes(
        [
            parent.x0 + 0.685 * parent.width,
            parent.y0 + 0.515 * parent.height,
            0.285 * parent.width,
            0.285 * parent.height,
        ],
        projection="3d",
    )
    inset.patch.set_facecolor((1.0, 1.0, 1.0, 0.80))
    inset.patch.set_edgecolor("none")
    for direction, color, label in zip(
        directions,
        base.COMPONENT_COLORS,
        (r"$v_{100}$", r"$v_{200}$", r"$v_{400}$"),
    ):
        inset.quiver(
            0.0,
            0.0,
            0.0,
            direction[0],
            direction[1],
            direction[2],
            color=color,
            linewidth=1.35,
            arrow_length_ratio=0.16,
            normalize=False,
        )
        endpoint = 1.10 * direction
        inset.text(
            endpoint[0],
            endpoint[1],
            endpoint[2],
            label,
            color=color,
            fontsize=5.1,
            fontweight="bold",
            ha="center",
            va="center",
        )
    inset.scatter([0.0], [0.0], [0.0], s=4, color=base.COLORS["dark"])
    inset.set(xlim=(-1.15, 1.15), ylim=(-1.15, 1.15), zlim=(-1.15, 1.15))
    inset.set_box_aspect((1, 1, 1), zoom=1.0)
    inset.view_init(elev=23, azim=-52)
    inset.set_axis_off()
    inset.text2D(
        0.5,
        1.03,
        "mode projections",
        transform=inset.transAxes,
        ha="center",
        va="bottom",
        fontsize=5.2,
        color=base.COLORS["dark"],
    )


def _plot_transparent_trajectories(
    axis, trajectories: np.ndarray, state_codes: np.ndarray
) -> None:
    """Show sampled trajectory states as faint, class-colored vector points."""
    points = trajectories.reshape(-1, 3)
    codes = state_codes.reshape(-1)
    colors = [base.STATE_COLORS[int(code)] for code in codes]
    density_scale = np.sqrt(8000.0 / max(len(points), 1))
    axis.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        s=1.6 * min(1.0, density_scale**0.35),
        c=colors,
        alpha=0.12 * min(1.0, density_scale),
        edgecolors="none",
        depthshade=False,
        rasterized=True,
        zorder=1,
    )


def _plot_state_markers(axis, points: np.ndarray, *, fixed: bool) -> None:
    _cube_edges(
        axis,
        points,
        color=base.COLORS["gray" if fixed else "light_gray"],
        lw=0.8,
        ls="-" if fixed else "--",
        alpha=0.70,
    )
    for code, point in enumerate(points):
        color = base.STATE_COLORS[code]
        axis.scatter(
            [point[0]],
            [point[1]],
            [point[2]],
            s=72 if fixed else 50,
            marker="D" if fixed else "o",
            facecolors=color,
            edgecolors="white",
            linewidths=0.8 if fixed else 0.65,
            depthshade=False,
            zorder=5,
        )


def _plot_origin(axis, point: np.ndarray, *, stable: bool) -> None:
    if stable:
        axis.scatter(
            [point[0]],
            [point[1]],
            [point[2]],
            s=92,
            marker="o",
            facecolors="white",
            edgecolors=base.COLORS["dark"],
            linewidths=1.1,
            depthshade=False,
            zorder=8,
        )
        axis.scatter(
            [point[0]],
            [point[1]],
            [point[2]],
            s=12,
            marker="o",
            color=base.COLORS["dark"],
            depthshade=False,
            zorder=9,
        )
    else:
        axis.scatter(
            [point[0]],
            [point[1]],
            [point[2]],
            s=105,
            marker="X",
            color=base.COLORS["red"],
            edgecolors="white",
            linewidths=0.7,
            depthshade=False,
            zorder=9,
        )


def _state_legend_handles() -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            marker="o",
            ms=5.3,
            lw=0,
            markerfacecolor=base.STATE_COLORS[code],
            markeredgecolor="white",
            markeredgewidth=0.5,
            label=_sign_label(code),
        )
        for code in range(8)
    ]


def _geometry_triptych(axes, rich_dir: Path) -> float:
    expanded_bcl = rich_dir / "analysis" / "bcl_minimal_geometry_640traj" / "geometry.npz"
    bcl_path = expanded_bcl if expanded_bcl.exists() else (
        rich_dir / "analysis" / "bcl_minimal_geometry" / "geometry.npz"
    )
    geometry_path = base.preferred_geometry_path(rich_dir)
    with np.load(bcl_path) as data:
        bcl_trajectories = data["cloud_states"].astype(float)
        bcl_codes = data["cloud_state_codes"].astype(int)
        bcl_centroids = data["centroids"].astype(float)
    with np.load(geometry_path) as data:
        trajectory_codes = data["sample_state_codes"].astype(int)
        early_trajectories = data["cloud_pca_step_500"].astype(float)
        final_trajectories = data["cloud_pca_final"].astype(float)
        components = data["pca_components"].astype(float)
        mean = data["pca_mean"].astype(float)
        early_hidden_centroids = data["hidden_centroids_step_500"].astype(float)
        explained = float(data["pca_explained_variance_ratio"][:3].sum())
    if not np.array_equal(bcl_codes, trajectory_codes):
        raise ValueError("BCL and network trajectories do not use the same stimuli")

    # Rotate the analytic realization -90 degrees around its z_200 axis. This
    # preserves all distances and dynamics while matching the visual ordering
    # of state colors in the learned-network panels.
    rotate_about_z200 = np.asarray(
        [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
    )
    bcl_trajectories = bcl_trajectories @ rotate_about_z200.T
    bcl_centroids = bcl_centroids @ rotate_about_z200.T
    bcl_mode_directions = np.eye(3) @ rotate_about_z200.T
    _, network_mode_directions = base.output_coupled_eigenvector_data(rich_dir)

    early_centroids = (early_hidden_centroids - mean) @ components[:3].T
    fixed = base.fixed_point_data(rich_dir)
    network_origin = (-mean) @ components[:3].T
    early_limits = _robust_limits(early_trajectories, early_centroids, fraction=0.10)
    final_limits = _robust_limits(final_trajectories, fixed, fraction=0.10)
    bcl_limits = _robust_limits(bcl_trajectories, bcl_centroids, fraction=0.10)

    specs = [
        (
            bcl_trajectories,
            bcl_codes,
            bcl_centroids,
            np.zeros(3),
            True,
            False,
            bcl_limits,
            (r"$z_{100}$", r"$z_{200}$", r"$z_{400}$"),
            True,
            "C1  Minimal BCL RNN",
            "exact 3-state realization · stable origin",
            bcl_mode_directions,
        ),
        (
            early_trajectories,
            trajectory_codes,
            early_centroids,
            network_origin,
            True,
            False,
            early_limits,
            ("PC1", "PC2", "PC3"),
            False,
            "C2  Post-BCL network",
            "step 500 · all BCL-acquired; stable origin",
            network_mode_directions,
        ),
        (
            final_trajectories,
            trajectory_codes,
            fixed,
            network_origin,
            False,
            True,
            final_limits,
            ("PC1", "PC2", "PC3"),
            False,
            "C3  Final network",
            "step 4000 · unstable origin; stable fixed points",
            None,
        ),
    ]
    for axis, (
        trajectories,
        codes,
        markers,
        origin,
        stable_origin,
        fixed_markers,
        limits,
        labels,
        rotated_bcl,
        title,
        subtitle,
        mode_directions,
    ) in zip(axes, specs):
        _plot_transparent_trajectories(axis, trajectories, codes)
        _plot_state_markers(axis, markers, fixed=fixed_markers)
        _plot_origin(axis, origin, stable=stable_origin)
        _style_geometry_axis(
            axis,
            limits,
            labels,
            bcl_rotated_about_middle_axis=rotated_bcl,
        )
        axis.set_title(title, fontsize=7.4, fontweight="bold", pad=0)
        axis.text2D(
            0.5,
            0.94,
            subtitle,
            transform=axis.transAxes,
            ha="center",
            va="top",
            fontsize=5.9,
            color=base.COLORS["gray"],
        )
        if mode_directions is not None:
            _add_mode_projection_inset(axis, mode_directions)
    return explained


def _panel_heading(fig: plt.Figure, axis, label: str, title: str, subtitle: str) -> None:
    box = axis.get_position()
    y = box.y1 + 0.065
    fig.text(
        box.x0 - 0.018,
        y,
        label,
        fontsize=10.5,
        fontweight="bold",
        ha="right",
        va="center",
    )
    fig.text(
        box.x0,
        y,
        title,
        fontsize=8.8,
        fontweight="bold",
        ha="left",
        va="center",
    )
    fig.text(
        box.x0,
        y - 0.027,
        subtitle,
        fontsize=6.2,
        color=base.COLORS["gray"],
        ha="left",
        va="center",
    )


def build(args: argparse.Namespace) -> None:
    base.style()
    plt.rcParams.update(
        {
            "font.size": 7.1,
            "axes.labelsize": 7.2,
            "axes.titlesize": 7.7,
            "xtick.labelsize": 6.3,
            "ytick.labelsize": 6.3,
            "legend.fontsize": 6.2,
        }
    )

    rich_dir = args.rich_dir.resolve()
    fig = plt.figure(figsize=(7.55, 6.55))
    grid = fig.add_gridspec(
        2,
        1,
        height_ratios=[0.88, 1.15],
        left=0.072,
        right=0.965,
        bottom=0.095,
        top=0.865,
        hspace=0.48,
    )
    top_grid = grid[0, 0].subgridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.30)
    loss_grid = top_grid[0, 0].subgridspec(3, 1, hspace=0.08)
    loss_axes = []
    for index in range(3):
        loss_axes.append(
            fig.add_subplot(
                loss_grid[index, 0],
                sharex=loss_axes[0] if loss_axes else None,
                sharey=loss_axes[0] if loss_axes else None,
            )
        )
    mode_axis = fig.add_subplot(top_grid[0, 1])
    geometry_grid = grid[1, 0].subgridspec(
        1, 3, wspace=-0.20 if args.geometry == "3d" else 0.12
    )
    geometry_axes = [
        fig.add_subplot(
            geometry_grid[0, index],
            projection="3d" if args.geometry == "3d" else None,
        )
        for index in range(3)
    ]

    base.panel_rich_loss(
        loss_axes,
        rich_dir,
        args.linear_training.resolve(),
        args.wiener_baseline.resolve(),
    )
    base.panel_mode_timescales(mode_axis, rich_dir, smoothing_window=0)
    if args.geometry == "3d":
        explained = _geometry_triptych(geometry_axes, rich_dir)
        selected_codes = np.arange(8, dtype=int)
        _, displayed_points = base.geometry_sampling(rich_dir)
    else:
        from plot_panel_c_geometry_2d import geometry_triptych_2d

        geometry_metadata = geometry_triptych_2d(geometry_axes, rich_dir)
        explained = float(geometry_metadata["explained"])
        selected_codes = np.asarray(geometry_metadata["selected_codes"], dtype=int)
        displayed_points = int(geometry_metadata["n_points"])

    bcl_trajectories = base.load_json(
        rich_dir / "analysis" / "bcl_anchored_mode_trajectories" / "branches.json"
    )
    for branch, axis, color in zip(
        bcl_trajectories["branches"],
        loss_axes,
        base.COMPONENT_COLORS,
    ):
        axis.scatter(
            branch["anchor"]["step"],
            branch["anchor"]["validation_mse"],
            s=21,
            marker="o",
            facecolors="white",
            edgecolors=color,
            linewidths=0.9,
            zorder=7,
        )

    # Replace the inherited long methods note with a compact, panel-specific note.
    for item in list(mode_axis.texts):
        item.remove()
    mode_axis.text(
        0.02,
        0.97,
        "circles: per-bit BCL anchors; triangles: crossings\n"
        "dotted: backtrack; dashed: post-instability",
        transform=mode_axis.transAxes,
        ha="left",
        va="top",
        fontsize=5.6,
        color=base.COLORS["gray"],
    )

    # Align the behavioral and dynamical timelines and identify the geometry snapshot.
    for axis in [*loss_axes, mode_axis]:
        axis.set_xlim(9, 4300)
        axis.axvline(
            500,
            color=base.COLORS["gray"],
            lw=0.65,
            ls=(0, (1.5, 2.0)),
            alpha=0.62,
            zorder=0,
        )
    mode_axis.set_title("")
    legend = loss_axes[0].get_legend()
    if legend is not None and len(legend.get_texts()) >= 3:
        legend.get_texts()[2].set_text("BCL theory")

    fig.suptitle(
        "BCL-level dynamical scaffold precedes nonlinear memory attractors",
        x=0.072,
        y=0.973,
        ha="left",
        fontsize=10.1,
        fontweight="bold",
    )
    _panel_heading(
        fig,
        loss_axes[0],
        "A",
        "Functional behavior",
        "BCL-level plateaus precede nonlinear improvement",
    )
    _panel_heading(
        fig,
        mode_axis,
        "B",
        "Predictive dynamics",
        "per-bit BCL anchors → successive crossings",
    )
    geometry_box = geometry_axes[0].get_position()
    geometry_heading_y = geometry_box.y1 + (0.090 if args.geometry == "2d" else 0.047)
    n_trajectories, _ = base.geometry_sampling(rich_dir)
    fig.text(
        geometry_box.x0 - 0.018,
        geometry_heading_y,
        "C",
        fontsize=10.5,
        fontweight="bold",
        ha="right",
        va="center",
    )
    fig.text(
        geometry_box.x0,
        geometry_heading_y,
        "Latent-state geometry",
        fontsize=8.8,
        fontweight="bold",
        ha="left",
        va="center",
    )
    fig.text(
        geometry_box.x0,
        geometry_heading_y - 0.021,
        (
            "analytic linear scaffold → post-BCL network → nonlinear memory attractors"
            if args.geometry == "3d"
            else "slow-mode linear scaffold → PC1–PC2 network geometry → memory attractors"
        ),
        fontsize=6.2,
        color=base.COLORS["gray"],
        ha="left",
        va="center",
    )
    for left_axis, right_axis in zip(geometry_axes[:-1], geometry_axes[1:]):
        left_box = left_axis.get_position()
        right_box = right_axis.get_position()
        fig.text(
            0.5 * (left_box.x1 + right_box.x0),
            0.5 * (left_box.y0 + left_box.y1),
            "→",
            fontsize=12,
            color=base.COLORS["gray"],
            ha="center",
            va="center",
        )

    fig.text(
        0.26,
        0.071,
        r"memory state $(y_{100},y_{200},y_{400})$:",
        fontsize=5.8,
        color=base.COLORS["gray"],
        ha="right",
        va="center",
    )
    fig.legend(
        handles=[_state_legend_handles()[code] for code in selected_codes],
        loc="lower left",
        bbox_to_anchor=(0.265, 0.058),
        ncol=len(selected_codes),
        frameon=False,
        fontsize=5.8,
        handletextpad=0.22,
        columnspacing=0.65,
        borderaxespad=0,
    )

    fig.text(
        0.072,
        0.010,
        "All panels: one representative 512-unit, three-channel MSE-trained tanh RNN.\n"
        f"C2–C3 use one {'PC1–PC2' if args.geometry == '2d' else 'PCA'} basis "
        f"({100 * explained:.1f}% variance); circles are state-conditioned centroids, "
        "diamonds are stable zero-input fixed points.\n"
        f"{n_trajectories:,} matched inference sequences; {displayed_points:,} displayed states per view. "
        "Bullseye: stable origin; red X: unstable origin.\n"
        + (
            "Views are independently scaled; points are colored by target state."
            if args.geometry == "3d"
            else "The fast-bit direction is omitted; y100=−1 leaves four y200 × y400 states."
        ),
        ha="left",
        va="bottom",
        fontsize=5.6,
        color="#555555",
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, facecolor="white", dpi=600)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    source_dir = Path(__file__).resolve().parent
    figure_dir = source_dir.parent
    repo_root = source_dir.parents[4]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rich-dir",
        type=Path,
        default=figure_dir / "data" / "rich_mse",
    )
    parser.add_argument(
        "--linear-training",
        type=Path,
        default=figure_dir / "data" / "matched_linear" / "training_losses.json",
    )
    parser.add_argument(
        "--wiener-baseline",
        type=Path,
        default=figure_dir / "data" / "wiener_baseline.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "output" / "pdf" / "figure3_reduced_scaffold_draft_v1.pdf",
    )
    parser.add_argument(
        "--geometry",
        choices=("3d", "2d"),
        default="3d",
        help="Panel C geometry variant.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    build(parse_args())
