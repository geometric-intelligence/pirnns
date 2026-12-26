#!/usr/bin/env python3
"""Render a purely two-dimensional alternative for Figure 3C.

The minimal BCL panel uses the invariant eigenplane spanned by the two slowest
scalar modes, z_200 and z_400.  Its horizontal sign is chosen to match the
orientation of the network's PC1--PC2 views.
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


def _sign_label(code: int) -> str:
    return "".join("+" if code & (1 << bit) else "−" for bit in range(3))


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


def _limits(*arrays: np.ndarray, padding: float = 0.07):
    points = np.concatenate([array.reshape(-1, 2) for array in arrays], axis=0)
    result = []
    for dimension in range(2):
        low, high = np.percentile(points[:, dimension], [0.5, 99.5])
        margin = padding * max(high - low, 1e-6)
        result.append((float(low - margin), float(high + margin)))
    return tuple(result)


def _cube_edges(
    axis, points: np.ndarray, state_codes: np.ndarray, *, color: str
) -> None:
    for left in range(len(points)):
        for right in range(left + 1, len(points)):
            if bin(int(state_codes[left]) ^ int(state_codes[right])).count("1") != 1:
                continue
            axis.plot(
                [points[left, 0], points[right, 0]],
                [points[left, 1], points[right, 1]],
                color=color,
                lw=0.75,
                alpha=0.62,
                zorder=2,
            )


def _panel(
    axis,
    trajectories: np.ndarray,
    codes: np.ndarray,
    markers: np.ndarray,
    marker_codes: np.ndarray,
    origin: np.ndarray,
    *,
    stable_origin: bool,
    fixed: bool,
    x_label: str,
    y_label: str,
    title: str,
    subtitle: str,
    mode_directions: np.ndarray | None = None,
) -> None:
    points = trajectories.reshape(-1, 2)
    flat_codes = codes.reshape(-1)
    colors = [base.STATE_COLORS[int(code)] for code in flat_codes]
    density_scale = np.sqrt(4000.0 / max(len(points), 1))
    axis.scatter(
        points[:, 0],
        points[:, 1],
        s=2.0 * min(1.0, density_scale**0.35),
        c=colors,
        alpha=0.12 * min(1.0, density_scale),
        edgecolors="none",
        rasterized=True,
        zorder=1,
    )
    _cube_edges(
        axis,
        markers,
        marker_codes,
        color=base.COLORS["gray" if fixed else "light_gray"],
    )
    for code, point in zip(marker_codes, markers):
        axis.scatter(
            point[0],
            point[1],
            s=78 if fixed else 56,
            marker="D" if fixed else "o",
            facecolor=base.STATE_COLORS[int(code)],
            edgecolor="white",
            linewidth=0.8 if fixed else 0.65,
            zorder=4,
        )

    limits = _limits(trajectories, markers, origin.reshape(1, 2))
    limits = tuple(
        (
            0.5 * (low + high) - 0.5 * (high - low) / 2.25,
            0.5 * (low + high) + 0.5 * (high - low) / 2.25,
        )
        for low, high in limits
    )
    axis.set_xlim(*limits[0])
    axis.set_ylim(*limits[1])
    axis.set_box_aspect(1)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.spines[["top", "right", "bottom", "left"]].set_visible(False)

    if stable_origin:
        axis.scatter(
            origin[0],
            origin[1],
            s=88,
            marker="o",
            facecolor="white",
            edgecolor=base.COLORS["dark"],
            linewidth=1.1,
            zorder=7,
        )
        axis.scatter(
            origin[0],
            origin[1],
            s=11,
            marker="o",
            color=base.COLORS["dark"],
            zorder=8,
        )
    else:
        axis.scatter(
            origin[0],
            origin[1],
            s=100,
            marker="X",
            color=base.COLORS["red"],
            edgecolor="white",
            linewidth=0.7,
            zorder=8,
        )

    # Small axis inset, preserving the uncluttered style of the 3D version.
    origin = (0.075, 0.075)
    axis.annotate(
        "",
        xy=(0.245, 0.075),
        xytext=origin,
        xycoords=axis.transAxes,
        arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": base.COLORS["dark"]},
    )
    axis.annotate(
        "",
        xy=(0.075, 0.245),
        xytext=origin,
        xycoords=axis.transAxes,
        arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": base.COLORS["dark"]},
    )
    axis.text(
        0.258,
        0.067,
        x_label,
        transform=axis.transAxes,
        ha="left",
        va="center",
        fontsize=6.6,
    )
    axis.text(
        0.069,
        0.263,
        y_label,
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.6,
    )
    axis.set_title(title, fontsize=8.2, fontweight="bold", pad=10)
    axis.text(
        0.5,
        1.015,
        subtitle,
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.5,
        color=base.COLORS["gray"],
    )

    if mode_directions is not None:
        inset = axis.inset_axes([0.70, 0.67, 0.27, 0.27])
        inset.set_facecolor((1.0, 1.0, 1.0, 0.82))
        theta = np.linspace(0.0, 2.0 * np.pi, 160)
        inset.plot(
            np.cos(theta),
            np.sin(theta),
            color=base.COLORS["light_gray"],
            lw=0.55,
            alpha=0.75,
            zorder=0,
        )
        inset.axhline(0.0, color=base.COLORS["light_gray"], lw=0.45, zorder=0)
        inset.axvline(0.0, color=base.COLORS["light_gray"], lw=0.45, zorder=0)
        for direction, color, label in zip(
            mode_directions,
            base.COMPONENT_COLORS,
            [r"$v_{100}$", r"$v_{200}$", r"$v_{400}$"],
        ):
            norm = float(np.linalg.norm(direction))
            if norm < 1e-8:
                inset.scatter(
                    [0.0],
                    [0.0],
                    marker="x",
                    s=18,
                    color=color,
                    linewidth=1.0,
                    zorder=3,
                )
                label_position = np.asarray([0.12, 0.12])
            else:
                inset.annotate(
                    "",
                    xy=direction,
                    xytext=(0.0, 0.0),
                    arrowprops={
                        "arrowstyle": "-|>",
                        "lw": 1.0,
                        "color": color,
                        "mutation_scale": 7,
                        "shrinkA": 0,
                        "shrinkB": 0,
                    },
                    zorder=3,
                )
                label_position = 1.13 * direction
            inset.text(
                label_position[0],
                label_position[1],
                label,
                color=color,
                fontsize=5.2,
                ha="center",
                va="center",
                zorder=4,
            )
        inset.set_xlim(-1.28, 1.28)
        inset.set_ylim(-1.28, 1.28)
        inset.set_aspect("equal")
        inset.set_xticks([])
        inset.set_yticks([])
        inset.spines[["top", "right", "bottom", "left"]].set_visible(False)
        inset.set_title("mode projections", fontsize=5.2, pad=0.5)


def geometry_triptych_2d(axes, rich_dir: Path) -> dict[str, float | np.ndarray]:
    """Render the 2D C1--C3 triptych into caller-provided axes."""
    with np.load(
        (
            rich_dir / "analysis" / "bcl_minimal_geometry_640traj" / "geometry.npz"
            if (rich_dir / "analysis" / "bcl_minimal_geometry_640traj" / "geometry.npz").exists()
            else rich_dir / "analysis" / "bcl_minimal_geometry" / "geometry.npz"
        )
    ) as data:
        bcl_states = data["cloud_states"].astype(float)
        bcl_codes = data["cloud_state_codes"].astype(int)
        bcl_centroids_3d = data["centroids"].astype(float)
    with np.load(
        base.preferred_geometry_path(rich_dir)
    ) as data:
        codes = data["sample_state_codes"].astype(int)
        early = data["cloud_pca_step_500"].astype(float)[..., :2]
        final = data["cloud_pca_final"].astype(float)[..., :2]
        components = data["pca_components"].astype(float)[:3]
        mean = data["pca_mean"].astype(float)
        early_centroids_3d = (
            data["hidden_centroids_step_500"].astype(float) - mean
        ) @ components.T
        explained = float(data["pca_explained_variance_ratio"][:2].sum())
    if not np.array_equal(bcl_codes, codes):
        raise ValueError("BCL and network panels must use matched trajectories")

    bcl = np.stack([-bcl_states[..., 2], bcl_states[..., 1]], axis=-1)
    bcl_centroids = np.stack(
        [-bcl_centroids_3d[:, 2], bcl_centroids_3d[:, 1]], axis=-1
    )
    fixed_3d = base.fixed_point_data(rich_dir)
    network_origin = (-mean) @ components.T
    _, network_mode_directions = base.output_coupled_eigenvector_data(rich_dir)

    def omitted_bit(centroids_3d: np.ndarray) -> tuple[int, float]:
        in_plane_fractions = []
        pc3_fractions = []
        for bit in range(3):
            positive = centroids_3d[
                [code for code in range(8) if code & (1 << bit)]
            ].mean(axis=0)
            negative = centroids_3d[
                [code for code in range(8) if not code & (1 << bit)]
            ].mean(axis=0)
            direction = positive - negative
            norm = max(float(np.linalg.norm(direction)), np.finfo(float).tiny)
            in_plane_fractions.append(float(np.linalg.norm(direction[:2]) / norm))
            pc3_fractions.append(float(abs(direction[2]) / norm))
        index = int(np.argmin(in_plane_fractions))
        return index, pc3_fractions[index]

    early_omitted, early_pc3_fraction = omitted_bit(early_centroids_3d)
    final_omitted, final_pc3_fraction = omitted_bit(fixed_3d)
    if early_omitted != 0 or final_omitted != 0:
        raise ValueError(
            "Expected PC1-PC2 to least represent the y100 direction; got "
            f"step500 bit {early_omitted}, final bit {final_omitted}"
        )

    selected_codes = np.asarray([0, 2, 4, 6], dtype=int)
    selected_mask = (codes & 1) == 0
    bcl_mask = (bcl_codes & 1) == 0
    bcl = bcl[bcl_mask]
    bcl_codes = bcl_codes[bcl_mask]
    early = early[selected_mask]
    final = final[selected_mask]
    codes = codes[selected_mask]
    bcl_centroids = bcl_centroids[selected_codes]
    early_centroids = early_centroids_3d[selected_codes, :2]
    fixed = fixed_3d[selected_codes, :2]

    _panel(
        axes[0], bcl, bcl_codes, bcl_centroids, selected_codes, np.zeros(2),
        stable_origin=True, fixed=False, x_label=r"$-z_{400}$", y_label=r"$z_{200}$",
        title="C1  Minimal BCL RNN", subtitle=r"omitted: $z_{100}$ · stable origin",
        mode_directions=np.asarray([[0.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]),
    )
    _panel(
        axes[1], early, codes, early_centroids, selected_codes, network_origin[:2],
        stable_origin=True, fixed=False, x_label="PC1", y_label="PC2",
        title="C2  Post-BCL network",
        subtitle=rf"$y_{{100}}$: {100 * early_pc3_fraction:.1f}% along PC3 · stable origin",
        mode_directions=network_mode_directions[:, :2],
    )
    _panel(
        axes[2], final, codes, fixed, selected_codes, network_origin[:2],
        stable_origin=False, fixed=True, x_label="PC1", y_label="PC2",
        title="C3  Final network",
        subtitle=rf"$y_{{100}}$: {100 * final_pc3_fraction:.1f}% along PC3 · unstable origin",
    )
    return {
        "explained": explained,
        "selected_codes": selected_codes,
        "n_points": int(len(codes)),
    }


def parse_args() -> argparse.Namespace:
    source_dir = Path(__file__).resolve().parent
    figure_dir = source_dir.parent
    repo_root = source_dir.parents[4]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rich-dir", type=Path, default=figure_dir / "data" / "rich_mse"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "output" / "pdf" / "figure3_panel_c_geometry_2d.pdf",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rich_dir = args.rich_dir.resolve()
    base.style()

    with np.load(
        (
            rich_dir / "analysis" / "bcl_minimal_geometry_640traj" / "geometry.npz"
            if (rich_dir / "analysis" / "bcl_minimal_geometry_640traj" / "geometry.npz").exists()
            else rich_dir / "analysis" / "bcl_minimal_geometry" / "geometry.npz"
        )
    ) as data:
        bcl_states = data["cloud_states"].astype(float)
        bcl_codes = data["cloud_state_codes"].astype(int)
        bcl_centroids_3d = data["centroids"].astype(float)
    with np.load(
        base.preferred_geometry_path(rich_dir)
    ) as data:
        codes = data["sample_state_codes"].astype(int)
        early = data["cloud_pca_step_500"].astype(float)[..., :2]
        final = data["cloud_pca_final"].astype(float)[..., :2]
        components = data["pca_components"].astype(float)[:3]
        mean = data["pca_mean"].astype(float)
        early_centroids_3d = (
            data["hidden_centroids_step_500"].astype(float) - mean
        ) @ components.T
        explained = float(data["pca_explained_variance_ratio"][:2].sum())
    if not np.array_equal(bcl_codes, codes):
        raise ValueError("BCL and network panels must use matched trajectories")

    # True invariant eigenplane of the diagonal BCL realization. PC1 is
    # anti-aligned with the longest-timescale state, hence the minus sign.
    bcl = np.stack([-bcl_states[..., 2], bcl_states[..., 1]], axis=-1)
    bcl_centroids = np.stack(
        [-bcl_centroids_3d[:, 2], bcl_centroids_3d[:, 1]], axis=-1
    )
    fixed_3d = base.fixed_point_data(rich_dir)
    network_origin = (-mean) @ components.T
    _, network_mode_directions = base.output_coupled_eigenvector_data(rich_dir)

    def omitted_bit(centroids_3d: np.ndarray) -> tuple[int, float]:
        in_plane_fractions = []
        pc3_fractions = []
        for bit in range(3):
            positive = centroids_3d[
                [code for code in range(8) if code & (1 << bit)]
            ].mean(axis=0)
            negative = centroids_3d[
                [code for code in range(8) if not code & (1 << bit)]
            ].mean(axis=0)
            direction = positive - negative
            norm = max(float(np.linalg.norm(direction)), np.finfo(float).tiny)
            in_plane_fractions.append(float(np.linalg.norm(direction[:2]) / norm))
            pc3_fractions.append(float(abs(direction[2]) / norm))
        index = int(np.argmin(in_plane_fractions))
        return index, pc3_fractions[index]

    early_omitted, early_pc3_fraction = omitted_bit(early_centroids_3d)
    final_omitted, final_pc3_fraction = omitted_bit(fixed_3d)
    if early_omitted != 0 or final_omitted != 0:
        raise ValueError(
            "Expected PC1-PC2 to least represent the y100 direction; got "
            f"step500 bit {early_omitted}, final bit {final_omitted}"
        )

    # Hold the omitted fast bit at y100=-1 and retain the four configurations
    # spanning y200 x y400. The same state subset is used in every panel.
    selected_codes = np.asarray([0, 2, 4, 6], dtype=int)
    selected_mask = (codes & 1) == 0
    bcl_mask = (bcl_codes & 1) == 0
    bcl = bcl[bcl_mask]
    bcl_codes = bcl_codes[bcl_mask]
    early = early[selected_mask]
    final = final[selected_mask]
    codes = codes[selected_mask]
    bcl_centroids = bcl_centroids[selected_codes]
    early_centroids = early_centroids_3d[selected_codes, :2]
    fixed = fixed_3d[selected_codes, :2]

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.15))
    fig.subplots_adjust(left=0.025, right=0.985, bottom=0.16, top=0.76, wspace=0.14)
    _panel(
        axes[0],
        bcl,
        bcl_codes,
        bcl_centroids,
        selected_codes,
        np.zeros(2),
        stable_origin=True,
        fixed=False,
        x_label=r"$-z_{400}$",
        y_label=r"$z_{200}$",
        title="C1  Minimal BCL RNN",
        subtitle=r"omitted: $z_{100}$ · stable origin",
        mode_directions=np.asarray([[0.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]),
    )
    _panel(
        axes[1],
        early,
        codes,
        early_centroids,
        selected_codes,
        network_origin[:2],
        stable_origin=True,
        fixed=False,
        x_label="PC1",
        y_label="PC2",
        title="C2  Post-BCL network",
        subtitle=rf"$y_{{100}}$: {100 * early_pc3_fraction:.1f}% along PC3 · stable origin",
        mode_directions=network_mode_directions[:, :2],
    )
    _panel(
        axes[2],
        final,
        codes,
        fixed,
        selected_codes,
        network_origin[:2],
        stable_origin=False,
        fixed=True,
        x_label="PC1",
        y_label="PC2",
        title="C3  Final network",
        subtitle=rf"$y_{{100}}$: {100 * final_pc3_fraction:.1f}% along PC3 · unstable origin",
    )

    n_trajectories, _ = base.geometry_sampling(rich_dir)
    fig.text(
        0.025,
        0.955,
        "C  Latent-state geometry — 2D view",
        ha="left",
        va="top",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.text(
        0.025,
        0.895,
        "slow-mode linear scaffold  →  PC1–PC2 network geometry  →  memory attractors",
        ha="left",
        va="top",
        fontsize=7.0,
        color=base.COLORS["gray"],
    )
    for left_axis, right_axis in zip(axes[:-1], axes[1:]):
        left_box, right_box = left_axis.get_position(), right_axis.get_position()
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
        0.245,
        0.105,
        r"memory state $(y_{100},y_{200},y_{400})$:",
        fontsize=6.2,
        color=base.COLORS["gray"],
        ha="right",
        va="center",
    )
    fig.legend(
        handles=[_state_legend_handles()[code] for code in selected_codes],
        loc="lower left",
        bbox_to_anchor=(0.25, 0.088),
        ncol=4,
        frameon=False,
        fontsize=6.2,
        handletextpad=0.25,
        columnspacing=0.85,
        borderaxespad=0,
    )
    fig.text(
        0.025,
        0.018,
        f"C2–C3: shared PC1–PC2 basis ({100 * explained:.1f}% pooled variance), independently scaled views. "
        f"{n_trajectories:,} matched inference sequences; points are the states with y100=-1. "
        "Bullseye: stable origin; red X: unstable origin.\n"
        "All panels omit the least represented fast-bit direction and show only the four y200 × y400 configurations.",
        ha="left",
        va="bottom",
        fontsize=5.8,
        color=base.COLORS["gray"],
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, facecolor="white", dpi=600)
    fig.savefig(args.output.with_suffix(".png"), facecolor="white", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
