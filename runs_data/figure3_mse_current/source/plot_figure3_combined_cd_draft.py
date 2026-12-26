#!/usr/bin/env python3
"""Draft a clearer combined Figure 3 C/D panel from existing summaries.

The upper and lower rows deliberately retain their separate provenance:

* upper: dense functional-order checkpoint runs;
* lower: independent functional-linearity checkpoint runs.

Both sets use the same one-bit task/model family, but they are not
pointwise-matched trajectories.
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

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GRAY = "#666666"
LIGHT_GRAY = "#D9D9D9"


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _selected_runs(summary: dict, p_pulse: float = 0.05) -> list[dict]:
    runs = [
        run
        for run in summary["runs"]
        if np.isclose(float(run.get("p_pulse", p_pulse)), p_pulse)
    ]
    if not runs:
        raise ValueError(f"No runs found for p_pulse={p_pulse}")
    return sorted(runs, key=lambda run: int(run["seed"]))


def _common_series(runs: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    common_steps = set(int(record["step"]) for record in runs[0]["records"])
    for run in runs[1:]:
        common_steps &= {int(record["step"]) for record in run["records"]}
    steps = np.asarray(sorted(common_steps), dtype=float)
    if steps.size == 0:
        raise ValueError(f"No common checkpoints for {key}")

    values = []
    for run in runs:
        by_step = {int(record["step"]): float(record[key]) for record in run["records"]}
        values.append([by_step[int(step)] for step in steps])
    return steps, np.asarray(values, dtype=float)


def _first_threshold_step(run: dict, key: str, threshold: float) -> float:
    for record in sorted(run["records"], key=lambda item: int(item["step"])):
        if float(record[key]) >= threshold:
            return float(record["step"])
    return np.nan


def _first_sustained_threshold_step(run: dict, key: str, threshold: float) -> float:
    records = sorted(run["records"], key=lambda item: int(item["step"]))
    values = np.asarray([float(record[key]) for record in records])
    steps = np.asarray([float(record["step"]) for record in records])
    for index in range(values.size):
        if np.all(values[index:] >= threshold):
            return steps[index]
    return np.nan


def _range_label(values: np.ndarray) -> str:
    finite = values[np.isfinite(values)].astype(int)
    if finite.size == 0:
        return "not reached"
    if finite.min() == finite.max():
        return f"step {finite.min()}"
    return f"steps {finite.min()}-{finite.max()}"


def _draw_seed_traces(
    ax: plt.Axes,
    steps: np.ndarray,
    values: np.ndarray,
    *,
    color: str,
    alpha: float = 0.18,
) -> None:
    for seed_values in values:
        ax.plot(steps, seed_values, color=color, lw=0.85, alpha=alpha, zorder=1)


def _draw_median_and_range(
    ax: plt.Axes,
    steps: np.ndarray,
    values: np.ndarray,
    *,
    color: str,
    label: str,
    lw: float = 2.25,
) -> None:
    median = np.median(values, axis=0)
    lower = np.min(values, axis=0)
    upper = np.max(values, axis=0)
    ax.fill_between(steps, lower, upper, color=color, alpha=0.09, linewidth=0, zorder=1)
    ax.plot(steps, median, color=color, lw=lw, label=label, zorder=3)


def _event_band(
    ax: plt.Axes,
    events: np.ndarray,
    *,
    color: str,
    linestyle: str = "--",
) -> None:
    events = events[np.isfinite(events)]
    if events.size == 0:
        return
    low = float(events.min())
    high = float(events.max())
    if high > low:
        ax.axvspan(low, high, color=color, alpha=0.07, lw=0, zorder=0)
    ax.axvline(float(np.median(events)), color=color, lw=1.05, ls=linestyle, alpha=0.85, zorder=2)


def build_figure(dense_path: Path, linearity_path: Path, output_path: Path) -> None:
    dense_runs = _selected_runs(_load_json(dense_path))
    linearity_runs = _selected_runs(_load_json(linearity_path))

    dense_steps, wiener_acq = _common_series(dense_runs, "wiener_component_acquisition")
    dense_steps_h, higher_acq = _common_series(dense_runs, "higher_order_energy_acquisition")
    if not np.array_equal(dense_steps, dense_steps_h):
        raise ValueError("Dense acquisition series do not share checkpoints")

    linear_steps, bla_distance = _common_series(linearity_runs, "bla_to_wiener_distance")
    linear_steps_o, origin_distance = _common_series(
        linearity_runs, "origin_to_wiener_distance"
    )
    if not np.array_equal(linear_steps, linear_steps_o):
        raise ValueError("Linearity series do not share checkpoints")

    wiener_90 = np.asarray(
        [_first_threshold_step(run, "wiener_component_acquisition", 0.90) for run in dense_runs]
    )
    higher_90 = np.asarray(
        [_first_threshold_step(run, "higher_order_energy_acquisition", 0.90) for run in dense_runs]
    )
    dense_rho_cross = np.asarray(
        [_first_threshold_step(run, "spectral_radius", 1.0) for run in dense_runs]
    )
    sustained_rho_cross = np.asarray(
        [
            _first_sustained_threshold_step(run, "spectral_radius", 1.0)
            for run in linearity_runs
        ]
    )

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.titlesize": 9.4,
            "axes.labelsize": 8.7,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.7,
            "axes.linewidth": 0.8,
            "lines.solid_capstyle": "round",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        figsize=(7.45, 5.65),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.14], "hspace": 0.21},
    )
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.180, top=0.805)
    fig.suptitle(
        "A task-aligned linear component is learned early\n"
        "and persists through nonlinear reorganization",
        x=0.115,
        y=0.982,
        ha="left",
        va="top",
        fontsize=10.8,
        fontweight="bold",
    )

    # Upper row: explain Panel C directly in terms of target-component recovery.
    _draw_seed_traces(ax_top, dense_steps, wiener_acq, color=BLUE)
    _draw_seed_traces(ax_top, dense_steps, higher_acq, color=ORANGE)
    _draw_median_and_range(
        ax_top,
        dense_steps,
        wiener_acq,
        color=BLUE,
        label="Linear (Wiener) target component",
    )
    _draw_median_and_range(
        ax_top,
        dense_steps,
        higher_acq,
        color=ORANGE,
        label="Higher-order target component",
    )
    _event_band(ax_top, wiener_90, color=BLUE)
    _event_band(ax_top, dense_rho_cross, color=GRAY, linestyle=":")
    _event_band(ax_top, higher_90, color=ORANGE)
    ax_top.axhline(0.90, color="#9A9A9A", lw=0.8, ls=(0, (2.0, 2.0)), zorder=0)
    ax_top.text(
        0.995,
        0.90,
        "90%",
        transform=ax_top.get_yaxis_transform(),
        ha="right",
        va="bottom",
        color="#777777",
        fontsize=7.0,
    )
    ax_top.set_ylim(-0.055, 1.48)
    ax_top.set_ylabel("Normalized component acquisition\n(1 = target level)")
    ax_top.set_title(
        "C1  Order-resolved functional acquisition",
        loc="left",
        pad=24,
        fontweight="bold",
    )
    ax_top.text(
        0.00,
        1.025,
        f"90% linear\n{_range_label(wiener_90)}",
        transform=ax_top.transAxes,
        ha="left",
        va="bottom",
        color=BLUE,
        fontsize=7.4,
        fontweight="bold",
    )
    ax_top.text(
        0.34,
        1.025,
        "origin tangent " + r"$\rho(J_0)\geq1$" + f"\n{_range_label(dense_rho_cross)}",
        transform=ax_top.transAxes,
        ha="left",
        va="bottom",
        color=GRAY,
        fontsize=7.4,
        fontweight="bold",
    )
    ax_top.text(
        0.67,
        1.025,
        f"90% higher order\n{_range_label(higher_90)}",
        transform=ax_top.transAxes,
        ha="left",
        va="bottom",
        color=ORANGE,
        fontsize=7.4,
        fontweight="bold",
    )
    ax_top.legend(
        loc="lower right",
        frameon=True,
        framealpha=0.95,
        edgecolor=LIGHT_GRAY,
        borderpad=0.55,
        handlelength=2.2,
    )

    # Lower row: contrast the behavioral linear projection with the local tangent.
    _draw_seed_traces(ax_bottom, linear_steps, bla_distance, color=GREEN, alpha=0.22)
    _draw_seed_traces(ax_bottom, linear_steps, origin_distance, color=PURPLE, alpha=0.22)
    _draw_median_and_range(
        ax_bottom,
        linear_steps,
        bla_distance,
        color=GREEN,
        label="Behavioral BLA (fit input-output map)",
    )
    _draw_median_and_range(
        ax_bottom,
        linear_steps,
        origin_distance,
        color=PURPLE,
        label="Origin tangent (linearize at h=0)",
    )
    ax_bottom.axhline(1.0, color="#777777", lw=0.85, ls=(0, (2.0, 2.0)), zorder=0)
    ax_bottom.text(
        1500,
        1.15,
        "zero-filter error",
        color="#777777",
        fontsize=7.0,
        va="bottom",
        ha="right",
    )
    finite_sustained = sustained_rho_cross[np.isfinite(sustained_rho_cross)]
    if finite_sustained.size:
        event_step = float(np.median(finite_sustained))
        ax_bottom.axvline(event_step, color=GRAY, lw=1.05, ls=":", alpha=0.9, zorder=2)
        ax_bottom.text(
            event_step * 1.075,
            2.5e3,
            r"sustained $\rho(J_0)\geq1$" + f"\n{_range_label(sustained_rho_cross)}",
            color=GRAY,
            fontsize=7.3,
            ha="left",
            va="top",
            fontweight="bold",
        )
    ax_bottom.set_yscale("log")
    ax_bottom.set_ylim(2.0e-3, 3.5e3)
    ax_bottom.set_ylabel("Relative filter error to\ntask Wiener predictor")
    ax_bottom.set_xlabel("Optimization step")
    ax_bottom.set_title(
        "C2  Behavioral linear projection versus the local origin tangent",
        loc="left",
        pad=7,
        fontweight="bold",
    )
    ax_bottom.legend(
        loc="center left",
        bbox_to_anchor=(0.01, 0.55),
        frameon=True,
        framealpha=0.95,
        edgecolor=LIGHT_GRAY,
        borderpad=0.55,
        handlelength=2.2,
    )

    for ax in (ax_top, ax_bottom):
        ax.set_xscale("log")
        ax.set_xlim(1, 1700)
        ax.grid(axis="y", color="#E8E8E8", lw=0.65, zorder=-1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(which="both", direction="out", length=2.8, width=0.7)
    ax_bottom.set_xticks([1, 3, 10, 30, 100, 300, 1000])
    ax_bottom.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_bottom.get_xaxis().set_minor_formatter(mpl.ticker.NullFormatter())

    fig.text(
        0.115,
        0.030,
        "Lines: median; shading: seed range; faint traces: individual seeds (n=3).\n"
        "Top/bottom: independent checkpoint runs; same MSE-trained one-bit task/model family.\n"
        "p_pulse=0.05. Trajectories are not pointwise matched.",
        ha="left",
        va="bottom",
        fontsize=6.6,
        color="#555555",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor="white")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    source_dir = Path(__file__).resolve().parent
    figure_dir = source_dir.parent
    repo_root = source_dir.parents[4]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dense-summary",
        type=Path,
        default=figure_dir
        / "data"
        / "functional_order_dense"
        / "dense_functional_acquisition_summary.json",
    )
    parser.add_argument(
        "--linearity-summary",
        type=Path,
        default=figure_dir / "data" / "functional_order" / "unified_linearity_summary.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "output" / "pdf" / "figure3_combined_cd_draft_v1.pdf",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_figure(args.dense_summary, args.linearity_summary, args.output)
