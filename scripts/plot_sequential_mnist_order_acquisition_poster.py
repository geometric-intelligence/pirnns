#!/usr/bin/env python3
"""Create the poster plot for predictive-order acquisition on sequential MNIST."""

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
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter


_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_WORKSPACE_ROOT = _REPOSITORY_ROOT

DEFAULT_SUMMARY = _REPOSITORY_ROOT / (
    "runs/experiments/sequential_mnist_functional_order_benchmark/"
    "rnn_predictive_order_projection_summary.json"
)
DEFAULT_OUTPUT = _WORKSPACE_ROOT / (
    "figures/poster/sequential-mnist-order-acquisition"
)

# Okabe--Ito colors, matching the companion flip-flop poster figure.
ORDER_COLORS = ("#0072B2", "#009E73", "#D55E00", "#CC79A7")
GRID_COLOR = "#D9D9D9"
TEXT_COLOR = "#202020"
REFERENCE_COLOR = "#777777"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": TEXT_COLOR,
            "axes.linewidth": 1.1,
            "axes.labelcolor": TEXT_COLOR,
            "axes.labelsize": 14,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 12,
            "legend.fontsize": 12.5,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def pooled_order_trajectories(
    summary: dict, network: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    runs = summary["runs"].get(network, [])
    if not runs:
        raise ValueError(f"No runs found for network {network!r}")

    common_steps = sorted(set.intersection(*(set(run["steps"]) for run in runs)))
    values = []
    for run in runs:
        record_by_step = {
            record["step"]: record["order_acquisition_fraction"]
            for record in run["records"]
        }
        values.append([record_by_step[step] for step in common_steps])

    array = np.asarray(values, dtype=float)
    steps = np.asarray(common_steps, dtype=float)
    positive = steps > 0
    steps = steps[positive]
    array = array[:, positive, :]
    mean = np.nanmean(array, axis=0)
    if len(runs) > 1:
        sem = np.nanstd(array, axis=0, ddof=1) / np.sqrt(len(runs))
    else:
        sem = np.zeros_like(mean)
    return steps, mean, sem, len(runs)


def configure_log_x(axis: plt.Axes, steps: np.ndarray) -> None:
    preferred_ticks = np.asarray([500, 1000, 2000, 5000, 10000], dtype=float)
    ticks = preferred_ticks[
        (preferred_ticks >= steps.min()) & (preferred_ticks <= steps.max())
    ]
    if len(ticks) < 2:
        ticks = np.unique(np.asarray([steps.min(), steps.max()]))

    axis.set_xscale("log")
    # Leave multiplicative padding so the endpoint labels and curves are not
    # flush with the axes on the logarithmic scale.
    axis.set_xlim(steps.min() / 1.10, steps.max() * 1.10)
    axis.xaxis.set_major_locator(FixedLocator(ticks))
    axis.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{int(value):,}")
    )
    axis.xaxis.set_minor_formatter(NullFormatter())


def make_figure(
    summary_path: Path,
    output_stem: Path,
    network: str,
    log_y: bool = False,
) -> None:
    summary = json.loads(summary_path.read_text())
    steps, mean, sem, n_runs = pooled_order_trajectories(summary, network)
    configure_style()

    figure, axis = plt.subplots(figsize=(6.55, 4.65))
    for order_index in range(mean.shape[1]):
        color = ORDER_COLORS[order_index % len(ORDER_COLORS)]
        axis.fill_between(
            steps,
            mean[:, order_index] - sem[:, order_index],
            mean[:, order_index] + sem[:, order_index],
            color=color,
            alpha=0.16,
            linewidth=0,
        )
        axis.plot(
            steps,
            mean[:, order_index],
            color=color,
            linewidth=2.5,
            label=rf"$q={order_index + 1}$",
        )

    axis.axhline(
        1.0,
        color=REFERENCE_COLOR,
        linestyle=(0, (1.5, 2.5)),
        linewidth=1.2,
        zorder=0,
    )
    axis.text(
        0.985,
        1.0,
        "target",
        transform=axis.get_yaxis_transform(),
        color=REFERENCE_COLOR,
        fontsize=10,
        ha="right",
        va="bottom",
    )

    configure_log_x(axis, steps)
    if log_y:
        y_ticks = np.asarray([0.4, 0.5, 0.6, 0.8, 1.0])
        axis.set_yscale("log")
        axis.set_ylim(0.4, 1.055)
        axis.yaxis.set_major_locator(FixedLocator(y_ticks))
        axis.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value:.1f}")
        )
        axis.yaxis.set_minor_formatter(NullFormatter())
    else:
        axis.set_ylim(0.0, 1.055)
        axis.set_yticks(np.arange(0.0, 1.01, 0.2))
    axis.set_xlabel("Optimization step")
    axis.set_ylabel("Fraction of target order coordinate")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color=GRID_COLOR, linewidth=0.75, alpha=0.75)
    axis.tick_params(which="major", direction="out", length=5, width=1.0)
    axis.tick_params(
        which="minor",
        direction="out",
        length=2.8,
        width=0.75,
        color="#555555",
    )

    figure.suptitle(
        "Sequential MNIST learning dynamics",
        fontsize=17,
        fontweight="bold",
        y=0.975,
    )
    figure.text(
        0.5,
        0.912,
        rf"Rate-tanh RNN  $\cdot$  mean $\pm$ s.e.m. across {n_runs} seeds",
        ha="center",
        va="top",
        fontsize=11.5,
        color="#555555",
    )
    axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=mean.shape[1],
        frameon=False,
        handlelength=2.6,
        columnspacing=1.35,
        borderaxespad=0,
    )
    figure.subplots_adjust(left=0.18, right=0.975, bottom=0.17, top=0.76)

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), dpi=400, facecolor="white")
    figure.savefig(output_stem.with_suffix(".pdf"), facecolor="white")
    figure.savefig(output_stem.with_suffix(".svg"), facecolor="white")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--output-stem", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--network", default="tanh_rate")
    parser.add_argument("--log-y", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    make_figure(args.summary, args.output_stem, args.network, log_y=args.log_y)
    for suffix in (".svg", ".pdf", ".png"):
        print(args.output_stem.with_suffix(suffix).resolve())


if __name__ == "__main__":
    main()
