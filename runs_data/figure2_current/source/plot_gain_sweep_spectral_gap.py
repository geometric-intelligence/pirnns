#!/usr/bin/env python3
"""Aggregate and plot the Figure 2 recurrent-gain/spectral-gap sweep."""

from __future__ import annotations

# Resolve this checkout before any environment-installed package.
from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '__notebook__.py')).resolve()
_layout_root = next((p for p in _layout_file.parents if (p / 'pyproject.toml').is_file()), None)
if _layout_root is not None:
    _layout_sys.path.insert(0, str(_layout_root))
    _layout_sys.path.insert(0, str(_layout_root / 'src'))


import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
FIGURE_DIR = HERE.parent
DATA_DIR = FIGURE_DIR / "data" / "gain_sweep"
OUTPUT_DIR = FIGURE_DIR / "output"
WIENER_PER_CHANNEL = np.asarray(
    [0.4830113053, 0.4750158787, 0.4429742396], dtype=float
)
WIENER_MEAN = float(WIENER_PER_CHANNEL.mean())
THRESHOLD = 0.005


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty(values.size, dtype=float)
    index = 0
    while index < values.size:
        end = index + 1
        while end < values.size and values[order[end]] == values[order[index]]:
            end += 1
        ranks[order[index:end]] = 0.5 * (index + end - 1) + 1.0
        index = end
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def load_runs() -> tuple[list[dict], dict[tuple[float, int], dict]]:
    spectra = json.loads((DATA_DIR / "spectral_gaps.json").read_text())["runs"]
    spectral_by_run = {(float(row["gain"]), int(row["seed"])): row for row in spectra}
    runs = []
    for path in sorted(DATA_DIR.glob("g_*/seed_*/training_losses.json")):
        gain = float(path.parts[-3].split("_", 1)[1])
        seed = int(path.parts[-2].split("_", 1)[1])
        curve = json.loads(path.read_text())
        steps = np.asarray(curve["steps"], dtype=int)
        losses = np.asarray(curve["val_losses"], dtype=float)
        excess = losses - WIENER_MEAN
        hits = np.flatnonzero(excess <= THRESHOLD)
        gap_row = spectral_by_run[(gain, seed)]
        runs.append(
            {
                "gain": gain,
                "seed": seed,
                "steps": steps,
                "losses": losses,
                "excess": excess,
                "time_to_threshold": int(steps[hits[0]]) if hits.size else None,
                "final_loss": float(losses[-1]),
                "final_excess": float(excess[-1]),
                "minimum_loss": float(losses.min()),
                "minimum_step": int(steps[losses.argmin()]),
                "log_step_auc": float(
                    np.trapz(np.maximum(excess, 0.0), np.log(steps))
                ),
                "mean_initial_gap": float(gap_row["initial_mean_nearest_gap"]),
                "gap_by_task": np.asarray(
                    gap_row["initial_nearest_gap_by_task"], dtype=float
                ),
            }
        )
    return runs, spectral_by_run


def aggregate(runs: list[dict]) -> dict:
    gains = sorted({row["gain"] for row in runs})
    summaries = []
    for gain in gains:
        group = [row for row in runs if row["gain"] == gain]
        curves = np.stack([row["excess"] for row in group])
        summaries.append(
            {
                "gain": gain,
                "steps": group[0]["steps"].tolist(),
                "excess_q25": np.quantile(curves, 0.25, axis=0).tolist(),
                "excess_median": np.median(curves, axis=0).tolist(),
                "excess_q75": np.quantile(curves, 0.75, axis=0).tolist(),
                "gap_mean": float(np.mean([row["mean_initial_gap"] for row in group])),
                "gap_std": float(np.std([row["mean_initial_gap"] for row in group])),
                "gap_by_task_mean": np.mean(
                    np.stack([row["gap_by_task"] for row in group]), axis=0
                ).tolist(),
                "threshold_step_median": float(
                    np.median([row["time_to_threshold"] for row in group])
                ),
                "threshold_step_q25": float(
                    np.quantile([row["time_to_threshold"] for row in group], 0.25)
                ),
                "threshold_step_q75": float(
                    np.quantile([row["time_to_threshold"] for row in group], 0.75)
                ),
                "final_loss_mean": float(np.mean([row["final_loss"] for row in group])),
                "final_loss_std": float(np.std([row["final_loss"] for row in group])),
                "final_excess_median": float(np.median([row["final_excess"] for row in group])),
                "log_step_auc_median": float(np.median([row["log_step_auc"] for row in group])),
            }
        )

    gaps = np.asarray([row["mean_initial_gap"] for row in runs])
    times = np.asarray([row["time_to_threshold"] for row in runs], dtype=float)
    finals = np.asarray([row["final_loss"] for row in runs])
    aucs = np.asarray([row["log_step_auc"] for row in runs])
    return {
        "wiener_mean_validation_floor": WIENER_MEAN,
        "threshold_excess_mse": THRESHOLD,
        "n_seeds": 5,
        "gain_summaries": summaries,
        "run_metrics": [
            {
                key: value
                for key, value in row.items()
                if key not in {"steps", "losses", "excess", "gap_by_task"}
            }
            for row in runs
        ],
        "spearman_gap_vs_threshold_step": spearman(gaps, times),
        "spearman_gap_vs_final_loss": spearman(gaps, finals),
        "spearman_gap_vs_log_step_auc": spearman(gaps, aucs),
    }


def make_figure(runs: list[dict], summary: dict) -> None:
    import matplotlib.pyplot as plt
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes.flat
    gain_summaries = summary["gain_summaries"]
    gains = np.asarray([row["gain"] for row in gain_summaries])
    colors = plt.cm.YlOrRd(np.linspace(0.2, 0.9, gains.size))
    color_by_gain = dict(zip(gains, colors))

    for row, color in zip(gain_summaries, colors):
        steps = np.asarray(row["steps"])
        median = np.maximum(np.asarray(row["excess_median"]), 2e-5)
        low = np.maximum(np.asarray(row["excess_q25"]), 2e-5)
        high = np.maximum(np.asarray(row["excess_q75"]), 2e-5)
        ax_a.fill_between(steps, low, high, color=color, alpha=0.16, linewidth=0)
        ax_a.plot(steps, median, color=color, lw=1.7, label=f"g = {row['gain']:g}")
    ax_a.axhline(THRESHOLD, color="0.45", lw=0.8, ls="--")
    ax_a.set(xscale="log", yscale="log", xlabel="Optimization step", ylabel="Validation MSE − Wiener floor", title="A  Learning curves")
    ax_a.legend(frameon=False, ncol=2)

    task_times = [100, 200, 400]
    markers = ["o", "s", "^"]
    for task_index, (task_time, marker) in enumerate(zip(task_times, markers)):
        values = np.asarray([row["gap_by_task_mean"][task_index] for row in gain_summaries])
        ax_b.plot(gains, values, color="0.25", alpha=0.75, marker=marker, ms=4, lw=1, label=rf"$\tau={task_time}$")
    ax_b.set(xlabel="Recurrent gain, g", ylabel="Initial spectral gap", title="B  Task poles to initial spectrum")
    ax_b.legend(frameon=False)

    for row in runs:
        ax_c.scatter(row["mean_initial_gap"], row["time_to_threshold"], s=26, color=color_by_gain[row["gain"]], edgecolor="none", alpha=0.8)
        ax_d.scatter(row["mean_initial_gap"], 1e3 * row["final_excess"], s=26, color=color_by_gain[row["gain"]], edgecolor="none", alpha=0.8)
    med_gaps = np.asarray([row["gap_mean"] for row in gain_summaries])
    med_times = np.asarray([row["threshold_step_median"] for row in gain_summaries])
    med_final = 1e3 * np.asarray([row["final_excess_median"] for row in gain_summaries])
    ax_c.plot(med_gaps, med_times, color="0.25", lw=1, zorder=0)
    ax_d.plot(med_gaps, med_final, color="0.25", lw=1, zorder=0)
    ax_c.set(xlabel="Mean initial spectral gap", ylabel=rf"Steps to excess MSE $\leq {THRESHOLD:g}$", title="C  Smaller gap learns faster")
    ax_d.set(xlabel="Mean initial spectral gap", ylabel=r"Final excess MSE ($\times 10^{-3}$)", title="D  Smaller gap leaves larger residual error")

    for label, axis in zip("ABCD", axes.flat):
        axis.text(-0.16, 1.08, label, transform=axis.transAxes, fontweight="bold", fontsize=11, va="top")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "figure2_gain_spectral_gap_analysis.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "figure2_gain_spectral_gap_analysis.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    runs, _ = load_runs()
    summary = aggregate(runs)
    (DATA_DIR / "gain_sweep_summary.json").write_text(json.dumps(summary, indent=2))
    try:
        make_figure(runs, summary)
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        print("matplotlib unavailable; wrote summary data without static exports")
    print(DATA_DIR / "gain_sweep_summary.json")
    if (OUTPUT_DIR / "figure2_gain_spectral_gap_analysis.pdf").exists():
        print(OUTPUT_DIR / "figure2_gain_spectral_gap_analysis.pdf")


if __name__ == "__main__":
    main()
