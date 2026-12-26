#!/usr/bin/env python3
"""Compare the original and expanded N=512 gain-sweep results."""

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

import matplotlib.pyplot as plt
import numpy as np


GAINS = (0.3, 0.5, 0.7, 0.9, 0.99)
TREND_COLORS = tuple(plt.get_cmap("viridis")(x) for x in (0.18, 0.38, 0.58, 0.78))
EXCEPTION_COLOR = "#CC79A7"


def load_run(path: Path) -> dict:
    return json.loads(path.read_text())


def load_runs(original: Path, extra: Path, gain: float) -> list[dict]:
    runs = [load_run(p) for p in sorted((original / "runs" / f"s1_g{gain}").glob("seed_*/training_losses.json"))]
    if gain in (0.9, 0.99):
        runs += [load_run(p) for p in sorted((extra / f"s1_g{gain}").glob("seed_*/training_losses.json"))]
    return runs


def common_arrays(runs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    mappings = [dict(zip(run["steps"], run["val_losses"])) for run in runs]
    steps = np.asarray(sorted(set.intersection(*(set(mapping) for mapping in mappings))), dtype=float)
    values = np.asarray([[mapping[int(step)] for step in steps] for mapping in mappings], dtype=float)
    return steps, values


def crossing_time(run: dict, threshold: float) -> float | None:
    for step, value in zip(run["steps"], run["val_losses"]):
        if value <= threshold:
            return float(step)
    return None


def summarize(all_runs: dict[float, list[dict]]) -> dict:
    result = {}
    for gain, runs in all_runs.items():
        steps, values = common_arrays(runs)
        final = values[:, -1]
        result[str(gain)] = {
            "n": len(runs),
            "common_final_step": int(steps[-1]),
            "validation_mse_at_common_final_step": {
                "mean": float(final.mean()),
                "sem": float(final.std(ddof=1) / np.sqrt(len(final))),
                "values": final.tolist(),
            },
            "first_crossing_step": {
                str(threshold): [crossing_time(run, threshold) for run in runs]
                for threshold in (0.6, 0.55, 0.5)
            },
        }
    return result


def style_axis(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=8, width=0.7, length=3)
    axis.grid(False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("extra", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()

    all_runs = {gain: load_runs(args.original, args.extra, gain) for gain in GAINS}
    colors = TREND_COLORS + (EXCEPTION_COLOR,)
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.15))

    for gain, color in zip(GAINS, colors):
        runs = all_runs[gain]
        steps, values = common_arrays(runs)
        mean = values.mean(axis=0)
        sem = values.std(axis=0, ddof=1) / np.sqrt(len(runs))
        special = gain == 0.99
        axes[0].fill_between(steps, mean - sem, mean + sem, color=color, alpha=0.14, linewidth=0)
        axes[0].plot(steps, mean, color=color, lw=1.6 if special else 1.25,
                     ls="--" if special else "-", label=rf"$g={gain}$ ($n={len(runs)}$)")

    for gain, color in ((0.9, TREND_COLORS[-1]), (0.99, EXCEPTION_COLOR)):
        runs = all_runs[gain]
        for run in runs:
            axes[1].plot(run["steps"], run["val_losses"], color=color, alpha=0.22, lw=0.75)
        steps, values = common_arrays(runs)
        mean = values.mean(axis=0)
        sem = values.std(axis=0, ddof=1) / np.sqrt(len(runs))
        axes[1].fill_between(steps, mean - sem, mean + sem, color=color, alpha=0.16, linewidth=0)
        axes[1].plot(steps, mean, color=color, lw=2.0, ls="--" if gain == 0.99 else "-",
                     label=rf"$g={gain}$ mean")

    axes[0].set_title("Expanded gain sweep", fontsize=10)
    axes[1].set_title(r"Near-marginal comparison ($n=5$ each)", fontsize=10)
    for axis in axes:
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(10, 4000)
        axis.set_ylim(0.45, 1.03)
        axis.set_xlabel("Optimization step", fontsize=9)
        axis.set_ylabel("Validation MSE", fontsize=9)
        axis.set_xticks([10, 100, 1000, 4000], labels=["10", "100", "1000", "4000"])
        axis.set_yticks([0.5, 0.6, 0.8, 1.0], labels=["0.5", "0.6", "0.8", "1.0"])
        axis.legend(frameon=False, fontsize=7, ncol=2 if axis is axes[0] else 1)
        style_axis(axis)

    fig.tight_layout(w_pad=2.4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summarize(all_runs), indent=2))
    print(args.output)
    print(args.summary)


if __name__ == "__main__":
    main()
