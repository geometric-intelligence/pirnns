#!/usr/bin/env python3
"""Recompute the high-gain endpoint displacement analysis with five seeds."""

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
import numpy as np
from scipy.optimize import linear_sum_assignment


COLORS = ("#B8B8B8", "#4C78A8", "#7A5195")


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def complex_array(values: list[list[float]]) -> np.ndarray:
    return np.asarray([complex(*value) for value in values])


def remove_modes(eigenvalues: np.ndarray, modes: np.ndarray) -> np.ndarray:
    keep = np.ones(len(eigenvalues), dtype=bool)
    for mode in modes:
        available = np.flatnonzero(keep)
        keep[available[np.argmin(np.abs(eigenvalues[available] - mode))]] = False
    return eigenvalues[keep]


def endpoints(rows: list[dict], gain: float, seed: int) -> tuple[dict, dict]:
    selected = [row for row in rows if row["gain"] == gain and row["seed"] == seed]
    selected.sort(key=lambda row: row["step"])
    return selected[0], selected[-1]


def analyze(tracked_rows: list[dict], spectra: dict, targets: np.ndarray) -> tuple[list[dict], list[dict]]:
    bulk_rows, task_rows = [], []
    for seed in range(5):
        first, last = endpoints(tracked_rows, 0.99, seed)
        initial_modes = complex_array(first["matched"])
        final_modes = complex_array(last["matched"])
        initial_bulk = remove_modes(complex_array(spectra[f"0.99_{seed}"]["initial"]), initial_modes)
        final_bulk = remove_modes(complex_array(spectra[f"0.99_{seed}"]["final"]), final_modes)
        row_indices, column_indices = linear_sum_assignment(np.abs(initial_bulk[:, None] - final_bulk[None, :]))
        start = initial_bulk[row_indices]
        end = final_bulk[column_indices]
        d0 = np.min(np.abs(start[:, None] - targets[None, :]), axis=1)
        df = np.min(np.abs(end[:, None] - targets[None, :]), axis=1)
        threshold = np.quantile(d0, 0.05)
        for index, (z0, z1) in enumerate(zip(start, end)):
            bulk_rows.append({
                "seed": seed,
                "near": bool(d0[index] <= threshold),
                "z0": z0,
                "z1": z1,
                "radial": float(df[index] - d0[index]),
            })
        for tau, z0, z1, target in zip((100, 200, 400), initial_modes, final_modes, targets):
            task_rows.append({
                "seed": seed,
                "tau": tau,
                "z0": z0,
                "z1": z1,
                "radial": float(abs(z1 - target) - abs(z0 - target)),
            })
    return bulk_rows, task_rows


def summary(bulk: list[dict], task: list[dict]) -> dict:
    groups = {
        "remaining_bulk": [row for row in bulk if not row["near"]],
        "nearest_5pct_bulk": [row for row in bulk if row["near"]],
        "task_modes": task,
    }
    result = {}
    for name, rows in groups.items():
        values = np.asarray([row["radial"] for row in rows])
        seed_medians = [float(np.median([row["radial"] for row in rows if row["seed"] == seed])) for seed in range(5)]
        result[name] = {
            "n_modes": int(len(values)),
            "pooled_median": float(np.median(values)),
            "pooled_iqr": [float(x) for x in np.quantile(values, [0.25, 0.75])],
            "fraction_moving_away": float(np.mean(values > 0)),
            "seed_medians": seed_medians,
            "median_of_seed_medians": float(np.median(seed_medians)),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("original_root", type=Path)
    parser.add_argument("extra_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    original_tracked = load(args.original_root / "spectral_clearance_tracked.json")
    extra_tracked = load(args.extra_root / "n512_extra_spectral_clearance_tracked.json")
    tracked_rows = original_tracked["rows"] + extra_tracked["rows"]
    spectra = load(args.original_root / "highg_endpoint_spectra_all_seeds.json")
    spectra.update(load(args.extra_root / "n512_extra_highg_endpoint_spectra.json"))
    targets = complex_array(original_tracked["targets"])
    bulk, task = analyze(tracked_rows, spectra, targets)
    groups = [
        ("Remaining\nbulk", [row for row in bulk if not row["near"]]),
        ("Nearest 5%\nof bulk", [row for row in bulk if row["near"]]),
        ("Task\nmodes", task),
    ]

    rng = np.random.default_rng(12)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1.25, 1]})
    max_abs = 1.08 * max(abs(row["radial"]) for _, rows in groups for row in rows)
    for index, ((label, rows), color) in enumerate(zip(groups, COLORS)):
        values = np.asarray([row["radial"] for row in rows])
        shown = rows if index == 2 else [row for row in rows if rng.random() < (0.12 if index == 0 else 1.0)]
        jitter = rng.uniform(-0.18, 0.18, len(shown))
        axes[0].scatter(index + jitter, [row["radial"] for row in shown], s=7 if index < 2 else 18,
                        color=color, alpha=0.22 if index < 2 else 0.85, linewidths=0)
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        axes[0].vlines(index, q1, q3, color="#222222", lw=3.0, zorder=5)
        axes[0].hlines(median, index - 0.16, index + 0.16, color="#222222", lw=1.4, zorder=6)

        seed_medians = np.asarray([np.median([row["radial"] for row in rows if row["seed"] == seed]) for seed in range(5)])
        axes[1].scatter(np.full(5, index) + rng.uniform(-0.07, 0.07, 5), seed_medians,
                        s=32, color=color, edgecolor="white", linewidth=0.6, zorder=4)
        axes[1].hlines(np.median(seed_medians), index - 0.18, index + 0.18, color="#222222", lw=1.8, zorder=5)

    for axis in axes:
        axis.axhline(0, color="#777777", lw=0.7, ls="--")
        axis.set_xlim(-0.48, 2.48)
        axis.set_ylim(-max_abs, max_abs)
        axis.set_xticks(range(3), [group[0] for group in groups])
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8)
        axis.set_ylabel("Change in distance to nearest task pole", fontsize=8.5)
    axes[0].set_title("Mode-level distributions (5 seeds)", fontsize=10)
    axes[1].set_title("Network-level medians ($n=5$)", fontsize=10)
    fig.tight_layout(w_pad=2.2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

    summary_path = args.extra_root / "expanded_spectral_displacement_summary.json"
    summary_path.write_text(json.dumps(summary(bulk, task), indent=2))
    print(args.output)
    print(summary_path)


if __name__ == "__main__":
    main()
