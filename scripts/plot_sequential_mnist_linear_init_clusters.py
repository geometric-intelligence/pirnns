#!/usr/bin/env python3
"""Compare linear initialization trajectories with matched nonlinear runs."""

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


OPTIMAL_LINEAR_LOSS = 0.03738672286272049
OPTIMAL_LINEAR_ACCURACY = 0.8658


MATCHES = {
    "linear_gaussian_g0p5_s0p03": ["gaussian_g0p5_s0p03_b0p25"],
    "linear_gaussian_g0p5_s0p1": ["gaussian_g0p5_s0p1_b0p25"],
    "linear_gaussian_g0p5_s0p3": ["gaussian_g0p5_s0p3_b0p25"],
    "linear_ortho_g0p85_s0p5": [
        "ortho_g0p85_s0p5_b0p15", "ortho_g0p85_s0p5_b0p2", "ortho_g0p85_s0p5_b0p3"
    ],
    "linear_ortho_g0p85_s1": [
        "ortho_g0p85_s1_b0p15", "ortho_g0p85_s1_b0p2", "ortho_g0p85_s1_b0p3"
    ],
    "linear_ortho_g0p85_s1p5": [
        "ortho_g0p85_s1p5_b0p15", "ortho_g0p85_s1p5_b0p2", "ortho_g0p85_s1p5_b0p3"
    ],
}

TITLES = {
    "linear_gaussian_g0p5_s0p03": "Gaussian  g=.5, s=.03",
    "linear_gaussian_g0p5_s0p1": "Gaussian  g=.5, s=.1",
    "linear_gaussian_g0p5_s0p3": "Gaussian  g=.5, s=.3",
    "linear_ortho_g0p85_s0p5": "Orthogonal  g=.85, s=.5",
    "linear_ortho_g0p85_s1": "Orthogonal  g=.85, s=1",
    "linear_ortho_g0p85_s1p5": "Orthogonal  g=.85, s=1.5",
}


def read_curve(run_dir: Path) -> dict:
    payload = json.loads((run_dir / "training_losses.json").read_text())
    latest = {
        int(step): (float(loss), float(accuracy))
        for step, loss, accuracy in zip(
            payload["steps"], payload["val_losses"], payload["val_accuracies"], strict=True
        )
    }
    steps = np.asarray(sorted(latest), dtype=int)
    return {
        "steps": steps,
        "loss": np.asarray([latest[step][0] for step in steps]),
        "accuracy": np.asarray([latest[step][1] for step in steps]),
    }


def nonlinear_label(name: str) -> str:
    beta = name.rsplit("_b", 1)[1].replace("p", ".")
    return f"nonlinear β={beta}"


def plot_metric(
    out_path: Path,
    linear: dict[str, dict],
    nonlinear: dict[str, dict],
    metric: str,
) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(11.2, 6.8), sharex=True)
    colors = ["#0072B2", "#009E73", "#E69F00"]
    for axis, linear_name in zip(axes.flat, MATCHES, strict=True):
        line = linear[linear_name]
        axis.plot(
            np.log10(line["steps"] + 1), line[metric], color="black", linewidth=2.4,
            label="linear RNN", zorder=5,
        )
        reference = (
            OPTIMAL_LINEAR_LOSS if metric == "loss" else OPTIMAL_LINEAR_ACCURACY
        )
        axis.axhline(
            reference,
            color="#CC79A7",
            linewidth=1.7,
            linestyle=(0, (6, 3)),
            label=(
                f"optimal linear ({reference:.4f})"
                if metric == "loss"
                else f"optimal linear ({reference:.3f})"
            ),
            zorder=4,
        )
        for color, nonlinear_name in zip(colors, MATCHES[linear_name]):
            candidate = nonlinear[nonlinear_name]
            axis.plot(
                np.log10(candidate["steps"] + 1), candidate[metric], color=color,
                linewidth=1.55, alpha=0.88, label=nonlinear_label(nonlinear_name),
            )
        axis.set_title(TITLES[linear_name], fontsize=10.5)
        axis.grid(axis="y", which="both", color="0.90", linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)
        if metric == "loss":
            axis.set_yscale("log")
        else:
            axis.set_ylim(0.0, 1.01)
        axis.legend(frameon=False, fontsize=7.5)

    tick_steps = np.asarray([0, 10, 50, 100, 500, 1000, 3000])
    for axis in axes[-1]:
        axis.set_xticks(np.log10(tick_steps + 1), [str(step) for step in tick_steps])
        axis.set_xlabel("optimizer step")
    axes[0, 0].set_ylabel("validation MSE" if metric == "loss" else "validation accuracy")
    axes[1, 0].set_ylabel("validation MSE" if metric == "loss" else "validation accuracy")
    figure.suptitle(
        "Linear versus matched nonlinear initialization: "
        + ("loss" if metric == "loss" else "accuracy")
    )
    figure.tight_layout()
    figure.savefig(out_path, dpi=220, bbox_inches="tight")
    figure.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--linear-dir", type=Path, required=True)
    parser.add_argument("--nonlinear-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    linear = {
        name: read_curve(args.linear_dir / name / "seed_0") for name in MATCHES
    }
    nonlinear = {
        name: read_curve(args.nonlinear_dir / name / "seed_0")
        for names in MATCHES.values() for name in names
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_metric(args.out_dir / "matched_linear_nonlinear_loss.png", linear, nonlinear, "loss")
    plot_metric(
        args.out_dir / "matched_linear_nonlinear_accuracy.png", linear, nonlinear, "accuracy"
    )

    windows = {"0_50": (0, 50), "50_200": (50, 200), "200_1000": (200, 1000)}
    comparisons = []
    for linear_name, nonlinear_names in MATCHES.items():
        reference = linear[linear_name]
        for nonlinear_name in nonlinear_names:
            candidate = nonlinear[nonlinear_name]
            row = {"linear": linear_name, "nonlinear": nonlinear_name}
            for window, (start, end) in windows.items():
                keep = (candidate["steps"] >= start) & (candidate["steps"] <= end)
                expected = np.interp(
                    candidate["steps"][keep], reference["steps"], reference["loss"]
                )
                row[f"loss_log10_mae_{window}"] = float(np.mean(np.abs(
                    np.log10(candidate["loss"][keep]) - np.log10(expected)
                )))
            comparisons.append(row)
    (args.out_dir / "matched_curve_similarity.json").write_text(
        json.dumps(comparisons, indent=2)
    )
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
