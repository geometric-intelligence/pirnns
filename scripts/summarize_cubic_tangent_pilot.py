#!/usr/bin/env python3
"""Summarize the checkpoint-dense cubic tangent pilot across beta values."""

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


def first_step(records: list[dict], key: str, threshold: float) -> int | None:
    return next(
        (int(record["step"]) for record in records if record[key] >= threshold),
        None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    tags = [".25", ".5", "1", "2"]
    colors = ["#3B4CC0", "#2586AB", "#45A778", "#D66B36"]
    families = []
    for tag in tags:
        path = args.root / f"s1_beta{tag}" / "seed_0" / "tangent_analysis" / "tangent_escape_metrics.json"
        with path.open() as handle:
            records = json.load(handle)
        families.append((float(records[0]["beta"]), records))

    summary = []
    for beta, records in families:
        step100 = next(record for record in records if record["step"] == 100)
        plateau = [
            record
            for record in records
            if 50 <= record["step"] <= min(300, records[-1]["step"])
            and record["cubic_coefficient"] < 0.02
        ]
        curvatures = np.asarray([record["activation_third_rms"] for record in plateau])
        summary.append(
            {
                "beta": beta,
                "cubic_onset_step_a3_ge_0.02": first_step(
                    records, "cubic_coefficient", 0.02
                ),
                "cubic_escape_step_a3_ge_0.05": first_step(
                    records, "cubic_coefficient", 0.05
                ),
                "step100_cubic_tangent_rate_gd": step100["cubic_self_rate_gd"],
                "step100_activation_third_rms": step100["activation_third_rms"],
                "plateau_activation_third_relative_range": float(
                    (curvatures.max() - curvatures.min()) / curvatures.mean()
                ),
            }
        )
    betas = np.asarray([row["beta"] for row in summary])
    rates = np.asarray([row["step100_cubic_tangent_rate_gd"] for row in summary])
    onsets = np.asarray([row["cubic_onset_step_a3_ge_0.02"] for row in summary])
    rate_exponent = float(np.polyfit(np.log(betas), np.log(rates), 1)[0])
    onset_exponent = float(np.polyfit(np.log(betas), np.log(onsets), 1)[0])
    result = {
        "conditions": summary,
        "step100_tangent_rate_power_exponent_vs_beta": rate_exponent,
        "cubic_onset_power_exponent_vs_beta": onset_exponent,
        "log_rate_log_onset_correlation": float(
            np.corrcoef(np.log(rates), np.log(onsets))[0, 1]
        ),
        "notes": [
            "Single-seed checkpoint-dense pilot; event resolution is 50 optimizer steps.",
            "The a3>=0.02 onset avoids finite-validation loss-threshold bias.",
            "Power laws over four beta values are descriptive, not inferential.",
        ],
    }
    with (args.root / "pilot_summary.json").open("w") as handle:
        json.dump(result, handle, indent=2)

    figure, axes = plt.subplots(2, 2, figsize=(9.0, 6.4), constrained_layout=True)
    for (beta, records), color in zip(families, colors, strict=True):
        steps = np.asarray([record["step"] for record in records])
        plot_steps = steps + 1
        label = rf"$\beta={beta:g}$"
        axes[0, 0].plot(plot_steps, [r["cubic_coefficient"] for r in records], "o-", ms=3, color=color, label=label)
        axes[0, 1].semilogy(plot_steps, np.maximum([r["cubic_self_rate_gd"] for r in records], 1e-5), "o-", ms=3, color=color)
        base = next(r["activation_third_rms"] for r in records if r["step"] == 50)
        axes[1, 0].plot(plot_steps[1:], [r["activation_third_rms"] / base for r in records[1:]], "o-", ms=3, color=color)
    axes[0, 0].axhline(0.02, color="0.45", linestyle="--", linewidth=1)
    axes[0, 0].set_ylabel("Cubic coefficient $a_3$")
    axes[0, 0].legend(frameon=False)
    axes[0, 1].set_ylabel("Cubic tangent rate (gradient flow)")
    axes[1, 0].axhline(1.0, color="0.45", linestyle="--", linewidth=1)
    axes[1, 0].set_ylabel(r"Sampled $\phi'''$ RMS / step-50 value")
    axes[1, 1].loglog(betas, onsets, "o", color="#222222")
    fit = np.exp(np.polyval(np.polyfit(np.log(betas), np.log(onsets), 1), np.log(betas)))
    axes[1, 1].loglog(betas, fit, "--", color="#666666", label=rf"slope ${onset_exponent:.2f}$")
    axes[1, 1].set_xlabel(r"Activation parameter $\beta$")
    axes[1, 1].set_ylabel(r"First $a_3\geq0.02$ step")
    axes[1, 1].legend(frameon=False)
    for axis in axes.flat[:3]:
        axis.set_xscale("log")
        ticks = [1, 51, 101, 301, 1001]
        axis.set_xticks(ticks, ["0", "50", "100", "300", "1k"])
        axis.set_xlabel("Optimizer step")
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(args.root / "pilot_summary.png", dpi=200)
    plt.close(figure)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
