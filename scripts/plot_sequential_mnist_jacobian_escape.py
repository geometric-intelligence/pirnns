#!/usr/bin/env python3
"""Relate nonlinear escape from the linear threshold to origin stability."""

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
import torch


OPTIMAL_LINEAR_MSE = 0.03738672286272049

RUNS = {
    "ortho_g0p85_s1_b0p15_jacobian": (0.15, "#0072B2"),
    "ortho_g0p85_s1_b0p2_jacobian": (0.20, "#009E73"),
    "ortho_g0p85_s1_b0p3_jacobian": (0.30, "#E69F00"),
}


def loss_curve(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    payload = json.loads((run_dir / "training_losses.json").read_text())
    latest = {
        int(step): float(loss)
        for step, loss in zip(payload["steps"], payload["val_losses"], strict=True)
    }
    steps = np.asarray(sorted(latest), dtype=int)
    return steps, np.asarray([latest[step] for step in steps])


def radius_curve(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    payload = torch.load(
        run_dir / "spectral_trajectory.pt", map_location="cpu", weights_only=False
    )
    # The dense validation schedule is implemented in three Trainer stages.
    # Each later stage emits an ``init`` record with local step zero even
    # though its parameters come from step 200 or 1000.  Excluding those
    # restart markers preserves the cumulative validation-step timeline.
    latest = {
        int(record["step"]): float(np.max(np.abs(record["eigvals_jacobian"])))
        for record in payload["records"]
        if record["tag"] != "init"
    }
    steps = np.asarray(sorted(latest), dtype=int)
    return steps, np.asarray([latest[step] for step in steps])


def first_step(steps: np.ndarray, values: np.ndarray, predicate) -> int | None:
    matches = np.flatnonzero(predicate(values))
    return int(steps[matches[0]]) if len(matches) else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    figure, (loss_axis, radius_axis) = plt.subplots(
        2, 1, figsize=(9.0, 7.4), sharex=True, gridspec_kw={"hspace": 0.08}
    )
    summaries = []
    for name, (beta, color) in RUNS.items():
        run_dir = args.run_dir / name / "seed_0"
        loss_steps, losses = loss_curve(run_dir)
        radius_steps, radii = radius_curve(run_dir)
        escape_step = first_step(
            loss_steps, losses, lambda values: values < OPTIMAL_LINEAR_MSE
        )
        unstable_step = first_step(radius_steps, radii, lambda values: values >= 1.0)

        x_loss = np.log10(loss_steps + 1)
        x_radius = np.log10(radius_steps + 1)
        loss_axis.plot(x_loss, losses, color=color, linewidth=2.0, label=fr"$\beta={beta:g}$")
        radius_axis.plot(x_radius, radii, color=color, linewidth=2.0)
        if escape_step is not None:
            escape_x = np.log10(escape_step + 1)
            loss_axis.scatter(
                [escape_x], [np.interp(escape_step, loss_steps, losses)],
                color=color, edgecolor="white", linewidth=0.8, s=46, zorder=7,
            )
            radius_axis.axvline(
                escape_x, color=color, linestyle=(0, (2, 3)), linewidth=1.0, alpha=0.65
            )
        if unstable_step is not None:
            unstable_x = np.log10(unstable_step + 1)
            radius_axis.scatter(
                [unstable_x], [np.interp(unstable_step, radius_steps, radii)],
                marker="X", color=color, edgecolor="white", linewidth=0.7,
                s=58, zorder=7,
            )

        summaries.append(
            {
                "beta": beta,
                "initial_origin_spectral_radius": float(radii[0]),
                "final_origin_spectral_radius": float(radii[-1]),
                "maximum_origin_spectral_radius": float(radii.max()),
                "optimal_linear_mse_crossing_step": escape_step,
                "origin_instability_crossing_step": unstable_step,
                "radius_at_loss_crossing": (
                    float(np.interp(escape_step, radius_steps, radii))
                    if escape_step is not None else None
                ),
            }
        )

    loss_axis.axhline(
        OPTIMAL_LINEAR_MSE, color="#CC79A7", linewidth=1.8,
        linestyle=(0, (6, 3)), label=f"optimal linear MSE ({OPTIMAL_LINEAR_MSE:.4f})",
    )
    radius_axis.axhline(
        1.0, color="0.2", linewidth=1.5, linestyle=(0, (6, 3)),
        label=r"stability boundary $\rho(J_0)=1$",
    )
    loss_axis.set_yscale("log")
    loss_axis.set_ylabel("validation MSE")
    radius_axis.set_ylabel(r"origin spectral radius $\rho(J_0)$")
    radius_axis.set_xlabel("optimizer step")
    tick_steps = np.asarray([0, 10, 50, 100, 200, 500, 1000, 3000])
    radius_axis.set_xticks(np.log10(tick_steps + 1), [str(step) for step in tick_steps])
    for axis in (loss_axis, radius_axis):
        axis.grid(axis="y", which="both", color="0.90", linewidth=0.65)
        axis.spines[["top", "right"]].set_visible(False)
    loss_axis.legend(frameon=False, ncol=2, fontsize=9)
    radius_axis.legend(frameon=False, fontsize=9)
    figure.suptitle(
        r"Sequential MNIST: nonlinear escape versus origin stability "
        r"(orthogonal, $g=.85$, $s=1$)"
    )
    output = args.out_dir / "loss_and_origin_jacobian_stability.png"
    figure.savefig(output, dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)

    summary_path = args.out_dir / "jacobian_escape_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2))
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
