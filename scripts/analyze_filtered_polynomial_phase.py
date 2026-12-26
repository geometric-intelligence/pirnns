#!/usr/bin/env python3
"""Aggregate the filtered-cubic phase sweep into figure-ready CSV/JSON/PNG."""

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
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml


def first_persistent_crossing(steps, values, threshold, persistence=3):
    values = np.asarray(values, dtype=float)
    for index in range(max(0, len(values) - persistence + 1)):
        if np.all(values[index : index + persistence] >= threshold):
            return int(steps[index])
    return None


def read_run(run_dir: Path) -> dict | None:
    curve_path = run_dir / "training_losses.json"
    config_path = run_dir / "run_config.yaml"
    if not curve_path.exists() or not config_path.exists():
        return None
    curve = json.loads(curve_path.read_text())
    config = yaml.safe_load(config_path.read_text())
    recoveries = curve.get("val_component_recoveries", {})
    linear = recoveries.get("order_1", [])
    cubic = recoveries.get("order_3", [])
    steps = curve.get("steps", [])
    if not steps or len(linear) != len(steps) or len(cubic) != len(steps):
        return None
    spectral_path = run_dir / "spectral_trajectory.pt"
    radii = []
    unstable_step = None
    if spectral_path.exists():
        records = torch.load(spectral_path, map_location="cpu", weights_only=False)[
            "records"
        ]
        radii = [float(np.max(np.abs(row["eigvals_jacobian"]))) for row in records]
        unstable = [row for row, radius in zip(records, radii) if radius >= 1.0]
        unstable_step = int(unstable[0]["step"]) if unstable else None
    t_linear_50 = first_persistent_crossing(steps, linear, 0.5)
    t_linear_90 = first_persistent_crossing(steps, linear, 0.9)
    t_cubic_50 = first_persistent_crossing(steps, cubic, 0.5)
    return {
        "condition": run_dir.parent.name,
        "seed": int(config["seed"]),
        "init_scale": float(config["global_init_scale"]),
        "beta": float(config.get("activation_kwargs", {}).get("beta", 1.0)),
        "final_val_loss": float(curve["val_losses"][-1]),
        "final_val_r2": float(curve["val_accuracies"][-1]),
        "final_linear_recovery": float(linear[-1]),
        "final_cubic_recovery": float(cubic[-1]),
        "linear_50_step": t_linear_50,
        "linear_90_step": t_linear_90,
        "cubic_50_step": t_cubic_50,
        "linear_first": bool(
            t_linear_50 is not None
            and (t_cubic_50 is None or t_linear_50 < t_cubic_50)
        ),
        "linear_plateau_steps": (
            None
            if t_linear_90 is None or t_cubic_50 is None
            else int(t_cubic_50 - t_linear_90)
        ),
        "initial_spectral_radius": radii[0] if radii else None,
        "final_spectral_radius": radii[-1] if radii else None,
        "max_spectral_radius": max(radii) if radii else None,
        "first_unstable_step": unstable_step,
    }


def aggregate(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["init_scale"], row["beta"]), []).append(row)
    summaries = []
    metrics = (
        "final_val_loss",
        "final_val_r2",
        "final_linear_recovery",
        "final_cubic_recovery",
        "linear_plateau_steps",
        "initial_spectral_radius",
        "final_spectral_radius",
        "max_spectral_radius",
    )
    for (scale, beta), group in sorted(grouped.items()):
        summary = {
            "init_scale": scale,
            "beta": beta,
            "n": len(group),
            "linear_first_fraction": float(np.mean([r["linear_first"] for r in group])),
        }
        for metric in metrics:
            values = [r[metric] for r in group if r[metric] is not None]
            summary[f"{metric}_mean"] = float(np.mean(values)) if values else None
            summary[f"{metric}_sem"] = (
                float(np.std(values, ddof=1) / np.sqrt(len(values)))
                if len(values) > 1
                else None
            )
        summaries.append(summary)
    return summaries


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_phase(path, summaries):
    scales = sorted({row["init_scale"] for row in summaries})
    betas = sorted({row["beta"] for row in summaries})
    lookup = {(row["init_scale"], row["beta"]): row for row in summaries}
    panels = [
        ("final_val_loss_mean", "Final validation MSE"),
        ("linear_first_fraction", "Linear-first fraction"),
        ("linear_plateau_steps_mean", "Linear plateau (steps)"),
        ("max_spectral_radius_mean", "Maximum spectral radius"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), constrained_layout=True)
    for axis, (metric, title) in zip(axes, panels, strict=True):
        matrix = np.asarray(
            [[lookup.get((scale, beta), {}).get(metric, np.nan) for scale in scales]
             for beta in betas],
            dtype=float,
        )
        image = axis.imshow(matrix, origin="lower", aspect="auto")
        axis.set_title(title)
        axis.set_xticks(range(len(scales)), [f"{value:g}" for value in scales])
        axis.set_yticks(range(len(betas)), [f"{value:g}" for value in betas])
        axis.set_xlabel("initialization scale")
        axis.set_ylabel(r"$\beta$")
        fig.colorbar(image, ax=axis, fraction=0.046)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    sweep_dir = args.sweep_dir.resolve()
    out_dir = (args.out_dir or sweep_dir / "analysis").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [row for run in sweep_dir.glob("*/seed_*") if (row := read_run(run))]
    summaries = aggregate(rows)
    write_csv(out_dir / "runs.csv", rows)
    write_csv(out_dir / "conditions.csv", summaries)
    (out_dir / "summary.json").write_text(
        json.dumps({"runs": rows, "conditions": summaries}, indent=2)
    )
    if summaries:
        plot_phase(out_dir / "phase_diagram.png", summaries)
    print(f"analyzed {len(rows)} runs across {len(summaries)} conditions -> {out_dir}")


if __name__ == "__main__":
    main()
