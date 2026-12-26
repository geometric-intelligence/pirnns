#!/usr/bin/env python3
"""Create a compact, analysis-ready bundle from completed Figure 2 runs."""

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
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.optimize import linear_sum_assignment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def jsonable(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    raise TypeError(type(value).__name__)


def compact_snapshot(
    path: Path, p_pulse: list[float], tag: str
) -> tuple[dict, dict]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    eigvals = np.asarray(blob["eigvals_eig"], dtype=np.complex128)
    eigvecs = np.asarray(blob["V"], dtype=np.complex128)
    readout = np.asarray(blob["W_out"], dtype=np.float64)
    input_map = (
        np.asarray(blob["alphas"], dtype=np.float64)[:, None]
        * np.asarray(blob["W_in"], dtype=np.float64)
    )
    output_factors = readout @ eigvecs
    input_factors = np.linalg.solve(eigvecs, input_map)
    residues = output_factors[:, :, None] * input_factors[None, :, :]
    matched_residues = np.stack(
        [residues[channel, :, channel] for channel in range(len(p_pulse))]
    )

    target_poles = 1.0 - np.asarray(p_pulse, dtype=np.float64)
    residue_strength = np.abs(matched_residues)
    residue_strength /= np.maximum(
        residue_strength.max(axis=1, keepdims=True), np.finfo(float).tiny
    )
    pole_distance = np.abs(target_poles[:, None] - eigvals[None, :])
    # Prefer poles that are both functionally coupled to the matching channel
    # and close to its analytic target. Hungarian assignment prevents two
    # channels from claiming the same eigenmode.
    assignment_cost = pole_distance / (0.05 + residue_strength)
    assigned_channels, assigned_modes = linear_sum_assignment(assignment_cost)
    selected = np.empty(len(p_pulse), dtype=np.int64)
    selected[assigned_channels] = assigned_modes
    selected_unique = np.unique(selected)
    bulk_mask = np.ones(eigvals.size, dtype=bool)
    if tag == "final":
        bulk_mask[selected_unique] = False
    slow_threshold = float(np.min(target_poles))
    mode_condition = np.linalg.norm(eigvecs, axis=0) * np.linalg.norm(
        np.linalg.inv(eigvecs), axis=1
    )

    task_modes = []
    for channel, mode_index in enumerate(selected):
        bulk_distances = np.abs(eigvals[bulk_mask] - eigvals[mode_index])
        task_modes.append(
            {
                "channel": channel,
                "target_pole": float(target_poles[channel]),
                "mode_index": int(mode_index),
                "eigenvalue": jsonable(eigvals[mode_index]),
                "pole_error": float(abs(eigvals[mode_index] - target_poles[channel])),
                "matched_residue_abs": float(abs(matched_residues[channel, mode_index])),
                "eigenvector_condition": float(mode_condition[mode_index]),
                "nearest_bulk_distance": float(np.min(bulk_distances)),
            }
        )

    unused_mask = bulk_mask & (eigvals.real >= slow_threshold)
    summary = {
        "source": str(path),
        "spectral_radius": float(np.max(np.abs(eigvals))),
        "max_real": float(np.max(eigvals.real)),
        "bulk_max_real_excluding_residue_modes": float(np.max(eigvals[bulk_mask].real)),
        "n_unused_modes_in_target_region": int(np.sum(unused_mask)),
        "unused_target_region_matched_residue_l1": [
            float(np.sum(np.abs(matched_residues[channel, unused_mask])))
            for channel in range(len(p_pulse))
        ],
        "task_modes": task_modes,
    }
    arrays = {
        "eigvals": eigvals,
        "output_factors": output_factors,
        "input_factors": input_factors,
        "matched_residues": matched_residues,
        "mode_condition": mode_condition,
        "selected_mode_indices": selected,
    }
    return summary, arrays


def main() -> None:
    args = parse_args()
    sweep_dir = args.sweep_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []

    for result_path in sorted(sweep_dir.glob("*/seed_*/job_result.yaml")):
        run_dir = result_path.parent
        result = yaml.safe_load(result_path.read_text())
        if (
            not result
            or result.get("completed_at") is None
            or result.get("skipped")
            or result.get("final_val_loss") is None
            or not (run_dir / "spectral_final.pt").exists()
        ):
            continue
        config = yaml.safe_load((run_dir / "run_config.yaml").read_text())
        final_model = run_dir / f"final_model_seed{config['seed']}.pth"
        if not final_model.exists():
            continue
        condition = run_dir.parent.name
        seed_name = run_dir.name
        destination = out_dir / "runs" / condition / seed_name
        destination.mkdir(parents=True, exist_ok=True)

        for name in (
            "run_config.yaml",
            "job_result.yaml",
            "training_losses.json",
            "spectral_stats_init.json",
            "spectral_stats_final.json",
            final_model.name,
        ):
            source = run_dir / name
            if source.exists():
                shutil.copy2(source, destination / name)

        snapshot_summaries = {}
        for tag in ("init", "final"):
            summary, arrays = compact_snapshot(
                run_dir / f"spectral_{tag}.pt", config["p_pulse"], tag
            )
            snapshot_summaries[tag] = summary
            np.savez_compressed(destination / f"spectral_{tag}_compact.npz", **arrays)
        (destination / "spectral_compact_summary.json").write_text(
            json.dumps(snapshot_summaries, indent=2, default=jsonable)
        )

        records.append(
            {
                "condition": condition,
                "seed": int(config["seed"]),
                "recurrent_gain": float(config["recurrent_gain"]),
                "wrec_init_scale": float(config.get("wrec_init_scale", 1.0)),
                "gain_scale_product": float(
                    config["recurrent_gain"] * config.get("wrec_init_scale", 1.0)
                ),
                "final_val_loss": float(result["final_val_loss"]),
                "final_score": (
                    None
                    if result.get("convergence", {}).get("final_score") is None
                    else float(result["convergence"]["final_score"])
                ),
                "relative_path": str(destination.relative_to(out_dir)),
                "spectral": snapshot_summaries,
            }
        )
        print(f"extracted {condition}/{seed_name}", flush=True)

    payload = {
        "source_sweep": str(sweep_dir),
        "n_completed_runs": len(records),
        "records": records,
    }
    (out_dir / "completed_runs_summary.json").write_text(
        json.dumps(payload, indent=2, default=jsonable)
    )
    print(f"saved {len(records)} completed runs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
