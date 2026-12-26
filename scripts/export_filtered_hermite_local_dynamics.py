#!/usr/bin/env python3
"""Export compact JSON summaries from saved local-dynamics trajectories."""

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
import math
from pathlib import Path

import numpy as np
import torch
import yaml


def _run_dirs(sweep_dirs: list[Path]) -> list[Path]:
    output = []
    for sweep_dir in sweep_dirs:
        output.extend(path.parent for path in sweep_dir.glob("*/seed_*/run_config.yaml"))
    return sorted(set(output))


def _finite_or_none(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _spectrum_metrics(record: dict, prefix: str) -> dict:
    values = record.get(f"{prefix}_eigvals")
    if values is None:
        return {
            f"{prefix}_spectral_radius": _finite_or_none(
                record.get(f"{prefix}_spectral_radius")
            ),
            f"{prefix}_unstable_modes": None,
        }
    modulus = np.abs(np.asarray(values))
    finite = modulus[np.isfinite(modulus)]
    return {
        f"{prefix}_spectral_radius": (
            float(finite.max()) if finite.size else None
        ),
        f"{prefix}_unstable_modes": (
            int(np.sum(finite >= 1.0)) if finite.size else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dirs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--origin-fixed-tolerance", type=float, default=1e-6)
    args = parser.parse_args()

    runs = []
    records = []
    for run_dir in _run_dirs(args.sweep_dirs):
        config = yaml.safe_load((run_dir / "run_config.yaml").read_text())
        condition = run_dir.parent.name
        seed = int(config["seed"])
        trajectory_path = run_dir / "local_dynamics_trajectory.pt"
        job_result_path = run_dir / "job_result.yaml"
        successful = job_result_path.is_file()
        if not trajectory_path.is_file():
            runs.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "successful": successful,
                    "n_records": 0,
                }
            )
            continue
        trajectory = torch.load(
            trajectory_path, map_location="cpu", weights_only=False
        )
        raw_records = trajectory.get("records", [])
        runs.append(
            {
                "condition": condition,
                "seed": seed,
                "successful": successful,
                "n_records": len(raw_records),
            }
        )
        for raw in raw_records:
            origin_residual = _finite_or_none(raw.get("origin_residual_l2"))
            result = {
                "condition": condition,
                "seed": seed,
                "successful": successful,
                "tag": raw.get("tag"),
                "step": int(raw.get("step", 0)),
                "origin_residual_l2": origin_residual,
                "origin_is_fixed": (
                    origin_residual is not None
                    and origin_residual <= args.origin_fixed_tolerance
                ),
                "fixed_point_converged": bool(
                    raw.get("fixed_point_converged", False)
                ),
                "fixed_point_residual_l2": _finite_or_none(
                    raw.get("fixed_point_residual_l2")
                ),
                "fixed_point_iteration_residual_l2": _finite_or_none(
                    raw.get("fixed_point_iteration_residual_l2")
                ),
                "fixed_point_iterations": (
                    int(raw["fixed_point_iterations"])
                    if raw.get("fixed_point_iterations") is not None
                    else None
                ),
            }
            result.update(_spectrum_metrics(raw, "origin"))
            result.update(_spectrum_metrics(raw, "fixed_point"))
            records.append(result)

    output = {
        "definition": {
            "origin_fixed_tolerance": args.origin_fixed_tolerance,
            "stability_boundary": 1.0,
            "note": (
                "The Jacobian at the origin is a stability diagnostic only when "
                "origin_is_fixed is true."
            ),
        },
        "runs": runs,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
