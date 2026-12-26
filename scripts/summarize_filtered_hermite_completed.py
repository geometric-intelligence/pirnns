#!/usr/bin/env python3
"""Build a host-independent summary of completed filtered-Hermite sweeps.

The summary keeps numerical failures separate from performance estimates.  A
run is successful only when it produced ``job_result.yaml``, reached the
configured maximum step, and ended with finite validation metrics.  Channel
performance is then summarized over successful seeds, while failure counts are
reported for every condition.

For acquisition curves, the four pole channels at a fixed Hermite order are
first averaged within a seed.  Means and standard errors are then taken across
seeds, so poles are not treated as independent replicates.
"""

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
from statistics import mean, median, stdev
from typing import Optional, Tuple

import yaml


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _mean_std(values: list[float]) -> Tuple[Optional[float], Optional[float]]:
    finite = [float(value) for value in values if _finite(value)]
    if not finite:
        return None, None
    return mean(finite), stdev(finite) if len(finite) > 1 else 0.0


def _sem(values: list[float]) -> Optional[float]:
    _, spread = _mean_std(values)
    if spread is None:
        return None
    return spread / math.sqrt(len([value for value in values if _finite(value)]))


def _acquisition_step(
    steps: list[int], values: list[float], threshold: float, consecutive: int
) -> Optional[int]:
    above = [_finite(value) and float(value) >= threshold for value in values]
    for index in range(0, len(above) - consecutive + 1):
        if all(above[index : index + consecutive]):
            return int(steps[index])
    return None


def _run_dirs(sweep_dirs: list[Path]) -> list[Path]:
    found: list[Path] = []
    for sweep_dir in sweep_dirs:
        found.extend(path.parent for path in sweep_dir.glob("*/seed_*/run_config.yaml"))
    return sorted(set(found))


def _load_runs(
    sweep_dirs: list[Path], threshold: float, consecutive: int
) -> tuple[list[dict], list[dict], list[dict]]:
    run_records: list[dict] = []
    channel_records: list[dict] = []
    trajectory_records: list[dict] = []

    for run_dir in _run_dirs(sweep_dirs):
        config = yaml.safe_load((run_dir / "run_config.yaml").read_text())
        curve_path = run_dir / "training_losses.json"
        metadata_path = run_dir / "task_metadata.json"
        job_result_path = run_dir / "job_result.yaml"
        curve = json.loads(curve_path.read_text()) if curve_path.is_file() else {}
        metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
        job_result = (
            yaml.safe_load(job_result_path.read_text()) if job_result_path.is_file() else None
        )

        condition = run_dir.parent.name
        seed = int(config["seed"])
        steps = [int(value) for value in curve.get("steps", [])]
        val_losses = curve.get("val_losses", [])
        val_r_squared = curve.get("val_accuracies", [])
        max_steps = int(config["max_steps"])
        reached_end = bool(steps) and steps[-1] >= max_steps
        final_loss = float(val_losses[-1]) if val_losses and _finite(val_losses[-1]) else None
        final_r_squared = (
            float(val_r_squared[-1])
            if val_r_squared and _finite(val_r_squared[-1])
            else None
        )
        successful = bool(
            job_result is not None
            and reached_end
            and final_loss is not None
            and final_r_squared is not None
        )

        first_nonfinite_step = None
        for index, step in enumerate(steps):
            metric_values = []
            if index < len(val_losses):
                metric_values.append(val_losses[index])
            if index < len(val_r_squared):
                metric_values.append(val_r_squared[index])
            if metric_values and not all(_finite(value) for value in metric_values):
                first_nonfinite_step = step
                break

        run_records.append(
            {
                "host": run_dir.parents[2].name,
                "sweep": run_dir.parents[1].name,
                "condition": condition,
                "seed": seed,
                "activation": config["activation"],
                "dynamics_type": config["dynamics_type"],
                "optimizer": config["optimizer_name"],
                "learning_rate": float(config["learning_rate"]),
                "recurrent_gain": float(config["recurrent_gain"]),
                "successful": successful,
                "last_step": steps[-1] if steps else 0,
                "max_steps": max_steps,
                "first_nonfinite_step": first_nonfinite_step,
                "final_val_loss": final_loss,
                "final_r_squared": final_r_squared,
            }
        )

        channels = metadata.get("channel_order", [])
        per_channel = curve.get("val_accuracies_per_bit", {})
        for channel, info in enumerate(channels):
            values = per_channel.get(f"channel_{channel}", [])
            if successful and values and _finite(values[-1]):
                channel_records.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "order": int(info["hermite_order"]),
                        "pole": float(info["pole_radius"]),
                        "final_r_squared": float(values[-1]),
                        "acquisition_step": _acquisition_step(
                            steps, values, threshold, consecutive
                        ),
                    }
                )
            if successful:
                for step, value in zip(steps, values):
                    if _finite(value):
                        trajectory_records.append(
                            {
                                "condition": condition,
                                "seed": seed,
                                "step": int(step),
                                "order": int(info["hermite_order"]),
                                "pole": float(info["pole_radius"]),
                                "r_squared": float(value),
                            }
                        )

    return run_records, channel_records, trajectory_records


def _run_summary(run_records: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for record in run_records:
        grouped.setdefault(record["condition"], []).append(record)
    output = []
    for condition, records in sorted(grouped.items()):
        successes = [record for record in records if record["successful"]]
        losses = [record["final_val_loss"] for record in successes]
        scores = [record["final_r_squared"] for record in successes]
        loss_mean, loss_std = _mean_std(losses)
        score_mean, score_std = _mean_std(scores)
        output.append(
            {
                "condition": condition,
                "n_total": len(records),
                "n_success": len(successes),
                "n_failed": len(records) - len(successes),
                "success_fraction": len(successes) / len(records),
                "final_val_loss_mean": loss_mean,
                "final_val_loss_std": loss_std,
                "final_r_squared_mean": score_mean,
                "final_r_squared_std": score_std,
                "failure_steps": sorted(
                    record["first_nonfinite_step"]
                    for record in records
                    if record["first_nonfinite_step"] is not None
                ),
            }
        )
    return output


def _channel_summary(channel_records: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, int, float], list[dict]] = {}
    for record in channel_records:
        key = (record["condition"], record["order"], record["pole"])
        grouped.setdefault(key, []).append(record)
    output = []
    for (condition, order, pole), records in sorted(grouped.items()):
        scores = [record["final_r_squared"] for record in records]
        score_mean, score_std = _mean_std(scores)
        acquired = [
            record["acquisition_step"]
            for record in records
            if record["acquisition_step"] is not None
        ]
        acquisition_mean, acquisition_std = _mean_std(acquired)
        output.append(
            {
                "condition": condition,
                "order": order,
                "pole": pole,
                "n": len(records),
                "final_r_squared_mean": score_mean,
                "final_r_squared_std": score_std,
                "final_r_squared_sem": _sem(scores),
                "acquisition_fraction": len(acquired) / len(records),
                "acquisition_step_mean": acquisition_mean,
                "acquisition_step_std": acquisition_std,
            }
        )
    return output


def _trajectory_axis_summary(
    trajectory_records: list[dict], axis: str
) -> list[dict]:
    """Marginal trajectory for one axis, preserving seeds as replicates."""
    if axis not in {"order", "pole"}:
        raise ValueError(f"unsupported axis: {axis}")
    # First average the other task axis within each seed/coordinate/step.  Then
    # aggregate seeds.
    within_seed: dict[tuple[str, int, float, int], list[float]] = {}
    for record in trajectory_records:
        key = (
            record["condition"],
            record["seed"],
            record[axis],
            record["step"],
        )
        within_seed.setdefault(key, []).append(record["r_squared"])
    seed_means = {
        key: mean(values) for key, values in within_seed.items() if values
    }
    across_seed: dict[tuple[str, float, int], list[float]] = {}
    for (condition, _seed, coordinate, step), value in seed_means.items():
        across_seed.setdefault((condition, coordinate, step), []).append(value)

    output = []
    for (condition, coordinate, step), values in sorted(across_seed.items()):
        value_mean, value_std = _mean_std(values)
        output.append(
            {
                "condition": condition,
                axis: coordinate,
                "step": step,
                "n_seeds": len(values),
                "r_squared_mean": value_mean,
                "r_squared_std": value_std,
                "r_squared_sem": _sem(values),
            }
        )
    return output


def _cell_trajectory_summary(trajectory_records: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, int, float, int], list[float]] = {}
    for record in trajectory_records:
        key = (
            record["condition"],
            record["order"],
            record["pole"],
            record["step"],
        )
        grouped.setdefault(key, []).append(record["r_squared"])
    output = []
    for (condition, order, pole, step), values in sorted(grouped.items()):
        value_mean, value_std = _mean_std(values)
        output.append(
            {
                "condition": condition,
                "order": order,
                "pole": pole,
                "step": step,
                "n_seeds": len(values),
                "r_squared_mean": value_mean,
                "r_squared_std": value_std,
                "r_squared_sem": _sem(values),
            }
        )
    return output


def _axis_summary(channel_records: list[dict], axis: str) -> list[dict]:
    """Summarize one task axis without treating channels as replicates."""
    if axis not in {"order", "pole"}:
        raise ValueError(f"unsupported axis: {axis}")
    within_seed: dict[tuple[str, int, float], list[float]] = {}
    for record in channel_records:
        key = (record["condition"], record["seed"], record[axis])
        within_seed.setdefault(key, []).append(record["final_r_squared"])
    across_seed: dict[tuple[str, float], list[float]] = {}
    for (condition, _seed, coordinate), values in within_seed.items():
        across_seed.setdefault((condition, coordinate), []).append(mean(values))

    output = []
    for (condition, coordinate), values in sorted(across_seed.items()):
        value_mean, value_std = _mean_std(values)
        output.append(
            {
                "condition": condition,
                axis: coordinate,
                "n_seeds": len(values),
                "final_r_squared_mean": value_mean,
                "final_r_squared_std": value_std,
                "final_r_squared_sem": _sem(values),
            }
        )
    return output


def _acquisition_summary(channel_records: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, int], list[dict]] = {}
    for record in channel_records:
        grouped.setdefault((record["condition"], record["order"]), []).append(record)
    output = []
    for (condition, order), records in sorted(grouped.items()):
        acquired = [
            record["acquisition_step"]
            for record in records
            if record["acquisition_step"] is not None
        ]
        step_mean, step_std = _mean_std(acquired)
        output.append(
            {
                "condition": condition,
                "order": order,
                "n_channels": len(records),
                "n_acquired": len(acquired),
                "acquisition_fraction": len(acquired) / len(records),
                "acquisition_step_mean_among_acquired": step_mean,
                "acquisition_step_std_among_acquired": step_std,
            }
        )
    return output


def _load_dynamics(paths: list[Path]) -> list[dict]:
    # Validation and final callbacks can both record the terminal step.  Keep
    # the later record while retaining one point per run and optimizer step.
    deduplicated: dict[tuple[str, int, int], dict] = {}
    for path in paths:
        payload = json.loads(path.read_text())
        for record in payload.get("records", []):
            key = (record["condition"], int(record["seed"]), int(record["step"]))
            deduplicated[key] = record
    return [deduplicated[key] for key in sorted(deduplicated)]


def _dynamics_summary(records: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, int], list[dict]] = {}
    for record in records:
        if record.get("successful"):
            grouped.setdefault((record["condition"], record["step"]), []).append(
                record
            )
    output = []
    for (condition, step), values in sorted(grouped.items()):
        origin_residuals = [
            record["origin_residual_l2"]
            for record in values
            if _finite(record.get("origin_residual_l2"))
        ]
        origin_radii = [
            record["origin_spectral_radius"]
            for record in values
            if _finite(record.get("origin_spectral_radius"))
        ]
        fixed_radii = [
            record["fixed_point_spectral_radius"]
            for record in values
            if record.get("fixed_point_converged")
            and _finite(record.get("fixed_point_spectral_radius"))
        ]
        origin_radius_mean, origin_radius_std = _mean_std(origin_radii)
        fixed_radius_mean, fixed_radius_std = _mean_std(fixed_radii)
        output.append(
            {
                "condition": condition,
                "step": step,
                "n_seeds": len(values),
                "origin_fixed_fraction": mean(
                    [float(record.get("origin_is_fixed", False)) for record in values]
                ),
                "origin_residual_l2_mean": (
                    mean(origin_residuals) if origin_residuals else None
                ),
                "origin_residual_l2_median": (
                    median(origin_residuals) if origin_residuals else None
                ),
                "origin_spectral_radius_mean": origin_radius_mean,
                "origin_spectral_radius_std": origin_radius_std,
                "fixed_point_converged_fraction": mean(
                    [
                        float(record.get("fixed_point_converged", False))
                        for record in values
                    ]
                ),
                "fixed_point_spectral_radius_mean": fixed_radius_mean,
                "fixed_point_spectral_radius_std": fixed_radius_std,
                "n_fixed_point_radii": len(fixed_radii),
            }
        )
    return output


def _dynamics_run_summary(records: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, int], list[dict]] = {}
    for record in records:
        if record.get("successful"):
            grouped.setdefault((record["condition"], record["seed"]), []).append(
                record
            )
    output = []
    for (condition, seed), values in sorted(grouped.items()):
        values = sorted(values, key=lambda record: record["step"])
        output.append(
            {
                "condition": condition,
                "seed": seed,
                "first_origin_not_fixed_step": next(
                    (
                        record["step"]
                        for record in values
                        if not record.get("origin_is_fixed", False)
                    ),
                    None,
                ),
                "first_origin_radius_ge_one_step": next(
                    (
                        record["step"]
                        for record in values
                        if _finite(record.get("origin_spectral_radius"))
                        and record["origin_spectral_radius"] >= 1.0
                    ),
                    None,
                ),
                "first_valid_origin_instability_step": next(
                    (
                        record["step"]
                        for record in values
                        if record.get("origin_is_fixed", False)
                        and _finite(record.get("origin_spectral_radius"))
                        and record["origin_spectral_radius"] >= 1.0
                    ),
                    None,
                ),
                "first_converged_fixed_point_instability_step": next(
                    (
                        record["step"]
                        for record in values
                        if record.get("fixed_point_converged", False)
                        and _finite(record.get("fixed_point_spectral_radius"))
                        and record["fixed_point_spectral_radius"] >= 1.0
                    ),
                    None,
                ),
            }
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dirs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--consecutive", type=int, default=3)
    parser.add_argument("--dynamics", nargs="*", type=Path, default=[])
    args = parser.parse_args()

    run_records, channel_records, trajectory_records = _load_runs(
        args.sweep_dirs, args.threshold, args.consecutive
    )
    dynamics_records = _load_dynamics(args.dynamics)
    result = {
        "definition": {
            "acquisition_threshold": args.threshold,
            "consecutive_validations": args.consecutive,
            "failure_policy": (
                "Performance excludes runs without a completed finite job result; "
                "failure rates retain all attempted seeds."
            ),
        },
        "runs": run_records,
        "run_summary": _run_summary(run_records),
        "channels": channel_records,
        "channel_summary": _channel_summary(channel_records),
        "order_summary": _axis_summary(channel_records, "order"),
        "pole_summary": _axis_summary(channel_records, "pole"),
        "acquisition_summary": _acquisition_summary(channel_records),
        # ``trajectory_summary`` is retained as a compatibility alias for the
        # order-marginal trajectory used by the first analysis figure.
        "trajectory_summary": _trajectory_axis_summary(
            trajectory_records, "order"
        ),
        "order_trajectory_summary": _trajectory_axis_summary(
            trajectory_records, "order"
        ),
        "pole_trajectory_summary": _trajectory_axis_summary(
            trajectory_records, "pole"
        ),
        "cell_trajectory_summary": _cell_trajectory_summary(
            trajectory_records
        ),
        "dynamics_records": dynamics_records,
        "dynamics_summary": _dynamics_summary(dynamics_records),
        "dynamics_run_summary": _dynamics_run_summary(dynamics_records),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
