#!/usr/bin/env python3
"""Build channel-specific, BCL-anchored task-mode trajectories for Figure 3.

Mode identity is defined without future information while the origin is stable:

1. Each channel's BCL anchor is its own first BCL-loss crossing.
2. At every stable checkpoint, including before that anchor, select the real mode or conjugate group with the
   largest matched-channel prediction-weighted energy.
3. At the last stable checkpoint, initialize one eigenvector per channel and
   continue it forward by adjacent eigenvector overlap until that branch crosses
   the unit circle.

This treats a transient conjugate pair as one group and avoids forcing an
arbitrary individual-eigenvector identity through a real/complex collision.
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
import re
from pathlib import Path

import numpy as np
import yaml

from compare_mse_mode_scores import load_state


STEP_PATTERN = re.compile(r"checkpoint-step=(\d+)\.ckpt$")


def load_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def eigensystem(path: Path, recurrent_scale: float) -> tuple[np.ndarray, np.ndarray]:
    state = load_state(path)
    alpha = state["rnn_step.alphas"].astype(np.float64)
    recurrent = recurrent_scale * state["rnn_step.W_rec.weight"].astype(np.float64)
    jacobian = np.diag(1.0 - alpha) + alpha[:, None] * recurrent
    return np.linalg.eig(jacobian)


def tracked_record(
    step: int,
    mode: int,
    eigenvalues: np.ndarray,
    overlap: float,
) -> dict:
    value = eigenvalues[mode]
    magnitude = float(abs(value))
    return {
        "step": int(step),
        "mode_index": int(mode),
        "group_members": [int(mode)],
        "eigenvalue_real": float(value.real),
        "eigenvalue_imag": float(value.imag),
        "eigenvalue_magnitude": magnitude,
        "characteristic_timescale_steps": float(1.0 / abs(np.log(magnitude))),
        "source": "forward overlap continuation from last stable assignment",
        "phase": "post-instability continuation",
        "adjacent_eigenvector_overlap": float(overlap),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--training-losses", type=Path, required=True)
    parser.add_argument("--wiener-baseline", type=Path, required=True)
    parser.add_argument("--score-comparison", type=Path, required=True)
    parser.add_argument("--origin-stability", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-step", type=int, default=1960)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    config = yaml.safe_load((run_dir / "run_config.yaml").read_text())
    training = load_json(args.training_losses)
    baseline = load_json(args.wiener_baseline)
    comparison = load_json(args.score_comparison)
    stability = load_json(args.origin_stability)
    pulse_probabilities = np.asarray(config["p_pulse"], dtype=float)

    n_hidden = int(config["hidden_size"])
    recurrent_scale = (
        float(config["recurrent_gain"]) / np.sqrt(n_hidden)
        if config["recurrent_parameterization"] == "clark"
        else float(config["recurrent_gain"])
    )

    checkpoints = {}
    for path in (run_dir / "checkpoints").glob("checkpoint-step=*.ckpt"):
        match = STEP_PATTERN.search(path.name)
        if match is not None:
            step = int(match.group(1))
            if step <= args.maximum_step:
                checkpoints[step] = path

    first_unstable_step = next(
        int(row["step"])
        for row in stability["rows"]
        if float(row["spectral_radius"]) >= 1.0
    )
    stable_steps = [
        int(row["step"])
        for row in comparison["rows"]
        if int(row["step"]) < first_unstable_step
    ]
    last_stable_step = max(stable_steps)
    comparison_by_step = {int(row["step"]): row for row in comparison["rows"]}

    loss_steps = np.asarray(training["steps"], dtype=int)
    anchor_steps = {}
    for channel, bcl_loss in enumerate(baseline["finite_horizon_mse_per_channel"]):
        losses = np.asarray(
            training["val_losses_per_bit"][f"channel_{channel}"], dtype=float
        )
        index = int(np.flatnonzero(losses <= float(bcl_loss))[0])
        anchor_steps[channel] = int(loss_steps[index])

    branches = []
    terminal_vectors = {}
    records_by_channel: dict[int, list[dict]] = {}
    terminal_modes = {}

    terminal_eigenvalues, terminal_right = eigensystem(
        checkpoints[last_stable_step], recurrent_scale
    )
    for channel in range(pulse_probabilities.size):
        records = []
        for step in stable_steps:
            selected = comparison_by_step[step]["channels"][channel][
                "prediction_weighted"
            ]
            records.append(
                {
                    "step": step,
                    "mode_index": int(selected["mode_index"]),
                    "group_members": [int(value) for value in selected["group_members"]],
                    "eigenvalue_real": float(selected["eigenvalue_real"]),
                    "eigenvalue_imag": float(selected["eigenvalue_imag"]),
                    "eigenvalue_magnitude": float(selected["eigenvalue_magnitude"]),
                    "characteristic_timescale_steps": float(
                        selected["characteristic_timescale_steps"]
                    ),
                    "prediction_weighted_score": float(selected["score"]),
                    "source": "checkpoint-local prediction-weighted selection",
                    "phase": (
                        "pre-BCL backtrack"
                        if step < anchor_steps[channel]
                        else "BCL-acquired stable selection"
                    ),
                }
            )
        terminal = records[-1]
        terminal_mode = int(terminal["mode_index"])
        terminal_modes[channel] = terminal_mode
        terminal_vectors[channel] = terminal_right[:, terminal_mode]
        records_by_channel[channel] = records

    active = set(range(pulse_probabilities.size))
    crossing_steps = {}
    minimum_overlaps = {channel: 1.0 for channel in active}
    for step in sorted(value for value in checkpoints if value > last_stable_step):
        if not active:
            break
        eigenvalues, right = eigensystem(checkpoints[step], recurrent_scale)
        for channel in list(active):
            overlaps = np.abs(np.conjugate(terminal_vectors[channel]) @ right)
            mode = int(np.argmax(overlaps))
            overlap = float(overlaps[mode])
            minimum_overlaps[channel] = min(minimum_overlaps[channel], overlap)
            record = tracked_record(step, mode, eigenvalues, overlap)
            records_by_channel[channel].append(record)
            terminal_vectors[channel] = right[:, mode]
            if record["eigenvalue_magnitude"] >= 1.0:
                crossing_steps[channel] = step
                active.remove(channel)

    for channel in range(pulse_probabilities.size):
        anchor_step = anchor_steps[channel]
        anchor_row = comparison_by_step[anchor_step]["channels"][channel]
        branch_records = records_by_channel[channel]
        branches.append(
            {
                "output": channel,
                "task_timescale_steps": float(1.0 / pulse_probabilities[channel]),
                "anchor": {
                    "step": anchor_step,
                    "validation_mse": float(
                        training["val_losses_per_bit"][f"channel_{channel}"][
                            training["steps"].index(anchor_step)
                        ]
                    ),
                    "bcl_mse": float(
                        baseline["finite_horizon_mse_per_channel"][channel]
                    ),
                    "prediction_weighted_mode": anchor_row["prediction_weighted"],
                    "raw_and_prediction_weighted_agree": bool(
                        anchor_row["same_group"]
                    ),
                },
                "last_stable_assignment_step": last_stable_step,
                "last_stable_mode_index": terminal_modes[channel],
                "first_unit_circle_crossing_step": crossing_steps.get(channel),
                "minimum_post_instability_overlap": float(minimum_overlaps[channel]),
                "records": branch_records,
            }
        )

    result = {
        "run_dir": str(run_dir),
        "definition": (
            "Each curve is shown from the earliest saved checkpoint, with the channel's "
            "first BCL-loss crossing marked as its anchor. While the origin is stable, "
            "mode groups are selected checkpoint-locally by matched-channel prediction-"
            "weighted energy, including for the pre-BCL backtrack. The last stable "
            "assignment is then continued forward by adjacent right-eigenvector overlap "
            "until crossing."
        ),
        "first_unstable_step": first_unstable_step,
        "last_stable_assignment_step": last_stable_step,
        "branches": branches,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {
                "anchors": {str(b["output"]): b["anchor"]["step"] for b in branches},
                "crossings": {
                    str(b["output"]): b["first_unit_circle_crossing_step"]
                    for b in branches
                },
                "minimum_post_instability_overlaps": {
                    str(b["output"]): b["minimum_post_instability_overlap"]
                    for b in branches
                },
            },
            indent=2,
        )
    )
    print(args.output)


if __name__ == "__main__":
    main()
