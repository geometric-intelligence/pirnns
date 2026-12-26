#!/usr/bin/env python3
"""Analyze mode trajectories for the matched MSE-trained linear RNN.

The script produces two complementary diagnostics:

1. the three eigenvalues with largest real part at each checkpoint;
2. one mode per output, anchored by final diagonal residue coupling and tracked
   backward jointly by adjacent right-eigenvector overlap.

It is designed to run beside the checkpoint directory on the training host.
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
from scipy.linalg import eig
from scipy.optimize import linear_sum_assignment
import torch
import yaml


STEP_PATTERN = re.compile(r"checkpoint-step=(\d+)\.ckpt$")


def checkpoint_step(path: Path) -> int | None:
    match = STEP_PATTERN.search(path.name)
    return int(match.group(1)) if match else None


def load_system(path: Path, config: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["state_dict"]
    n_hidden = int(config["hidden_size"])
    alpha = state["model.rnn_step.alphas"].double().numpy().reshape(-1)
    if alpha.size == 1:
        alpha = np.repeat(alpha, n_hidden)
    raw_recurrent = state["model.rnn_step.W_rec.weight"].double().numpy()
    recurrent_scale = float(config["recurrent_gain"])
    if config.get("recurrent_parameterization") == "clark":
        recurrent_scale /= np.sqrt(n_hidden)
    recurrent = recurrent_scale * raw_recurrent
    transition = np.diag(1.0 - alpha) + alpha[:, None] * recurrent
    input_map = alpha[:, None] * state["model.rnn_step.W_in.weight"].double().numpy()
    readout = state["model.W_out.weight"].double().numpy()
    gamma_out = config.get("output_coupling_gamma")
    if gamma_out is not None:
        readout = readout / (n_hidden * float(gamma_out))
    return transition, input_map, readout


def mode_record(step: int, index: int, value: complex, overlap: float | None = None) -> dict:
    magnitude = float(abs(value))
    timescale = None
    if 0.0 < magnitude < 1.0:
        timescale = float(-1.0 / np.log(magnitude))
    record = {
        "step": int(step),
        "mode_index": int(index),
        "eigenvalue_real": float(value.real),
        "eigenvalue_imag": float(value.imag),
        "eigenvalue_magnitude": magnitude,
        "decay_timescale_steps": timescale,
        "stable": bool(magnitude < 1.0),
    }
    if overlap is not None:
        record["adjacent_right_eigenvector_overlap"] = float(overlap)
    return record


def final_residue_assignment(
    transition: np.ndarray,
    input_map: np.ndarray,
    readout: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[int, int], dict[int, float]]:
    values, left, right = eig(transition, left=True, right=True, check_finite=False)
    n_outputs = readout.shape[0]
    strengths = np.zeros((n_outputs, values.size), dtype=float)
    for index in range(values.size):
        overlap = np.vdot(left[:, index], right[:, index])
        if abs(overlap) <= 1e-14:
            continue
        output_factor = readout @ right[:, index]
        input_factor = np.conjugate(left[:, index]) @ input_map / overlap
        diagonal = output_factor * input_factor[:n_outputs]
        strengths[:, index] = np.abs(diagonal) ** 2
    output_indices, mode_indices = linear_sum_assignment(-strengths)
    assignment = {
        int(output): int(mode) for output, mode in zip(output_indices, mode_indices)
    }
    scores = {
        int(output): float(strengths[output, mode])
        for output, mode in assignment.items()
    }
    return values, right, assignment, scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=50)
    parser.add_argument("--bulk-stride", type=int, default=200)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    config = yaml.safe_load((run_dir / "run_config.yaml").read_text())
    checkpoint_dir = run_dir / "checkpoints"
    candidates: list[tuple[int, Path]] = []
    for path in checkpoint_dir.glob("checkpoint-step=*.ckpt"):
        step = checkpoint_step(path)
        if step is not None and step % args.stride == 0:
            candidates.append((step, path))
    untrained = checkpoint_dir / "untrained.ckpt"
    if untrained.exists():
        candidates.append((0, untrained))
    candidates = sorted(dict(candidates).items())
    if not candidates:
        raise RuntimeError("No checkpoints found")

    final_step, final_path = candidates[-1]
    final_transition, final_input, final_readout = load_system(final_path, config)
    final_values, final_right, anchors, anchor_strengths = final_residue_assignment(
        final_transition, final_input, final_readout
    )

    task_timescales = [1.0 / float(value) for value in config["p_pulse"]]
    tracked = {output: [] for output in sorted(anchors)}
    current_vectors = {
        output: final_right[:, mode] for output, mode in anchors.items()
    }
    top_real_rows = []
    bulk_rows = []

    for count, (step, path) in enumerate(reversed(candidates), start=1):
        transition, _, _ = load_system(path, config)
        values, right = eig(transition, left=False, right=True, check_finite=False)

        if step % args.bulk_stride == 0 or step == final_step:
            bulk_rows.append(
                {
                    "step": int(step),
                    "eigenvalues": [
                        [float(value.real), float(value.imag)] for value in values
                    ],
                }
            )

        top_indices = np.argsort(values.real)[-3:][::-1]
        top_real_rows.append(
            {
                "step": int(step),
                "modes": [
                    mode_record(step, int(index), values[index])
                    for index in top_indices
                ],
            }
        )

        if step == final_step:
            assignment = anchors
            overlaps = {output: 1.0 for output in anchors}
        else:
            outputs = sorted(current_vectors)
            overlap_matrix = np.stack(
                [
                    np.abs(np.conjugate(current_vectors[output]) @ right)
                    for output in outputs
                ]
            )
            row_indices, mode_indices = linear_sum_assignment(-overlap_matrix)
            assignment = {
                outputs[row]: int(mode)
                for row, mode in zip(row_indices, mode_indices)
            }
            overlaps = {
                output: float(overlap_matrix[outputs.index(output), mode])
                for output, mode in assignment.items()
            }

        for output in sorted(assignment):
            mode = assignment[output]
            tracked[output].append(
                mode_record(step, mode, values[mode], overlaps[output])
            )
            current_vectors[output] = right[:, mode]

        if count == 1 or count % 10 == 0 or step == 0:
            print(f"[{count:03d}/{len(candidates):03d}] step={step}", flush=True)

    result = {
        "run_dir": str(run_dir),
        "checkpoint_stride": int(args.stride),
        "task_timescales_steps": task_timescales,
        "final_step": int(final_step),
        "final_residue_assignment": {
            str(output): {
                "mode_index": int(anchors[output]),
                "diagonal_residue_energy": float(anchor_strengths[output]),
            }
            for output in sorted(anchors)
        },
        "tracked_modes": [
            {
                "output": int(output),
                "task_timescale_steps": float(task_timescales[output]),
                "records": sorted(tracked[output], key=lambda row: row["step"]),
            }
            for output in sorted(tracked)
        ],
        "largest_real_part": sorted(top_real_rows, key=lambda row: row["step"]),
        "bulk_eigenvalues": sorted(bulk_rows, key=lambda row: row["step"]),
        "notes": [
            "Final modes are assigned one-to-one to outputs by diagonal residue energy.",
            "Tracked branches move backward jointly by maximum adjacent right-eigenvector overlap.",
            "The largest-real-part diagnostic ranks individual eigenvalues and may include behaviorally weak modes or both members of a conjugate pair.",
            "Decay timescale is reported only for stable modes with |lambda| < 1.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(args.output)


if __name__ == "__main__":
    main()
