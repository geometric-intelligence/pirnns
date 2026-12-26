#!/usr/bin/env python3
"""Track residue-selected origin-Jacobian modes continuously through learning.

Each output branch is anchored at the checkpoint where its checkpoint-local
matched-channel-residue winner first crosses the unit circle. Moving backward
through training, the branch is assigned to the eigenvector with maximum
adjacent-checkpoint overlap. This separates mode identity from instantaneous
residue rank and avoids artificial jumps when two modes exchange rank.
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
from scipy.optimize import linear_sum_assignment
import torch
import yaml


STEP_PATTERN = re.compile(r"checkpoint-step=(\d+)\.ckpt$")


def load_state(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return {
        key.removeprefix("model."): value
        for key, value in payload["state_dict"].items()
        if key.startswith("model.")
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--minimum-step", type=int, default=100)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()

    config = yaml.safe_load((run_dir / "run_config.yaml").read_text())
    n_hidden = int(config["hidden_size"])
    recurrent_scale = (
        float(config["recurrent_gain"]) / np.sqrt(n_hidden)
        if config["recurrent_parameterization"] == "clark"
        else float(config["recurrent_gain"])
    )
    comparison_path = (
        run_dir / "analysis" / "mode_relevance_comparison" / "comparison.json"
    )
    comparison = json.loads(comparison_path.read_text())
    rows_by_step = {int(row["step"]): row for row in comparison["rows"]}

    anchors = {}
    for output in range(len(config["p_pulse"])):
        for row in comparison["rows"]:
            item = next(
                value
                for value in row["matched_channel_residue"]
                if int(value["output"]) == output
            )
            if float(item["eigenvalue_magnitude"]) >= 1.0:
                anchors[output] = {
                    "step": int(row["step"]),
                    "mode_index": int(item["mode_index"]),
                    "anchor_strength": float(item["strength"]),
                }
                break
    if len(anchors) != len(config["p_pulse"]):
        raise RuntimeError(f"Could not find all channel anchors: {anchors}")

    checkpoints = []
    maximum_step = max(anchor["step"] for anchor in anchors.values())
    for path in (run_dir / "checkpoints").glob("checkpoint-step=*.ckpt"):
        match = STEP_PATTERN.search(path.name)
        if match:
            step = int(match.group(1))
            if args.minimum_step <= step <= maximum_step:
                checkpoints.append((step, path))
    checkpoints.sort(reverse=True)

    task_timescales = [1.0 / float(value) for value in config["p_pulse"]]
    current_vectors: dict[int, np.ndarray] = {}
    branches = {output: [] for output in anchors}
    for count, (step, path) in enumerate(checkpoints, start=1):
        state = load_state(path)
        alpha = state["rnn_step.alphas"].double().numpy()
        recurrent = recurrent_scale * state["rnn_step.W_rec.weight"].double().numpy()
        jacobian = np.diag(1.0 - alpha) + alpha[:, None] * recurrent
        eigenvalues, right = np.linalg.eig(jacobian)

        newly_anchored = []
        for output, anchor in anchors.items():
            if step == anchor["step"]:
                mode = anchor["mode_index"]
                current_vectors[output] = right[:, mode]
                newly_anchored.append(output)
                magnitude = float(abs(eigenvalues[mode]))
                branches[output].append(
                    {
                        "step": step,
                        "mode_index": mode,
                        "eigenvalue_real": float(eigenvalues[mode].real),
                        "eigenvalue_imag": float(eigenvalues[mode].imag),
                        "eigenvalue_magnitude": magnitude,
                        "characteristic_timescale_steps": float(
                            1.0 / abs(np.log(magnitude))
                        ),
                        "adjacent_eigenvector_overlap": 1.0,
                    }
                )

        active = [output for output in sorted(current_vectors) if output not in newly_anchored]
        if active:
            overlaps = np.stack(
                [np.abs(np.conjugate(current_vectors[output]) @ right) for output in active]
            )
            row_indices, mode_indices = linear_sum_assignment(-overlaps)
            assignment = {
                active[row]: int(mode) for row, mode in zip(row_indices, mode_indices)
            }
            for output in active:
                mode = assignment[output]
                magnitude = float(abs(eigenvalues[mode]))
                branches[output].append(
                    {
                        "step": step,
                        "mode_index": mode,
                        "eigenvalue_real": float(eigenvalues[mode].real),
                        "eigenvalue_imag": float(eigenvalues[mode].imag),
                        "eigenvalue_magnitude": magnitude,
                        "characteristic_timescale_steps": float(
                            1.0 / abs(np.log(magnitude))
                        ),
                        "adjacent_eigenvector_overlap": float(overlaps[active.index(output), mode]),
                    }
                )
                current_vectors[output] = right[:, mode]

        if count == 1 or count % 20 == 0 or step == args.minimum_step:
            print(f"[{count:03d}/{len(checkpoints):03d}] step={step}", flush=True)

    result = {
        "run_dir": str(run_dir),
        "definition": (
            "Each branch is anchored at the first unit-circle crossing of the "
            "checkpoint-local matched-channel-residue winner, then tracked backward "
            "by maximum absolute right-eigenvector overlap between adjacent checkpoints."
        ),
        "minimum_step": args.minimum_step,
        "task_timescales": task_timescales,
        "anchors": {str(key): value for key, value in anchors.items()},
        "branches": [],
    }
    for output in sorted(branches):
        records = sorted(branches[output], key=lambda row: row["step"])
        result["branches"].append(
            {
                "output": output,
                "task_timescale_steps": task_timescales[output],
                "records": records,
                "minimum_adjacent_eigenvector_overlap": float(
                    min(row["adjacent_eigenvector_overlap"] for row in records)
                ),
            }
        )

    output_dir = run_dir / "analysis" / "continuous_mode_branches"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "branches.json"
    output_path.write_text(json.dumps(result, indent=2))
    print(output_path)


if __name__ == "__main__":
    main()
