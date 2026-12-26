#!/usr/bin/env python3
"""Compare output-only and residue-based origin-mode assignments over training."""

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

import numpy as np
import torch
import yaml


def load_state(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "state_dict" not in payload:
        return payload
    return {
        key.removeprefix("model."): value
        for key, value in payload["state_dict"].items()
        if key.startswith("model.")
    }


def mode_row(mode: int, eigvals: np.ndarray, strength: float) -> dict:
    eigenvalue = eigvals[mode]
    magnitude = float(abs(eigenvalue))
    log_magnitude = float(np.log(magnitude))
    return {
        "mode_index": int(mode),
        "eigenvalue_real": float(eigenvalue.real),
        "eigenvalue_imag": float(eigenvalue.imag),
        "eigenvalue_magnitude": magnitude,
        "characteristic_timescale_steps": (
            None if abs(log_magnitude) < 1e-12 else float(1.0 / abs(log_magnitude))
        ),
        "regime": "decay" if log_magnitude < 0 else "growth",
        "strength": float(strength),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-file", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()

    with (run_dir / "run_config.yaml").open() as handle:
        config = yaml.safe_load(handle)
    stability_path = run_dir / "analysis" / "origin_stability_over_training.json"
    with stability_path.open() as handle:
        checkpoint_rows = json.load(handle)["rows"]

    n_hidden = int(config["hidden_size"])
    recurrent_scale = (
        float(config["recurrent_gain"]) / np.sqrt(n_hidden)
        if config["recurrent_parameterization"] == "clark"
        else float(config["recurrent_gain"])
    )
    readout_scale = (
        1.0
        if config.get("output_coupling_gamma") is None
        else 1.0 / (n_hidden * float(config["output_coupling_gamma"]))
    )
    task_timescales = [1.0 / float(value) for value in config["p_pulse"]]

    rows = []
    for index, checkpoint_row in enumerate(checkpoint_rows, start=1):
        step = int(checkpoint_row["step"])
        name = checkpoint_row["checkpoint"]
        path = (
            run_dir / "final_model_seed0.pth"
            if name == "final_model_seed0.pth"
            else run_dir / "checkpoints" / name
        )
        state = load_state(path)
        alpha = state["rnn_step.alphas"].double().numpy()
        recurrent = recurrent_scale * state["rnn_step.W_rec.weight"].double().numpy()
        input_map = alpha[:, None] * state["rnn_step.W_in.weight"].double().numpy()
        readout = readout_scale * state["W_out.weight"].double().numpy()
        jacobian = np.diag(1.0 - alpha) + alpha[:, None] * recurrent

        eigvals, right = np.linalg.eig(jacobian)
        inverse_right = np.linalg.inv(right)
        output_projection = readout @ right
        modal_input = inverse_right @ input_map

        output_strength = np.abs(output_projection)
        input_norm = np.linalg.norm(modal_input, axis=1)
        residue_row_strength = output_strength * input_norm[None, :]
        diagonal_residue_strength = np.abs(
            output_projection * modal_input.T
        )

        definitions = {
            "output_coupling": output_strength,
            "residue_row_norm": residue_row_strength,
            "matched_channel_residue": diagonal_residue_strength,
        }
        result = {"step": step, "checkpoint": name}
        for definition, strengths in definitions.items():
            selected = np.argmax(strengths, axis=1)
            result[definition] = [
                {
                    "output": output,
                    "task_timescale_steps": task_timescales[output],
                    **mode_row(
                        int(selected[output]),
                        eigvals,
                        float(strengths[output, selected[output]]),
                    ),
                }
                for output in range(len(task_timescales))
            ]
        rows.append(result)
        print(f"[{index:02d}/{len(checkpoint_rows):02d}] step={step}", flush=True)

    comparison = {}
    for alternative in ("residue_row_norm", "matched_channel_residue"):
        per_output = []
        for output in range(len(task_timescales)):
            differing = [
                row["step"]
                for row in rows
                if row["output_coupling"][output]["mode_index"]
                != row[alternative][output]["mode_index"]
            ]
            per_output.append(
                {
                    "output": output,
                    "task_timescale_steps": task_timescales[output],
                    "n_different_checkpoints": len(differing),
                    "different_steps": differing,
                }
            )
        comparison[alternative] = per_output

    result = {
        "run_dir": str(run_dir),
        "definitions": {
            "output_coupling": "q_ij = |(C v_j)_i| for unit-norm right eigenvectors v_j.",
            "residue_row_norm": "q_ij = ||(C v_j)_i (V^{-1} B)_{j,:}||_2; output-specific row norm of the modal residue matrix.",
            "matched_channel_residue": "q_ij = |(C v_j)_i (V^{-1} B)_{j,i}|; input-i to output-i residue magnitude.",
            "input_map": "B = diag(alpha) W_in for the discrete voltage-RNN linearization.",
        },
        "comparison_to_output_coupling": comparison,
        "rows": rows,
    }
    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    with args.out_file.open("w") as handle:
        json.dump(result, handle, indent=2)
    print(f"saved {args.out_file}")


if __name__ == "__main__":
    main()
