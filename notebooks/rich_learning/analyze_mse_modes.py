#!/usr/bin/env python3
"""Track origin stability and residue-selected modes through an MSE run."""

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
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    analysis_dir = run_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    with (run_dir / "run_config.yaml").open() as handle:
        config = yaml.safe_load(handle)
    if config.get("task") != "signed_flip_flop":
        raise ValueError("Expected the signed-flip-flop MSE task")
    if config.get("activation") != "Tanh" or config.get("use_biases", True):
        raise ValueError("Expected a bias-free tanh RNN")

    checkpoints = []
    for path in (run_dir / "checkpoints").glob("checkpoint-step=*.ckpt"):
        match = STEP_PATTERN.search(path.name)
        if match:
            checkpoints.append((int(match.group(1)), path))
    checkpoints.sort()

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

    stability_rows = []
    mode_rows = []
    for index, (step, path) in enumerate(checkpoints, start=1):
        state = load_state(path)
        alpha = state["rnn_step.alphas"].double().numpy()
        recurrent = recurrent_scale * state["rnn_step.W_rec.weight"].double().numpy()
        input_map = alpha[:, None] * state["rnn_step.W_in.weight"].double().numpy()
        readout = readout_scale * state["W_out.weight"].double().numpy()
        jacobian = np.diag(1.0 - alpha) + alpha[:, None] * recurrent

        eigvals, right = np.linalg.eig(jacobian)
        inverse_right = np.linalg.inv(right)
        magnitudes = np.abs(eigvals)
        order = np.argsort(magnitudes)[::-1]
        dominant = eigvals[order[0]]
        stability_rows.append(
            {
                "step": step,
                "checkpoint": path.name,
                "spectral_radius": float(magnitudes[order[0]]),
                "stability_margin": float(1.0 - magnitudes[order[0]]),
                "stable_origin": bool(np.all(magnitudes < 1.0)),
                "n_eigenvalues_at_or_outside_unit_circle": int(np.sum(magnitudes >= 1.0)),
                "n_eigenvalues_within_0.01_of_unit_circle": int(
                    np.sum(np.abs(magnitudes - 1.0) <= 0.01)
                ),
                "dominant_eigenvalue_real": float(dominant.real),
                "dominant_eigenvalue_imag": float(dominant.imag),
            }
        )

        output_projection = readout @ right
        modal_input = inverse_right @ input_map
        definitions = {
            "output_coupling": np.abs(output_projection),
            "residue_row_norm": np.abs(output_projection)
            * np.linalg.norm(modal_input, axis=1)[None, :],
            "matched_channel_residue": np.abs(output_projection * modal_input.T),
        }
        result = {"step": step, "checkpoint": path.name}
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
        mode_rows.append(result)
        if index == 1 or index % 20 == 0 or index == len(checkpoints):
            print(
                f"[{index:03d}/{len(checkpoints):03d}] step={step} "
                f"rho={magnitudes[order[0]]:.6f}",
                flush=True,
            )

    stability = {
        "run_dir": str(run_dir),
        "task": config["task"],
        "activation": config["activation"],
        "criterion": "strictly stable iff all eigenvalues of DF(0) have magnitude < 1",
        "rows": stability_rows,
    }
    with (analysis_dir / "origin_stability_over_training.json").open("w") as handle:
        json.dump(stability, handle, indent=2)

    comparison = {
        "run_dir": str(run_dir),
        "definitions": {
            "output_coupling": "q_ij = |(C v_j)_i|.",
            "residue_row_norm": "q_ij = ||(C v_j)_i (V^{-1} B)_{j,:}||_2.",
            "matched_channel_residue": "q_ij = |(C v_j)_i (V^{-1} B)_{j,i}|.",
            "input_map": "B = diag(alpha) W_in for the discrete voltage-RNN linearization.",
        },
        "rows": mode_rows,
    }
    out_dir = analysis_dir / "mode_relevance_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "comparison.json").open("w") as handle:
        json.dump(comparison, handle, indent=2)
    print(f"saved {analysis_dir}", flush=True)


if __name__ == "__main__":
    main()
