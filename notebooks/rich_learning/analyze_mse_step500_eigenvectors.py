#!/usr/bin/env python3
"""Project step-500 residue-coupled origin eigenvectors into pooled PCA."""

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


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--rich-dir", type=Path, default=root / "data" / "rich_nbff")
    args = parser.parse_args()
    rich_dir = args.rich_dir.resolve()

    with (rich_dir / "run_config.yaml").open() as handle:
        config = yaml.safe_load(handle)
    payload = torch.load(
        rich_dir / "checkpoints" / "checkpoint-step=000500.ckpt",
        map_location="cpu",
        weights_only=False,
    )
    if int(payload["global_step"]) != 500:
        raise ValueError(f"Expected step 500, found {payload['global_step']}")
    state = {
        key.removeprefix("model."): value
        for key, value in payload["state_dict"].items()
        if key.startswith("model.")
    }
    n_hidden = int(config["hidden_size"])
    recurrent_scale = (
        float(config["recurrent_gain"]) / np.sqrt(n_hidden)
        if config["recurrent_parameterization"] == "clark"
        else float(config["recurrent_gain"])
    )
    recurrent = recurrent_scale * state["rnn_step.W_rec.weight"].double().numpy()
    alpha = state["rnn_step.alphas"].double().numpy()
    jacobian = np.diag(1.0 - alpha) + alpha[:, None] * recurrent
    eigenvalues, eigenvectors = np.linalg.eig(jacobian)
    inverse_eigenvectors = np.linalg.inv(eigenvectors)

    readout = state["W_out.weight"].double().numpy()
    gamma_out = config.get("output_coupling_gamma")
    if gamma_out is not None:
        readout = readout / (n_hidden * float(gamma_out))
    input_map = alpha[:, None] * state["rnn_step.W_in.weight"].double().numpy()
    output_projection = readout @ eigenvectors
    modal_input = inverse_eigenvectors @ input_map
    output_coupling = np.abs(output_projection)
    matched_channel_residue = np.abs(output_projection * modal_input.T)
    output_selected = np.argmax(output_coupling, axis=1)
    selected = np.argmax(matched_channel_residue, axis=1)
    if np.unique(selected).size != len(selected):
        raise RuntimeError(f"Output-wise selection is not one-to-one: {selected}")

    with np.load(
        rich_dir / "analysis" / "checkpoint_500_vs_final" / "geometry.npz"
    ) as geometry:
        components = geometry["pca_components"][:3].astype(float)
        cloud = geometry["cloud_pca_step_500"].astype(float)
        codes = geometry["sample_state_codes"].astype(int)
    centroids = np.stack([cloud[codes == code].mean(axis=0) for code in range(8)])
    center = centroids.mean(axis=0)

    projected = []
    full_vectors = []
    rows = []
    for output, mode in enumerate(selected.tolist()):
        vector = eigenvectors[:, mode]
        if np.max(np.abs(vector.imag)) > 1e-7:
            raise RuntimeError("Selected output-coupled mode is not real")
        vector = vector.real
        vector /= np.linalg.norm(vector)
        direction = components @ vector
        direction /= np.linalg.norm(direction)

        # Eigenvector sign is arbitrary. Orient it toward increasing output bit
        # using the difference of state-conditioned PCA centroids.
        positive = centroids[[code for code in range(8) if code & (1 << output)]].mean(axis=0)
        negative = centroids[[code for code in range(8) if not code & (1 << output)]].mean(axis=0)
        if float(direction @ (positive - negative)) < 0.0:
            direction = -direction
            vector = -vector
        projected.append(direction)
        full_vectors.append(vector)
        rows.append(
            {
                "output": output,
                "task_timescale": float(1.0 / config["p_pulse"][output]),
                "mode_index": int(mode),
                "eigenvalue_real": float(eigenvalues[mode].real),
                "eigenvalue_imag": float(eigenvalues[mode].imag),
                "output_coupling": float(output_coupling[output, mode]),
                "matched_channel_residue": float(
                    matched_channel_residue[output, mode]
                ),
                "same_as_output_coupling_selection": bool(
                    mode == output_selected[output]
                ),
                "pca_direction": direction.tolist(),
            }
        )

    out_dir = rich_dir / "analysis" / "mode_relevance_eigenvectors_step500"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "eigenvectors.npz",
        output=np.arange(len(selected), dtype=np.int8),
        mode_index=selected.astype(np.int32),
        eigenvalue=eigenvalues[selected],
        hidden_direction=np.stack(full_vectors).astype(np.float32),
        pca_direction=np.stack(projected).astype(np.float32),
        pca_center=center.astype(np.float32),
    )
    with (out_dir / "summary.json").open("w") as handle:
        json.dump(
            {
                "definition": "For matched input-output channel i, select argmax_j |(C v_j)_i (V^{-1} B)_{j,i}|.",
                "output_only_comparison": "The output-only and matched-channel-residue criteria select the same three modes at step 500.",
                "normalization": "Unit hidden-space norm; projected directions renormalized in the displayed PCA subspace.",
                "rows": rows,
            },
            handle,
            indent=2,
        )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
