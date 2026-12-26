#!/usr/bin/env python3
"""Measure task-equivalent versus raw spectral realization quality."""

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

import numpy as np
import torch


def markov_sequence(A, B, C, horizon):
    result = np.empty((horizon, C.shape[0], B.shape[1]), dtype=np.float64)
    state = B.copy()
    for lag in range(horizon):
        result[lag] = C @ state
        state = A @ state
    return result


def realization_metrics(snapshot_path: Path, metadata_path: Path, horizon: int):
    blob = torch.load(snapshot_path, map_location="cpu", weights_only=False)
    metadata = json.loads(metadata_path.read_text())
    A = np.asarray(blob["J"], dtype=np.float64)
    alpha = np.asarray(blob["alphas"], dtype=np.float64)
    B = alpha[:, None] * np.asarray(blob["W_in"], dtype=np.float64)
    C = np.asarray(blob["W_out"], dtype=np.float64)
    learned = markov_sequence(A, B, C, horizon)
    target = np.asarray(metadata["markov_parameters"], dtype=np.float64)[:horizon, :, None]
    eigvals, left, right = None, None, None
    from scipy.linalg import eig

    eigvals, left, right = eig(A, left=True, right=True)
    residues = []
    strengths = []
    for index in range(len(eigvals)):
        overlap = left[:, index].conj() @ right[:, index]
        if abs(overlap) < np.finfo(float).eps:
            residue = np.zeros((C.shape[0], B.shape[1]), dtype=np.complex128)
        else:
            residue = (C @ right[:, index : index + 1]) @ (
                left[:, index : index + 1].conj().T @ B
            ) / overlap
        residues.append(residue)
        strengths.append(float(np.linalg.norm(residue, ord="fro")))
    error = learned - target
    weights = np.asarray(strengths)
    weights = weights / weights.sum() if weights.sum() else weights
    target_poles = np.asarray(
        [
            complex(row["real"], row["imag_abs"] * sign)
            for row in metadata["target_poles"]
            for sign in (1.0, -1.0)
        ]
    )
    raw_nearest = np.min(np.abs(eigvals[:, None] - target_poles[None, :]), axis=1)
    return {
        "markov_rmse": float(np.sqrt(np.mean(np.abs(error) ** 2))),
        "markov_relative_frobenius_error": float(
            np.linalg.norm(error) / np.linalg.norm(target)
        ),
        "uniform_mean_nearest_pole_error": float(np.mean(raw_nearest)),
        "residue_weighted_mean_nearest_pole_error": float(weights @ raw_nearest),
        "spectral_radius": float(np.max(np.abs(eigvals))),
        "effective_mode_count": float(
            1.0 / np.sum(weights**2) if np.sum(weights**2) else 0.0
        ),
        "top_modes": [
            {
                "eigenvalue_real": float(eigvals[index].real),
                "eigenvalue_imag": float(eigvals[index].imag),
                "residue_strength": strengths[index],
            }
            for index in np.argsort(-np.asarray(strengths))[:12]
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    sweep_dir = args.sweep_dir.resolve()
    out_dir = (args.out_dir or sweep_dir / "analysis").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    details = []
    for run in sweep_dir.glob("*/seed_*"):
        snapshot = run / "spectral_final.pt"
        metadata = run / "task_metadata.json"
        if not snapshot.exists() or not metadata.exists():
            continue
        metrics = realization_metrics(snapshot, metadata, args.horizon)
        seed = int(run.name.removeprefix("seed_"))
        row = {"condition": run.parent.name, "seed": seed}
        row.update({key: value for key, value in metrics.items() if key != "top_modes"})
        rows.append(row)
        details.append({**row, "top_modes": metrics["top_modes"]})
    if rows:
        with (out_dir / "realization_metrics.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out_dir / "realization_details.json").write_text(json.dumps(details, indent=2))
    print(f"analyzed {len(rows)} runs -> {out_dir}")


if __name__ == "__main__":
    main()
