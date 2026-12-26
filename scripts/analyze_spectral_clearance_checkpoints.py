#!/usr/bin/env python3
"""Measure pole-centered and mode-centered spectral clearance through training."""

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
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


TARGETS = np.array([0.99, 0.995, 0.9975], dtype=np.complex128)
GAINS = [0.3, 0.5, 0.7, 0.9, 0.99]


def checkpoint_files(run_dir: Path) -> list[tuple[int, Path]]:
    files = [(0, run_dir / "checkpoints" / "untrained.ckpt")]
    for path in sorted((run_dir / "checkpoints").glob("checkpoint-step=*.ckpt")):
        step = int(path.stem.split("=")[-1])
        files.append((step, path))
    return files


def spectrum(gain: float, filename: Path) -> np.ndarray:
    state = torch.load(filename, map_location="cpu", weights_only=False)["state_dict"]
    weights = state["model.rnn_step.W_rec.weight"].detach().cpu().numpy().astype(np.float64)
    alphas = state["model.rnn_step.alphas"].detach().cpu().numpy().astype(np.float64).reshape(-1)
    n = weights.shape[0]
    jacobian = np.diag(1.0 - alphas) + alphas[:, None] * (gain / np.sqrt(n)) * weights
    return np.linalg.eigvals(jacobian)


def analyze_run(args: tuple[float, int, str]) -> list[dict]:
    gain, seed, run_name = args
    snapshots = [(step, spectrum(gain, path)) for step, path in checkpoint_files(Path(run_name))]

    final_step, final_eigs = snapshots[-1]
    target_rows, eig_cols = linear_sum_assignment(np.abs(TARGETS[:, None] - final_eigs[None, :]))
    tracked = np.empty(len(TARGETS), dtype=np.complex128)
    tracked[target_rows] = final_eigs[eig_cols]

    rows = []
    for step, eigvals in reversed(snapshots):
        track_rows, eig_cols = linear_sum_assignment(np.abs(tracked[:, None] - eigvals[None, :]))
        matched = np.empty(len(TARGETS), dtype=np.complex128)
        matched[track_rows] = eigvals[eig_cols]
        bulk_mask = np.ones(len(eigvals), dtype=bool)
        bulk_mask[eig_cols] = False
        bulk = eigvals[bulk_mask]
        rows.append({
            "gain": gain,
            "seed": seed,
            "step": step,
            "target_clearance": np.min(np.abs(TARGETS[:, None] - bulk[None, :]), axis=1).tolist(),
            "mode_clearance": np.min(np.abs(matched[:, None] - bulk[None, :]), axis=1).tolist(),
            "matched": [[z.real, z.imag] for z in matched],
            "final_spectrum": (
                [[z.real, z.imag] for z in eigvals] if step == final_step and seed == 0 else None
            ),
        })
        tracked = matched
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    parser.add_argument(
        "--gains",
        type=float,
        nargs="+",
        default=GAINS,
        help="Gain values to analyze (default: the full gain sweep).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(range(3)),
        help="Seed indices to analyze (default: 0 1 2).",
    )
    args = parser.parse_args()

    jobs: list[tuple[float, int, str]] = []
    for gain in args.gains:
        for seed in args.seeds:
            condition = f"s1_g{gain}"
            if not (args.root / condition).exists():
                condition = f"g{gain}"
            run_dir = args.root / condition / f"seed_{seed}"
            jobs.append((gain, seed, str(run_dir)))

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(analyze_run, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            if index % 2 == 0:
                print(f"completed {index}/{len(jobs)}", flush=True)

    rows.sort(key=lambda row: (row["gain"], row["seed"], row["step"]))
    payload = {
        "targets": [[z.real, z.imag] for z in TARGETS],
        "taus": [100, 200, 400],
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")))
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
