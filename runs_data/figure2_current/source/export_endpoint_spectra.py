#!/usr/bin/env python3
"""Export initial and latest-checkpoint eigenvalues for selected gain-sweep runs."""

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


def spectrum(gain: float, checkpoint: Path) -> np.ndarray:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    weights = state["model.rnn_step.W_rec.weight"].detach().cpu().numpy().astype(np.float64)
    alphas = state["model.rnn_step.alphas"].detach().cpu().numpy().astype(np.float64).reshape(-1)
    n = weights.shape[0]
    jacobian = np.diag(1.0 - alphas) + alphas[:, None] * (gain / np.sqrt(n)) * weights
    return np.linalg.eigvals(jacobian)


def pairs(values: np.ndarray) -> list[list[float]]:
    return [[float(value.real), float(value.imag)] for value in values]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gain", type=float, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()

    payload = {}
    condition = args.root / f"s1_g{args.gain}"
    if not condition.exists():
        condition = args.root / f"g{args.gain}"
    for seed in args.seeds:
        run = condition / f"seed_{seed}"
        checkpoints = sorted((run / "checkpoints").glob("checkpoint-step=*.ckpt"))
        if not checkpoints:
            raise FileNotFoundError(f"No saved checkpoints in {run}")
        initial = spectrum(args.gain, run / "checkpoints" / "untrained.ckpt")
        final = spectrum(args.gain, checkpoints[-1])
        payload[f"{args.gain}_{seed}"] = {
            "initial": pairs(initial),
            "final": pairs(final),
            "final_checkpoint": checkpoints[-1].name,
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")))
    print(args.output)


if __name__ == "__main__":
    main()
