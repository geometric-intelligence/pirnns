#!/usr/bin/env python3
"""Estimate minibatch signal-to-noise along the cubic functional tangent."""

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

from analyze_cubic_tangent_escape import (
    CheckpointRateRNN,
    filtered_cubic_validation,
    flattened_dot,
)
from run_cubic_tangent_pilot import training_batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output_path", type=Path)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--num-batches", type=int, default=32)
    parser.add_argument("--num-tangent-trajectories", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    with (args.run_dir / "run_config.yaml").open() as handle:
        config = yaml.safe_load(handle)
    path = args.run_dir / "checkpoints" / f"checkpoint-step={args.step:06d}.ckpt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    device = torch.device(args.device)
    model = CheckpointRateRNN(
        checkpoint,
        beta=float(config["activation_kwargs"]["beta"]),
        recurrent_gain=float(config["recurrent_gain"]),
    ).to(device)
    burn_in = int(config["loss_burn_in_steps"])
    val_inputs, component1, component3 = filtered_cubic_validation(
        args.num_tangent_trajectories,
        int(config["num_time_steps"]),
        0.9,
        int(config["validation_seed"]),
    )
    val_inputs = val_inputs.to(device)
    component1 = component1[:, burn_in:].to(device)
    component3 = component3[:, burn_in:].to(device)
    prediction, _ = model(val_inputs, burn_in)
    gram = torch.stack(
        [
            torch.stack(
                [(component1 * component1).mean(), (component1 * component3).mean()]
            ),
            torch.stack(
                [(component3 * component1).mean(), (component3 * component3).mean()]
            ),
        ]
    )
    correlations = torch.stack(
        [(prediction * component1).mean(), (prediction * component3).mean()]
    )
    coefficients = torch.linalg.solve(gram, correlations)
    parameters = tuple(model.parameters())
    cubic_tangent = tuple(
        value.detach()
        for value in torch.autograd.grad(coefficients[1], parameters)
    )

    rng = np.random.RandomState(10_000 + int(config["seed"]))
    velocities = []
    losses = []
    for _ in range(args.num_batches):
        inputs, targets = training_batch(
            rng,
            int(config["batch_size"]),
            int(config["num_time_steps"]),
            0.9,
        )
        outputs, _ = model(inputs.to(device), burn_in)
        loss = (outputs - targets[:, burn_in:].to(device)).square().mean()
        gradient = torch.autograd.grad(loss, parameters)
        velocities.append(-flattened_dot(cubic_tangent, gradient))
        losses.append(float(loss.detach()))

    values = np.asarray(velocities)
    result = {
        "run_dir": str(args.run_dir),
        "checkpoint": str(path),
        "step": args.step,
        "beta": float(config["activation_kwargs"]["beta"]),
        "num_batches": args.num_batches,
        "batch_size": int(config["batch_size"]),
        "cubic_coefficient": float(coefficients[1].detach()),
        "velocity_mean": float(values.mean()),
        "velocity_std": float(values.std(ddof=1)),
        "velocity_snr": float(values.mean() / values.std(ddof=1)),
        "positive_fraction": float((values > 0).mean()),
        "loss_mean": float(np.mean(losses)),
        "velocities": velocities,
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
