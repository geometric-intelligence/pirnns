#!/usr/bin/env python3
"""Run a checkpoint-dense filtered-cubic pilot without Lightning dependencies."""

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
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from analyze_cubic_tangent_escape import CheckpointRateRNN, filtered_cubic_validation


def training_batch(
    rng: np.random.RandomState,
    batch_size: int,
    num_time_steps: int,
    pole: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    raw = rng.standard_normal((batch_size, num_time_steps)).astype(np.float32)
    phi1 = raw
    phi3 = (raw**3 - 3.0 * raw) / math.sqrt(6.0)
    innovations = np.stack(
        [math.sqrt(3.0 / 5.0) * phi1, math.sqrt(2.0 / 5.0) * phi3], axis=-1
    ).astype(np.float32)
    components = np.empty_like(innovations)
    previous = np.zeros((batch_size, 2), dtype=np.float32)
    scale = math.sqrt(1.0 - pole**2)
    for time_index in range(num_time_steps):
        previous = pole * previous + scale * innovations[:, time_index]
        components[:, time_index] = previous
    return torch.from_numpy(raw[..., None]), torch.from_numpy(components.sum(axis=-1))


def initial_checkpoint(hidden_size: int, init_scale: float, seed: int) -> dict:
    torch.manual_seed(seed)
    w_in = torch.empty(hidden_size, 1)
    torch.nn.init.xavier_uniform_(w_in)
    w_in.mul_(init_scale)
    w_rec = torch.empty(hidden_size, hidden_size)
    torch.nn.init.normal_(w_rec, std=1.0 / math.sqrt(hidden_size))
    w_rec.mul_(init_scale)
    w_out = torch.empty(1, hidden_size)
    torch.nn.init.xavier_uniform_(w_out)
    w_out.mul_(init_scale)
    tau = torch.ones(hidden_size)
    alpha = 1.0 - torch.exp(-1.0 / tau)
    return {
        "state_dict": {
            "model.rnn_step._dt_val": torch.tensor(1.0),
            "model.rnn_step.time_constants": tau,
            "model.rnn_step.alphas": alpha,
            "model.rnn_step.W_in.weight": w_in,
            "model.rnn_step.W_rec.weight": w_rec,
            "model.W_out.weight": w_out,
            "model.W_h_init.weight": torch.zeros(hidden_size, 1),
        },
        "global_step": 0,
        "optimizer_states": [],
    }


def checkpoint_payload(
    model: CheckpointRateRNN, optimizer: torch.optim.Adam, step: int
) -> dict:
    return {
        "state_dict": {
            "model.rnn_step._dt_val": torch.tensor(1.0),
            "model.rnn_step.time_constants": torch.ones_like(model.alphas),
            "model.rnn_step.alphas": model.alphas.detach().cpu(),
            "model.rnn_step.W_in.weight": model.w_in.detach().cpu(),
            "model.rnn_step.W_rec.weight": model.w_rec.detach().cpu(),
            "model.W_out.weight": model.w_out.detach().cpu(),
            "model.W_h_init.weight": torch.zeros(model.w_rec.shape[0], 1),
        },
        "global_step": int(step),
        "optimizer_states": [optimizer.state_dict()],
    }


@torch.no_grad()
def validation_metrics(
    model: CheckpointRateRNN,
    inputs: torch.Tensor,
    component1: torch.Tensor,
    component3: torch.Tensor,
    burn_in: int,
) -> dict[str, float]:
    prediction, _ = model(inputs, burn_in)
    scored1 = component1[:, burn_in:]
    scored3 = component3[:, burn_in:]
    gram = torch.stack(
        [
            torch.stack([(scored1 * scored1).mean(), (scored1 * scored3).mean()]),
            torch.stack([(scored3 * scored1).mean(), (scored3 * scored3).mean()]),
        ]
    )
    correlations = torch.stack(
        [(prediction * scored1).mean(), (prediction * scored3).mean()]
    )
    coefficients = torch.linalg.solve(gram, correlations)
    return {
        "loss": float((prediction - scored1 - scored3).square().mean()),
        "linear_coefficient": float(coefficients[0]),
        "cubic_coefficient": float(coefficients[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--beta", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-time-steps", type=int, default=256)
    parser.add_argument("--burn-in", type=int, default=128)
    parser.add_argument("--num-val-trajectories", type=int, default=128)
    parser.add_argument("--init-scale", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    config = {
        "activation_kwargs": {"beta": args.beta},
        "recurrent_gain": 0.5,
        "loss_burn_in_steps": args.burn_in,
        "num_time_steps": args.num_time_steps,
        "pole_radius": 0.9,
        "validation_seed": 2718,
        "hidden_size": args.hidden_size,
        "batch_size": args.batch_size,
        "num_val_trajectories": args.num_val_trajectories,
        "global_init_scale": args.init_scale,
        "learning_rate": args.learning_rate,
        "optimizer_name": "adam",
        "gradient_clip_val": 1.0,
        "seed": args.seed,
        "max_steps": args.max_steps,
        "pilot_runner": "run_cubic_tangent_pilot.py",
    }
    with (args.output_dir / "run_config.yaml").open("w") as handle:
        yaml.safe_dump(config, handle, sort_keys=True)

    initial = initial_checkpoint(args.hidden_size, args.init_scale, args.seed)
    torch.save(initial, checkpoint_dir / "untrained.ckpt")
    device = torch.device(args.device)
    model = CheckpointRateRNN(initial, args.beta, recurrent_gain=0.5).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    rng = np.random.RandomState(args.seed)
    val_inputs, val1, val3 = filtered_cubic_validation(
        args.num_val_trajectories, args.num_time_steps, 0.9, 2718
    )
    val_inputs, val1, val3 = val_inputs.to(device), val1.to(device), val3.to(device)

    records = [{"step": 0, **validation_metrics(model, val_inputs, val1, val3, args.burn_in)}]
    print(json.dumps(records[-1]), flush=True)
    model.train()
    for step in range(1, args.max_steps + 1):
        inputs, targets = training_batch(
            rng, args.batch_size, args.num_time_steps, 0.9
        )
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        predictions, _ = model(inputs, args.burn_in)
        loss = (predictions - targets[:, args.burn_in :]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % args.checkpoint_every == 0 or step == args.max_steps:
            model.eval()
            metrics = validation_metrics(model, val_inputs, val1, val3, args.burn_in)
            records.append({"step": step, **metrics})
            torch.save(
                checkpoint_payload(model, optimizer, step),
                checkpoint_dir / f"checkpoint-step={step:06d}.ckpt",
            )
            print(json.dumps(records[-1]), flush=True)
            model.train()

    with (args.output_dir / "training_losses.json").open("w") as handle:
        json.dump(records, handle, indent=2)


if __name__ == "__main__":
    main()
