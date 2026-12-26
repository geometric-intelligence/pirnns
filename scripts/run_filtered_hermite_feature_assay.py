#!/usr/bin/env python3
"""Compact instantaneous feature-synthesis control for Hermite orders 1--4."""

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

import torch
import torch.nn as nn

from learning_dynamics.rnns.activations import resolve_activation


def normalized_hermite_features(inputs: torch.Tensor, max_order: int = 4):
    previous = torch.ones_like(inputs)
    current = inputs
    features = [current]
    for degree in range(1, max_order):
        previous, current = current, inputs * current - degree * previous
        features.append(current / math.sqrt(math.factorial(degree + 1)))
    return torch.cat(features, dim=-1)


class FeatureNetwork(nn.Module):
    def __init__(self, activation_name: str, width: int) -> None:
        super().__init__()
        activation_factory = resolve_activation(
            activation_name,
            {"coefficient": 0.5}
            if activation_name == "ResidualQuadratic"
            else None,
        )
        self.network = nn.Sequential(
            nn.Linear(1, width),
            activation_factory(),
            nn.Linear(width, width),
            activation_factory(),
            nn.Linear(width, 4),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


def r_squared(prediction: torch.Tensor, target: torch.Tensor) -> list[float]:
    residual = ((prediction - target) ** 2).mean(dim=0)
    variance = ((target - target.mean(dim=0)) ** 2).mean(dim=0)
    return (1.0 - residual / variance).detach().cpu().tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activation", required=True, choices=[
        "Tanh", "ReLU", "ResidualQuadratic"
    ])
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--validation-size", type=int, default=16384)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-threads", type=int, default=2)
    args = parser.parse_args()

    torch.set_num_threads(args.num_threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = FeatureNetwork(args.activation, args.width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    validation_generator = torch.Generator().manual_seed(10000 + args.seed)
    validation_input = torch.randn(
        args.validation_size, 1, generator=validation_generator
    ).to(device)
    validation_target = normalized_hermite_features(validation_input)
    records = []

    for step in range(args.steps + 1):
        if step % args.log_every == 0 or step == args.steps:
            model.eval()
            with torch.inference_mode():
                prediction = model(validation_input)
                records.append(
                    {
                        "step": step,
                        "loss": float(((prediction - validation_target) ** 2).mean()),
                        "r_squared": r_squared(prediction, validation_target),
                    }
                )
            model.train()
        if step == args.steps:
            break
        inputs = torch.randn(args.batch_size, 1, device=device)
        targets = normalized_hermite_features(inputs)
        loss = ((model(inputs) - targets) ** 2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    run_dir = args.output_dir / args.activation.lower() / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "activation": args.activation,
        "seed": args.seed,
        "orders": [1, 2, 3, 4],
        "width": args.width,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "analytic_linear_r_squared": [1.0, 0.0, 0.0, 0.0],
        "records": records,
    }
    (run_dir / "metrics.json").write_text(json.dumps(payload, indent=2))
    torch.save(model.state_dict(), run_dir / "model.pt")
    print(json.dumps(records[-1]))


if __name__ == "__main__":
    main()
