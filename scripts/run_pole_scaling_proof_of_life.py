#!/usr/bin/env python3
"""Train modal linear RNNs on an orthogonal many-pole scaling task.

The task is constructed so that its population-optimal width-N loss is known:

    L_N^* = sum_{j>N} e_j / sum_j e_j,

where e_j follows a prescribed power law.  The trained model is a real-pole
linear RNN in modal coordinates, with dense input and output maps.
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
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--modes", type=int, default=64)
    parser.add_argument("--widths", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64])
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--horizon-train", type=int, default=128)
    parser.add_argument("--horizon-eval", type=int, default=512)
    parser.add_argument("--min-tau", type=float, default=2.0)
    parser.add_argument("--max-tau", type=float, default=64.0)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def task_parameters(
    modes: int,
    alpha: float,
    min_tau: float,
    max_tau: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Largest-energy modes also receive the longest timescales.  Energies are
    # normalized so that mean target variance is one.
    indices = torch.arange(1, modes + 1, device=device, dtype=torch.float32)
    energies = indices.pow(-(1.0 + alpha))
    energies = modes * energies / energies.sum()
    taus = torch.logspace(
        math.log10(max_tau),
        math.log10(min_tau),
        modes,
        device=device,
    )
    poles = torch.exp(-1.0 / taus)
    residues = torch.sqrt(energies * (1.0 - poles.square()))
    return energies, poles, residues


def dense_target(
    residues: torch.Tensor,
    poles: torch.Tensor,
    horizon: int,
) -> torch.Tensor:
    lag = torch.arange(horizon, device=poles.device, dtype=poles.dtype)[:, None]
    diagonal = residues[None, :] * poles[None, :].pow(lag)
    return torch.diag_embed(diagonal)


class ModalLinearRNN(torch.nn.Module):
    def __init__(self, width: int, channels: int, pole_min: float, pole_max: float):
        super().__init__()
        initial_poles = torch.empty(width).uniform_(pole_min, pole_max)
        initial_poles = initial_poles.clamp(1e-4, 1.0 - 1e-4)
        self.raw_poles = torch.nn.Parameter(torch.logit(initial_poles))
        self.input = torch.nn.Parameter(torch.empty(width, channels))
        self.output = torch.nn.Parameter(torch.empty(channels, width))
        torch.nn.init.xavier_normal_(self.input, gain=0.2)
        torch.nn.init.xavier_normal_(self.output, gain=0.2)

    def poles(self) -> torch.Tensor:
        return 0.999 * torch.sigmoid(self.raw_poles)

    def markov_parameters(self, horizon: int) -> torch.Tensor:
        poles = self.poles()
        lag = torch.arange(horizon, device=poles.device, dtype=poles.dtype)[:, None]
        powers = poles[None, :].pow(lag)
        return torch.einsum("on,kn,ni->koi", self.output, powers, self.input)


def normalized_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (prediction - target).square().sum() / target.square().sum()


def finite_horizon_oracle(
    energies: torch.Tensor,
    poles: torch.Tensor,
    width: int,
    horizon: int,
) -> float:
    captured = energies * (1.0 - poles.pow(2 * horizon))
    return float(captured[width:].sum() / captured.sum())


def train_width(
    args: argparse.Namespace,
    width: int,
    energies: torch.Tensor,
    task_poles: torch.Tensor,
    target_train: torch.Tensor,
    target_eval: torch.Tensor,
) -> dict:
    device = target_train.device
    model = ModalLinearRNN(
        width=width,
        channels=args.modes,
        pole_min=float(task_poles.min()),
        pole_max=float(task_poles.max()),
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    oracle_train = finite_horizon_oracle(
        energies, task_poles, width, args.horizon_train
    )
    history: list[dict[str, float | int]] = []
    started = time.time()
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    consecutive_close = 0

    for step in range(args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        prediction = model.markov_parameters(args.horizon_train)
        loss = normalized_loss(prediction, target_train)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss for width={width}, step={step}")
        if step > 0:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

        value = float(loss.detach())
        if value < best_loss:
            best_loss = value
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

        tolerance = max(2e-4, 0.03 * max(oracle_train, 1e-3))
        if value <= oracle_train + tolerance:
            consecutive_close += 1
        else:
            consecutive_close = 0

        if step % args.log_every == 0 or step == args.steps:
            elapsed = time.time() - started
            history.append({"step": step, "loss": value, "elapsed_seconds": elapsed})
            print(
                f"seed={args.seed} alpha={args.alpha:g} width={width:3d} "
                f"step={step:4d} loss={value:.6g} oracle={oracle_train:.6g} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )
        if consecutive_close >= 50:
            break

    if best_state is None:
        raise RuntimeError("Training produced no model state")
    model.load_state_dict(best_state)
    with torch.no_grad():
        prediction_eval = model.markov_parameters(args.horizon_eval)
        eval_loss = float(normalized_loss(prediction_eval, target_eval))
        target_by_output = target_eval.square().sum(dim=(0, 2))
        error_by_output = (prediction_eval - target_eval).square().sum(dim=(0, 2))
        recovery = 1.0 - error_by_output / target_by_output.clamp_min(1e-12)
        learned_poles = torch.sort(model.poles()).values.cpu().tolist()

    oracle_eval = finite_horizon_oracle(
        energies, task_poles, width, args.horizon_eval
    )
    return {
        "width": width,
        "steps_completed": history[-1]["step"],
        "train_best_loss": best_loss,
        "eval_loss": eval_loss,
        "oracle_train_loss": oracle_train,
        "oracle_eval_loss": oracle_eval,
        "oracle_infinite_loss": float(energies[width:].sum() / energies.sum()),
        "elapsed_seconds": time.time() - started,
        "learned_poles": learned_poles,
        "recovery_by_channel": recovery.cpu().tolist(),
        "history": history,
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)

    energies, task_poles, residues = task_parameters(
        args.modes, args.alpha, args.min_tau, args.max_tau, device
    )
    target_train = dense_target(residues, task_poles, args.horizon_train)
    target_eval = dense_target(residues, task_poles, args.horizon_eval)

    config = vars(args).copy()
    config["output"] = str(args.output)
    config["torch_version"] = torch.__version__
    config["device_name"] = (
        torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    )
    config["task_energies"] = energies.detach().cpu().tolist()
    config["task_poles"] = task_poles.detach().cpu().tolist()
    atomic_json(args.output / "config.json", config)

    results: list[dict] = []
    sweep_started = time.time()
    for width in args.widths:
        result = train_width(
            args,
            width,
            energies,
            task_poles,
            target_train,
            target_eval,
        )
        results.append(result)
        atomic_json(
            args.output / "results.json",
            {
                "complete": False,
                "elapsed_seconds": time.time() - sweep_started,
                "results": results,
            },
        )

    atomic_json(
        args.output / "results.json",
        {
            "complete": True,
            "elapsed_seconds": time.time() - sweep_started,
            "results": results,
        },
    )
    print(f"Completed sweep in {time.time() - sweep_started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
