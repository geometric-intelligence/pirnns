#!/usr/bin/env python3
"""Measure the cubic tangent susceptibility along filtered-cubic training.

The diagnostic is intentionally standalone: it reconstructs the small rate RNN
directly from Lightning checkpoints, generates the deterministic validation set,
and differentiates the demixed cubic recovery coefficient with respect to the
trainable weights.  This avoids requiring the original training environment.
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
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml


CHECKPOINT_STEP = re.compile(r"checkpoint-step=(\d+)\.ckpt$")


def filtered_cubic_validation(
    num_trajectories: int,
    num_time_steps: int,
    pole: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return inputs and the two normalized filtered-Hermite contributions."""
    rng = np.random.RandomState(seed)
    raw = rng.standard_normal((num_trajectories, num_time_steps)).astype(np.float32)
    phi1 = raw
    phi3 = (raw**3 - 3.0 * raw) / math.sqrt(6.0)
    innovations = np.stack(
        [math.sqrt(3.0 / 5.0) * phi1, math.sqrt(2.0 / 5.0) * phi3], axis=-1
    ).astype(np.float32)
    components = np.empty_like(innovations)
    previous = np.zeros((num_trajectories, 2), dtype=np.float32)
    innovation_scale = math.sqrt(1.0 - pole**2)
    for time_index in range(num_time_steps):
        previous = pole * previous + innovation_scale * innovations[:, time_index]
        components[:, time_index] = previous
    return (
        torch.from_numpy(raw[..., None]),
        torch.from_numpy(components[..., 0]),
        torch.from_numpy(components[..., 1]),
    )


class CheckpointRateRNN(torch.nn.Module):
    """Minimal implementation of the bias-free rate RNN used in Figure 4."""

    def __init__(self, checkpoint: dict, beta: float, recurrent_gain: float) -> None:
        super().__init__()
        state = checkpoint["state_dict"]
        self.w_in = torch.nn.Parameter(state["model.rnn_step.W_in.weight"].clone())
        self.w_rec = torch.nn.Parameter(state["model.rnn_step.W_rec.weight"].clone())
        self.w_out = torch.nn.Parameter(state["model.W_out.weight"].clone())
        self.beta = float(beta)
        self.recurrent_gain = float(recurrent_gain)
        self.register_buffer("alphas", state["model.rnn_step.alphas"].clone())

    def activation(self, value: torch.Tensor) -> torch.Tensor:
        if self.beta == 0.0:
            return value
        return torch.tanh(self.beta * value) / self.beta

    def forward(
        self, inputs: torch.Tensor, burn_in: int
    ) -> tuple[torch.Tensor, dict[str, float]]:
        hidden = torch.zeros(
            inputs.shape[0], self.w_rec.shape[0], dtype=inputs.dtype, device=inputs.device
        )
        outputs: list[torch.Tensor] = []
        curvature_sum = 0.0
        curvature_sq_sum = 0.0
        preactivation_sq_sum = 0.0
        curvature_count = 0
        for time_index in range(inputs.shape[1]):
            preactivation = (
                self.recurrent_gain * F.linear(hidden, self.w_rec)
                + F.linear(inputs[:, time_index], self.w_in)
            )
            hidden = (1.0 - self.alphas) * hidden + self.alphas * self.activation(
                preactivation
            )
            if time_index >= burn_in:
                outputs.append(F.linear(hidden, self.w_out)[:, 0])
                with torch.no_grad():
                    preactivation_sq_sum += float(preactivation.square().sum())
                    curvature_count += preactivation.numel()
                    if self.beta != 0.0:
                        tanh_value = torch.tanh(self.beta * preactivation)
                        sech_sq = 1.0 - tanh_value.square()
                        third = (
                            -2.0
                            * self.beta**2
                            * sech_sq
                            * (1.0 - 3.0 * tanh_value.square())
                        )
                        curvature_sum += float(third.sum())
                        curvature_sq_sum += float(third.square().sum())
        predictions = torch.stack(outputs, dim=1)
        statistics = {
            "preactivation_rms": math.sqrt(preactivation_sq_sum / curvature_count),
            "activation_third_mean": curvature_sum / curvature_count,
            "activation_third_rms": math.sqrt(curvature_sq_sum / curvature_count),
        }
        return predictions, statistics


def flattened_dot(left: tuple[torch.Tensor, ...], right: tuple[torch.Tensor, ...]) -> float:
    return float(sum((a * b).sum() for a, b in zip(left, right, strict=True)).detach())


def squared_norm(values: tuple[torch.Tensor, ...]) -> float:
    return flattened_dot(values, values)


def checkpoint_step(path: Path, checkpoint: dict) -> int:
    if path.name == "untrained.ckpt":
        return 0
    match = CHECKPOINT_STEP.match(path.name)
    if match:
        return int(match.group(1))
    if path.name.startswith("validation-schedule-step="):
        return int(path.stem.rsplit("=", 1)[1])
    return int(checkpoint.get("global_step", 0))


def adam_history_velocity(
    checkpoint: dict,
    recovery_gradient: tuple[torch.Tensor, ...],
) -> float:
    """First-order change in cubic recovery from the stored Adam direction."""
    optimizer_states = checkpoint.get("optimizer_states", [])
    if not optimizer_states:
        return float("nan")
    optimizer = optimizer_states[0]
    group = optimizer["param_groups"][0]
    beta1, beta2 = group["betas"]
    epsilon = group["eps"]
    learning_rate = group["lr"]
    total = 0.0
    # Parameter ids 0, 1, and 2 are W_in, W_rec, and W_out.  W_h_init is
    # frozen in these runs and has no optimizer state.
    for parameter_id, gradient in zip(group["params"][:3], recovery_gradient, strict=True):
        state = optimizer["state"].get(parameter_id)
        if state is None:
            return float("nan")
        step = int(state["step"].item())
        first = state["exp_avg"] / (1.0 - beta1**step)
        second = state["exp_avg_sq"] / (1.0 - beta2**step)
        total -= learning_rate * float((gradient * first / (second.sqrt() + epsilon)).sum())
    return total


def adam_preconditioned_cubic_rate(
    checkpoint: dict,
    recovery_gradient: tuple[torch.Tensor, ...],
    cubic_correlation_gradient: tuple[torch.Tensor, ...],
) -> float:
    """Positive local cubic rate under the checkpoint's frozen Adam metric.

    This is the diagonal-preconditioned analogue of ``cubic_self_rate_gd``.
    It freezes Adam's second moment but replaces the momentum direction by the
    population cubic-residual gradient, isolating accessibility of that mode.
    The returned value includes the learning rate and is therefore in recovery
    coefficient per optimizer step.
    """
    optimizer_states = checkpoint.get("optimizer_states", [])
    if not optimizer_states:
        return float("nan")
    optimizer = optimizer_states[0]
    group = optimizer["param_groups"][0]
    _, beta2 = group["betas"]
    epsilon = group["eps"]
    learning_rate = group["lr"]
    total = 0.0
    for parameter_id, grad_a3, grad_d3 in zip(
        group["params"][:3],
        recovery_gradient,
        cubic_correlation_gradient,
        strict=True,
    ):
        state = optimizer["state"].get(parameter_id)
        if state is None:
            return float("nan")
        step = int(state["step"].item())
        second = state["exp_avg_sq"] / (1.0 - beta2**step)
        total += float((grad_a3 * grad_d3 / (second.sqrt() + epsilon)).sum())
    return 2.0 * learning_rate * total


def analyze_checkpoint(
    path: Path,
    config: dict,
    inputs: torch.Tensor,
    component1: torch.Tensor,
    component3: torch.Tensor,
    device: torch.device,
) -> dict[str, float | int | str]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = CheckpointRateRNN(
        checkpoint,
        beta=float(config["activation_kwargs"]["beta"]),
        recurrent_gain=float(config["recurrent_gain"]),
    ).to(device)
    model.eval()
    scored1 = component1[:, int(config["loss_burn_in_steps"]) :].to(device)
    scored3 = component3[:, int(config["loss_burn_in_steps"]) :].to(device)
    predictions, activation_stats = model(
        inputs.to(device), int(config["loss_burn_in_steps"])
    )
    target = scored1 + scored3

    gram = torch.stack(
        [
            torch.stack([(scored1 * scored1).mean(), (scored1 * scored3).mean()]),
            torch.stack([(scored3 * scored1).mean(), (scored3 * scored3).mean()]),
        ]
    )
    correlations = torch.stack(
        [(predictions * scored1).mean(), (predictions * scored3).mean()]
    )
    coefficients = torch.linalg.solve(gram, correlations)
    loss = (predictions - target).square().mean()
    parameters = tuple(model.parameters())
    grad_a3 = torch.autograd.grad(coefficients[1], parameters, retain_graph=True)
    grad_d3 = torch.autograd.grad(correlations[1], parameters, retain_graph=True)
    grad_loss = torch.autograd.grad(loss, parameters, create_graph=True)

    tangent_norm = math.sqrt(squared_norm(grad_a3))
    unit_cubic = tuple(value.detach() / max(tangent_norm, 1e-20) for value in grad_a3)
    directional_derivative = sum(
        (gradient * direction).sum()
        for gradient, direction in zip(grad_loss, unit_cubic, strict=True)
    )
    hessian_vector = torch.autograd.grad(directional_derivative, parameters)
    cubic_rayleigh = flattened_dot(unit_cubic, hessian_vector)

    cubic_self_rate = 2.0 * flattened_dot(grad_a3, grad_d3)
    full_gradient_flow_velocity = -flattened_dot(grad_a3, grad_loss)
    record: dict[str, float | int | str] = {
        "checkpoint": str(path),
        "step": checkpoint_step(path, checkpoint),
        "beta": float(config["activation_kwargs"]["beta"]),
        "num_trajectories": int(inputs.shape[0]),
        "validation_mse": float(loss.detach()),
        "linear_coefficient": float(coefficients[0].detach()),
        "cubic_coefficient": float(coefficients[1].detach()),
        "cubic_tangent_grad_norm": tangent_norm,
        "cubic_self_rate_gd": cubic_self_rate,
        "full_velocity_gd": full_gradient_flow_velocity,
        "loss_hessian_cubic_rayleigh": cubic_rayleigh,
        "adam_history_delta_a3": adam_history_velocity(checkpoint, grad_a3),
        "adam_cubic_rate_per_step": adam_preconditioned_cubic_rate(
            checkpoint, grad_a3, grad_d3
        ),
        **activation_stats,
    }
    return record


def selected_checkpoints(run_dir: Path) -> list[Path]:
    directory = run_dir / "checkpoints"
    paths = [directory / "untrained.ckpt"]
    paths.extend(sorted(directory.glob("checkpoint-step=*.ckpt")))
    paths.extend(sorted(directory.glob("validation-schedule-step=*.ckpt")))
    existing = [path for path in paths if path.is_file()]
    # A validation-schedule boundary and a periodic callback can save the same
    # optimizer step. Prefer the ordinary periodic checkpoint in that case.
    by_step: dict[int, Path] = {}
    for path in existing:
        lightweight = {"global_step": 0}
        step = checkpoint_step(path, lightweight)
        by_step.setdefault(step, path)
        if path.name.startswith("checkpoint-step="):
            by_step[step] = path
    return [by_step[step] for step in sorted(by_step)]


def write_outputs(records: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "tangent_escape_metrics.json").open("w") as handle:
        json.dump(records, handle, indent=2)
    with (output_dir / "tangent_escape_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    steps = np.asarray([record["step"] for record in records])
    figure, axes = plt.subplots(2, 2, figsize=(8.2, 5.8), constrained_layout=True)
    axes[0, 0].plot(steps, [record["cubic_coefficient"] for record in records], "o-")
    axes[0, 0].axhline(0.05, color="0.5", linestyle="--", linewidth=1)
    axes[0, 0].set_ylabel("Demixed cubic coefficient")
    axes[0, 1].plot(steps, [record["validation_mse"] for record in records], "o-")
    axes[0, 1].axhline(0.36, color="0.5", linestyle="--", linewidth=1)
    axes[0, 1].set_ylabel("Validation MSE")
    axes[1, 0].semilogy(
        steps, [max(record["cubic_self_rate_gd"], 1e-20) for record in records], "o-"
    )
    axes[1, 0].set_ylabel("Cubic tangent rate (GD)")
    axes[1, 1].plot(
        steps, [record["adam_cubic_rate_per_step"] for record in records], "o-"
    )
    axes[1, 1].set_ylabel("Adam-metric cubic rate / step")
    for axis in axes.flat:
        axis.set_xlabel("Optimizer step")
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(output_dir / "tangent_escape_diagnostic.png", dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--num-trajectories", type=int, default=128)
    parser.add_argument("--max-checkpoints", type=int)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    with (args.run_dir / "run_config.yaml").open() as handle:
        config = yaml.safe_load(handle)
    inputs, component1, component3 = filtered_cubic_validation(
        args.num_trajectories,
        int(config["num_time_steps"]),
        float(config["pole_radius"]),
        int(config["validation_seed"]),
    )
    paths = selected_checkpoints(args.run_dir)
    if args.max_checkpoints is not None:
        paths = paths[: args.max_checkpoints]
    if not paths:
        raise FileNotFoundError(f"No checkpoints found in {args.run_dir / 'checkpoints'}")
    device = torch.device(args.device)
    records = []
    for index, path in enumerate(paths, start=1):
        print(f"[{index}/{len(paths)}] {path.name}", flush=True)
        records.append(
            analyze_checkpoint(
                path, config, inputs, component1, component3, device
            )
        )
    records.sort(key=lambda record: record["step"])
    write_outputs(records, args.output_dir)
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
