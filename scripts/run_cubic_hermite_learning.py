#!/usr/bin/env python3
"""Train paired MLPs on linear, Hermite-residual, and cubic targets.

The primary loss is a deterministic approximation to the Gaussian population MSE
using probabilists' Gauss--Hermite quadrature.  Every metric checkpoint projects the
learned scalar function onto normalized and unnormalized probabilists' Hermites.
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
import copy
import json
import math
import os
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from scipy.special import roots_hermitenorm


TARGETS = ("linear_only", "residual_only", "cubic_mixture")
ACTIVATIONS = ("tanh", "relu", "residual_quadratic")
TARGET_A = {
    "linear_only": {1: 3.0},
    "residual_only": {3: 1.0},
    "cubic_mixture": {1: 3.0, 3: 1.0},
}


class ResidualQuadratic(nn.Module):
    """Dependency-light copy of the project's stabilized residual quadratic."""

    def __init__(self, coefficient: float = 0.5) -> None:
        super().__init__()
        self.coefficient = float(coefficient)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        squared = inputs.square()
        return inputs + self.coefficient * squared / (1.0 + squared)


@dataclass(frozen=True)
class RunConfig:
    target: str
    seed: int
    activation: str
    activation_coefficient: float
    width: int
    steps: int
    learning_rate: float
    init_scale: float
    quadrature_points: int
    max_order: int
    metric_every_early: int
    metric_every_late: int
    metric_switch_step: int
    save_every: int
    mc_eval_size: int
    mc_eval_every: int
    mc_eval_seed: int
    visualization_points: int
    optimizer: str
    bias: bool
    parameter_dtype: str
    metric_dtype: str
    device: str
    num_threads: int


class CubicMLP(nn.Module):
    """Two-hidden-layer scalar MLP used in the cubic-Hermite assay."""

    def __init__(
        self,
        width: int,
        bias: bool = False,
        activation: str = "tanh",
        activation_coefficient: float = 0.5,
    ) -> None:
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(
                f"Unknown activation {activation!r}; choose from {ACTIVATIONS}"
            )

        def make_activation() -> nn.Module:
            if activation == "tanh":
                return nn.Tanh()
            if activation == "relu":
                return nn.ReLU()
            return ResidualQuadratic(coefficient=activation_coefficient)

        self.network = nn.Sequential(
            nn.Linear(1, width, bias=bias),
            make_activation(),
            nn.Linear(width, width, bias=bias),
            make_activation(),
            nn.Linear(width, 1, bias=bias),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


def initialize_model(model: nn.Module, seed: int, init_scale: float) -> None:
    """Initialize every affine weight as N(0, init_scale^2 / fan_in)."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for module in model.modules():
            if not isinstance(module, nn.Linear):
                continue
            standard_deviation = init_scale / math.sqrt(module.in_features)
            values = torch.randn(
                module.weight.shape,
                generator=generator,
                dtype=module.weight.dtype,
                device="cpu",
            )
            module.weight.copy_(values.to(module.weight.device) * standard_deviation)
            if module.bias is not None:
                module.bias.zero_()


def hermite_values(values: np.ndarray, max_order: int) -> np.ndarray:
    """Return unnormalized probabilists' H_0,...,H_max_order."""
    values = np.asarray(values, dtype=np.float64)
    output = np.empty((values.size, max_order + 1), dtype=np.float64)
    output[:, 0] = 1.0
    if max_order == 0:
        return output
    output[:, 1] = values
    for order in range(1, max_order):
        output[:, order + 1] = values * output[:, order] - order * output[:, order - 1]
    return output


def normalized_hermite_values(values: np.ndarray, max_order: int) -> np.ndarray:
    output = hermite_values(values, max_order)
    normalization = np.sqrt(
        np.asarray([math.factorial(order) for order in range(max_order + 1)])
    )
    return output / normalization[None, :]


def gaussian_quadrature(num_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Return nodes and probability weights for X ~ N(0, 1)."""
    nodes, weights = roots_hermitenorm(num_points)
    probability_weights = weights / math.sqrt(2.0 * math.pi)
    probability_weights /= probability_weights.sum()
    return nodes.astype(np.float64), probability_weights.astype(np.float64)


def target_a_coefficients(target: str, max_order: int) -> np.ndarray:
    if target not in TARGET_A:
        raise ValueError(f"Unknown target {target!r}; choose from {TARGETS}")
    coefficients = np.zeros(max_order + 1, dtype=np.float64)
    for order, value in TARGET_A[target].items():
        if order <= max_order:
            coefficients[order] = value
    return coefficients


def target_b_coefficients(target: str, max_order: int) -> np.ndarray:
    a_values = target_a_coefficients(target, max_order)
    scale = np.sqrt(
        np.asarray([math.factorial(order) for order in range(max_order + 1)])
    )
    return a_values * scale


def evaluate_target(values: np.ndarray, target: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if target == "linear_only":
        return 3.0 * values
    if target == "residual_only":
        return values**3 - 3.0 * values
    if target == "cubic_mixture":
        return values**3
    raise ValueError(f"Unknown target {target!r}; choose from {TARGETS}")


def project_function(
    prediction: np.ndarray,
    normalized_features: np.ndarray,
    probability_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project prediction onto normalized and unnormalized Hermite coordinates."""
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    weights = np.asarray(probability_weights, dtype=np.float64).reshape(-1)
    b_coefficients = normalized_features.T @ (weights * prediction)
    factorial_scale = np.sqrt(
        np.asarray(
            [math.factorial(order) for order in range(normalized_features.shape[1])]
        )
    )
    a_coefficients = b_coefficients / factorial_scale
    return a_coefficients, b_coefficients


def weighted_mse(
    prediction: np.ndarray, target: np.ndarray, probability_weights: np.ndarray
) -> float:
    residual = np.asarray(prediction, dtype=np.float64).reshape(-1) - np.asarray(
        target, dtype=np.float64
    ).reshape(-1)
    return float(np.sum(np.asarray(probability_weights) * residual**2))


def parameter_norms(model: nn.Module) -> dict[str, float]:
    return {
        name: float(parameter.detach().double().norm().cpu())
        for name, parameter in model.named_parameters()
    }


def parameter_displacement(
    model: nn.Module, initial_state: dict[str, torch.Tensor]
) -> tuple[float, float, dict[str, float]]:
    displacement_squared = 0.0
    initial_squared = 0.0
    per_parameter = {}
    for name, parameter in model.named_parameters():
        difference = parameter.detach().cpu().double() - initial_state[name].double()
        displacement = float(difference.norm())
        per_parameter[name] = displacement
        displacement_squared += displacement**2
        initial_squared += float(initial_state[name].double().norm()) ** 2
    absolute = math.sqrt(displacement_squared)
    relative = absolute / max(math.sqrt(initial_squared), 1e-30)
    return absolute, relative, per_parameter


def gradient_norms(model: nn.Module) -> tuple[float, dict[str, float]]:
    total_squared = 0.0
    per_parameter = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            value = 0.0
        else:
            value = float(parameter.grad.detach().double().norm().cpu())
        per_parameter[name] = value
        total_squared += value**2
    return math.sqrt(total_squared), per_parameter


def metric_steps(
    steps: int,
    early_every: int,
    late_every: int,
    switch_step: int,
) -> set[int]:
    selected = {0, steps}
    for step in range(0, min(steps, switch_step) + 1, early_every):
        selected.add(step)
    for step in range(switch_step, steps + 1, late_every):
        selected.add(step)
    return selected


def _predict_numpy(
    model: nn.Module,
    values: np.ndarray,
    device: torch.device,
    parameter_dtype: torch.dtype,
    batch_size: int = 16384,
) -> np.ndarray:
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            batch = torch.from_numpy(values[start : start + batch_size, None]).to(
                device=device, dtype=parameter_dtype
            )
            predictions.append(model(batch).squeeze(-1).cpu().double().numpy())
    return np.concatenate(predictions)


def _make_monte_carlo_evaluation(size: int, seed: int) -> np.ndarray:
    if size % 2:
        raise ValueError("mc_eval_size must be even for antithetic evaluation")
    generator = np.random.default_rng(seed)
    positive = generator.standard_normal(size // 2)
    return np.concatenate([positive, -positive]).astype(np.float64)


def _optimizer(model: nn.Module, name: str, learning_rate: float):
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=learning_rate)
    if name == "gd":
        return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.0)
    raise ValueError(f"Unsupported optimizer {name!r}")


def _serialize_config(path: Path, config: RunConfig) -> None:
    payload = asdict(config)
    payload.update(
        {
            "python": sys.version,
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
        }
    )
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _save_trajectory(
    path: Path,
    records: list[dict],
    prediction_steps: list[int],
    prediction_grid: np.ndarray,
    grid_values: np.ndarray,
    grid_target: np.ndarray,
    target_a: np.ndarray,
    target_b: np.ndarray,
) -> None:
    scalar_fields = (
        "step",
        "wall_time_seconds",
        "train_mse_quadrature",
        "eval_mse_monte_carlo",
        "tail_error_above_max_order",
        "monomial_c_x",
        "monomial_c_x3",
        "gradient_norm",
        "parameter_displacement_absolute",
        "parameter_displacement_relative",
    )
    payload = {
        field: np.asarray([record[field] for record in records])
        for field in scalar_fields
    }
    payload["steps"] = payload.pop("step").astype(np.int64)
    payload.update(
        {
            "a_coefficients": np.asarray(
                [record["a_coefficients"] for record in records]
            ),
            "b_coefficients": np.asarray(
                [record["b_coefficients"] for record in records]
            ),
            "order_error_contributions": np.asarray(
                [record["order_error_contributions"] for record in records]
            ),
            "target_a_coefficients": target_a,
            "target_b_coefficients": target_b,
            "prediction_steps": np.asarray(prediction_steps, dtype=np.int64),
            "prediction_grid": np.asarray(prediction_grid),
            "grid_values": grid_values,
            "grid_target": grid_target,
        }
    )
    np.savez_compressed(path, **payload)


def run_target(
    args: argparse.Namespace,
    target: str,
    initial_state: dict[str, torch.Tensor],
    quadrature_nodes: np.ndarray,
    quadrature_weights: np.ndarray,
    normalized_features: np.ndarray,
    mc_values: np.ndarray,
    output_root: Path,
) -> Path:
    device = torch.device(args.device)
    parameter_dtype = torch.float64 if args.float64 else torch.float32
    model = CubicMLP(
        args.width,
        bias=args.bias,
        activation=args.activation,
        activation_coefficient=args.activation_coefficient,
    ).to(device=device, dtype=parameter_dtype)
    model.load_state_dict(initial_state)
    optimizer = _optimizer(model, args.optimizer, args.learning_rate)
    target_a = target_a_coefficients(target, args.max_order)
    target_b = target_b_coefficients(target, args.max_order)

    run_dir = output_root / target / f"seed_{args.seed}"
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config = RunConfig(
        target=target,
        seed=args.seed,
        activation=args.activation,
        activation_coefficient=args.activation_coefficient,
        width=args.width,
        steps=args.steps,
        learning_rate=args.learning_rate,
        init_scale=args.init_scale,
        quadrature_points=args.quadrature_points,
        max_order=args.max_order,
        metric_every_early=args.metric_every_early,
        metric_every_late=args.metric_every_late,
        metric_switch_step=args.metric_switch_step,
        save_every=args.save_every,
        mc_eval_size=args.mc_eval_size,
        mc_eval_every=args.mc_eval_every,
        mc_eval_seed=args.mc_eval_seed,
        visualization_points=args.visualization_points,
        optimizer=args.optimizer,
        bias=args.bias,
        parameter_dtype=str(parameter_dtype).removeprefix("torch."),
        metric_dtype="float64",
        device=str(device),
        num_threads=args.num_threads,
    )
    _serialize_config(run_dir / "run_config.json", config)
    torch.save(initial_state, run_dir / "initial_state.pt")

    x_train = torch.from_numpy(quadrature_nodes[:, None]).to(
        device=device, dtype=parameter_dtype
    )
    weights_train = torch.from_numpy(quadrature_weights).to(
        device=device, dtype=torch.float64
    )
    y_train = torch.from_numpy(evaluate_target(quadrature_nodes, target)[:, None]).to(
        device=device, dtype=parameter_dtype
    )
    grid_values = np.linspace(-4.0, 4.0, args.visualization_points, dtype=np.float64)
    grid_target = evaluate_target(grid_values, target)
    selected_metric_steps = metric_steps(
        args.steps,
        args.metric_every_early,
        args.metric_every_late,
        args.metric_switch_step,
    )

    records: list[dict] = []
    prediction_steps: list[int] = []
    prediction_grid: list[np.ndarray] = []
    last_gradient_norm = 0.0
    last_per_gradient: dict[str, float] = {}
    start_time = time.monotonic()

    for step in range(args.steps + 1):
        if step in selected_metric_steps:
            quadrature_prediction = _predict_numpy(
                model,
                quadrature_nodes,
                device=device,
                parameter_dtype=parameter_dtype,
            )
            a_values, b_values = project_function(
                quadrature_prediction, normalized_features, quadrature_weights
            )
            loss_value = weighted_mse(
                quadrature_prediction,
                evaluate_target(quadrature_nodes, target),
                quadrature_weights,
            )
            contributions = (b_values - target_b) ** 2
            tail_error = loss_value - float(contributions.sum())
            absolute_displacement, relative_displacement, per_displacement = (
                parameter_displacement(model, initial_state)
            )
            mc_mse = math.nan
            if step == args.steps or step % args.mc_eval_every == 0:
                mc_prediction = _predict_numpy(
                    model,
                    mc_values,
                    device=device,
                    parameter_dtype=parameter_dtype,
                )
                mc_residual = mc_prediction - evaluate_target(mc_values, target)
                mc_mse = float(np.mean(mc_residual**2))
            record = {
                "step": step,
                "wall_time_seconds": time.monotonic() - start_time,
                "train_mse_quadrature": loss_value,
                "eval_mse_monte_carlo": mc_mse,
                "a_coefficients": a_values.tolist(),
                "b_coefficients": b_values.tolist(),
                "target_a_coefficients": target_a.tolist(),
                "target_b_coefficients": target_b.tolist(),
                "order_error_contributions": contributions.tolist(),
                "tail_error_above_max_order": tail_error,
                "monomial_c_x": float(a_values[1] - 3.0 * a_values[3]),
                "monomial_c_x3": float(a_values[3]),
                "gradient_norm": last_gradient_norm,
                "gradient_norms_by_parameter": last_per_gradient,
                "parameter_norms": parameter_norms(model),
                "parameter_displacement_absolute": absolute_displacement,
                "parameter_displacement_relative": relative_displacement,
                "parameter_displacement_by_parameter": per_displacement,
            }
            records.append(record)
            prediction_steps.append(step)
            prediction_grid.append(
                _predict_numpy(
                    model,
                    grid_values,
                    device=device,
                    parameter_dtype=parameter_dtype,
                )
            )
            if args.verbose:
                print(
                    json.dumps(
                        {
                            "target": target,
                            "step": step,
                            "loss": loss_value,
                            "mc_mse": mc_mse,
                            "a1": float(a_values[1]),
                            "a3": float(a_values[3]),
                            "tail": tail_error,
                        }
                    ),
                    flush=True,
                )

        if step % args.save_every == 0 or step == args.steps:
            torch.save(
                {
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": asdict(config),
                },
                checkpoint_dir / f"step_{step:06d}.pt",
            )

        if step == args.steps:
            break

        model.train()
        prediction = model(x_train)
        residual_squared = (prediction - y_train).squeeze(-1).double().square()
        loss = torch.sum(weights_train * residual_squared)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        last_gradient_norm, last_per_gradient = gradient_norms(model)
        if not math.isfinite(last_gradient_norm) or not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite training state for {target} at step {step}: "
                f"loss={float(loss.detach().cpu())}, grad={last_gradient_norm}"
            )
        optimizer.step()

    _save_trajectory(
        run_dir / "trajectory.npz",
        records,
        prediction_steps,
        np.asarray(prediction_grid),
        grid_values,
        grid_target,
        target_a,
        target_b,
    )
    summary = {
        "status": "completed",
        "target": target,
        "seed": args.seed,
        "n_metric_checkpoints": len(records),
        "final": records[-1],
        "elapsed_seconds": time.monotonic() - start_time,
    }
    (run_dir / "trajectory_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    return run_dir


def validate_numerics(quadrature_points: int = 64, max_order: int = 12) -> dict:
    nodes, weights = gaussian_quadrature(quadrature_points)
    normalized = normalized_hermite_values(nodes, max_order)
    results = {}
    analytic_functions = {
        "zero": np.zeros_like(nodes),
        "linear": 3.0 * nodes,
        "h3": nodes**3 - 3.0 * nodes,
        "cubic": nodes**3,
        "mixed": (
            2.0 * nodes
            - 0.5 * (nodes**3 - 3.0 * nodes)
            + 0.25 * (nodes**5 - 10.0 * nodes**3 + 15.0 * nodes)
        ),
    }
    expected = {
        "zero": {},
        "linear": {1: 3.0},
        "h3": {3: 1.0},
        "cubic": {1: 3.0, 3: 1.0},
        "mixed": {1: 2.0, 3: -0.5, 5: 0.25},
    }
    for name, values in analytic_functions.items():
        a_values, _ = project_function(values, normalized, weights)
        target = np.zeros(max_order + 1)
        for order, coefficient in expected[name].items():
            target[order] = coefficient
        error = float(np.max(np.abs(a_values - target)))
        if error > 1e-10:
            raise AssertionError(f"{name} coefficient error {error} exceeds 1e-10")
        results[f"{name}_max_coefficient_error"] = error

    cubic = nodes**3
    loss_zero = weighted_mse(np.zeros_like(nodes), cubic, weights)
    loss_linear = weighted_mse(3.0 * nodes, cubic, weights)
    if abs(loss_zero - 15.0) > 1e-10:
        raise AssertionError(f"Expected zero-model cubic loss 15, got {loss_zero}")
    if abs(loss_linear - 6.0) > 1e-10:
        raise AssertionError(f"Expected linear cubic loss 6, got {loss_linear}")
    results["zero_model_cubic_loss"] = loss_zero
    results["linear_model_cubic_loss"] = loss_linear
    results["quadrature_weight_sum"] = float(weights.sum())
    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--activation", choices=ACTIVATIONS, default="tanh")
    parser.add_argument("--activation-coefficient", type=float, default=0.5)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--init-scale", type=float, default=1.0)
    parser.add_argument("--quadrature-points", type=int, default=256)
    parser.add_argument("--max-order", type=int, default=8)
    parser.add_argument("--metric-every-early", type=int, default=5)
    parser.add_argument("--metric-every-late", type=int, default=25)
    parser.add_argument("--metric-switch-step", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--mc-eval-size", type=int, default=65536)
    parser.add_argument("--mc-eval-every", type=int, default=5000)
    parser.add_argument("--mc-eval-seed", type=int, default=314159)
    parser.add_argument("--visualization-points", type=int, default=801)
    parser.add_argument("--optimizer", choices=("adam", "gd"), default="adam")
    parser.add_argument("--bias", action="store_true")
    parser.add_argument("--float64", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-threads", type=int, default=max(1, os.cpu_count() or 1))
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    torch.set_num_threads(args.num_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    validation = validate_numerics(
        quadrature_points=max(64, min(args.quadrature_points, 256)),
        max_order=max(args.max_order, 12),
    )
    print(json.dumps({"numerical_validation": validation}, indent=2), flush=True)
    if args.validate_only:
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    quadrature_nodes, quadrature_weights = gaussian_quadrature(args.quadrature_points)
    normalized_features = normalized_hermite_values(quadrature_nodes, args.max_order)
    mc_values = _make_monte_carlo_evaluation(args.mc_eval_size, args.mc_eval_seed)

    parameter_dtype = torch.float64 if args.float64 else torch.float32
    base_model = CubicMLP(
        args.width,
        bias=args.bias,
        activation=args.activation,
        activation_coefficient=args.activation_coefficient,
    ).to(dtype=parameter_dtype)
    initialize_model(base_model, args.seed, args.init_scale)
    initial_state = copy.deepcopy(base_model.state_dict())
    run_dirs = []
    for target in args.targets:
        run_dirs.append(
            run_target(
                args,
                target,
                initial_state,
                quadrature_nodes,
                quadrature_weights,
                normalized_features,
                mc_values,
                args.output_dir,
            )
        )
    print(
        json.dumps({"completed_run_dirs": [str(path) for path in run_dirs]}, indent=2)
    )


if __name__ == "__main__":
    main()
