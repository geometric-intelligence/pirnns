#!/usr/bin/env python3
"""Finite-data scaling experiment for noisy cubic regression.

For each seed, the datasets are nested across P: the training set of size P is
the first P examples of one shared maximum-size draw.  The network is compared
with two transparent controls in the normalized Hermite basis (phi_1, phi_3):

* Hermite OLS, which estimates both coefficients jointly; and
* the raw empirical cross moments E_hat[Y phi_q(X)].

The population prediction error is evaluated deterministically with Gaussian
quadrature.  For Y = X^3 + sigma epsilon, the reported total test MSE is the
prediction error plus the irreducible Bayes floor sigma^2.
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
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

try:
    from scripts.run_cubic_hermite_learning import (
        CubicMLP,
        gaussian_quadrature,
        initialize_model,
        normalized_hermite_values,
    )
except ModuleNotFoundError:  # Support ``python scripts/this_file.py``.
    from run_cubic_hermite_learning import (
        CubicMLP,
        gaussian_quadrature,
        initialize_model,
        normalized_hermite_values,
    )


TARGET_B1 = 3.0
TARGET_B3 = math.sqrt(6.0)


@dataclass(frozen=True)
class ScalingConfig:
    p: int
    exponent: int
    seed: int
    sigma: float
    width: int
    bias: bool
    init_scale: float
    learning_rate: float
    final_learning_rate_fraction: float
    batch_size: int
    epochs: float
    min_steps: int
    max_steps: int
    total_steps: int
    effective_passes: float
    metric_checkpoints: int
    quadrature_points: int
    max_hermite_order: int
    device: str
    parameter_count: int


def format_float(value: float) -> str:
    """Filesystem-safe, readable float label."""
    return f"{value:g}".replace("-", "m").replace(".", "p")


def make_nested_dataset(
    max_p: int, seed: int, sigma: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw one dataset whose prefixes define every P for a condition."""
    input_generator = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    noise_generator = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    inputs = input_generator.standard_normal(max_p).astype(np.float64)
    noise = noise_generator.standard_normal(max_p).astype(np.float64)
    targets = inputs**3 + float(sigma) * noise
    return inputs, targets, noise


def target_b_coefficients(max_order: int) -> np.ndarray:
    coefficients = np.zeros(max_order + 1, dtype=np.float64)
    if max_order >= 1:
        coefficients[1] = TARGET_B1
    if max_order >= 3:
        coefficients[3] = TARGET_B3
    return coefficients


def population_metrics(
    prediction: np.ndarray,
    nodes: np.ndarray,
    weights: np.ndarray,
    normalized_features: np.ndarray,
    sigma: float,
) -> dict[str, float | list[float]]:
    """Project a predictor and exactly decompose its Gaussian test error."""
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    target = nodes**3
    target_b = target_b_coefficients(normalized_features.shape[1] - 1)
    coefficients = normalized_features.T @ (weights * prediction)
    contributions = (coefficients - target_b) ** 2
    excess_mse = float(np.sum(weights * (prediction - target) ** 2))
    resolved_error = float(np.sum(contributions))
    unresolved_tail = max(0.0, excess_mse - resolved_error)
    inactive = np.ones(coefficients.size, dtype=bool)
    inactive[[1, 3]] = False
    return {
        "population_excess_mse": excess_mse,
        "population_total_mse": excess_mse + float(sigma) ** 2,
        "bayes_mse": float(sigma) ** 2,
        "b_coefficients": coefficients.tolist(),
        "order_error_contributions": contributions.tolist(),
        "h1_coefficient": float(coefficients[1]),
        "h3_coefficient": float(coefficients[3]),
        "h1_fraction": float(coefficients[1] / TARGET_B1),
        "h3_fraction": float(coefficients[3] / TARGET_B3),
        "h1_error": float(contributions[1]),
        "h3_error": float(contributions[3]),
        "resolved_inactive_error": float(np.sum(contributions[inactive])),
        "unresolved_tail_error": unresolved_tail,
    }


def fit_hermite_controls(
    inputs: np.ndarray,
    targets: np.ndarray,
    nodes: np.ndarray,
    weights: np.ndarray,
    normalized_features: np.ndarray,
    sigma: float,
) -> dict[str, dict]:
    """Fit joint least squares and raw cross-moment Hermite controls."""
    train_features = normalized_hermite_values(inputs, max_order=3)[:, [1, 3]]
    evaluation_features = normalized_features[:, [1, 3]]

    ols_coefficients = np.linalg.lstsq(train_features, targets, rcond=None)[0]
    moment_coefficients = np.mean(train_features * targets[:, None], axis=0)

    output = {}
    for name, coefficients in (
        ("hermite_ols", ols_coefficients),
        ("cross_moment", moment_coefficients),
    ):
        prediction = evaluation_features @ coefficients
        metrics = population_metrics(
            prediction,
            nodes,
            weights,
            normalized_features,
            sigma,
        )
        metrics["fitted_b1"] = float(coefficients[0])
        metrics["fitted_b3"] = float(coefficients[1])
        output[name] = metrics
    return output


def cross_moment_thresholds(sigma: float, quadrature_points: int = 128) -> dict:
    """Return P where each empirical cross moment has signal-to-noise ratio one."""
    nodes, weights = gaussian_quadrature(quadrature_points)
    features = normalized_hermite_values(nodes, max_order=3)
    signal = {"h1": TARGET_B1, "h3": TARGET_B3}
    orders = {"h1": 1, "h3": 3}
    output = {}
    for name, order in orders.items():
        phi = features[:, order]
        noiseless_product = nodes**3 * phi
        variance = float(
            np.sum(weights * noiseless_product**2)
            - signal[name] ** 2
            + float(sigma) ** 2 * np.sum(weights * phi**2)
        )
        output[name] = {
            "signal": signal[name],
            "single_sample_variance": variance,
            "snr_one_P": variance / signal[name] ** 2,
        }
    return output


def metric_schedule(total_steps: int, checkpoints: int) -> np.ndarray:
    """Dense early and regular late checkpoints, including both endpoints."""
    if total_steps < 1:
        return np.asarray([0], dtype=np.int64)
    checkpoints = max(4, int(checkpoints))
    geometric = np.geomspace(1, total_steps, num=checkpoints // 2)
    linear = np.linspace(0, total_steps, num=checkpoints // 2 + 1)
    return np.unique(
        np.rint(np.concatenate(([0, total_steps], geometric, linear))).astype(np.int64)
    )


def total_training_steps(
    p: int,
    batch_size: int,
    epochs: float,
    min_steps: int,
    max_steps: int,
) -> int:
    examples_per_step = min(p, batch_size)
    requested = math.ceil(float(epochs) * p / examples_per_step)
    return min(max_steps, max(min_steps, requested))


def _predict_numpy(
    model: torch.nn.Module,
    values: np.ndarray,
    device: torch.device,
    batch_size: int = 16384,
) -> np.ndarray:
    predictions = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, values.size, batch_size):
            batch = torch.from_numpy(values[start : start + batch_size, None]).to(
                device=device, dtype=torch.float32
            )
            predictions.append(model(batch).squeeze(-1).cpu().double().numpy())
    return np.concatenate(predictions)


def _model_seed(seed: int) -> int:
    return 1_000_003 + int(seed)


def train_network(
    inputs: np.ndarray,
    targets: np.ndarray,
    sigma: float,
    seed: int,
    width: int,
    bias: bool,
    init_scale: float,
    learning_rate: float,
    final_learning_rate_fraction: float,
    batch_size: int,
    total_steps: int,
    checkpoints: int,
    nodes: np.ndarray,
    weights: np.ndarray,
    normalized_features: np.ndarray,
    device: torch.device,
    verbose: bool,
) -> tuple[list[dict], dict, dict, int, float]:
    """Train one MLP and retain final and population-oracle-best metrics."""
    model = CubicMLP(width=width, bias=bias, activation="tanh").to(
        device=device, dtype=torch.float32
    )
    initialize_model(model, seed=_model_seed(seed), init_scale=init_scale)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=learning_rate * final_learning_rate_fraction,
    )

    x_train = torch.from_numpy(inputs[:, None]).to(device=device, dtype=torch.float32)
    y_train = torch.from_numpy(targets[:, None]).to(device=device, dtype=torch.float32)
    actual_batch_size = min(inputs.size, batch_size)
    batch_generator = torch.Generator(device="cpu").manual_seed(
        2_000_003 + int(seed) * 1009 + inputs.size
    )
    if inputs.size > actual_batch_size:
        batch_indices = torch.randint(
            inputs.size,
            (total_steps, actual_batch_size),
            generator=batch_generator,
            device="cpu",
        ).to(device)
    else:
        batch_indices = None

    selected_steps = set(metric_schedule(total_steps, checkpoints).tolist())
    history: list[dict] = []
    best: dict | None = None
    start_time = time.monotonic()

    for step in range(total_steps + 1):
        if step in selected_steps:
            prediction = _predict_numpy(model, nodes, device)
            metrics = population_metrics(
                prediction,
                nodes,
                weights,
                normalized_features,
                sigma,
            )
            with torch.inference_mode():
                train_prediction = model(x_train)
                empirical_mse = float(
                    torch.mean((train_prediction - y_train).square()).detach().cpu()
                )
            record = {
                "step": step,
                "examples_seen": step * actual_batch_size,
                "effective_passes": step * actual_batch_size / inputs.size,
                "wall_time_seconds": time.monotonic() - start_time,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "train_noisy_mse": empirical_mse,
                **metrics,
            }
            history.append(record)
            if best is None or record["population_excess_mse"] < best[
                "population_excess_mse"
            ]:
                best = dict(record)
            if verbose:
                print(
                    json.dumps(
                        {
                            "P": inputs.size,
                            "seed": seed,
                            "step": step,
                            "train": empirical_mse,
                            "excess": metrics["population_excess_mse"],
                            "b1": metrics["h1_coefficient"],
                            "b3": metrics["h3_coefficient"],
                        }
                    ),
                    flush=True,
                )

        if step == total_steps:
            break

        model.train()
        if batch_indices is None:
            x_batch, y_batch = x_train, y_train
        else:
            indices = batch_indices[step]
            x_batch, y_batch = x_train[indices], y_train[indices]
        loss = torch.mean((model(x_batch) - y_batch).square())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"non-finite loss at P={inputs.size}, seed={seed}, step={step}"
            )
        optimizer.step()
        scheduler.step()

    assert best is not None
    return history, history[-1], best, parameter_count, time.monotonic() - start_time


def _save_history(path: Path, history: list[dict]) -> None:
    scalar_fields = (
        "step",
        "examples_seen",
        "effective_passes",
        "wall_time_seconds",
        "learning_rate",
        "train_noisy_mse",
        "population_excess_mse",
        "population_total_mse",
        "h1_coefficient",
        "h3_coefficient",
        "h1_fraction",
        "h3_fraction",
        "h1_error",
        "h3_error",
        "resolved_inactive_error",
        "unresolved_tail_error",
    )
    payload = {
        field: np.asarray([record[field] for record in history])
        for field in scalar_fields
    }
    payload["steps"] = payload.pop("step").astype(np.int64)
    payload["b_coefficients"] = np.asarray(
        [record["b_coefficients"] for record in history]
    )
    payload["order_error_contributions"] = np.asarray(
        [record["order_error_contributions"] for record in history]
    )
    np.savez_compressed(path, **payload)


def _result_directory(
    output_root: Path, sigma: float, init_scale: float, p: int, seed: int
) -> Path:
    return (
        output_root
        / f"sigma_{format_float(sigma)}"
        / f"init_{format_float(init_scale)}"
        / f"P_{p:06d}"
        / f"seed_{seed:03d}"
    )


def run_one(
    args: argparse.Namespace,
    exponent: int,
    seed: int,
    sigma: float,
    init_scale: float,
    nested_inputs: np.ndarray,
    nested_targets: np.ndarray,
    nodes: np.ndarray,
    weights: np.ndarray,
    normalized_features: np.ndarray,
) -> dict:
    p = 2**exponent
    run_dir = _result_directory(args.output_dir, sigma, init_scale, p, seed)
    result_path = run_dir / "result.json"
    if result_path.exists() and not args.overwrite:
        result = json.loads(result_path.read_text())
        print(json.dumps({"skipped_completed": str(run_dir)}), flush=True)
        return result

    run_dir.mkdir(parents=True, exist_ok=True)
    inputs = nested_inputs[:p]
    targets = nested_targets[:p]
    controls = fit_hermite_controls(
        inputs,
        targets,
        nodes,
        weights,
        normalized_features,
        sigma,
    )
    total_steps = total_training_steps(
        p,
        args.batch_size,
        args.epochs,
        args.min_steps,
        args.max_steps,
    )
    history, final, best, parameter_count, elapsed = train_network(
        inputs=inputs,
        targets=targets,
        sigma=sigma,
        seed=seed,
        width=args.width,
        bias=args.bias,
        init_scale=init_scale,
        learning_rate=args.learning_rate,
        final_learning_rate_fraction=args.final_learning_rate_fraction,
        batch_size=args.batch_size,
        total_steps=total_steps,
        checkpoints=args.metric_checkpoints,
        nodes=nodes,
        weights=weights,
        normalized_features=normalized_features,
        device=torch.device(args.device),
        verbose=args.verbose,
    )
    config = ScalingConfig(
        p=p,
        exponent=exponent,
        seed=seed,
        sigma=sigma,
        width=args.width,
        bias=args.bias,
        init_scale=init_scale,
        learning_rate=args.learning_rate,
        final_learning_rate_fraction=args.final_learning_rate_fraction,
        batch_size=min(p, args.batch_size),
        epochs=args.epochs,
        min_steps=args.min_steps,
        max_steps=args.max_steps,
        total_steps=total_steps,
        effective_passes=total_steps * min(p, args.batch_size) / p,
        metric_checkpoints=args.metric_checkpoints,
        quadrature_points=args.quadrature_points,
        max_hermite_order=args.max_hermite_order,
        device=args.device,
        parameter_count=parameter_count,
    )
    result = {
        "status": "completed",
        "config": asdict(config),
        "network": {"final": final, "best_population_checkpoint": best},
        "controls": controls,
        "cross_moment_thresholds": cross_moment_thresholds(
            sigma, args.quadrature_points
        ),
        "elapsed_seconds": elapsed,
    }
    _save_history(run_dir / "trajectory.npz", history)
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "completed": str(run_dir),
                "P": p,
                "seed": seed,
                "sigma": sigma,
                "best_excess": best["population_excess_mse"],
                "final_excess": final["population_excess_mse"],
                "elapsed_seconds": elapsed,
            }
        ),
        flush=True,
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--p-exponents", type=int, nargs="+", default=list(range(2, 15)))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--sigmas", type=float, nargs="+", default=[1.0])
    parser.add_argument("--init-scales", type=float, nargs="+", default=[0.1])
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--bias", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--final-learning-rate-fraction", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--epochs", type=float, default=50.0)
    parser.add_argument("--min-steps", type=int, default=5000)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--metric-checkpoints", type=int, default=80)
    parser.add_argument("--quadrature-points", type=int, default=128)
    parser.add_argument("--max-hermite-order", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-threads", type=int, default=max(1, os.cpu_count() or 1))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.p_exponents) < 1:
        raise SystemExit("all P exponents must be positive")
    if args.max_hermite_order < 3:
        raise SystemExit("max Hermite order must be at least 3")
    if args.min_steps > args.max_steps:
        raise SystemExit("min steps cannot exceed max steps")
    if not 0.0 <= args.final_learning_rate_fraction <= 1.0:
        raise SystemExit("final learning-rate fraction must be in [0, 1]")
    torch.set_num_threads(args.num_threads)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    if args.device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    nodes, weights = gaussian_quadrature(args.quadrature_points)
    normalized_features = normalized_hermite_values(
        nodes, args.max_hermite_order
    )
    max_p = 2 ** max(args.p_exponents)
    manifest = {
        "task": "Y = X^3 + sigma * epsilon; X, epsilon iid N(0,1)",
        "p_exponents": args.p_exponents,
        "seeds": args.seeds,
        "sigmas": args.sigmas,
        "init_scales": args.init_scales,
        "nested_datasets_across_P": True,
        "checkpoint_selection": "minimum exact population excess MSE along training",
        "final_checkpoint_also_retained": True,
        "python": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    results = []
    for sigma in args.sigmas:
        for seed in args.seeds:
            nested_inputs, nested_targets, _ = make_nested_dataset(
                max_p=max_p,
                seed=3_000_017 + seed,
                sigma=sigma,
            )
            for init_scale in args.init_scales:
                for exponent in sorted(args.p_exponents):
                    results.append(
                        run_one(
                            args,
                            exponent,
                            seed,
                            sigma,
                            init_scale,
                            nested_inputs,
                            nested_targets,
                            nodes,
                            weights,
                            normalized_features,
                        )
                    )
    print(json.dumps({"completed_or_skipped_runs": len(results)}), flush=True)


if __name__ == "__main__":
    main()
