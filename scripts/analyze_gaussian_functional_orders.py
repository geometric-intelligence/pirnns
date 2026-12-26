#!/usr/bin/env python3
"""Measure Gaussian functional-order energy in saved tanh-RNN checkpoints.

For a centered scalar function of a zero-mean Gaussian input trajectory,

    f = sum_{r>=1} f^(r),

the Wiener--Hermite components are orthogonal.  Symmetry gives the total even
and odd energies from f(x) and f(-x).  A cross-fitted causal LTI best linear
approximation (BLA) estimates the first-order energy; the residual odd energy
then aggregates orders 3, 5, ... without enumerating multivariate Hermite
features.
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
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(1, str(REPOSITORY_ROOT / "src/learning_dynamics"))

from learning_dynamics.datamodules.gaussian_flip_flop_surrogate import (  # noqa: E402
    simulate_gaussian_flip_flop_surrogate,
)
from learning_dynamics.datamodules.signed_flip_flop import (  # noqa: E402
    apply_wiener_flip_flop_filter,
    wiener_flip_flop_r_squared,
)
from learning_dynamics.train import _create_rnn_model  # noqa: E402


RUN_RE = re.compile(r"^gaussian_tanh_p([0-9.]+)$")
COLORS = {
    "first_order": "#4477AA",
    "higher_odd": "#CC6677",
    "even": "#EECC66",
    "mean": "#999999",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--fit-trajectories", type=int, default=16384)
    parser.add_argument("--eval-trajectories", type=int, default=16384)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--analysis-seed", type=int, default=271828)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def _checkpoint_paths(run_dir: Path) -> dict[str, Path]:
    checkpoint_dir = run_dir / "checkpoints"
    result = {}
    untrained = checkpoint_dir / "untrained.ckpt"
    last = checkpoint_dir / "last.ckpt"
    best = sorted(checkpoint_dir.glob("best-model-*.ckpt"))
    if untrained.exists():
        result["untrained"] = untrained
    if best:
        result["best"] = best[-1]
    if last.exists():
        result["last"] = last
    return result


def _predict(
    model: torch.nn.Module,
    inputs: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    outputs = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            batch = torch.from_numpy(inputs[start : start + batch_size]).to(device)
            _, prediction = model(inputs=batch)
            outputs.append(prediction[..., 0].cpu().numpy())
    return np.concatenate(outputs, axis=0)


def _fit_causal_lti_bla(
    inputs: np.ndarray,
    prediction: np.ndarray,
    burn_in: int,
) -> np.ndarray:
    """Fit pooled lag coefficients using Gaussian-input orthogonality."""
    values = np.asarray(inputs[..., 0], dtype=np.float64)
    centered = prediction.astype(np.float64) - prediction.mean(axis=0, keepdims=True)
    num_time_steps = values.shape[1]
    coefficients = np.zeros(num_time_steps, dtype=np.float64)
    for lag in range(num_time_steps):
        start = max(burn_in, lag)
        if start >= num_time_steps:
            break
        x_slice = values[:, start - lag : num_time_steps - lag]
        y_slice = centered[:, start:]
        denominator = np.sum(x_slice**2)
        coefficients[lag] = np.sum(x_slice * y_slice) / max(denominator, 1e-30)
    return coefficients


def _apply_causal_lti(inputs: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    values = np.asarray(inputs[..., 0], dtype=np.float64)
    result = np.zeros_like(values)
    for lag, coefficient in enumerate(coefficients):
        if coefficient != 0.0:
            result[:, lag:] += coefficient * values[:, : values.shape[1] - lag]
    return result


def _functional_metrics(
    prediction: np.ndarray,
    negative_prediction: np.ndarray,
    target: np.ndarray,
    inputs: np.ndarray,
    coefficients: np.ndarray,
    burn_in: int,
    bayes_r_squared: float,
) -> dict:
    """Return parity-resolved energy and a cross-fitted BLA residual."""
    target = np.asarray(target[:, burn_in:, 0], dtype=np.float64)
    prediction = np.asarray(prediction[:, burn_in:], dtype=np.float64)
    negative_prediction = np.asarray(
        negative_prediction[:, burn_in:], dtype=np.float64
    )

    # The mean can depend on time because every trajectory starts from h=0.
    mean_signal = 0.5 * (
        prediction.mean(axis=0) + negative_prediction.mean(axis=0)
    )
    centered = prediction - mean_signal
    negative_centered = negative_prediction - mean_signal
    output_variance = 0.5 * np.mean(centered**2 + negative_centered**2)
    parity_cross = np.mean(centered * negative_centered)
    even_energy = 0.5 * (output_variance + parity_cross)
    odd_energy = 0.5 * (output_variance - parity_cross)

    linear = _apply_causal_lti(inputs, coefficients)[:, burn_in:]
    linear -= linear.mean(axis=0, keepdims=True)
    linear_negative = -linear
    linear_variance = np.mean(linear**2)
    linear_cross = 0.5 * (
        np.mean(centered * linear)
        + np.mean(negative_centered * linear_negative)
    )
    # Cross-fitting makes this residual an approximately unbiased upper bound:
    # true higher-order energy plus BLA coefficient-estimation error.
    higher_odd_residual = odd_energy + linear_variance - 2.0 * linear_cross
    total_higher_residual = even_energy + higher_odd_residual
    first_order_lower = 2.0 * linear_cross - linear_variance

    target_variance = np.var(target)
    mse = np.mean((prediction - target) ** 2)
    r_squared = 1.0 - mse / target_variance
    excess_risk = bayes_r_squared - r_squared
    mean_energy = np.mean(mean_signal**2)
    return {
        "r_squared": float(r_squared),
        "bayes_r_squared": float(bayes_r_squared),
        "excess_risk_fraction_target": float(excess_risk),
        "target_variance": float(target_variance),
        "output_variance": float(output_variance),
        "mean_energy": float(mean_energy),
        "even_order_energy": float(even_energy),
        "odd_order_energy": float(odd_energy),
        "first_order_energy_lower": float(first_order_lower),
        "higher_odd_energy_upper": float(higher_odd_residual),
        "total_higher_order_energy_upper": float(total_higher_residual),
        "linear_cross": float(linear_cross),
        "linear_variance": float(linear_variance),
        "energy_fractions_target": {
            "mean": float(mean_energy / target_variance),
            "first_order_lower": float(first_order_lower / target_variance),
            "even": float(even_energy / target_variance),
            "higher_odd_upper": float(higher_odd_residual / target_variance),
            "total_higher_upper": float(total_higher_residual / target_variance),
        },
        "energy_fractions_output": {
            "even": float(even_energy / max(output_variance, 1e-30)),
            "higher_odd_upper": float(
                higher_odd_residual / max(output_variance, 1e-30)
            ),
            "total_higher_upper": float(
                total_higher_residual / max(output_variance, 1e-30)
            ),
        },
    }


def _oracle_floor(
    fit_inputs: np.ndarray,
    eval_inputs: np.ndarray,
    eval_targets: np.ndarray,
    p_pulse: float,
    burn_in: int,
) -> dict:
    fit_prediction = apply_wiener_flip_flop_filter(fit_inputs, p_pulse)[..., 0]
    coefficients = _fit_causal_lti_bla(fit_inputs, fit_prediction, burn_in)
    prediction = apply_wiener_flip_flop_filter(eval_inputs, p_pulse)[..., 0]
    return _functional_metrics(
        prediction=prediction,
        negative_prediction=-prediction,
        target=eval_targets,
        inputs=eval_inputs,
        coefficients=coefficients,
        burn_in=burn_in,
        bayes_r_squared=wiener_flip_flop_r_squared(p_pulse),
    )


def _analyze_run(
    run_dir: Path,
    datasets: dict,
    batch_size: int,
    device: torch.device,
) -> dict:
    config_path = next(run_dir.glob("config_seed*.yaml"))
    config = yaml.safe_load(config_path.read_text())
    p_pulse = float(config["p_pulse"])
    burn_in = int(config.get("loss_burn_in_steps", 0))
    fit_inputs, eval_inputs, eval_targets = datasets[p_pulse]
    bayes_r_squared = wiener_flip_flop_r_squared(p_pulse)
    records = []
    for label, checkpoint_path in _checkpoint_paths(run_dir).items():
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        _, lightning_module = _create_rnn_model(dict(config))
        lightning_module.load_state_dict(checkpoint["state_dict"], strict=True)
        model = lightning_module.model.to(device)
        fit_prediction = _predict(model, fit_inputs, batch_size, device)
        coefficients = _fit_causal_lti_bla(
            fit_inputs, fit_prediction, burn_in=burn_in
        )
        prediction = _predict(model, eval_inputs, batch_size, device)
        negative_prediction = _predict(model, -eval_inputs, batch_size, device)
        metrics = _functional_metrics(
            prediction=prediction,
            negative_prediction=negative_prediction,
            target=eval_targets,
            inputs=eval_inputs,
            coefficients=coefficients,
            burn_in=burn_in,
            bayes_r_squared=bayes_r_squared,
        )
        metrics.update(
            {
                "checkpoint_label": label,
                "checkpoint": str(checkpoint_path),
                "step": int(checkpoint.get("global_step", 0)),
                "bla_coefficients": coefficients.tolist(),
            }
        )
        records.append(metrics)
        del model, lightning_module, checkpoint
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {
        "p_pulse": p_pulse,
        "seed": int(config["seed"]),
        "records": records,
    }


def _record(run: dict, label: str) -> dict:
    return next(row for row in run["records"] if row["checkpoint_label"] == label)


def _summaries(runs: list[dict]) -> dict:
    result = {}
    for p_pulse in sorted({run["p_pulse"] for run in runs}):
        selected = [run for run in runs if run["p_pulse"] == p_pulse]
        by_checkpoint = {}
        for label in ("untrained", "best", "last"):
            rows = [_record(run, label) for run in selected]
            metrics = {}
            for key in (
                "r_squared",
                "excess_risk_fraction_target",
                "even_order_energy",
                "higher_odd_energy_upper",
                "total_higher_order_energy_upper",
            ):
                values = np.asarray([row[key] for row in rows])
                metrics[key] = {
                    "values": values.tolist(),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                }
            for key in ("even", "higher_odd_upper", "total_higher_upper"):
                values = np.asarray(
                    [row["energy_fractions_target"][key] for row in rows]
                )
                metrics[f"target_fraction_{key}"] = {
                    "values": values.tolist(),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                }
            by_checkpoint[label] = metrics
        result[f"p{p_pulse:g}"] = by_checkpoint
    return result


def _plot(runs: list[dict], oracle_floors: dict, output_path: Path) -> None:
    p_values = sorted({run["p_pulse"] for run in runs})
    figure, axes = plt.subplots(2, 2, figsize=(10.8, 7.6))
    positions = np.arange(len(p_values))

    for offset, label, display_label in (
        (-0.12, "untrained", "untrained"),
        (0.12, "last", "trained checkpoint"),
    ):
        means = []
        stds = []
        for p_pulse in p_values:
            values = [
                _record(run, label)["r_squared"]
                for run in runs
                if run["p_pulse"] == p_pulse
            ]
            means.append(np.mean(values))
            stds.append(np.std(values, ddof=1))
        axes[0, 0].errorbar(
            positions + offset,
            means,
            yerr=stds,
            marker="o",
            capsize=3,
            linestyle="none",
            label=display_label,
        )
    axes[0, 0].scatter(
        positions,
        [wiener_flip_flop_r_squared(p) for p in p_values],
        marker="_",
        s=350,
        color="black",
        label="Bayes/Wiener",
    )
    axes[0, 0].set_xticks(positions, [f"p={p:g}" for p in p_values])
    axes[0, 0].set_ylabel("held-out $R^2$")
    axes[0, 0].set_title("Gaussian-task performance")
    axes[0, 0].legend(frameon=False, fontsize=8)

    width = 0.24
    for index, (key, label) in enumerate(
        (("even", "even orders"), ("higher_odd_upper", "orders 3,5,..."))
    ):
        means = []
        stds = []
        for p_pulse in p_values:
            values = [
                _record(run, "last")["energy_fractions_target"][key]
                for run in runs
                if run["p_pulse"] == p_pulse
            ]
            means.append(np.mean(values))
            stds.append(np.std(values, ddof=1))
        axes[0, 1].bar(
            positions + (index - 0.5) * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            color=COLORS["even" if index == 0 else "higher_odd"],
            label=label,
        )
    axes[0, 1].scatter(
        positions + 0.5 * width,
        [
            oracle_floors[f"p{p:g}"]["energy_fractions_target"][
                "higher_odd_upper"
            ]
            for p in p_values
        ],
        color="black",
        marker="x",
        label="BLA estimator floor",
    )
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_xticks(positions, [f"p={p:g}" for p in p_values])
    axes[0, 1].set_ylabel("fraction of target variance")
    axes[0, 1].set_title("Final spurious higher-order energy")
    axes[0, 1].legend(frameon=False, fontsize=8)

    tick_positions = []
    tick_labels = []
    for p_index, p_pulse in enumerate(p_values):
        selected = [run for run in runs if run["p_pulse"] == p_pulse]
        for label_index, label in enumerate(("untrained", "last")):
            x_position = 2 * p_index + label_index
            tick_positions.append(x_position)
            tick_labels.append(
                f"{'init' if label == 'untrained' else 'trained'}\np={p_pulse:g}"
            )
            bottom = 0.0
            for key, color in (
                ("even", COLORS["even"]),
                ("higher_odd_upper", COLORS["higher_odd"]),
            ):
                values = np.asarray(
                    [
                        _record(run, label)["energy_fractions_target"][key]
                        for run in selected
                    ]
                )
                axes[1, 0].bar(
                    x_position,
                    values.mean(),
                    bottom=bottom,
                    color=color,
                    alpha=0.85,
                )
                bottom += values.mean()
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_xticks(tick_positions, tick_labels)
    axes[1, 0].set_ylabel("higher-order energy / target variance")
    axes[1, 0].set_title("Only trace output nonlinearity appears")

    for p_index, p_pulse in enumerate(p_values):
        selected = [run for run in runs if run["p_pulse"] == p_pulse]
        measured = np.asarray(
            [
                _record(run, "last")["energy_fractions_target"][
                    "total_higher_upper"
                ]
                for run in selected
            ]
        )
        bound = np.asarray(
            [_record(run, "last")["excess_risk_fraction_target"] for run in selected]
        )
        axes[1, 1].scatter(
            bound,
            measured,
            color=("#4477AA", "#AA3377")[p_index],
            label=f"p={p_pulse:g}",
        )
    limit = max(axes[1, 1].get_xlim()[1], axes[1, 1].get_ylim()[1])
    axes[1, 1].plot([0, limit], [0, limit], color="black", linestyle=":")
    axes[1, 1].set_xlabel("Bayes excess-risk bound")
    axes[1, 1].set_ylabel("measured higher-order upper bound")
    axes[1, 1].set_title("Independent consistency check")
    axes[1, 1].legend(frameon=False, fontsize=8)

    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Functional-order negative control: jointly Gaussian task")
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = _parse_args()
    sweep_dir = args.sweep_dir.resolve()
    run_dirs = []
    for path in sorted(sweep_dir.glob("gaussian_tanh_p*/seed_*")):
        if RUN_RE.match(path.parent.name) and _checkpoint_paths(path):
            run_dirs.append(path)
    if not run_dirs:
        raise RuntimeError(f"No Gaussian tanh checkpoints found below {sweep_dir}")

    configs = [yaml.safe_load(next(path.glob("config_seed*.yaml")).read_text()) for path in run_dirs]
    p_values = sorted({float(config["p_pulse"]) for config in configs})
    datasets = {}
    oracle_floors = {}
    for index, p_pulse in enumerate(p_values):
        config = next(config for config in configs if float(config["p_pulse"]) == p_pulse)
        kwargs = {
            "num_time_steps": int(config["num_time_steps"]),
            "n_bits": 1,
            "p_pulse": p_pulse,
        }
        fit_inputs, _, _ = simulate_gaussian_flip_flop_surrogate(
            num_trajectories=args.fit_trajectories,
            rng=np.random.RandomState(args.analysis_seed + 10 * index),
            **kwargs,
        )
        eval_inputs, eval_targets, _ = simulate_gaussian_flip_flop_surrogate(
            num_trajectories=args.eval_trajectories,
            rng=np.random.RandomState(args.analysis_seed + 10 * index + 1),
            **kwargs,
        )
        datasets[p_pulse] = (fit_inputs, eval_inputs, eval_targets)
        oracle_floors[f"p{p_pulse:g}"] = _oracle_floor(
            fit_inputs,
            eval_inputs,
            eval_targets,
            p_pulse=p_pulse,
            burn_in=int(config.get("loss_burn_in_steps", 0)),
        )

    requested_device = args.device
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        requested_device = "cpu"
    device = torch.device(requested_device)
    runs = []
    for index, run_dir in enumerate(run_dirs, start=1):
        print(f"[{index}/{len(run_dirs)}] {run_dir}", flush=True)
        runs.append(_analyze_run(run_dir, datasets, args.batch_size, device))

    result = {
        "definition": {
            "even_order_energy": "sum of Gaussian chaos energies V_2+V_4+...",
            "higher_odd_energy_upper": (
                "V_3+V_5+... plus cross-fitted BLA coefficient-estimation error"
            ),
            "total_higher_order_energy_upper": (
                "all chaos orders >=2 plus BLA coefficient-estimation error"
            ),
        },
        "evaluation": {
            "fit_trajectories": args.fit_trajectories,
            "eval_trajectories": args.eval_trajectories,
            "analysis_seed": args.analysis_seed,
            "device": str(device),
        },
        "oracle_estimator_floors": oracle_floors,
        "summary": _summaries(runs),
        "runs": runs,
    }
    output_json = sweep_dir / "gaussian_functional_order_summary.json"
    output_figure = sweep_dir / "gaussian_functional_order_negative_control.png"
    output_json.write_text(json.dumps(result, indent=2))
    _plot(runs, oracle_floors, output_figure)
    print(json.dumps({"summary": result["summary"], "oracle_floors": oracle_floors}, indent=2))
    print(f"Saved {output_json}")
    print(f"Saved {output_figure}")


if __name__ == "__main__":
    main()
