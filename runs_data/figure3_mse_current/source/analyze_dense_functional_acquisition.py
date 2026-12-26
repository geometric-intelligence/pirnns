#!/usr/bin/env python3
"""Analyze the early functional acquisition of the dense one-bit MSE run.

This is deliberately narrower than ``analyze_flip_flop_unified_linearity``:
it evaluates the orthogonal functional-order projections and origin spectral
radius at every very-early checkpoint, then thins later checkpoints.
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

import numpy as np
import torch
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(1, str(REPOSITORY_ROOT / "src/learning_dynamics"))

from learning_dynamics.datamodules.signed_flip_flop import (  # noqa: E402
    decompose_flip_flop_functional_orders,
    flip_flop_order_variance,
    simulate_signed_flip_flop_trajectories,
)
from learning_dynamics.train import _create_rnn_model  # noqa: E402


STEP_RE = re.compile(r"checkpoint-step=(\d+)\.ckpt$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--n-trajectories", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--analysis-seed", type=int, default=271828)
    parser.add_argument("--max-gate-order", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def selected_checkpoints(run_dir: Path) -> list[Path]:
    paths = [run_dir / "checkpoints" / "untrained.ckpt"]
    for path in (run_dir / "checkpoints").glob("checkpoint-step=*.ckpt"):
        match = STEP_RE.search(path.name)
        if match is None:
            continue
        step = int(match.group(1))
        if step <= 200 or (step <= 500 and step % 5 == 0) or step % 20 == 0:
            paths.append(path)
    return paths


def predict(model, inputs: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    outputs = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            batch = torch.from_numpy(inputs[start : start + batch_size]).to(device)
            _, prediction = model(inputs=batch)
            outputs.append(prediction.cpu().numpy())
    return np.concatenate(outputs, axis=0)


def projection_coefficients(prediction: np.ndarray, components: np.ndarray) -> np.ndarray:
    values = prediction.reshape(-1).astype(np.float64)
    design = components.reshape(-1, components.shape[-1]).astype(np.float64)
    values -= values.mean()
    design -= design.mean(axis=0, keepdims=True)
    gram = design.T @ design / len(values)
    cross = design.T @ values / len(values)
    ridge = 1e-10 * max(float(np.trace(gram)), 1.0)
    return np.linalg.solve(gram + ridge * np.eye(len(gram)), cross)


def spectral_radius(model: torch.nn.Module) -> float:
    step = model.rnn_step
    scale = float(step.recurrent_weight_scale)
    recurrent = scale * step.W_rec.weight.detach().cpu().double().numpy()
    hidden_size = recurrent.shape[0]
    recurrent_bias = (
        np.zeros(hidden_size)
        if step.W_rec.bias is None
        else scale * step.W_rec.bias.detach().cpu().double().numpy()
    )
    input_bias = (
        np.zeros(hidden_size)
        if step.W_in.bias is None
        else step.W_in.bias.detach().cpu().double().numpy()
    )
    derivative = 1.0 - np.tanh(recurrent_bias + input_bias) ** 2
    alpha = step.current_alphas.detach().cpu().double().numpy().reshape(-1)
    if alpha.size == 1:
        alpha = np.repeat(alpha, hidden_size)
    matrix = np.diag(1.0 - alpha) + (alpha * derivative)[:, None] * recurrent
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def analyze_run(run_dir: Path, args: argparse.Namespace, device: torch.device) -> dict:
    config_path = next(run_dir.glob("config_seed*.yaml"))
    config = yaml.safe_load(config_path.read_text())
    p_pulse = float(config["p_pulse"])
    seed = int(config["seed"])
    inputs, targets, _ = simulate_signed_flip_flop_trajectories(
        num_trajectories=args.n_trajectories,
        num_time_steps=int(config["num_time_steps"]),
        n_bits=1,
        p_pulse=p_pulse,
        pulse_amplitude=float(config.get("pulse_amplitude", 1.0)),
        rng=np.random.RandomState(args.analysis_seed),
    )
    components = decompose_flip_flop_functional_orders(
        inputs,
        p_pulse=p_pulse,
        max_gate_order=args.max_gate_order,
        pulse_amplitude=float(config.get("pulse_amplitude", 1.0)),
    )
    burn_in = int(config.get("loss_burn_in_steps", 0))
    scored_components = components[:, burn_in:, 0, :]
    target_coefficients = projection_coefficients(
        targets[:, burn_in:, 0], scored_components
    )
    variances = np.asarray(
        [flip_flop_order_variance(p_pulse, order) for order in range(len(target_coefficients))]
    )
    target_higher_energy = float(np.sum(variances[1:]))

    records = []
    for checkpoint_path in selected_checkpoints(run_dir):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        _, lightning_module = _create_rnn_model(dict(config))
        lightning_module.load_state_dict(checkpoint["state_dict"], strict=True)
        model = lightning_module.model.to(device).eval()
        prediction = predict(model, inputs, device, args.batch_size)
        coefficients = projection_coefficients(
            prediction[:, burn_in:, 0], scored_components
        )
        higher_energy = float(np.sum(coefficients[1:] ** 2 * variances[1:]))
        record = {
            "step": int(checkpoint.get("global_step", 0)),
            "wiener_component_acquisition": float(coefficients[0] / target_coefficients[0]),
            "higher_order_energy_acquisition": (
                higher_energy / target_higher_energy if target_higher_energy > 0 else 0.0
            ),
            "spectral_radius": spectral_radius(model),
            "checkpoint": str(checkpoint_path),
        }
        records.append(record)
        if record["step"] <= 10 or record["step"] % 100 == 0:
            print(
                f"seed={seed} step={record['step']} "
                f"a1={record['wiener_component_acquisition']:.4f} "
                f"higher={record['higher_order_energy_acquisition']:.4f} "
                f"rho={record['spectral_radius']:.4f}",
                flush=True,
            )
        del model, lightning_module, checkpoint
    records.sort(key=lambda row: row["step"])
    return {"p_pulse": p_pulse, "seed": seed, "records": records}


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    run_dirs = sorted(
        path
        for path in args.sweep_dir.glob("tanh_p*_dense/seed_*")
        if (path / "job_result.yaml").exists()
    )
    if not run_dirs:
        raise RuntimeError(f"No completed dense runs found under {args.sweep_dir}")
    summary = {
        "interpretation": (
            "Dense early-checkpoint functional-order projections. The order-1 coefficient is "
            "normalized by the target control; higher-order energy is normalized by target energy."
        ),
        "evaluation": {
            "n_trajectories": args.n_trajectories,
            "analysis_seed": args.analysis_seed,
            "max_gate_order": args.max_gate_order,
            "checkpoint_selection": "every step through 200; every 5 through 500; every 20 thereafter",
        },
        "runs": [analyze_run(path, args, device) for path in run_dirs],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2))
    print(args.output_json)


if __name__ == "__main__":
    main()
