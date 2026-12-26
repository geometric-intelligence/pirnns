#!/usr/bin/env python3
"""Analyze order-by-pole learning in the controlled filtered-Hermite grid.

The curve pass is lightweight and runs by default.  ``--kernels`` additionally
loads saved checkpoints and estimates the target-aligned Hermite-lag kernels

    K[m, c, k] = E[y_hat[t, c] phi_m(x[t-k])].

For target channel c=(q,r), the population value is zero unless m=q and is
sqrt(1-r^2) r^k when m=q.  These coefficients span every task-relevant term,
although a nonlinear predictor may also contain cross-lag chaos terms that are
orthogonal to the target and are therefore assessed by validation MSE.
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
import re
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_SCRIPT_DIR = REPOSITORY_ROOT / "src/learning_dynamics"
for import_path in (REPOSITORY_ROOT, PACKAGE_SCRIPT_DIR):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from learning_dynamics.datamodules.filtered_hermite import (
    generate_filtered_hermite_trajectories,
    normalized_hermite,
)
from learning_dynamics.train import _create_rnn_model


CHECKPOINT_STEP = re.compile(r"step=(\d+)")


def _checkpoint_step(path: Path) -> int:
    if path.name == "untrained.ckpt":
        return 0
    match = CHECKPOINT_STEP.search(path.name)
    if match is None:
        raise ValueError(f"cannot infer step from {path}")
    return int(match.group(1))


def _checkpoints(run_dir: Path, every: int) -> list[Path]:
    paths = [run_dir / "checkpoints" / "untrained.ckpt"]
    paths.extend(sorted((run_dir / "checkpoints").glob("checkpoint-step=*.ckpt")))
    return sorted(
        [
            path for path in paths
            if path.is_file() and _checkpoint_step(path) % every == 0
        ],
        key=_checkpoint_step,
    )


def _run_dirs(sweep_dirs: list[Path]) -> list[Path]:
    found = []
    for sweep_dir in sweep_dirs:
        found.extend(path.parent for path in sweep_dir.glob("*/seed_*/run_config.yaml"))
    return sorted(set(found))


def _curve_summary(run_dirs: list[Path], threshold: float) -> dict:
    records = []
    for run_dir in run_dirs:
        curve_path = run_dir / "training_losses.json"
        metadata_path = run_dir / "task_metadata.json"
        if not curve_path.is_file() or not metadata_path.is_file():
            continue
        curve = json.loads(curve_path.read_text())
        metadata = json.loads(metadata_path.read_text())
        steps = np.asarray(curve.get("steps", []), dtype=int)
        if not len(steps):
            continue
        channel_metadata = metadata["channel_order"]
        for channel, channel_info in enumerate(channel_metadata):
            values = np.asarray(
                curve["val_accuracies_per_bit"][f"channel_{channel}"],
                dtype=float,
            )
            above = values >= threshold
            acquisition = None
            for index in range(max(0, len(values) - 2)):
                if above[index : index + 3].all():
                    acquisition = int(steps[index])
                    break
            records.append(
                {
                    "condition": run_dir.parents[0].name,
                    "seed": int(run_dir.name.removeprefix("seed_")),
                    "order": int(channel_info["hermite_order"]),
                    "pole": float(channel_info["pole_radius"]),
                    "final_r_squared": float(values[-1]),
                    "acquisition_step": acquisition,
                    "last_step": int(steps[-1]),
                }
            )

    groups: dict[tuple[str, int, float], list[dict]] = {}
    for record in records:
        key = (record["condition"], record["order"], record["pole"])
        groups.setdefault(key, []).append(record)
    aggregates = []
    for (condition, order, pole), values in sorted(groups.items()):
        final = np.asarray([value["final_r_squared"] for value in values])
        acquired = np.asarray(
            [
                value["acquisition_step"]
                for value in values
                if value["acquisition_step"] is not None
            ],
            dtype=float,
        )
        aggregates.append(
            {
                "condition": condition,
                "order": order,
                "pole": pole,
                "n": len(values),
                "final_r_squared_mean": float(final.mean()),
                "final_r_squared_std": (
                    float(final.std(ddof=1)) if len(final) > 1 else 0.0
                ),
                "acquisition_fraction": float(len(acquired) / len(values)),
                "acquisition_step_mean": (
                    float(acquired.mean()) if len(acquired) else None
                ),
            }
        )
    return {"threshold": threshold, "runs": records, "aggregates": aggregates}


def hermite_lag_kernels(
    inputs: np.ndarray,
    predictions: np.ndarray,
    orders: list[int],
    burn_in: int,
    max_lag: int,
) -> np.ndarray:
    """Estimate centered K[order, output, lag] with one FFT correlation."""
    if max_lag > burn_in:
        raise ValueError("max_lag must not exceed burn_in for equal-length estimates")
    scalar_input = inputs[..., 0].astype(np.float64)
    features = np.stack(
        [normalized_hermite(scalar_input, order) for order in orders], axis=1
    )
    # features: batch x order x time; masked output: batch x output x time.
    batch_size, num_time_steps = scalar_input.shape
    scored_length = num_time_steps - burn_in
    masked_output = np.zeros_like(predictions, dtype=np.float64)
    masked_output[:, burn_in:, :] = predictions[:, burn_in:, :]
    masked_output = np.swapaxes(masked_output, 1, 2)
    fft_size = 1 << int(math.ceil(math.log2(2 * num_time_steps - 1)))
    feature_fft = np.fft.rfft(features, n=fft_size, axis=-1)
    output_fft = np.fft.rfft(masked_output, n=fft_size, axis=-1)
    cross_spectrum = np.einsum(
        "bcf,bmf->mcf", output_fft, np.conjugate(feature_fft), optimize=True
    )
    raw = np.fft.irfft(cross_spectrum, n=fft_size, axis=-1)[
        ..., : max_lag + 1
    ] / (batch_size * scored_length)

    output_mean = predictions[:, burn_in:, :].mean(axis=(0, 1))
    feature_means = np.empty((len(orders), max_lag + 1))
    for lag in range(max_lag + 1):
        feature_means[:, lag] = features[
            :, :, burn_in - lag : num_time_steps - lag
        ].mean(axis=(0, 2))
    return raw - feature_means[:, None, :] * output_mean[None, :, None]


def _target_kernels(
    channels: list[dict], orders: list[int], max_lag: int
) -> np.ndarray:
    result = np.zeros((len(orders), len(channels), max_lag + 1))
    lags = np.arange(max_lag + 1)
    for channel, info in enumerate(channels):
        order_index = orders.index(int(info["hermite_order"]))
        pole = float(info["pole_radius"])
        result[order_index, channel] = math.sqrt(1.0 - pole**2) * pole**lags
    return result


def _kernel_metrics(estimate: np.ndarray, target: np.ndarray, channels: list[dict]):
    records = []
    for channel, info in enumerate(channels):
        target_channel = target[:, channel]
        estimate_channel = estimate[:, channel]
        energy = float(np.square(target_channel).sum())
        target_order = int(info["hermite_order"])
        order_index = target_order - 1
        records.append(
            {
                "order": target_order,
                "pole": float(info["pole_radius"]),
                "target_aligned_recovery": float(
                    np.sum(estimate_channel * target_channel) / energy
                ),
                "normalized_kernel_error": float(
                    np.square(estimate_channel - target_channel).sum() / energy
                ),
                "cross_order_energy": float(
                    np.square(np.delete(estimate_channel, order_index, axis=0)).sum()
                ),
            }
        )
    return records


def _predict(model, inputs: np.ndarray, device: torch.device, batch_size: int):
    tensor = torch.from_numpy(inputs)
    outputs = []
    model.to(device).eval()
    with torch.inference_mode():
        for start in range(0, len(tensor), batch_size):
            _, prediction = model(tensor[start : start + batch_size].to(device))
            outputs.append(prediction.cpu().numpy())
    model.to("cpu")
    return np.concatenate(outputs)


def _kernel_pass(
    run_dirs: list[Path],
    checkpoint_every: int,
    trajectories: int,
    max_lag: int,
    batch_size: int,
    device: torch.device,
) -> list[dict]:
    output = []
    for run_dir in run_dirs:
        config = yaml.safe_load((run_dir / "run_config.yaml").read_text())
        orders = [int(value) for value in config["hermite_orders"]]
        poles = [float(value) for value in config["pole_radii"]]
        config["input_size"] = len(config["input_feature_orders"])
        config["output_size"] = len(orders) * len(poles)
        inputs, _, _ = generate_filtered_hermite_trajectories(
            trajectories,
            int(config["num_time_steps"]),
            hermite_orders=orders,
            pole_radii=poles,
            input_feature_orders=config["input_feature_orders"],
            stationary_initialization=True,
            rng=np.random.RandomState(8675309),
        )
        channels = [
            {"pole_radius": pole, "hermite_order": order}
            for pole in poles for order in orders
        ]
        target = _target_kernels(channels, orders, max_lag)
        for checkpoint_path in _checkpoints(run_dir, checkpoint_every):
            _, module = _create_rnn_model(dict(config))
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
            module.load_state_dict(checkpoint["state_dict"], strict=True)
            predictions = _predict(module.model, inputs, device, batch_size)
            estimate = hermite_lag_kernels(
                inputs,
                predictions,
                orders,
                int(config["loss_burn_in_steps"]),
                max_lag,
            )
            step = int(checkpoint.get("global_step", _checkpoint_step(checkpoint_path)))
            artifact = run_dir / f"hermite_lag_kernels_step{step:06d}.npz"
            np.savez_compressed(artifact, estimate=estimate, target=target)
            output.append(
                {
                    "condition": run_dir.parents[0].name,
                    "seed": int(config["seed"]),
                    "step": step,
                    "artifact": str(artifact),
                    "channels": _kernel_metrics(estimate, target, channels),
                }
            )
            del module, checkpoint, predictions
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dirs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--kernels", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--trajectories", type=int, default=256)
    parser.add_argument("--max-lag", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    run_dirs = _run_dirs(args.sweep_dirs)
    result = {"curves": _curve_summary(run_dirs, args.threshold)}
    if args.kernels:
        result["kernels"] = _kernel_pass(
            run_dirs,
            args.checkpoint_every,
            args.trajectories,
            args.max_lag,
            args.batch_size,
            torch.device(args.device),
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
