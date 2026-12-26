#!/usr/bin/env python3
"""Multistart lower-bound census of zero-input fixed points in trained RNNs."""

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

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = REPOSITORY_ROOT / "src/learning_dynamics"
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(PACKAGE_DIR))

from learning_dynamics.train import _create_rnn_model, create_datamodule


def checkpoint_paths(run_dir: Path) -> list[tuple[int, Path]]:
    checkpoints = run_dir / "checkpoints"
    result = [(0, checkpoints / "untrained.ckpt")]
    result.append((200, checkpoints / "validation-schedule-step=000200.ckpt"))
    for path in sorted(checkpoints.glob("checkpoint-step=*.ckpt")):
        step = int(re.search(r"step=(\d+)", path.name).group(1))
        result.append((step, path))
    return sorted(dict(result).items())


def load_checkpoint(lightning, path: Path) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    lightning.load_state_dict(payload["state_dict"], strict=True)


def make_starts(model, inputs: torch.Tensor, count: int, generator) -> torch.Tensor:
    with torch.no_grad():
        hidden, _ = model(inputs)
        empirical = hidden[:, -1]
    n_empirical = min(len(empirical), count // 4)
    empirical = empirical[:n_empirical]
    typical_norm = torch.linalg.vector_norm(empirical, dim=1).median().clamp_min(1e-3)
    random_count = count - 2 * n_empirical
    random = torch.randn(
        random_count, model.hidden_size, device=inputs.device, generator=generator
    )
    random = random / torch.linalg.vector_norm(random, dim=1, keepdim=True).clamp_min(1e-8)
    scales = torch.tensor(
        [0.05, 0.25, 0.5, 1.0, 2.0, 4.0], device=inputs.device
    )
    chosen = scales[torch.arange(random_count, device=inputs.device) % len(scales)]
    random = random * (chosen * typical_norm).unsqueeze(1)
    return torch.cat([empirical, -empirical, random], dim=0)


def fixed_map(states: torch.Tensor, model) -> torch.Tensor:
    step = model.rnn_step
    return step.activation(step.recurrent_weight_scale * step.W_rec(states))


def residual_norm(states: torch.Tensor, model) -> torch.Tensor:
    return torch.linalg.vector_norm(fixed_map(states, model) - states, dim=1)


def attracting_search(starts: torch.Tensor, model, iterations: int) -> torch.Tensor:
    states = starts.clone()
    alpha = model.rnn_step.current_alphas.unsqueeze(0)
    with torch.no_grad():
        for _ in range(iterations):
            states = (1.0 - alpha) * states + alpha * fixed_map(states, model)
    return states


def residual_search(starts: torch.Tensor, model, iterations: int) -> torch.Tensor:
    states = starts.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([states], lr=0.03)
    for _ in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        residual = fixed_map(states, model) - states
        loss = residual.square().sum(dim=1).mean()
        loss.backward()
        optimizer.step()
    return states.detach()


def cluster(points: np.ndarray, tolerance: float) -> list[np.ndarray]:
    centers: list[np.ndarray] = []
    counts: list[int] = []
    for point in points:
        if not centers:
            centers.append(point.copy())
            counts.append(1)
            continue
        distances = np.asarray([np.linalg.norm(point - center) for center in centers])
        nearest = int(np.argmin(distances))
        if distances[nearest] <= tolerance:
            counts[nearest] += 1
            centers[nearest] += (point - centers[nearest]) / counts[nearest]
        else:
            centers.append(point.copy())
            counts.append(1)
    return centers


def root_properties(roots: list[np.ndarray], model) -> list[dict]:
    step = model.rnn_step
    alpha = step.current_alphas.detach().cpu().numpy().astype(np.float64)
    weight = (
        step.recurrent_weight_scale
        * step.W_rec.weight.detach().cpu().numpy().astype(np.float64)
    )
    beta = float(step.activation.beta)
    identity_leak = np.diag(1.0 - alpha)
    properties = []
    for root in roots:
        preactivation = weight @ root
        derivative = 1.0 / np.cosh(beta * preactivation) ** 2
        jacobian = identity_leak + alpha[:, None] * derivative[:, None] * weight
        radius = float(np.max(np.abs(np.linalg.eigvals(jacobian))))
        with torch.no_grad():
            root_tensor = torch.as_tensor(
                root, dtype=step.W_rec.weight.dtype, device=step.W_rec.weight.device
            ).unsqueeze(0)
            logits = model.readout_scale * model.W_out(model.readout_features(root_tensor))
        properties.append(
            {
                "norm": float(np.linalg.norm(root)),
                "spectral_radius": radius,
                "stable": bool(radius < 1.0),
                "readout_argmax": int(logits.argmax(dim=1).item()),
            }
        )
    return properties


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--starts", type=int, default=512)
    parser.add_argument("--attractor-iterations", type=int, default=2500)
    parser.add_argument("--root-iterations", type=int, default=1800)
    args = parser.parse_args()

    config = yaml.safe_load((args.run_dir / "run_config.yaml").read_text())
    config["num_workers"] = 0
    datamodule = create_datamodule(config)
    datamodule.prepare_data()
    datamodule.setup("fit")
    inputs = next(iter(datamodule.val_dataloader()))[0][:128].to(args.device)
    model, lightning = _create_rnn_model(config)
    model = model.to(args.device).eval()
    lightning.model = model
    generator = torch.Generator(device=args.device).manual_seed(20260922)

    results = []
    for checkpoint_step, checkpoint in checkpoint_paths(args.run_dir):
        load_checkpoint(lightning, checkpoint)
        model.eval()
        starts = make_starts(model, inputs, args.starts, generator)
        attractor_candidates = attracting_search(
            starts, model, args.attractor_iterations
        )
        root_candidates = residual_search(starts, model, args.root_iterations)
        # With zero input and no biases, h=0 is analytically an exact fixed
        # point even after it becomes unstable and disappears from the basin
        # census. Include it explicitly in the root count.
        origin = torch.zeros(
            1, model.hidden_size, dtype=starts.dtype, device=starts.device
        )
        attractor_residuals = residual_norm(attractor_candidates, model)
        optimized_residuals = residual_norm(root_candidates, model)
        candidates = torch.cat([origin, attractor_candidates, root_candidates], dim=0)
        residuals = residual_norm(candidates, model)
        converged = candidates[residuals < 1e-5].detach().cpu().double().numpy()
        converged_residuals = residuals[residuals < 1e-5].detach().cpu().numpy()
        order = np.argsort(converged_residuals)
        converged = converged[order]
        roots = cluster(converged, tolerance=1e-2)
        properties = root_properties(roots, model)
        result = {
            "step": checkpoint_step,
            "starts": int(len(starts)),
            "candidate_solutions": int(len(candidates)),
            "converged_candidates": int(len(converged)),
            "converged_attractor_starts": int((attractor_residuals < 1e-5).sum()),
            "converged_residual_search_starts": int((optimized_residuals < 1e-5).sum()),
            "minimum_attractor_residual": float(attractor_residuals.min()),
            "minimum_optimized_residual": float(optimized_residuals.min()),
            "roots_at_tolerance_1e-3": len(cluster(converged, 1e-3)),
            "roots_at_tolerance_1e-2": len(roots),
            "roots_at_tolerance_1e-1": len(cluster(converged, 1e-1)),
            "stable_roots": int(sum(item["stable"] for item in properties)),
            "root_properties": properties,
        }
        results.append(result)
        print(json.dumps({key: value for key, value in result.items() if key != "root_properties"}))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
