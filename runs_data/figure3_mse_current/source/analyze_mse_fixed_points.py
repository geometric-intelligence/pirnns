#!/usr/bin/env python3
"""Find stable zero-input fixed points of the final bias-free voltage RNN."""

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
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch
import yaml


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--rich-dir", type=Path, default=root / "data" / "rich_nbff")
    parser.add_argument("--max-random-starts", type=int, default=160)
    parser.add_argument("--seed", type=int, default=1729)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rich_dir = args.rich_dir.resolve()
    with (rich_dir / "run_config.yaml").open() as handle:
        config = yaml.safe_load(handle)
    if config["activation"] != "Tanh" or config["dynamics_type"] != "voltage":
        raise ValueError("This analysis expects a voltage tanh RNN")
    if config.get("use_biases", True):
        raise ValueError("The symmetry-based search requires a bias-free RNN")

    state = torch.load(
        rich_dir / "final_model_seed0.pth", map_location="cpu", weights_only=False
    )
    n_hidden = int(config["hidden_size"])
    if config["recurrent_parameterization"] == "clark":
        recurrent_scale = float(config["recurrent_gain"]) / np.sqrt(n_hidden)
    else:
        recurrent_scale = float(config["recurrent_gain"])
    recurrent = (
        recurrent_scale
        * state["rnn_step.W_rec.weight"].detach().cpu().double().numpy()
    )
    alpha = state["rnn_step.alphas"].detach().cpu().double().numpy()
    readout = state["W_out.weight"].detach().cpu().double().numpy()
    gamma_out = config.get("output_coupling_gamma")
    if gamma_out is not None:
        readout = readout / (n_hidden * float(gamma_out))

    origin_jacobian = np.diag(1.0 - alpha) + alpha[:, None] * recurrent
    eigenvalues, eigenvectors = np.linalg.eig(origin_jacobian)
    unstable = np.flatnonzero(np.abs(eigenvalues) >= 1.0)
    unstable = unstable[np.argsort(np.abs(eigenvalues[unstable]))[::-1]]
    if unstable.size < 3:
        raise RuntimeError("Expected at least three unstable origin modes")
    basis, _ = np.linalg.qr(np.real(eigenvectors[:, unstable[:3]]))

    def objective(hidden: np.ndarray) -> tuple[float, np.ndarray]:
        rates = np.tanh(hidden)
        residual = hidden - recurrent @ rates
        value = 0.5 * float(residual @ residual)
        gradient = residual - (1.0 - rates**2) * (recurrent.T @ residual)
        return value, gradient

    geometry_path = rich_dir / "analysis" / "checkpoint_500_vs_final" / "geometry.npz"
    with np.load(geometry_path) as geometry:
        driven_centroids = geometry["hidden_centroids_final"].astype(float)

    rng = np.random.default_rng(args.seed)
    starts = []
    for amplitude in (0.5, 1.0, 2.0, 3.0):
        for code in range(8):
            signs = np.asarray(
                [1.0 if code & (1 << bit) else -1.0 for bit in range(3)]
            )
            starts.append(amplitude * (basis @ signs))
    for centroid in driven_centroids:
        for scale in (0.5, 1.0, 1.5, 2.0):
            starts.append(scale * centroid)
    for _ in range(args.max_random_starts):
        coefficients = rng.normal(size=3)
        coefficients /= np.linalg.norm(coefficients)
        coefficients *= rng.uniform(0.7, 4.0)
        starts.append(basis @ coefficients)

    stable_by_code: dict[int, dict] = {}
    all_converged = []
    for start in starts:
        result = minimize(
            objective,
            start,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-10, "maxls": 50},
        )
        residual = float(np.sqrt(2.0 * result.fun))
        if residual >= 1e-6 or np.linalg.norm(result.x) < 1e-3:
            continue
        hidden = result.x
        rates = np.tanh(hidden)
        output = readout @ rates
        local_jacobian = np.diag(1.0 - alpha) + alpha[:, None] * (
            recurrent * (1.0 - rates**2)[None, :]
        )
        spectral_radius = float(np.max(np.abs(np.linalg.eigvals(local_jacobian))))
        code = int(sum(int(value > 0.0) << bit for bit, value in enumerate(output)))
        row = {
            "code": code,
            "hidden": hidden,
            "output": output,
            "residual": residual,
            "spectral_radius": spectral_radius,
            "stable": spectral_radius < 1.0,
        }
        all_converged.append(row)
        if row["stable"] and (
            code not in stable_by_code
            or residual < stable_by_code[code]["residual"]
        ):
            stable_by_code[code] = row

        # With zero biases the fixed-point equation is odd, so every nonzero
        # solution has an exactly symmetry-related partner.
        partner_code = 7 - code
        partner = {
            **row,
            "code": partner_code,
            "hidden": -hidden,
            "output": -output,
        }
        if partner["stable"] and (
            partner_code not in stable_by_code
            or residual < stable_by_code[partner_code]["residual"]
        ):
            stable_by_code[partner_code] = partner
        if len(stable_by_code) == 8:
            break

    if len(stable_by_code) != 8:
        raise RuntimeError(
            f"Found stable fixed points for {len(stable_by_code)}/8 state codes: "
            f"{sorted(stable_by_code)}"
        )

    with np.load(geometry_path) as geometry:
        components = geometry["pca_components"][:3].astype(float)
        mean = geometry["pca_mean"].astype(float)
    ordered = [stable_by_code[code] for code in range(8)]
    hidden = np.stack([row["hidden"] for row in ordered])
    output = np.stack([row["output"] for row in ordered])
    pca = (hidden - mean[None, :]) @ components.T
    radii = np.asarray([row["spectral_radius"] for row in ordered])
    residuals = np.asarray([row["residual"] for row in ordered])

    analysis_dir = rich_dir / "analysis" / "fixed_points_final"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        analysis_dir / "fixed_points.npz",
        state_codes=np.arange(8, dtype=np.int8),
        hidden=hidden.astype(np.float32),
        output=output.astype(np.float32),
        pca=pca.astype(np.float32),
        spectral_radius=radii.astype(np.float64),
        residual=residuals.astype(np.float64),
    )
    summary = {
        "method": "L-BFGS minimization of 0.5 ||h - W tanh(h)||^2",
        "symmetry": "Bias-free odd dynamics: if h* is fixed, -h* is fixed.",
        "n_stable_fixed_points": 8,
        "state_codes": [format(code, "03b") for code in range(8)],
        "max_residual_l2": float(residuals.max()),
        "max_stable_spectral_radius": float(radii.max()),
        "rows": [
            {
                "state_code": format(code, "03b"),
                "output": output[code].tolist(),
                "residual_l2": float(residuals[code]),
                "spectral_radius": float(radii[code]),
            }
            for code in range(8)
        ],
    }
    with (analysis_dir / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
