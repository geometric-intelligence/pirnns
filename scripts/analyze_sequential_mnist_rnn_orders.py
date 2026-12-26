#!/usr/bin/env python3
"""Project trained sequential-MNIST RNN outputs onto predictive orders."""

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
import torch.nn as nn
import yaml
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from learning_dynamics.datamodules.sequential_mnist import (  # noqa: E402
    centered_one_hot,
    load_mnist_arrays,
)
from learning_dynamics.rnns.rnn import RNN  # noqa: E402


NETWORK_ORDER = ("linear", "tanh_rate", "tanh_voltage")
NETWORK_LABELS = {
    "linear": "linear RNN",
    "tanh_rate": "rate-tanh RNN",
    "tanh_voltage": "voltage-tanh RNN",
}
NETWORK_COLORS = {
    "linear": "#777777",
    "tanh_rate": "#4477AA",
    "tanh_voltage": "#EE6677",
}
ORDER_COLORS = ("#4477AA", "#EE6677", "#228833", "#AA3377")


def create_model(config: dict) -> RNN:
    return RNN(
        input_size=28,
        hidden_size=config["hidden_size"],
        output_size=10,
        dt=config["dt"],
        time_constants_config=config.get("time_constants_config"),
        activation=getattr(nn, config["activation"]),
        learn_time_constants=config["learn_time_constants"],
        init_time_constant=config.get("init_time_constant"),
        init_time_constants_config=config.get("init_time_constants_config"),
        shared_time_constant=config["shared_time_constant"],
        normalize_hidden=config["normalize_hidden"],
        zero_diag_wrec=config["zero_diag_wrec"],
        recurrent_gain=config["recurrent_gain"],
        noise_std=config["noise_std"],
        wrec_init=config["wrec_init"],
        wrec_init_config=config.get("wrec_init_config"),
        wrec_init_scale=config.get("wrec_init_scale", 1.0),
        recurrent_parameterization=config.get("recurrent_parameterization", "standard"),
        output_coupling_gamma=config.get("output_coupling_gamma"),
        use_biases=config.get("use_biases", True),
        input_bias_init_std=config.get("input_bias_init_std", 0.0),
        alpha_parameterization=config["alpha_parameterization"],
        stability_param=config.get("stability_param", 2.0),
        dynamics_type=config["dynamics_type"],
    )


def checkpoint_step(path: Path) -> int:
    if path.name == "untrained.ckpt":
        return 0
    match = re.search(r"step=(\d+)", path.name)
    if match is None:
        raise ValueError(f"Cannot infer optimizer step from {path}")
    return int(match.group(1))


def selected_checkpoints(run_dir: Path, every: int) -> list[Path]:
    paths = [run_dir / "checkpoints/untrained.ckpt"]
    paths.extend(sorted((run_dir / "checkpoints").glob("checkpoint-step=*.ckpt")))
    selected = [
        path
        for path in paths
        if path.is_file() and checkpoint_step(path) % every == 0
    ]
    return sorted(selected, key=checkpoint_step)


def load_checkpoint(model: RNN, path: Path) -> None:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    model_state = {
        key.removeprefix("model."): value
        for key, value in state_dict.items()
        if key.startswith("model.")
    }
    if not model_state:
        model_state = state_dict
    model.load_state_dict(model_state, strict=True)


def predict(
    model: RNN,
    inputs: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.to(device).eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            batch = inputs[start : start + batch_size].to(device)
            _, outputs = model(batch)
            predictions.append(outputs[:, -1].cpu().numpy())
    model.to("cpu")
    return np.concatenate(predictions, axis=0)


def standardized_columns(features: np.ndarray) -> np.ndarray:
    features = features.astype(np.float32, copy=True)
    features -= features.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = features.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    features /= scale
    return features


def residualize_outputs(
    outputs: np.ndarray,
    lower_features: np.ndarray,
) -> np.ndarray:
    """Remove the complete empirical lower-order feature space per output."""
    projection = Ridge(
        alpha=1e-6,
        fit_intercept=True,
        solver="lsqr",
        tol=1e-9,
        max_iter=5000,
    )
    projection.fit(lower_features, outputs)
    return outputs - projection.predict(lower_features)


def pure_order_basis(
    raw_pixels: np.ndarray,
    pca_fit_pixels: np.ndarray,
    pca_evaluation_pixels: np.ndarray,
    predictions: dict[int, np.ndarray],
    linear_prediction: np.ndarray,
    pca_dimension: int,
    seed: int,
) -> tuple[np.ndarray, dict[int, float]]:
    """Build task directions orthogonal to every retained lower-order feature.

    Order one is the unrestricted raw-pixel linear prediction.  For q>1, the
    cumulative degree-q task predictor is residualized against all raw linear
    pixels and all exact PCA-monomial features of degrees 2,...,q-1.  A final
    Gram-Schmidt pass handles finite numerical overlap among the task vectors.
    """
    pca = PCA(
        n_components=pca_dimension,
        whiten=True,
        svd_solver="randomized",
        random_state=seed,
    )
    pca.fit(pca_fit_pixels)
    z_evaluation = pca.transform(pca_evaluation_pixels).astype(np.float32)
    polynomial = PolynomialFeatures(
        degree=max(predictions) - 1,
        include_bias=False,
    )
    polynomial_features = polynomial.fit_transform(z_evaluation).astype(
        np.float32, copy=False
    )
    feature_degrees = polynomial.powers_.sum(axis=1)

    raw_features = standardized_columns(raw_pixels)
    exact_degree_features = {
        degree: standardized_columns(
            polynomial_features[:, feature_degrees == degree]
        )
        for degree in range(2, max(predictions))
    }

    candidates = {1: linear_prediction - predictions[0]}
    residual_norm_fraction = {1: 1.0}
    for order in range(2, max(predictions) + 1):
        lower_parts = [raw_features]
        lower_parts.extend(
            exact_degree_features[degree] for degree in range(2, order)
        )
        lower_features = np.concatenate(lower_parts, axis=1)
        candidate = predictions[order] - predictions[0]
        residual = residualize_outputs(candidate, lower_features)
        candidates[order] = residual
        residual_norm_fraction[order] = float(
            np.linalg.norm(residual) / np.linalg.norm(candidate)
        )

    basis = []
    for order in range(1, max(predictions) + 1):
        vector = candidates[order].reshape(-1).astype(np.float64)
        for previous in basis:
            vector -= np.dot(vector, previous) * previous
        norm = np.linalg.norm(vector)
        if norm < 1e-10:
            raise RuntimeError(f"Predictive-order direction {order} is degenerate")
        basis.append(vector / norm)
    return np.stack(basis), residual_norm_fraction


def evaluate_prediction(
    prediction: np.ndarray,
    targets: np.ndarray,
    baseline: np.ndarray,
    basis: np.ndarray,
    target_coordinates: np.ndarray,
) -> dict:
    residual = float(np.square(prediction - targets).sum())
    total = float(np.square(targets - baseline).sum())
    centered = (prediction - baseline).reshape(-1).astype(np.float64)
    coordinates = basis @ centered
    acquisition = np.divide(
        coordinates,
        target_coordinates,
        out=np.full_like(coordinates, np.nan),
        where=np.abs(target_coordinates) > 1e-12,
    )
    aligned_r2 = (
        2.0 * coordinates * target_coordinates - np.square(coordinates)
    ) / total
    return {
        "r_squared": 1.0 - residual / total,
        "accuracy": float(
            (prediction.argmax(axis=1) == targets.argmax(axis=1)).mean()
        ),
        "order_coordinates": coordinates.tolist(),
        "order_acquisition_fraction": acquisition.tolist(),
        "order_aligned_r_squared": aligned_r2.tolist(),
    }


def aggregate_curves(run_results: dict[str, list[dict]], field: str) -> dict:
    aggregate = {}
    for network, runs in run_results.items():
        if not runs:
            continue
        common_steps = sorted(set.intersection(*(set(run["steps"]) for run in runs)))
        values = []
        for run in runs:
            lookup = {step: index for index, step in enumerate(run["steps"])}
            values.append([run["records"][lookup[step]][field] for step in common_steps])
        array = np.asarray(values, dtype=float)
        aggregate[network] = {
            "steps": common_steps,
            "mean": array.mean(axis=0).tolist(),
            "standard_error": (array.std(axis=0) / np.sqrt(len(array))).tolist(),
        }
    return aggregate


def plot_summary(summary: dict, output_path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10.4, 7.4))
    for field, axis, label, title in (
        ("r_squared_curves", axes[0, 0], r"test $R^2$", "A  End-to-end predictive performance"),
        ("accuracy_curves", axes[0, 1], "test accuracy", "B  Classification during training"),
    ):
        for network in NETWORK_ORDER:
            curve = summary.get(field, {}).get(network)
            if curve is None:
                continue
            steps = np.asarray(curve["steps"])
            mean = np.asarray(curve["mean"])
            error = np.asarray(curve["standard_error"])
            # The random, untrained linear network has a very large negative
            # R^2, which otherwise compresses every trained curve into a thin
            # band. Keep initialization in the order-content panel, but start
            # the end-to-end performance panel at the first trained checkpoint.
            mask = steps > 0 if field == "r_squared_curves" else np.ones_like(steps, dtype=bool)
            axis.plot(
                steps[mask],
                mean[mask],
                color=NETWORK_COLORS[network],
                label=NETWORK_LABELS[network],
            )
            axis.fill_between(
                steps[mask],
                (mean - error)[mask],
                (mean + error)[mask],
                color=NETWORK_COLORS[network],
                alpha=0.16,
                linewidth=0,
            )
        axis.set_xlabel("optimizer step")
        axis.set_ylabel(label)
        axis.set_title(title)
        axis.legend(frameon=False)
    axes[0, 0].set_ylim(-0.05, 1.02)

    network = "tanh_rate"
    runs = summary["runs"].get(network, [])
    if runs:
        common_steps = sorted(set.intersection(*(set(run["steps"]) for run in runs)))
        all_values = []
        for run in runs:
            lookup = {step: index for index, step in enumerate(run["steps"])}
            all_values.append(
                [
                    run["records"][lookup[step]]["order_acquisition_fraction"]
                    for step in common_steps
                ]
            )
        values = np.asarray(all_values, dtype=float)
        for order in range(values.shape[2]):
            mean = values[:, :, order].mean(axis=0)
            error = values[:, :, order].std(axis=0) / np.sqrt(len(values))
            axes[1, 0].plot(
                common_steps,
                mean,
                color=ORDER_COLORS[order],
                label=rf"$q={order + 1}$",
            )
            axes[1, 0].fill_between(
                common_steps,
                mean - error,
                mean + error,
                color=ORDER_COLORS[order],
                alpha=0.16,
                linewidth=0,
            )
    axes[1, 0].axhline(1.0, color="0.5", linestyle="--", linewidth=0.9)
    axes[1, 0].axhline(0.0, color="0.75", linewidth=0.7)
    axes[1, 0].set_xlabel("optimizer step")
    axes[1, 0].set_ylabel("fraction of target order coordinate")
    axes[1, 0].set_title("C  Acquisition of predictive functional orders")
    axes[1, 0].legend(frameon=False, ncol=2)

    shown_networks, final_rows = [], []
    for network in NETWORK_ORDER:
        runs = summary["runs"].get(network, [])
        if not runs:
            continue
        shown_networks.append(network)
        final_rows.append(
            np.mean(
                [run["records"][-1]["order_acquisition_fraction"] for run in runs],
                axis=0,
            )
        )
    heatmap = np.asarray(final_rows)
    image = axes[1, 1].imshow(
        heatmap, vmin=0.0, vmax=1.2, cmap="viridis", aspect="auto"
    )
    for row in range(len(shown_networks)):
        for column in range(heatmap.shape[1]):
            value = heatmap[row, column]
            axes[1, 1].text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value < 0.55 else "black",
                fontsize=8,
            )
    axes[1, 1].set_xticks(
        range(heatmap.shape[1]), [rf"$q={q}$" for q in range(1, heatmap.shape[1] + 1)]
    )
    axes[1, 1].set_yticks(
        range(len(shown_networks)), [NETWORK_LABELS[item] for item in shown_networks]
    )
    axes[1, 1].set_title("D  Final order content of each RNN")
    figure.colorbar(image, ax=axes[1, 1], fraction=0.046, pad=0.04)

    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Sequential MNIST: network acquisition of predictive orders", y=1.01)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--predictive-orders", type=Path, required=True)
    parser.add_argument("--linear-reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=5000)
    parser.add_argument("--evaluation-seed", type=int, default=20260824)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--order-analysis-seed", type=int, default=1729)
    parser.add_argument("--pca-dimension", type=int, default=16)
    args = parser.parse_args()
    output_dir = args.output_dir or args.sweep_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    x_train, _, x_test, y_test = load_mnist_arrays(args.data_dir)
    train_pixels = x_train.reshape(len(x_train), -1).astype(np.float32) / 255.0
    mean = float(train_pixels.mean(dtype=np.float64))
    std = float(train_pixels.std(dtype=np.float64))
    n_test = min(args.n_test, len(x_test))
    evaluation_rng = np.random.RandomState(args.evaluation_seed)
    evaluation_indices = np.sort(
        evaluation_rng.choice(len(x_test), size=n_test, replace=False)
    )
    normalized_test = (
        (x_test[evaluation_indices].astype(np.float32) / 255.0 - mean) / std
    ).astype(np.float32)
    inputs = torch.from_numpy(normalized_test)
    targets = centered_one_hot(y_test[evaluation_indices])

    saved = np.load(args.predictive_orders)
    if not np.array_equal(
        saved["labels"][evaluation_indices], y_test[evaluation_indices]
    ):
        raise RuntimeError("Predictive-order artifacts and MNIST test labels differ")
    order_predictions = {
        int(key.removeprefix("degree_")): saved[key][evaluation_indices]
        for key in saved.files
        if key.startswith("degree_")
    }
    baseline = order_predictions[0]
    linear_artifacts = np.load(args.linear_reference)
    if not np.array_equal(
        linear_artifacts["labels"][evaluation_indices], y_test[evaluation_indices]
    ):
        raise RuntimeError("Linear-reference artifacts and MNIST test labels differ")
    linear_prediction = linear_artifacts["test_prediction"][evaluation_indices]

    split_rng = np.random.RandomState(args.order_analysis_seed)
    fit_indices = split_rng.permutation(len(x_train))[:50_000]
    fit_pixels = train_pixels[fit_indices]
    fit_mean = float(fit_pixels.mean(dtype=np.float64))
    fit_std = float(fit_pixels.std(dtype=np.float64))
    pca_fit_pixels = (fit_pixels - fit_mean) / fit_std
    evaluation_pixels = (
        x_test[evaluation_indices].reshape(n_test, -1).astype(np.float32) / 255.0
    )
    pca_evaluation_pixels = (evaluation_pixels - fit_mean) / fit_std
    basis, residual_norm_fraction = pure_order_basis(
        raw_pixels=evaluation_pixels,
        pca_fit_pixels=pca_fit_pixels,
        pca_evaluation_pixels=pca_evaluation_pixels,
        predictions=order_predictions,
        linear_prediction=linear_prediction,
        pca_dimension=args.pca_dimension,
        seed=args.order_analysis_seed,
    )
    target_vector = (targets - baseline).reshape(-1).astype(np.float64)
    target_coordinates = basis @ target_vector
    total_target_variation = float(np.square(targets - baseline).sum())
    order_ceiling_r2 = np.square(target_coordinates) / total_target_variation

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    run_results: dict[str, list[dict]] = {}
    for network in NETWORK_ORDER:
        for run_dir in sorted((args.sweep_dir / network).glob("seed_*")):
            checkpoints = selected_checkpoints(run_dir, args.checkpoint_every)
            if not checkpoints:
                continue
            with (run_dir / "run_config.yaml").open() as handle:
                config = yaml.safe_load(handle)
            model = create_model(config)
            records = []
            for path in checkpoints:
                load_checkpoint(model, path)
                prediction = predict(model, inputs, args.batch_size, device)
                record = {"step": checkpoint_step(path), "checkpoint": str(path)}
                record.update(
                    evaluate_prediction(
                        prediction, targets, baseline, basis, target_coordinates
                    )
                )
                records.append(record)
                print(
                    network,
                    run_dir.name,
                    record["step"],
                    f"R2={record['r_squared']:.4f}",
                    f"acc={record['accuracy']:.4f}",
                    flush=True,
                )
            run_results.setdefault(network, []).append(
                {
                    "seed": int(run_dir.name.removeprefix("seed_")),
                    "steps": [record["step"] for record in records],
                    "records": records,
                }
            )

    summary = {
        "definition": (
            "Order one is the unrestricted raw-pixel linear task prediction. "
            "Each higher-degree task prediction is residualized on the evaluation "
            "sample against all raw linear pixel features and all retained lower-"
            "degree PCA-polynomial features, followed by Gram-Schmidt across task "
            "directions. A value of one means the RNN matches the target coordinate "
            "along that empirical pure-order direction. This is not a full BLA of "
            "the nonlinear RNN."
        ),
        "n_test": n_test,
        "evaluation_seed": args.evaluation_seed,
        "evaluation_indices": evaluation_indices.tolist(),
        "checkpoint_every": args.checkpoint_every,
        "predictive_order_target_r_squared": order_ceiling_r2.tolist(),
        "candidate_residual_norm_fraction": {
            str(key): value for key, value in residual_norm_fraction.items()
        },
        "target_coordinates": target_coordinates.tolist(),
        "runs": run_results,
        "r_squared_curves": aggregate_curves(run_results, "r_squared"),
        "accuracy_curves": aggregate_curves(run_results, "accuracy"),
    }
    summary_path = output_dir / "rnn_predictive_order_projection_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    figure_path = output_dir / "rnn_predictive_order_acquisition.png"
    plot_summary(summary, figure_path)
    print(f"Saved {summary_path}")
    print(f"Saved {figure_path}")


if __name__ == "__main__":
    main()
