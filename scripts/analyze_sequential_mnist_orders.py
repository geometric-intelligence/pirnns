#!/usr/bin/env python3
"""Estimate a nested predictive polynomial hierarchy for sequential MNIST.

The image prefix is flattened, standardized, and reduced by training-only
whitened PCA.  Multi-output ridge predictors are then fit in nested polynomial
spaces of total degree <= q.  Cross-validated gains quantify task-relevant
functional order without attempting an unstable raw cumulant-tensor expansion.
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
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from learning_dynamics.datamodules.sequential_mnist import (
    centered_one_hot,
    load_mnist_arrays,
)


def regression_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    target_mean: np.ndarray,
) -> dict[str, float]:
    squared_error = float(np.square(predictions - targets).sum())
    total_variation = float(np.square(targets - target_mean).sum())
    return {
        "mse": float(np.square(predictions - targets).mean()),
        "r_squared": 1.0 - squared_error / total_variation,
        "accuracy": float(
            (predictions.argmax(axis=1) == targets.argmax(axis=1)).mean()
        ),
    }


def bootstrap_increment_ci(
    lower_predictions: np.ndarray,
    higher_predictions: np.ndarray,
    targets: np.ndarray,
    target_mean: np.ndarray,
    seed: int,
    n_bootstrap: int = 200,
) -> dict[str, list[float]]:
    rng = np.random.RandomState(seed)
    n = len(targets)
    r2_differences = []
    accuracy_differences = []
    for _ in range(n_bootstrap):
        indices = rng.randint(0, n, size=n)
        lower = regression_metrics(
            lower_predictions[indices], targets[indices], target_mean
        )
        higher = regression_metrics(
            higher_predictions[indices], targets[indices], target_mean
        )
        r2_differences.append(higher["r_squared"] - lower["r_squared"])
        accuracy_differences.append(higher["accuracy"] - lower["accuracy"])
    return {
        "delta_r_squared_95_ci": np.percentile(
            r2_differences, [2.5, 97.5]
        ).tolist(),
        "delta_accuracy_95_ci": np.percentile(
            accuracy_differences, [2.5, 97.5]
        ).tolist(),
    }


def standardize_pixels(
    train: np.ndarray,
    validation: np.ndarray,
    test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    # A single global scale matches the RNN preprocessing.  Per-pixel scaling
    # is numerically dangerous for nearly-always-blank border pixels: a rare
    # nonzero validation pixel can otherwise produce an enormous PCA score.
    mean = float(train.mean(dtype=np.float64))
    std = float(train.std(dtype=np.float64))
    if std < 1e-6:
        raise RuntimeError("pixel array has zero variance")
    return (
        (train - mean) / std,
        (validation - mean) / std,
        (test - mean) / std,
        mean,
        std,
    )


def standardize_features(
    train: np.ndarray,
    validation: np.ndarray,
    test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = train.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = train.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    train -= mean
    train /= std
    validation -= mean
    validation /= std
    test -= mean
    test /= std
    return train, validation, test


def plot_summary(summary: dict, output_path: Path) -> None:
    orders = np.asarray([entry["degree"] for entry in summary["orders"]])
    r_squared = np.asarray(
        [entry["test"]["r_squared"] for entry in summary["orders"]]
    )
    accuracy = np.asarray(
        [entry["test"]["accuracy"] for entry in summary["orders"]]
    )
    delta_r2 = np.asarray([entry["delta_r_squared"] for entry in summary["orders"]])

    figure, axes = plt.subplots(1, 3, figsize=(11.0, 3.4))
    axes[0].plot(orders, r_squared, "o-", color="#4477AA")
    axes[0].set_ylabel("held-out $R^2$")
    axes[1].plot(orders, accuracy, "o-", color="#228833")
    axes[1].axhline(0.1, color="0.65", linestyle="--", linewidth=0.9)
    axes[1].set_ylabel("held-out accuracy")
    axes[2].bar(orders, delta_r2, color="#CC6677")
    axes[2].axhline(0.0, color="0.5", linewidth=0.8)
    axes[2].set_ylabel(r"incremental $\Delta R^2$")
    for axis in axes:
        axis.set_xlabel("maximum polynomial order")
        axis.set_xticks(orders)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(
        "Sequential MNIST predictive-order profile "
        f"(prefix={summary['prefix_rows']} rows, PCA={summary['pca_dimension']})"
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pca-dimension", type=int, default=16)
    parser.add_argument("--max-degree", type=int, default=4)
    parser.add_argument("--prefix-rows", type=int, default=28)
    parser.add_argument("--fit-samples", type=int, default=50000)
    parser.add_argument("--validation-samples", type=int, default=10000)
    parser.add_argument("--tuning-samples", type=int, default=10000)
    parser.add_argument("--alphas", type=float, nargs="+", default=[1.0, 10.0, 100.0])
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()

    if not 1 <= args.prefix_rows <= 28:
        raise ValueError("prefix_rows must lie between 1 and 28")
    if args.max_degree < 1:
        raise ValueError("max_degree must be positive")

    x_train, y_train, x_test, y_test = load_mnist_arrays(args.data_dir)
    rng = np.random.RandomState(args.seed)
    permutation = rng.permutation(len(x_train))
    required = args.fit_samples + args.validation_samples
    if required > len(x_train):
        raise ValueError("fit_samples + validation_samples exceeds MNIST training size")
    fit_indices = permutation[: args.fit_samples]
    validation_indices = permutation[args.fit_samples : required]

    n_pixels = args.prefix_rows * 28
    x_fit = x_train[fit_indices, : args.prefix_rows].reshape(-1, n_pixels).astype(np.float32) / 255.0
    x_validation = x_train[validation_indices, : args.prefix_rows].reshape(-1, n_pixels).astype(np.float32) / 255.0
    x_test = x_test[:, : args.prefix_rows].reshape(-1, n_pixels).astype(np.float32) / 255.0
    x_fit, x_validation, x_test, _, _ = standardize_pixels(
        x_fit, x_validation, x_test
    )

    pca = PCA(
        n_components=args.pca_dimension,
        whiten=True,
        svd_solver="randomized",
        random_state=args.seed,
    )
    z_fit = pca.fit_transform(x_fit).astype(np.float32)
    z_validation = pca.transform(x_validation).astype(np.float32)
    z_test = pca.transform(x_test).astype(np.float32)

    polynomial = PolynomialFeatures(degree=args.max_degree, include_bias=False)
    phi_fit = polynomial.fit_transform(z_fit).astype(np.float32, copy=False)
    phi_validation = polynomial.transform(z_validation).astype(np.float32, copy=False)
    phi_test = polynomial.transform(z_test).astype(np.float32, copy=False)
    phi_fit, phi_validation, phi_test = standardize_features(
        phi_fit, phi_validation, phi_test
    )
    feature_degrees = polynomial.powers_.sum(axis=1)

    targets_fit = centered_one_hot(y_train[fit_indices])
    targets_validation = centered_one_hot(y_train[validation_indices])
    targets_test = centered_one_hot(y_test)
    target_mean = targets_fit.mean(axis=0)
    baseline_prediction = np.broadcast_to(target_mean, targets_test.shape).copy()
    previous_prediction = baseline_prediction

    summary = {
        "prefix_rows": args.prefix_rows,
        "pca_dimension": args.pca_dimension,
        "max_degree": args.max_degree,
        "fit_samples": args.fit_samples,
        "validation_samples": args.validation_samples,
        "tuning_samples": args.tuning_samples,
        "alpha_grid": args.alphas,
        "pca_explained_variance_ratio_sum": float(
            pca.explained_variance_ratio_.sum()
        ),
        "baseline": regression_metrics(
            baseline_prediction, targets_test, target_mean
        ),
        "orders": [],
    }
    saved_predictions = {"degree_0": baseline_prediction.astype(np.float32)}

    tune_count = min(args.tuning_samples, len(phi_fit))
    for degree in range(1, args.max_degree + 1):
        n_features = int((feature_degrees <= degree).sum())
        best_alpha = None
        best_validation_mse = float("inf")
        for alpha in args.alphas:
            tuning_model = Ridge(
                alpha=alpha,
                fit_intercept=True,
                solver="lsqr",
                tol=1e-4,
                max_iter=500,
            )
            tuning_model.fit(
                phi_fit[:tune_count, :n_features], targets_fit[:tune_count]
            )
            prediction = tuning_model.predict(phi_validation[:, :n_features])
            validation_mse = float(
                np.square(prediction - targets_validation).mean()
            )
            if validation_mse < best_validation_mse:
                best_validation_mse = validation_mse
                best_alpha = float(alpha)

        model = Ridge(
            alpha=best_alpha,
            fit_intercept=True,
            solver="lsqr",
            tol=1e-5,
            max_iter=1000,
        )
        model.fit(phi_fit[:, :n_features], targets_fit)
        validation_prediction = model.predict(phi_validation[:, :n_features])
        test_prediction = model.predict(phi_test[:, :n_features])
        validation_metrics = regression_metrics(
            validation_prediction, targets_validation, target_mean
        )
        test_metrics = regression_metrics(test_prediction, targets_test, target_mean)
        previous_metrics = regression_metrics(
            previous_prediction, targets_test, target_mean
        )
        entry = {
            "degree": degree,
            "n_features": n_features,
            "selected_alpha": best_alpha,
            "validation": validation_metrics,
            "test": test_metrics,
            "delta_r_squared": test_metrics["r_squared"]
            - previous_metrics["r_squared"],
            "delta_accuracy": test_metrics["accuracy"]
            - previous_metrics["accuracy"],
        }
        entry.update(
            bootstrap_increment_ci(
                previous_prediction,
                test_prediction,
                targets_test,
                target_mean,
                seed=args.seed + degree,
            )
        )
        summary["orders"].append(entry)
        saved_predictions[f"degree_{degree}"] = test_prediction.astype(np.float32)
        previous_prediction = test_prediction
        print(json.dumps(entry, indent=2), flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "predictive_order_summary.json"
    with summary_path.open("w") as handle:
        json.dump(summary, handle, indent=2)
    np.savez_compressed(
        args.output_dir / "predictive_order_test_predictions.npz",
        labels=y_test,
        targets=targets_test,
        **saved_predictions,
    )
    plot_summary(summary, args.output_dir / "predictive_order_profile.png")
    print(f"Saved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
