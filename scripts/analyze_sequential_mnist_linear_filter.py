#!/usr/bin/env python3
"""Fit and characterize the unrestricted finite-horizon linear MNIST filter."""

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
from sklearn.linear_model import Ridge

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from learning_dynamics.datamodules.sequential_mnist import (  # noqa: E402
    centered_one_hot,
    load_mnist_arrays,
)


def metrics(prediction: np.ndarray, target: np.ndarray, mean: np.ndarray) -> dict:
    residual = float(np.square(prediction - target).sum())
    total = float(np.square(target - mean).sum())
    return {
        "mse": float(np.square(prediction - target).mean()),
        "r_squared": 1.0 - residual / total,
        "accuracy": float(
            (prediction.argmax(axis=1) == target.argmax(axis=1)).mean()
        ),
    }


def block_hankel(markov_parameters: np.ndarray) -> np.ndarray:
    """Construct a balanced block Hankel matrix from H_1,...,H_27."""
    # markov_parameters[k] is H_k; H_0 is the direct term.  Fourteen block
    # rows and columns use the complete strictly proper sequence H_1,...,H_27.
    block_rows = block_columns = 14
    rows = []
    for row in range(block_rows):
        rows.append(
            np.concatenate(
                [markov_parameters[row + column + 1] for column in range(block_columns)],
                axis=1,
            )
        )
    return np.concatenate(rows, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fit-samples", type=int, default=50_000)
    parser.add_argument("--validation-samples", type=int, default=10_000)
    parser.add_argument("--tuning-samples", type=int, default=10_000)
    parser.add_argument(
        "--alphas", type=float, nargs="+", default=[0.1, 1.0, 10.0, 100.0, 1000.0]
    )
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()

    x_train, y_train, x_test, y_test = load_mnist_arrays(args.data_dir)
    rng = np.random.RandomState(args.seed)
    permutation = rng.permutation(len(x_train))
    required = args.fit_samples + args.validation_samples
    if required > len(x_train):
        raise ValueError("fit_samples + validation_samples exceeds training set")
    fit_indices = permutation[: args.fit_samples]
    validation_indices = permutation[args.fit_samples : required]

    x_fit = x_train[fit_indices].reshape(args.fit_samples, -1).astype(np.float32) / 255.0
    x_validation = (
        x_train[validation_indices]
        .reshape(args.validation_samples, -1)
        .astype(np.float32)
        / 255.0
    )
    x_test = x_test.reshape(len(x_test), -1).astype(np.float32) / 255.0
    global_mean = float(x_fit.mean(dtype=np.float64))
    global_std = float(x_fit.std(dtype=np.float64))
    x_fit = (x_fit - global_mean) / global_std
    x_validation = (x_validation - global_mean) / global_std
    x_test = (x_test - global_mean) / global_std

    target_fit = centered_one_hot(y_train[fit_indices])
    target_validation = centered_one_hot(y_train[validation_indices])
    target_test = centered_one_hot(y_test)
    target_mean = target_fit.mean(axis=0)

    tuning_count = min(args.tuning_samples, len(x_fit))
    validation_mse = {}
    best_alpha, best_mse = None, float("inf")
    for alpha in args.alphas:
        model = Ridge(
            alpha=alpha,
            fit_intercept=True,
            solver="lsqr",
            tol=1e-5,
            max_iter=1000,
        )
        model.fit(x_fit[:tuning_count], target_fit[:tuning_count])
        prediction = model.predict(x_validation)
        value = float(np.square(prediction - target_validation).mean())
        validation_mse[str(alpha)] = value
        if value < best_mse:
            best_alpha, best_mse = float(alpha), value

    validation_model = Ridge(
        alpha=best_alpha,
        fit_intercept=True,
        solver="lsqr",
        tol=1e-6,
        max_iter=2000,
    )
    validation_model.fit(x_fit, target_fit)
    validation_prediction = validation_model.predict(x_validation)

    # After selecting alpha without looking at the test split, refit the final
    # Wiener reference on all 60,000 official training examples.  This matches
    # the amount of training data available to the RNN sweep.
    x_full = np.concatenate([x_fit, x_validation], axis=0)
    target_full = np.concatenate([target_fit, target_validation], axis=0)
    target_full_mean = target_full.mean(axis=0)
    model = Ridge(
        alpha=best_alpha,
        fit_intercept=True,
        solver="lsqr",
        tol=1e-6,
        max_iter=2000,
    )
    model.fit(x_full, target_full)
    test_prediction = model.predict(x_test)

    # Coefficient columns are chronological rows.  Reverse row order so H_k
    # maps the input k rows before the final output time to y_27.
    chronological = model.coef_.reshape(10, 28, 28)
    markov_parameters = np.transpose(chronological[:, ::-1, :], (1, 0, 2))
    hankel = block_hankel(markov_parameters)
    singular_values = np.linalg.svd(hankel, compute_uv=False)
    squared = np.square(singular_values)
    cumulative_energy = np.cumsum(squared) / squared.sum()
    energy_ranks = {
        str(threshold): int(np.searchsorted(cumulative_energy, threshold) + 1)
        for threshold in (0.9, 0.95, 0.99, 0.999)
    }

    summary = {
        "definition": (
            "Unrestricted finite-horizon causal linear predictor from all 28 "
            "input rows to the final centered one-hot target, fit under MSE."
        ),
        "selected_alpha": best_alpha,
        "final_fit_samples": int(len(x_full)),
        "validation_mse_by_alpha": validation_mse,
        "validation": metrics(
            validation_prediction, target_validation, target_mean
        ),
        "test": metrics(test_prediction, target_test, target_full_mean),
        "markov_parameter_shape": list(markov_parameters.shape),
        "block_hankel_shape": list(hankel.shape),
        "block_hankel_numerical_rank": int(np.linalg.matrix_rank(hankel)),
        "block_hankel_energy_ranks": energy_ranks,
        "top_block_hankel_singular_values": singular_values[:20].tolist(),
        "caveat": (
            "The finite block-Hankel spectrum diagnoses realization complexity "
            "of the fitted 28-lag kernel; it is not by itself the trained RNN's "
            "transfer-function spectrum."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "linear_filter_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    np.savez_compressed(
        args.output_dir / "linear_filter_artifacts.npz",
        coefficients=model.coef_.astype(np.float32),
        intercept=model.intercept_.astype(np.float32),
        markov_parameters=markov_parameters.astype(np.float32),
        block_hankel_singular_values=singular_values.astype(np.float32),
        test_prediction=test_prediction.astype(np.float32),
        labels=y_test,
    )

    figure, axes = plt.subplots(1, 3, figsize=(10.6, 3.3))
    lag_norm = np.linalg.norm(markov_parameters, axis=(1, 2))
    axes[0].plot(range(28), lag_norm, "o-", color="#4477AA", markersize=3)
    axes[0].set_xlabel("lag $k$ (rows before output)")
    axes[0].set_ylabel(r"$\|H_k\|_F$")
    axes[0].set_title("A  Learned lag kernel")

    axes[1].semilogy(
        range(1, len(singular_values) + 1),
        singular_values / singular_values[0],
        color="#EE6677",
    )
    axes[1].axvline(128, color="0.45", linestyle="--", linewidth=0.9)
    axes[1].set_xlabel("Hankel singular-value index")
    axes[1].set_ylabel("relative singular value")
    axes[1].set_title("B  Finite realization spectrum")

    axes[2].plot(
        range(1, len(cumulative_energy) + 1), cumulative_energy, color="#228833"
    )
    for threshold in (0.9, 0.99):
        axes[2].axhline(threshold, color="0.7", linestyle="--", linewidth=0.8)
    axes[2].axvline(128, color="0.45", linestyle="--", linewidth=0.9, label="128 states")
    axes[2].set_xlabel("retained Hankel directions")
    axes[2].set_ylabel("cumulative squared spectrum")
    axes[2].set_ylim(0.0, 1.02)
    axes[2].set_title("C  Effective realization order")
    axes[2].legend(frameon=False)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Sequential MNIST unrestricted linear-filter reference")
    figure.tight_layout()
    figure.savefig(args.output_dir / "linear_filter_reference.png", dpi=200, bbox_inches="tight")
    figure.savefig(args.output_dir / "linear_filter_reference.pdf", bbox_inches="tight")
    plt.close(figure)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
