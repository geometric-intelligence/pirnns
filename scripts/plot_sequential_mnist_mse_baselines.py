#!/usr/bin/env python3
"""Plot sequential-MNIST RNN MSE traces against linear prediction baselines.

The checkpoint analysis stores held-out R-squared rather than MSE.  Because
all checkpoints were evaluated against the same target and constant baseline,
the conversion back to per-output-element MSE is exact:

    MSE = (1 - R^2) * ||Y - Y_bar||_F^2 / (n_examples * n_outputs).

For a finite sequence, an unrestricted causal linear filter and an
unrestricted finite-dimensional LTI state-space predictor define the same
class: the filter has a finite shift-register realization.  Their horizontal
references therefore coincide.  A fixed state dimension is a genuinely
different, nonconvex reduced-order problem and is not labeled as an analytic
optimum here.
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
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


NETWORKS = {
    "linear": ("Linear RNN", "#5B6770"),
    "tanh_rate": ("Tanh RNN", "#0072B2"),
}


def centered_one_hot(labels: np.ndarray, n_classes: int = 10) -> np.ndarray:
    targets = np.eye(n_classes, dtype=np.float32)[labels]
    return targets - 1.0 / n_classes


def mse_curve(curve: dict, mse_scale: float) -> dict[str, list[float]]:
    r_squared = np.asarray(curve["mean"], dtype=np.float64)
    r_squared_sem = np.asarray(curve["standard_error"], dtype=np.float64)
    return {
        "steps": list(curve["steps"]),
        "mean": ((1.0 - r_squared) * mse_scale).tolist(),
        "standard_error": (r_squared_sem * mse_scale).tolist(),
    }


def plot_summary(summary: dict, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.0, 4.5))

    for network, (label, color) in NETWORKS.items():
        curve = summary["mse_curves"][network]
        steps = np.asarray(curve["steps"])
        mean = np.asarray(curve["mean"])
        error = np.asarray(curve["standard_error"])
        axis.plot(steps, mean, color=color, linewidth=2.0, label=label)
        axis.fill_between(
            steps,
            np.maximum(mean - error, np.finfo(float).tiny),
            mean + error,
            color=color,
            alpha=0.17,
            linewidth=0,
        )

    baseline = summary["baselines"]["causal_linear"]["mse"]
    axis.axhline(
        baseline,
        color="#CC79A7",
        linewidth=2.1,
        linestyle=(0, (7, 4)),
        label="Best causal linear predictor",
        zorder=1,
    )
    axis.axhline(
        baseline,
        color="#D55E00",
        linewidth=1.2,
        linestyle=(0, (1.5, 2.5)),
        label="Best unrestricted state-space predictor",
        zorder=2,
    )
    axis.annotate(
        "same optimum",
        xy=(summary["max_step"] * 0.73, baseline),
        xytext=(0, 7),
        textcoords="offset points",
        color="#8C3B16",
        fontsize=8.5,
    )

    axis.set_yscale("log")
    axis.set_xlim(0, summary["max_step"])
    axis.set_xlabel("optimizer step")
    axis.set_ylabel("held-out MSE per output element")
    axis.set_title("Sequential MNIST under MSE")
    axis.grid(axis="y", which="both", color="0.90", linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, fontsize=8.5, ncol=2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--projection-summary", type=Path, required=True)
    parser.add_argument("--predictive-orders", type=Path, required=True)
    parser.add_argument("--linear-reference", type=Path, required=True)
    parser.add_argument("--linear-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    checkpoint_summary = json.loads(args.projection_summary.read_text())
    linear_summary = json.loads(args.linear_summary.read_text())
    evaluation_indices = np.asarray(
        checkpoint_summary["evaluation_indices"], dtype=np.int64
    )

    with np.load(args.predictive_orders) as predictive_artifacts:
        constant_prediction = predictive_artifacts["degree_0"][evaluation_indices]
        predictive_labels = predictive_artifacts["labels"][evaluation_indices]
    with np.load(args.linear_reference) as linear_artifacts:
        linear_prediction = linear_artifacts["test_prediction"][evaluation_indices]
        linear_labels = linear_artifacts["labels"][evaluation_indices]

    if not np.array_equal(predictive_labels, linear_labels):
        raise RuntimeError("The saved analyses do not use the same MNIST labels")
    targets = centered_one_hot(linear_labels)
    if constant_prediction.shape != targets.shape:
        raise RuntimeError("Constant predictor and target shapes differ")

    total_variation = float(np.square(targets - constant_prediction).sum())
    mse_scale = total_variation / targets.size
    causal_linear_mse = float(np.square(linear_prediction - targets).mean())
    causal_linear_r_squared = 1.0 - float(
        np.square(linear_prediction - targets).sum()
    ) / total_variation

    curves = {
        network: mse_curve(checkpoint_summary["r_squared_curves"][network], mse_scale)
        for network in NETWORKS
    }
    max_step = max(max(curve["steps"]) for curve in curves.values())
    state_dimension = 128
    hankel_rank = int(linear_summary["block_hankel_numerical_rank"])

    summary = {
        "definition": (
            "Held-out final-row MSE on the fixed sequential-MNIST evaluation "
            "subset. Curves are five-seed means with standard errors."
        ),
        "n_evaluation_examples": int(len(evaluation_indices)),
        "n_outputs": int(targets.shape[1]),
        "max_step": int(max_step),
        "network_state_dimension": state_dimension,
        "mse_scale_from_saved_r_squared": mse_scale,
        "baselines": {
            "causal_linear": {
                "mse": causal_linear_mse,
                "r_squared": causal_linear_r_squared,
                "estimator": (
                    "Closed-form finite-horizon linear ridge/Wiener estimate "
                    "selected on the training validation split and evaluated "
                    "on the same held-out examples as the RNN checkpoints."
                ),
            },
            "unrestricted_linear_state_space": {
                "mse": causal_linear_mse,
                "r_squared": causal_linear_r_squared,
                "reason_for_equality": (
                    "Every length-28 causal FIR predictor has a finite "
                    "shift-register state-space realization, so without a "
                    "state-dimension cap this predictor class is unchanged."
                ),
            },
        },
        "finite_state_caveat": {
            "state_dimension": state_dimension,
            "fitted_filter_block_hankel_numerical_rank": hankel_rank,
            "is_exact_realization_at_this_dimension": state_dimension >= hankel_rank,
            "interpretation": (
                "Fixing the state dimension can raise the optimum. The fitted "
                "filter has numerical block-Hankel rank 139, versus 128 RNN "
                "states. The globally best order-128 LTI realization under "
                "the MNIST input distribution is a structured nonconvex "
                "problem and has no general closed-form solution; a truncated "
                "Hankel/ERA model would be an approximation, not an analytic "
                "best-state-space baseline."
            ),
        },
        "mse_curves": curves,
        "final_mse": {
            network: {
                "mean": curve["mean"][-1],
                "standard_error": curve["standard_error"][-1],
            }
            for network, curve in curves.items()
        },
        "source_files": {
            "projection_summary": str(args.projection_summary),
            "predictive_orders": str(args.predictive_orders),
            "linear_reference": str(args.linear_reference),
            "linear_summary": str(args.linear_summary),
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "sequential_mnist_mse_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    figure_path = args.output_dir / "sequential_mnist_mse_linear_vs_tanh.png"
    plot_summary(summary, figure_path)
    print(json.dumps(summary, indent=2))
    print(f"Saved {summary_path}")
    print(f"Saved {figure_path}")


if __name__ == "__main__":
    main()
