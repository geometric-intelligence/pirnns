#!/usr/bin/env python3
"""Combine sequential-MNIST predictive-order analyses into one figure."""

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


ORDER_COLORS = ("#4477AA", "#EE6677", "#228833", "#AA3377")


def load_summary(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def ci_error(entry: dict, key: str) -> tuple[float, float]:
    value = float(entry[key])
    lower, upper = entry[f"{key}_95_ci"]
    return value - float(lower), float(upper) - value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or args.root
    output_dir.mkdir(parents=True, exist_ok=True)

    full_paths = {
        12: args.root / "pca12_q5_full/predictive_order_summary.json",
        16: args.root / "pca16_q4_full/predictive_order_summary.json",
        32: args.root / "pca32_q3_full/predictive_order_summary.json",
    }
    full = {
        dimension: load_summary(path)
        for dimension, path in full_paths.items()
        if path.is_file()
    }
    prefix_summaries = {
        rows: load_summary(
            args.root
            / f"pca16_q3_prefix{rows}/predictive_order_summary.json"
        )
        for rows in (7, 14, 21)
    }
    prefix_summaries[28] = full[16]

    combined = {
        "interpretation": {
            "order_definition": (
                "Nested total-degree polynomial predictor after a training-only "
                "whitened PCA compression of the observed row prefix."
            ),
            "order_1": (
                "Optimal ridge-regularized linear predictor in the retained PCA space."
            ),
            "increments": (
                "Held-out gain from enlarging the predictor space from degree q-1 "
                "to degree q; these are predictive functional orders, not raw "
                "cumulant-tensor norms."
            ),
            "uncertainty": (
                "Intervals are paired test-set bootstrap intervals conditional on "
                "the fixed train/validation split, PCA fit, and ridge fit; they do "
                "not measure variation across data splits."
            ),
            "prefix_comparison": (
                "PCA and polynomial predictors are refit separately at each row "
                "prefix, so the prefix plot compares nested degree ceilings at "
                "each time rather than tracking a single fixed feature basis."
            ),
        },
        "full_image": {str(dimension): summary for dimension, summary in full.items()},
        "prefix_pca16": {
            str(rows): summary for rows, summary in prefix_summaries.items()
        },
    }
    (output_dir / "sequential_mnist_order_benchmark_summary.json").write_text(
        json.dumps(combined, indent=2)
    )

    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))

    styles = {
        12: ("#228833", "^"),
        16: ("#4477AA", "o"),
        32: ("#EE6677", "s"),
    }
    for dimension in sorted(full):
        color, marker = styles[dimension]
        summary = full[dimension]
        orders = [entry["degree"] for entry in summary["orders"]]
        values = [entry["test"]["r_squared"] for entry in summary["orders"]]
        axes[0, 0].plot(
            orders,
            values,
            color=color,
            marker=marker,
            label=f"PCA {dimension}",
        )
    axes[0, 0].set_xlabel("maximum polynomial order")
    axes[0, 0].set_ylabel(r"held-out cumulative $R^2$")
    maximum_degree = max(summary["max_degree"] for summary in full.values())
    axes[0, 0].set_xticks(range(1, maximum_degree + 1))
    axes[0, 0].set_ylim(0.35, 0.94)
    axes[0, 0].set_title("A  Higher orders add predictive information")
    axes[0, 0].legend(frameon=False)

    width = 0.24
    offsets = np.linspace(-(len(full) - 1) / 2, (len(full) - 1) / 2, len(full))
    for offset, dimension in zip(offsets, sorted(full), strict=True):
        color, _ = styles[dimension]
        summary = full[dimension]
        orders = np.asarray([entry["degree"] for entry in summary["orders"]])
        values = np.asarray([entry["delta_r_squared"] for entry in summary["orders"]])
        errors = np.asarray(
            [ci_error(entry, "delta_r_squared") for entry in summary["orders"]]
        ).T
        axes[0, 1].bar(
            orders + offset * width,
            values,
            width,
            yerr=errors,
            capsize=2,
            color=color,
            label=f"PCA {dimension}",
        )
    axes[0, 1].axhline(0.0, color="0.55", linewidth=0.8)
    axes[0, 1].set_xlabel("newly included order")
    axes[0, 1].set_ylabel(r"incremental held-out $\Delta R^2$")
    axes[0, 1].set_xticks(range(1, maximum_degree + 1))
    axes[0, 1].set_title("B  Held-out increments are well resolved")
    axes[0, 1].legend(frameon=False)

    prefixes = np.asarray(sorted(prefix_summaries))
    cumulative = np.asarray(
        [
            [entry["test"]["r_squared"] for entry in prefix_summaries[rows]["orders"][:3]]
            for rows in prefixes
        ]
    )
    image = axes[1, 0].imshow(
        cumulative,
        vmin=0.0,
        vmax=0.9,
        cmap="viridis",
        aspect="auto",
        origin="lower",
    )
    for row in range(len(prefixes)):
        for column in range(3):
            value = cumulative[row, column]
            axes[1, 0].text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value < 0.48 else "black",
                fontsize=8,
            )
    axes[1, 0].set_xticks(range(3), [r"$q\leq1$", r"$q\leq2$", r"$q\leq3$"])
    axes[1, 0].set_yticks(range(len(prefixes)), prefixes)
    axes[1, 0].set_xlabel("predictor space")
    axes[1, 0].set_ylabel("observed image rows")
    axes[1, 0].set_title("C  Predictive order through sequence time")
    figure.colorbar(image, ax=axes[1, 0], fraction=0.046, pad=0.04, label=r"held-out $R^2$")

    for degree in range(1, 4):
        accuracy = [
            prefix_summaries[rows]["orders"][degree - 1]["test"]["accuracy"]
            for rows in prefixes
        ]
        axes[1, 1].plot(
            prefixes,
            accuracy,
            marker="o",
            color=ORDER_COLORS[degree - 1],
            label=rf"$q\leq {degree}$",
        )
    axes[1, 1].axhline(0.1, color="0.6", linewidth=0.9, linestyle="--")
    axes[1, 1].set_xlabel("observed image rows")
    axes[1, 1].set_ylabel("held-out classification accuracy")
    axes[1, 1].set_xticks(prefixes)
    axes[1, 1].set_ylim(0.05, 1.0)
    axes[1, 1].set_title("D  Functional order matters before the final row")
    axes[1, 1].legend(frameon=False)

    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Sequential MNIST: a predictive functional-order expansion", y=1.01)
    figure.tight_layout()
    figure_path = output_dir / "sequential_mnist_order_benchmark.png"
    figure.savefig(figure_path, dpi=200, bbox_inches="tight")
    figure.savefig(figure_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {figure_path}")


if __name__ == "__main__":
    main()
