#!/usr/bin/env python3
"""Overlay nonlinear plateau candidates with a matched 128-state linear RNN."""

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
import yaml


def curve(run_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    payload = json.loads((run_dir / "training_losses.json").read_text())
    latest = {
        int(step): (float(loss), float(accuracy))
        for step, loss, accuracy in zip(
            payload["steps"], payload["val_losses"], payload["val_accuracies"], strict=True
        )
    }
    steps = np.asarray(sorted(latest), dtype=int)
    losses = np.asarray([latest[step][0] for step in steps], dtype=float)
    accuracies = np.asarray([latest[step][1] for step in steps], dtype=float)
    return steps, losses, accuracies


def validation_indices(n: int, count: int | None, seed: int) -> np.ndarray:
    if count is None or count >= n:
        return np.arange(n)
    return np.random.RandomState(seed).choice(n, size=count, replace=False)


def display_name(name: str) -> str:
    if name.startswith("gaussian"):
        family = "Gaussian, g=.5"
    else:
        family = "Orthogonal, g=.85"
    fields = name.split("_")
    scale = next(field[1:] for field in fields if field.startswith("s"))
    beta = next(field[1:] for field in fields if field.startswith("b"))
    return f"{family}, s={scale.replace('p', '.')}, β={beta.replace('p', '.')}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nonlinear-dir", type=Path, required=True)
    parser.add_argument("--linear-dir", type=Path, required=True)
    parser.add_argument("--linear-reference", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    nonlinear = []
    for run_dir in sorted(args.nonlinear_dir.glob("*/seed_0")):
        steps, losses, accuracies = curve(run_dir)
        nonlinear.append((run_dir.parent.name, steps, losses, accuracies))
    if not nonlinear:
        raise RuntimeError("No nonlinear runs found")

    linear_runs = [curve(path) for path in sorted(args.linear_dir.glob("linear128/seed_*"))]
    if not linear_runs:
        raise RuntimeError("No linear runs found")
    linear_steps = linear_runs[0][0]
    if any(not np.array_equal(steps, linear_steps) for steps, _, _ in linear_runs[1:]):
        raise RuntimeError("Linear validation schedules differ across seeds")
    linear_curves = np.stack([losses for _, losses, _ in linear_runs])
    linear_accuracies = np.stack([accuracies for _, _, accuracies in linear_runs])
    linear_mean = linear_curves.mean(axis=0)
    linear_sem = linear_curves.std(axis=0, ddof=1) / np.sqrt(len(linear_runs))
    linear_accuracy_mean = linear_accuracies.mean(axis=0)
    linear_accuracy_sem = linear_accuracies.std(axis=0, ddof=1) / np.sqrt(len(linear_runs))
    linear_final = float(linear_mean[-1])
    linear_final_accuracy = float(linear_accuracy_mean[-1])

    config = yaml.safe_load(
        (args.linear_dir / "linear128" / "seed_0" / "run_config.yaml").read_text()
    )
    with np.load(args.linear_reference) as artifact:
        labels = artifact["labels"]
        predictions = artifact["test_prediction"]
    indices = validation_indices(
        len(labels), config.get("val_subset"), int(config.get("data_seed", 0)) + 1
    )
    targets = np.eye(10, dtype=np.float32)[labels[indices]] - 0.1
    unrestricted = float(np.square(predictions[indices] - targets).mean())
    unrestricted_accuracy = float(
        (predictions[indices].argmax(axis=1) == labels[indices]).mean()
    )

    figure, axis = plt.subplots(figsize=(10.5, 7.4))
    cmap = plt.get_cmap("turbo")
    colors = cmap(np.linspace(0.04, 0.92, len(nonlinear)))
    for color, (name, steps, losses, _) in zip(colors, nonlinear, strict=True):
        axis.plot(
            np.log10(steps + 1.0), losses, color=color, linewidth=1.45,
            alpha=0.82, label=display_name(name),
        )

    linear_x = np.log10(linear_steps + 1.0)
    axis.fill_between(
        linear_x, linear_mean - linear_sem, linear_mean + linear_sem,
        color="black", alpha=0.14, linewidth=0,
    )
    axis.plot(
        linear_x, linear_mean, color="black", linewidth=2.7,
        label="128-state linear RNN (5-seed mean)", zorder=8,
    )
    axis.axhline(
        linear_final, color="black", linewidth=1.5, linestyle=(0, (2, 2)),
        label=f"linear RNN at step 10k ({linear_final:.4f})", zorder=7,
    )
    axis.axhline(
        unrestricted, color="#CC79A7", linewidth=1.8, linestyle=(0, (7, 3)),
        label=f"unrestricted linear filter ({unrestricted:.4f})", zorder=7,
    )

    tick_steps = np.asarray([0, 10, 50, 100, 500, 1000, 3000, 10000])
    axis.set_xticks(np.log10(tick_steps + 1.0), [str(step) for step in tick_steps])
    axis.set_xlim(np.log10(1.0), np.log10(10001.0))
    axis.set_yscale("log")
    axis.set_xlabel("optimizer step")
    axis.set_ylabel("validation MSE")
    axis.set_title("Sequential MNIST: nonlinear trajectories and linear references")
    axis.grid(axis="y", which="both", color="0.91", linewidth=0.65)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(
        frameon=False, fontsize=7.4, ncol=3, loc="upper center",
        bbox_to_anchor=(0.5, -0.16), borderaxespad=0,
    )
    figure.tight_layout(rect=(0.0, 0.19, 1.0, 1.0))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / "nonlinear_with_linear_rnn_reference.png"
    figure.savefig(output, dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10.5, 7.4))
    for color, (name, steps, _, accuracies) in zip(colors, nonlinear, strict=True):
        axis.plot(
            np.log10(steps + 1.0), accuracies, color=color, linewidth=1.45,
            alpha=0.82, label=display_name(name),
        )
    axis.fill_between(
        linear_x,
        linear_accuracy_mean - linear_accuracy_sem,
        linear_accuracy_mean + linear_accuracy_sem,
        color="black", alpha=0.14, linewidth=0,
    )
    axis.plot(
        linear_x, linear_accuracy_mean, color="black", linewidth=2.7,
        label="128-state linear RNN (5-seed mean)", zorder=8,
    )
    axis.axhline(
        linear_final_accuracy, color="black", linewidth=1.5, linestyle=(0, (2, 2)),
        label=f"linear RNN at step 10k ({linear_final_accuracy:.3f})", zorder=7,
    )
    axis.axhline(
        unrestricted_accuracy, color="#CC79A7", linewidth=1.8,
        linestyle=(0, (7, 3)),
        label=f"unrestricted ridge predictor ({unrestricted_accuracy:.3f})", zorder=7,
    )
    axis.set_xticks(np.log10(tick_steps + 1.0), [str(step) for step in tick_steps])
    axis.set_xlim(np.log10(1.0), np.log10(10001.0))
    axis.set_ylim(0.0, 1.01)
    axis.set_xlabel("optimizer step")
    axis.set_ylabel("validation accuracy")
    axis.set_title("Sequential MNIST: accuracy trajectories")
    axis.grid(axis="y", color="0.91", linewidth=0.65)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(
        frameon=False, fontsize=7.4, ncol=3, loc="upper center",
        bbox_to_anchor=(0.5, -0.16), borderaxespad=0,
    )
    figure.tight_layout(rect=(0.0, 0.19, 1.0, 1.0))
    accuracy_output = args.out_dir / "accuracy_nonlinear_with_linear_rnn_reference.png"
    figure.savefig(accuracy_output, dpi=220, bbox_inches="tight")
    figure.savefig(accuracy_output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)

    windows = {"very_early_0_50": (0, 50), "early_50_200": (50, 200),
               "approach_200_1000": (200, 1000)}
    similarity = {}
    for window, (start, end) in windows.items():
        scores = []
        for name, steps, losses, _ in nonlinear:
            keep = (steps >= start) & (steps <= end)
            comparison = np.interp(steps[keep], linear_steps, linear_mean)
            score = float(
                np.mean(np.abs(np.log10(losses[keep]) - np.log10(comparison)))
            )
            scores.append({"condition": name, "mean_absolute_log10_distance": score})
        similarity[window] = sorted(
            scores, key=lambda item: item["mean_absolute_log10_distance"]
        )
    (args.out_dir / "nonlinear_linear_curve_similarity.json").write_text(
        json.dumps(similarity, indent=2)
    )
    interactive = {
        "nonlinear": [
            {
                "name": name,
                "label": display_name(name),
                "steps": steps.tolist(),
                "loss": losses.tolist(),
                "accuracy": accuracies.tolist(),
            }
            for name, steps, losses, accuracies in nonlinear
        ],
        "linear": {
            "steps": linear_steps.tolist(),
            "loss_mean": linear_mean.tolist(),
            "loss_sem": linear_sem.tolist(),
            "accuracy_mean": linear_accuracy_mean.tolist(),
            "accuracy_sem": linear_accuracy_sem.tolist(),
            "final_loss": linear_final,
            "final_accuracy": linear_final_accuracy,
        },
        "unrestricted": {
            "loss": unrestricted,
            "accuracy": unrestricted_accuracy,
        },
    }
    (args.out_dir / "interactive_curve_data.json").write_text(
        json.dumps(interactive, separators=(",", ":"))
    )
    print(output)


if __name__ == "__main__":
    main()
