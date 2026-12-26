#!/usr/bin/env python3
"""Summarize categorical-HMM component thresholds and data scaling."""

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


def power_law_fit(x: np.ndarray, y: np.ndarray) -> dict:
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    if int(mask.sum()) < 3:
        return {"exponent": None, "intercept": None, "r_squared": None, "n": 0}
    log_x = np.log(x[mask])
    log_y = np.log(y[mask])
    slope, intercept = np.polyfit(log_x, log_y, 1)
    fitted = slope * log_x + intercept
    denominator = np.sum((log_y - log_y.mean()) ** 2)
    r_squared = 1.0 - np.sum((log_y - fitted) ** 2) / denominator
    return {
        "exponent": float(-slope),
        "intercept": float(intercept),
        "r_squared": float(r_squared),
        "n": int(mask.sum()),
    }


def offset_power_law_fit(x: np.ndarray, y: np.ndarray) -> dict:
    """Fit ``y = amplitude * x^-exponent + floor`` by a stable grid search."""
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    x_fit = x[mask]
    y_fit = y[mask]
    if x_fit.size < 4:
        return {
            "exponent": None,
            "amplitude": None,
            "floor": None,
            "r_squared": None,
            "n": int(x_fit.size),
        }
    best = None
    for exponent in np.linspace(0.01, 2.0, 5000):
        design = np.column_stack(
            [x_fit ** (-exponent), np.ones_like(x_fit)]
        )
        amplitude, floor = np.linalg.lstsq(design, y_fit, rcond=None)[0]
        if amplitude <= 0.0 or floor < 0.0:
            continue
        residual = y_fit - design @ np.asarray([amplitude, floor])
        squared_error = float(residual @ residual)
        if best is None or squared_error < best[0]:
            best = (squared_error, exponent, amplitude, floor)
    if best is None:
        return {
            "exponent": None,
            "amplitude": None,
            "floor": None,
            "r_squared": None,
            "n": int(x_fit.size),
        }
    squared_error, exponent, amplitude, floor = best
    denominator = float(np.sum((y_fit - y_fit.mean()) ** 2))
    return {
        "exponent": float(exponent),
        "amplitude": float(amplitude),
        "floor": float(floor),
        "r_squared": float(1.0 - squared_error / denominator),
        "n": int(x_fit.size),
    }


def load_runs(sweep_dir: Path) -> list[dict]:
    runs = []
    for metadata_path in sorted(sweep_dir.glob("*/seed_*/task_metadata.json")):
        run_dir = metadata_path.parent
        curve_path = run_dir / "training_losses.json"
        if not curve_path.exists():
            continue
        metadata = json.loads(metadata_path.read_text())
        curve = json.loads(curve_path.read_text())
        losses = np.asarray(curve.get("val_losses", []), dtype=float)
        if losses.size == 0:
            continue
        best_index = int(np.nanargmin(losses))
        component_losses = []
        for index in range(int(metadata["n_components"])):
            values = curve.get("val_losses_per_bit", {}).get(
                f"channel_{index}", []
            )
            component_losses.append(
                None if best_index >= len(values) else float(values[best_index])
            )
        runs.append(
            {
                "run_dir": str(run_dir),
                "condition": run_dir.parent.name,
                "seed": int(run_dir.name.removeprefix("seed_")),
                "P": int(metadata["num_train_tokens"]),
                "best_validation_index": best_index,
                "best_validation_step": int(curve["steps"][best_index]),
                "best_validation_loss": float(losses[best_index]),
                "final_validation_loss": float(losses[-1]),
                "bayes_reference_loss": float(metadata["bayes_reference_loss"]),
                "excess_loss": float(
                    losses[best_index] - metadata["bayes_reference_loss"]
                ),
                "component_losses": component_losses,
                "component_reference_losses": list(
                    metadata["bayes_reference_losses_per_component"]
                ),
                "metadata": metadata,
            }
        )
    return sorted(runs, key=lambda run: (run["P"], run["seed"]))


def _anchored_power_line(
    x: np.ndarray, y: np.ndarray, exponent: float
) -> tuple[np.ndarray, np.ndarray] | None:
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    if not np.any(mask):
        return None
    intercept = np.mean(np.log(y[mask]) + exponent * np.log(x[mask]))
    x_line = np.geomspace(x[mask].min(), x[mask].max(), 200)
    return x_line, np.exp(intercept) * x_line ** (-exponent)


def make_figure(runs: list[dict], output_path: Path) -> dict:
    metadata = runs[-1]["metadata"]
    n_components = int(metadata["n_components"])
    component_names = metadata["component_names"]
    p_values = np.asarray([run["P"] for run in runs], dtype=float)
    losses = np.asarray([run["best_validation_loss"] for run in runs])
    references = np.asarray([run["bayes_reference_loss"] for run in runs])
    excess = losses - references
    observed_fit = power_law_fit(p_values, excess)
    offset_fit = offset_power_law_fit(p_values, excess)
    predicted_alpha = metadata.get("predicted_data_scaling_exponent")

    figure, axes = plt.subplots(2, 2, figsize=(11.5, 8.5), constrained_layout=True)
    axis_loss, axis_excess, axis_components, axis_statistics = axes.flat

    axis_loss.plot(p_values, losses, "o-", color="#315c9b", label="network")
    axis_loss.plot(p_values, references, "--", color="black", label="Bayes")
    axis_loss.set_xscale("log", base=2)
    axis_loss.set_xlabel("unique training tokens P")
    axis_loss.set_ylabel("next-token cross entropy (nats)")
    axis_loss.set_title("A  Validation loss")
    axis_loss.legend(frameon=False)

    positive = excess > 0.0
    axis_excess.loglog(
        p_values[positive], excess[positive], "o-", color="#c44e52", label="observed"
    )
    if offset_fit["exponent"] is not None:
        x_line = np.geomspace(p_values.min(), p_values.max(), 200)
        y_line = (
            offset_fit["amplitude"] * x_line ** (-offset_fit["exponent"])
            + offset_fit["floor"]
        )
        axis_excess.loglog(
            x_line,
            y_line,
            color="#c44e52",
            linestyle=":",
            label=rf"offset fit $\alpha={offset_fit['exponent']:.2f}$",
        )
    if predicted_alpha is not None:
        line = _anchored_power_line(p_values, excess, float(predicted_alpha))
        if line is not None:
            axis_excess.loglog(
                *line,
                color="black",
                linestyle="--",
                label=rf"task prediction $\alpha={predicted_alpha:.2f}$",
            )
    axis_excess.axhline(0.0, color="0.7", linewidth=0.8)
    axis_excess.set_xlabel("unique training tokens P")
    axis_excess.set_ylabel("excess cross entropy")
    axis_excess.set_title("B  Candidate data-scaling law")
    axis_excess.legend(frameon=False)

    colors = plt.cm.viridis(np.linspace(0.12, 0.9, n_components))
    component_excess_rows = []
    for index, (name, color) in enumerate(zip(component_names, colors, strict=True)):
        values = np.asarray(
            [run["component_losses"][index] for run in runs], dtype=float
        )
        component_reference = np.asarray(
            [run["component_reference_losses"][index] for run in runs], dtype=float
        )
        values_excess = values - component_reference
        component_excess_rows.append(values_excess)
        mask = values_excess > 0.0
        axis_components.loglog(
            p_values[mask], values_excess[mask], "o-", color=color, label=name
        )
    for threshold in metadata.get("detectability_token_threshold_proxies", []):
        if p_values.min() <= threshold <= p_values.max():
            axis_components.axvline(threshold, color="0.75", linewidth=0.8)
    axis_components.set_xlabel("unique training tokens P")
    axis_components.set_ylabel("marginal-bit excess cross entropy")
    axis_components.set_title("C  Component acquisition")
    axis_components.legend(frameon=False, ncol=2, fontsize=8)

    lags = np.asarray(metadata["statistic_fit_lags"], dtype=float)
    covariance = np.asarray(metadata["covariance_operator_proxy"], dtype=float)
    beta = metadata["beta_fit"]["exponent"]
    axis_statistics.loglog(
        lags, covariance / covariance[0], "o-", color="#4c956c", label="correlation"
    )
    context = np.arange(1, len(metadata["bayes_joint_entropy_curve"]) + 1)
    entropy_excess = (
        np.asarray(metadata["bayes_joint_entropy_curve"], dtype=float)
        - float(metadata["bayes_entropy_rate"])
    )
    displayed_entropy_max = max(metadata.get("entropy_fit_contexts", [context[-1]]))
    entropy_mask = (entropy_excess > 0.0) & (context <= displayed_entropy_max)
    axis_statistics.loglog(
        context[entropy_mask],
        entropy_excess[entropy_mask] / entropy_excess[entropy_mask][0],
        color="#8172b2",
        label="conditional-entropy excess",
    )
    gamma = metadata["gamma_fit"]["exponent"]
    axis_statistics.set_xlabel("lag or context length n")
    axis_statistics.set_ylabel("normalized task statistic")
    axis_statistics.set_title(
        rf"D  Task statistics: $\beta={beta:.2f}$, $\gamma={gamma:.2f}$"
    )
    axis_statistics.legend(frameon=False)

    figure.suptitle(
        f"Categorical HMM proof of life — {n_components} predictive modes",
        fontsize=14,
    )
    figure.savefig(output_path, dpi=180)
    plt.close(figure)

    return {
        "observed_data_scaling_fit": observed_fit,
        "observed_offset_data_scaling_fit": offset_fit,
        "predicted_data_scaling_exponent": predicted_alpha,
        "beta_fit": metadata["beta_fit"],
        "gamma_fit": metadata["gamma_fit"],
        "component_excess_losses": np.asarray(component_excess_rows).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    sweep_dir = args.sweep_dir.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else sweep_dir / "analysis"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(sweep_dir)
    if not runs:
        raise SystemExit(f"no completed categorical-HMM runs found under {sweep_dir}")

    summary = make_figure(runs, output_dir / "categorical_hmm_scaling.png")
    serializable_runs = [
        {key: value for key, value in run.items() if key != "metadata"}
        for run in runs
    ]
    summary["runs"] = serializable_runs
    (output_dir / "categorical_hmm_scaling_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
