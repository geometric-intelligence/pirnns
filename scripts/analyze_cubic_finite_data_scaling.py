#!/usr/bin/env python3
"""Aggregate the finite-data cubic scaling experiment."""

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
from collections import defaultdict
from pathlib import Path

import numpy as np


def power_law_fit(
    x: np.ndarray,
    y: np.ndarray,
    minimum_p: float | None = None,
    maximum_p: float | None = None,
) -> dict:
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    if minimum_p is not None:
        mask &= x >= minimum_p
    if maximum_p is not None:
        mask &= x <= maximum_p
    x_fit = x[mask]
    y_fit = y[mask]
    if x_fit.size < 3:
        return {
            "exponent": None,
            "amplitude": None,
            "r_squared_log": None,
            "n": int(x_fit.size),
            "minimum_p": minimum_p,
            "maximum_p": maximum_p,
        }
    log_x = np.log(x_fit)
    log_y = np.log(y_fit)
    slope, intercept = np.polyfit(log_x, log_y, 1)
    prediction = slope * log_x + intercept
    denominator = float(np.sum((log_y - np.mean(log_y)) ** 2))
    residual = float(np.sum((log_y - prediction) ** 2))
    return {
        "exponent": float(-slope),
        "amplitude": float(np.exp(intercept)),
        "r_squared_log": None if denominator == 0.0 else 1.0 - residual / denominator,
        "n": int(x_fit.size),
        "minimum_p": minimum_p,
        "maximum_p": maximum_p,
    }


def offset_power_law_fit(x: np.ndarray, y: np.ndarray) -> dict:
    """Fit y = amplitude * P^-exponent + floor in logarithmic loss space."""
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    x_fit = x[mask]
    y_fit = y[mask]
    if x_fit.size < 4:
        return {
            "exponent": None,
            "amplitude": None,
            "floor": None,
            "r_squared_log": None,
            "n": int(x_fit.size),
        }
    best = None
    for floor in np.linspace(0.0, float(np.min(y_fit)) * 0.999, 20000):
        adjusted = y_fit - floor
        log_x = np.log(x_fit)
        log_y = np.log(adjusted)
        slope, intercept = np.polyfit(log_x, log_y, 1)
        if slope >= 0.0:
            continue
        residual = log_y - (slope * log_x + intercept)
        squared_error = float(np.sum(residual**2))
        if best is None or squared_error < best[0]:
            best = (squared_error, -slope, math.exp(intercept), floor, log_y)
    if best is None:
        return {
            "exponent": None,
            "amplitude": None,
            "floor": None,
            "r_squared_log": None,
            "n": int(x_fit.size),
        }
    squared_error, exponent, amplitude, floor, adjusted_log_y = best
    denominator = float(np.sum((adjusted_log_y - np.mean(adjusted_log_y)) ** 2))
    return {
        "exponent": float(exponent),
        "amplitude": float(amplitude),
        "floor": float(floor),
        "r_squared_log": (
            None if denominator == 0.0 else 1.0 - squared_error / denominator
        ),
        "n": int(x_fit.size),
    }


def first_log_interpolated_crossing(
    p_values: np.ndarray, values: np.ndarray, threshold: float
) -> float | None:
    for index, value in enumerate(values):
        if not np.isfinite(value) or value < threshold:
            continue
        if index == 0:
            return float(p_values[0])
        left_value = values[index - 1]
        if not np.isfinite(left_value) or left_value >= threshold:
            return float(p_values[index])
        fraction = (threshold - left_value) / (value - left_value)
        log_p = np.log(p_values[index - 1]) + fraction * (
            np.log(p_values[index]) - np.log(p_values[index - 1])
        )
        return float(np.exp(log_p))
    return None


def _metric_summary(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(array)),
        "q25": float(np.quantile(array, 0.25)),
        "q75": float(np.quantile(array, 0.75)),
        "mean": float(np.mean(array)),
        "n": int(array.size),
    }


def load_results(results_dir: Path) -> list[dict]:
    results = []
    for path in sorted(results_dir.glob("**/result.json")):
        result = json.loads(path.read_text())
        if result.get("status") != "completed":
            continue
        result["path"] = str(path)
        results.append(result)
    return results


def condition_key(config: dict) -> str:
    return f"sigma_{config['sigma']:g}__init_{config['init_scale']:g}"


def aggregate_results(results: list[dict]) -> dict:
    grouped: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    condition_metadata = {}
    for result in results:
        config = result["config"]
        key = condition_key(config)
        grouped[key][int(config["p"])].append(result)
        condition_metadata[key] = {
            "sigma": float(config["sigma"]),
            "init_scale": float(config["init_scale"]),
            "width": int(config["width"]),
            "parameter_count": int(config["parameter_count"]),
            "total_steps": int(config["total_steps"]),
            "batch_protocol": "full batch",
        }

    metric_extractors = {
        "network_best_excess": lambda result: result["network"][
            "best_population_checkpoint"
        ]["population_excess_mse"],
        "network_final_excess": lambda result: result["network"]["final"][
            "population_excess_mse"
        ],
        "network_best_step": lambda result: result["network"][
            "best_population_checkpoint"
        ]["step"],
        "network_h1_fraction": lambda result: result["network"][
            "best_population_checkpoint"
        ]["h1_fraction"],
        "network_h3_fraction": lambda result: result["network"][
            "best_population_checkpoint"
        ]["h3_fraction"],
        "network_h1_error": lambda result: result["network"][
            "best_population_checkpoint"
        ]["h1_error"],
        "network_h3_error": lambda result: result["network"][
            "best_population_checkpoint"
        ]["h3_error"],
        "network_other_error": lambda result: result["network"][
            "best_population_checkpoint"
        ]["resolved_inactive_error"]
        + result["network"]["best_population_checkpoint"]["unresolved_tail_error"],
        "hermite_ols_excess": lambda result: result["controls"]["hermite_ols"][
            "population_excess_mse"
        ],
        "cross_moment_excess": lambda result: result["controls"]["cross_moment"][
            "population_excess_mse"
        ],
    }

    conditions = {}
    for key, by_p in grouped.items():
        rows = []
        seed_union = set()
        for p, p_results in sorted(by_p.items()):
            seed_union.update(int(result["config"]["seed"]) for result in p_results)
            row = {"P": p}
            for metric_name, extractor in metric_extractors.items():
                row[metric_name] = _metric_summary(
                    [float(extractor(result)) for result in p_results]
                )
            rows.append(row)
        conditions[key] = {
            **condition_metadata[key],
            "seeds": sorted(seed_union),
            "rows": rows,
        }

    primary_key = "sigma_1__init_0.1"
    if primary_key not in conditions:
        raise ValueError(f"primary condition {primary_key!r} not found")
    primary_rows = conditions[primary_key]["rows"]
    p_values = np.asarray([row["P"] for row in primary_rows], dtype=float)
    best_excess = np.asarray(
        [row["network_best_excess"]["median"] for row in primary_rows]
    )
    ols_excess = np.asarray(
        [row["hermite_ols_excess"]["median"] for row in primary_rows]
    )
    h1_fraction = np.asarray(
        [row["network_h1_fraction"]["median"] for row in primary_rows]
    )
    h3_fraction = np.asarray(
        [row["network_h3_fraction"]["median"] for row in primary_rows]
    )
    primary_result = next(
        result
        for result in results
        if condition_key(result["config"]) == primary_key
    )
    thresholds = primary_result["cross_moment_thresholds"]

    local_exponents = []
    for left, right, left_loss, right_loss in zip(
        p_values[:-1], p_values[1:], best_excess[:-1], best_excess[1:], strict=True
    ):
        local_exponents.append(
            {
                "left_P": int(left),
                "right_P": int(right),
                "exponent": float(-math.log(right_loss / left_loss) / math.log(right / left)),
            }
        )

    return {
        "n_runs": len(results),
        "primary_condition": primary_key,
        "conditions": conditions,
        "cross_moment_thresholds": thresholds,
        "primary_fits": {
            "all_P_pure_power": power_law_fit(p_values, best_excess),
            "pre_floor_P_4_to_512": power_law_fit(
                p_values, best_excess, minimum_p=4, maximum_p=512
            ),
            "late_P_512_to_16384": power_law_fit(
                p_values, best_excess, minimum_p=512, maximum_p=16384
            ),
            "all_P_offset_power": offset_power_law_fit(p_values, best_excess),
            "hermite_ols_P_16_to_16384": power_law_fit(
                p_values, ols_excess, minimum_p=16, maximum_p=16384
            ),
        },
        "network_acquisition_P": {
            "h1_fraction_0.9": first_log_interpolated_crossing(
                p_values, h1_fraction, 0.9
            ),
            "h3_fraction_0.9": first_log_interpolated_crossing(
                p_values, h3_fraction, 0.9
            ),
        },
        "primary_local_exponents": local_exponents,
    }


def make_report(summary: dict) -> str:
    primary = summary["conditions"][summary["primary_condition"]]
    fits = summary["primary_fits"]
    thresholds = summary["cross_moment_thresholds"]
    acquisition = summary["network_acquisition_P"]
    lines = [
        "# Finite-data cubic scaling: proof of life",
        "",
        "## Protocol",
        "",
        (
            "- Task: $X\\sim\\mathcal{N}(0,1)$, "
            "$Y=X^3+\\epsilon$, $\\epsilon\\sim\\mathcal{N}(0,1)$."
        ),
        (
            f"- Network: bias-free width-{primary['width']} two-hidden-layer tanh MLP "
            f"({primary['parameter_count']:,} parameters), 5,000 full-batch Adam updates."
        ),
        f"- Primary sweep: {len(primary['seeds'])} paired seeds with nested datasets across P.",
        "- Test excess MSE is deterministic Gaussian-population error; the Bayes floor is 1.",
        "- Both final and minimum-population-loss checkpoints are retained.",
        "",
        "## Main numerical result",
        "",
        (
            "The empirical cross-moment SNR=1 thresholds are "
            f"$P_1^*={thresholds['h1']['snr_one_P']:.1f}$ and "
            f"$P_3^*={thresholds['h3']['snr_one_P']:.1f}$. "
            "The network median reaches 90% of the target coefficient at "
            f"$P\\approx{acquisition['h1_fraction_0.9']:.1f}$ for $H_1$ and "
            f"$P\\approx{acquisition['h3_fraction_0.9']:.1f}$ for $H_3$."
        ),
        "",
        (
            "A pure power fit over the pre-floor range $P=4\\ldots512$ gives "
            f"$L_{{excess}}\\propto P^{{-{fits['pre_floor_P_4_to_512']['exponent']:.3f}}}$ "
            f"($R^2_{{log}}={fits['pre_floor_P_4_to_512']['r_squared_log']:.3f}$)."
        ),
        (
            "Over all P, an offset power fit gives exponent "
            f"{fits['all_P_offset_power']['exponent']:.3f}, floor "
            f"{fits['all_P_offset_power']['floor']:.4f}, and "
            f"$R^2_{{log}}={fits['all_P_offset_power']['r_squared_log']:.3f}$."
        ),
        (
            "The exact two-feature Hermite OLS control approaches the expected parametric law: "
            f"exponent {fits['hermite_ols_P_16_to_16384']['exponent']:.3f}."
        ),
        "",
        "## Primary medians",
        "",
        "| P | best excess MSE | final excess MSE | H1 fraction | H3 fraction | Hermite OLS excess |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in primary["rows"]:
        lines.append(
            "| {P} | {best:.5g} | {final:.5g} | {h1:.3f} | {h3:.3f} | {ols:.5g} |".format(
                P=row["P"],
                best=row["network_best_excess"]["median"],
                final=row["network_final_excess"]["median"],
                h1=row["network_h1_fraction"]["median"],
                h3=row["network_h3_fraction"]["median"],
                ols=row["hermite_ols_excess"]["median"],
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            (
                "This is evidence for the proposed mechanism, not an asymptotic neural scaling law. "
                "The two nonzero Hermite orders create two acquisition crossovers; after both are "
                "available, approximation and optimization error bend the curve toward a floor. "
                "A task with a long hierarchy of progressively weaker coefficients is needed to "
                "turn this staircase envelope into an extended power law."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    results_dir = args.results_dir.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else results_dir / "analysis"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(results_dir)
    if not results:
        raise SystemExit(f"no completed result.json files below {results_dir}")
    summary = aggregate_results(results)
    (output_dir / "cubic_finite_data_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    (output_dir / "CUBIC_FINITE_DATA_REPORT.md").write_text(
        make_report(summary) + "\n"
    )
    print(json.dumps({key: summary[key] for key in (
        "n_runs",
        "cross_moment_thresholds",
        "network_acquisition_P",
        "primary_fits",
    )}, indent=2))


if __name__ == "__main__":
    main()
