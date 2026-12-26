"""Aggregate completed TinyStories seed runs into JSON and Markdown reports."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import yaml


def _jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def _mean_std(values: list[float]) -> dict:
    return {
        "mean": statistics.mean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "minimum": min(values),
        "maximum": max(values),
    }


def summarize(run_root: Path) -> dict:
    run_root = run_root.expanduser().resolve()
    rows = []
    for result_path in sorted(run_root.glob("*/seed_*/job_result.yaml")):
        run_dir = result_path.parent
        with result_path.open() as handle:
            result = yaml.safe_load(handle)
        evaluations = _jsonl(run_dir / "evaluations.jsonl")
        metrics = _jsonl(run_dir / "training_metrics.jsonl")
        with (run_dir / "resolved_config.yaml").open() as handle:
            resolved = yaml.safe_load(handle)
        final_evaluation = evaluations[-1]
        throughputs = [float(record["tokens_per_second"]) for record in metrics]
        rows.append(
            {
                "seed": int(result["seed"]),
                "run_dir": str(run_dir),
                "fingerprint": result["fingerprint"],
                "learning_rate": float(result["learning_rate"]),
                "parameter_count": int(resolved["parameter_count"]),
                "tokens_seen": int(result["tokens_seen"]),
                "steps": int(result["steps"]),
                "validation_tokens": int(final_evaluation["validation_tokens"]),
                "validation_nll": float(result["final_validation_nll"]),
                "validation_perplexity": float(
                    result["final_validation_perplexity"]
                ),
                "validation_bits_per_source_byte": float(
                    final_evaluation["validation_bits_per_byte"]
                ),
                "clip_fraction": float(result["clip_fraction"]),
                "wall_time_seconds": float(result["wall_time_seconds"]),
                "median_training_tokens_per_second": statistics.median(throughputs),
                "peak_allocated_gib": max(
                    float(record.get("peak_allocated_gib", 0.0))
                    for record in metrics
                ),
                "samples_path": str(run_dir / "samples.jsonl"),
                "final_model_path": str(run_dir / "final_model.pt"),
            }
        )
    if not rows:
        raise RuntimeError(f"no completed seed runs found below {run_root}")
    rows.sort(key=lambda row: row["seed"])
    metric_names = (
        "validation_nll",
        "validation_perplexity",
        "validation_bits_per_source_byte",
        "clip_fraction",
        "wall_time_seconds",
        "median_training_tokens_per_second",
        "peak_allocated_gib",
    )
    aggregate = {
        name: _mean_std([float(row[name]) for row in rows])
        for name in metric_names
    }
    return {
        "format_version": 1,
        "run_root": str(run_root),
        "number_of_seeds": len(rows),
        "learning_rate": rows[0]["learning_rate"],
        "parameter_count": rows[0]["parameter_count"],
        "tokens_per_seed": rows[0]["tokens_seen"],
        "total_gpu_hours": sum(row["wall_time_seconds"] for row in rows) / 3600.0,
        "aggregate": aggregate,
        "per_seed": rows,
    }


def _markdown(summary: dict) -> str:
    aggregate = summary["aggregate"]
    lines = [
        "# TinyStories K=1 full-run summary",
        "",
        f"- Parameters: {summary['parameter_count']:,}",
        f"- Learning rate: {summary['learning_rate']:.1e}",
        f"- Seeds: {summary['number_of_seeds']}",
        f"- Training targets per seed: {summary['tokens_per_seed']:,}",
        f"- Total GPU-hours: {summary['total_gpu_hours']:.3f}",
        "",
        "| Seed | Validation NLL | Perplexity | Bits/source byte | Clip fraction | Wall time (s) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["per_seed"]:
        lines.append(
            f"| {row['seed']} | {row['validation_nll']:.6f} | "
            f"{row['validation_perplexity']:.4f} | "
            f"{row['validation_bits_per_source_byte']:.6f} | "
            f"{row['clip_fraction']:.4f} | {row['wall_time_seconds']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Aggregate (mean ± sample standard deviation)",
            "",
            f"- Validation NLL: {aggregate['validation_nll']['mean']:.6f} ± {aggregate['validation_nll']['sample_std']:.6f}",
            f"- Perplexity: {aggregate['validation_perplexity']['mean']:.4f} ± {aggregate['validation_perplexity']['sample_std']:.4f}",
            f"- Bits per source-file byte: {aggregate['validation_bits_per_source_byte']['mean']:.6f} ± {aggregate['validation_bits_per_source_byte']['sample_std']:.6f}",
            f"- Clip fraction: {aggregate['clip_fraction']['mean']:.4f} ± {aggregate['clip_fraction']['sample_std']:.4f}",
            f"- Median training throughput: {aggregate['median_training_tokens_per_second']['mean']:,.0f} tokens/s",
            f"- Peak allocated GPU memory: {aggregate['peak_allocated_gib']['mean']:.3f} GiB",
            "",
            "Bits/source byte uses the byte length of the pinned original validation file, including its textual story separators.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    args = parser.parse_args()
    summary = summarize(args.run_root)
    json_out = args.json_out or args.run_root / "experiment_summary.json"
    markdown_out = args.markdown_out or args.run_root / "experiment_summary.md"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    markdown_out.parent.mkdir(parents=True, exist_ok=True)
    temporary_json = json_out.with_suffix(json_out.suffix + ".partial")
    with temporary_json.open("w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary_json.replace(json_out)
    temporary_markdown = markdown_out.with_suffix(markdown_out.suffix + ".partial")
    temporary_markdown.write_text(_markdown(summary))
    temporary_markdown.replace(markdown_out)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
