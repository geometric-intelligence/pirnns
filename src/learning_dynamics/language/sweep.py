"""Run independent TinyStories jobs concurrently, one process per GPU."""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_jobs(sweep_path: Path, output_root_override: Path | None = None) -> list[dict]:
    with sweep_path.open() as handle:
        sweep = yaml.safe_load(handle)
    base_path = Path(sweep["base_config"])
    if not base_path.is_absolute():
        candidates = [
            (sweep_path.parent / base_path).resolve(),
            (sweep_path.resolve().parents[2] / base_path).resolve(),
        ]
        base_path = next((path for path in candidates if path.exists()), candidates[0])
    with base_path.open() as handle:
        base = yaml.safe_load(handle)

    output_root = (
        output_root_override.expanduser().resolve()
        if output_root_override is not None
        else Path(sweep["output_root"]).expanduser().resolve()
    )
    seeds = [int(seed) for seed in sweep.get("seeds", [0])]
    jobs = []
    for experiment in sweep["experiments"]:
        name = str(experiment["name"])
        experiment_config = _deep_merge(base, experiment.get("overrides", {}))
        for seed in seeds:
            config = copy.deepcopy(experiment_config)
            config["seed"] = seed
            config["experiment_name"] = name
            run_dir = output_root / name / f"seed_{seed}"
            jobs.append(
                {
                    "name": name,
                    "seed": seed,
                    "config": config,
                    "run_dir": run_dir,
                }
            )
    return jobs


def run_job(job: dict, gpu_id: int) -> dict:
    run_dir: Path = job["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "launch_config.yaml"
    with config_path.open("w") as handle:
        yaml.safe_dump(job["config"], handle, sort_keys=True)
    log_path = run_dir / "process.log"
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    command = [
        sys.executable,
        "-m",
        "learning_dynamics.language.train",
        "--config",
        str(config_path),
        "--run-dir",
        str(run_dir),
    ]
    label = f"[GPU {gpu_id}] {job['name']}/seed_{job['seed']}"
    print(f"{label} starting", flush=True)
    start = time.perf_counter()
    with log_path.open("a") as log:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=environment,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            if "step=" in line or "validation tokens=" in line or "Traceback" in line:
                print(f"{label} | {line.rstrip()}", flush=True)
        return_code = process.wait()
    elapsed = time.perf_counter() - start
    result = {
        "experiment_name": job["name"],
        "seed": job["seed"],
        "gpu": gpu_id,
        "return_code": return_code,
        "wall_time_seconds": elapsed,
        "run_dir": str(run_dir),
        "status": "completed" if return_code == 0 else "failed",
    }
    print(f"{label} {result['status']} in {elapsed:.1f}s", flush=True)
    return result


def _run_gpu_queue(gpu_id: int, jobs: list[dict]) -> list[dict]:
    """Run a deterministic queue sequentially on one physical GPU."""
    return [run_job(job, gpu_id) for job in jobs]


def run_sweep(
    sweep_path: Path,
    gpu_ids: list[int],
    output_root_override: Path | None = None,
) -> list[dict]:
    jobs = load_jobs(sweep_path.resolve(), output_root_override)
    if not gpu_ids:
        raise ValueError("at least one GPU ID is required")
    active_gpu_ids = gpu_ids[: min(len(jobs), len(gpu_ids))]
    queues = [jobs[index::len(active_gpu_ids)] for index in range(len(active_gpu_ids))]
    print(
        f"Launching {len(jobs)} jobs on GPUs {active_gpu_ids}; "
        f"queue lengths {[len(queue) for queue in queues]}"
    )
    results = []
    with ThreadPoolExecutor(max_workers=len(active_gpu_ids)) as executor:
        futures = {
            executor.submit(_run_gpu_queue, gpu, queue): gpu
            for gpu, queue in zip(active_gpu_ids, queues, strict=True)
        }
        for future in as_completed(futures):
            results.extend(future.result())
    output_root = Path(results[0]["run_dir"]).parents[1] if results else Path(".")
    summary_path = output_root / "sweep_summary.json"
    temporary = summary_path.with_suffix(".json.partial")
    with temporary.open("w") as handle:
        json.dump(sorted(results, key=lambda item: (item["experiment_name"], item["seed"])), handle, indent=2)
        handle.write("\n")
    os.replace(temporary, summary_path)
    failures = [result for result in results if result["status"] != "completed"]
    if failures:
        raise RuntimeError(f"{len(failures)} sweep job(s) failed")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    gpu_ids = [int(value) for value in args.gpus.split(",") if value.strip()]
    run_sweep(args.sweep, gpu_ids, args.output_root)


if __name__ == "__main__":
    main()
