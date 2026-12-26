"""Select the TinyStories pilot learning rate and emit the full-seed sweep."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import yaml


def select_learning_rate(
    pilot_root: Path,
    *,
    tie_tolerance: float,
    maximum_clip_fraction: float,
) -> dict:
    candidates = []
    for result_path in sorted(pilot_root.glob("*/seed_*/job_result.yaml")):
        with result_path.open() as handle:
            result = yaml.safe_load(handle)
        nll = float(result.get("final_validation_nll", math.inf))
        clip_fraction = float(result.get("clip_fraction", math.inf))
        eligible = (
            result.get("status") == "completed"
            and math.isfinite(nll)
            and clip_fraction <= maximum_clip_fraction
        )
        candidates.append(
            {
                "experiment_name": result_path.parents[1].name,
                "run_dir": str(result_path.parent),
                "learning_rate": float(result["learning_rate"]),
                "final_validation_nll": nll,
                "final_validation_perplexity": float(
                    result["final_validation_perplexity"]
                ),
                "clip_fraction": clip_fraction,
                "eligible": eligible,
            }
        )
    eligible = [candidate for candidate in candidates if candidate["eligible"]]
    if not eligible:
        raise RuntimeError("no eligible pilot runs were found")
    best_nll = min(candidate["final_validation_nll"] for candidate in eligible)
    tied = [
        candidate
        for candidate in eligible
        if candidate["final_validation_nll"] <= best_nll + tie_tolerance
    ]
    selected = min(tied, key=lambda candidate: candidate["learning_rate"])
    return {
        "selection_rule": {
            "primary": "lowest validation NLL at the final pilot token budget",
            "tie_tolerance_nats": tie_tolerance,
            "tie_break": "smaller learning rate",
            "maximum_clip_fraction": maximum_clip_fraction,
        },
        "selected_learning_rate": selected["learning_rate"],
        "selected_experiment": selected["experiment_name"],
        "best_validation_nll": best_nll,
        "candidates": sorted(candidates, key=lambda item: item["learning_rate"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-root", type=Path, required=True)
    parser.add_argument("--base-config", required=True)
    parser.add_argument("--full-output-root", type=Path, required=True)
    parser.add_argument("--full-sweep-out", type=Path, required=True)
    parser.add_argument("--tie-tolerance", type=float, default=0.01)
    parser.add_argument("--maximum-clip-fraction", type=float, default=0.5)
    args = parser.parse_args()
    selection = select_learning_rate(
        args.pilot_root.expanduser().resolve(),
        tie_tolerance=args.tie_tolerance,
        maximum_clip_fraction=args.maximum_clip_fraction,
    )
    selection_path = args.pilot_root / "lr_selection.json"
    temporary = selection_path.with_suffix(".json.partial")
    with temporary.open("w") as handle:
        json.dump(selection, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, selection_path)

    learning_rate = selection["selected_learning_rate"]
    full_sweep = {
        "base_config": args.base_config,
        "output_root": str(args.full_output_root.expanduser().resolve()),
        "seeds": [0, 1, 2, 3],
        "experiments": [
            {
                "name": f"lr_{learning_rate:.3g}",
                "overrides": {
                    "learning_rate": learning_rate,
                    "max_tokens": "one_epoch",
                },
            }
        ],
    }
    args.full_sweep_out.parent.mkdir(parents=True, exist_ok=True)
    temporary_sweep = args.full_sweep_out.with_suffix(".yaml.partial")
    with temporary_sweep.open("w") as handle:
        yaml.safe_dump(full_sweep, handle, sort_keys=False)
    os.replace(temporary_sweep, args.full_sweep_out)
    print(json.dumps(selection, indent=2, sort_keys=True))
    print(f"Full sweep written to {args.full_sweep_out}")


if __name__ == "__main__":
    main()
