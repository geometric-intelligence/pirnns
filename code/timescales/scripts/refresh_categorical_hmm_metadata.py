#!/usr/bin/env python3
"""Recompute categorical-HMM task metadata for completed sweep runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_SCRIPT_DIR = REPOSITORY_ROOT / "timescales"
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(1, str(PACKAGE_SCRIPT_DIR))

from train import create_datamodule


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    args = parser.parse_args()
    count = 0
    for config_path in sorted(args.sweep_dir.resolve().glob("*/seed_*/run_config.yaml")):
        config = yaml.safe_load(config_path.read_text())
        datamodule = create_datamodule(config)
        datamodule.setup()
        metadata = datamodule.analysis_metadata()
        output_path = config_path.parent / "task_metadata.json"
        output_path.write_text(json.dumps(metadata, indent=2))
        print(output_path)
        count += 1
    print(f"refreshed {count} runs")


if __name__ == "__main__":
    main()
