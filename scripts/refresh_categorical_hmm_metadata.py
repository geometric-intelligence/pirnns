#!/usr/bin/env python3
"""Recompute categorical-HMM task metadata for completed sweep runs."""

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
import sys

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_SCRIPT_DIR = REPOSITORY_ROOT / "src/learning_dynamics"
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(1, str(PACKAGE_SCRIPT_DIR))

from learning_dynamics.train import create_datamodule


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
