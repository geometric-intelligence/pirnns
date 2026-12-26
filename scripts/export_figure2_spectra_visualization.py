#!/usr/bin/env python3
"""Export representative compact spectra as browser-friendly JSON."""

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

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def load_condition(bundle: Path, condition: str) -> dict:
    run = bundle / "runs" / condition / "seed_0"
    summary = json.loads((run / "spectral_compact_summary.json").read_text())
    result = {}
    for tag in ("init", "final"):
        arrays = np.load(run / f"spectral_{tag}_compact.npz")
        eigvals = arrays["eigvals"]
        result[tag] = {
            "eigenvalues": [
                [round(float(value.real), 8), round(float(value.imag), 8)]
                for value in eigvals
            ],
            "selected": [int(value) for value in arrays["selected_mode_indices"]],
            "bulk_max_real": summary[tag]["bulk_max_real_excluding_residue_modes"],
            "unused_target_region": summary[tag]["n_unused_modes_in_target_region"],
        }
    return result


def main():
    args = parse_args()
    gains = ["0.3", "0.5", "0.7", "0.9", "0.99"]
    payload = {
        "gains": gains,
        "target_poles": [0.99, 0.995, 0.9975],
        "standard": {
            gain: load_condition(args.bundle, f"s1_g{gain}") for gain in gains
        },
        "fixed": {
            gain: load_condition(
                args.bundle,
                "s1_g0.5" if gain == "0.5" else f"fixedprod_g{gain}",
            )
            for gain in gains
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, separators=(",", ":")))
    print(args.out)


if __name__ == "__main__":
    main()
