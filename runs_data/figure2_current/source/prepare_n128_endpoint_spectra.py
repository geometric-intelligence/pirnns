#!/usr/bin/env python3
"""Export endpoint eigenvalues from the compact N=128 Figure 2 bundle."""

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


def pairs(values: np.ndarray) -> list[list[float]]:
    values = np.asarray(values, dtype=np.complex128)
    return [[float(value.real), float(value.imag)] for value in values]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    payload = {}
    for seed in range(3):
        run = root / "compact" / "runs" / "g0.99" / f"seed_{seed}"
        initial = np.load(run / "spectral_init_compact.npz")["eigvals"]
        final = np.load(run / "spectral_final_compact.npz")["eigvals"]
        payload[f"0.99_{seed}"] = {"initial": pairs(initial), "final": pairs(final)}
    output = root / "highg_endpoint_spectra_all_seeds.json"
    output.write_text(json.dumps(payload, separators=(",", ":")))
    print(output)


if __name__ == "__main__":
    main()
