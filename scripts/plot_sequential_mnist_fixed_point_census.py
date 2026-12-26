#!/usr/bin/env python3
"""Plot lower-bound fixed-point counts across Sequential-MNIST training."""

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


FILES = [
    (0.15, "fixed_points_beta_0p15.json", "#0072B2"),
    (0.20, "fixed_points_beta_0p2.json", "#009E73"),
    (0.30, "fixed_points_beta_0p3.json", "#E69F00"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis-dir", type=Path, required=True)
    args = parser.parse_args()

    figure, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), sharey=True)
    for axis, (beta, filename, color) in zip(axes, FILES, strict=True):
        rows = json.loads((args.analysis_dir / filename).read_text())
        steps = np.asarray([row["step"] for row in rows])
        total = np.asarray([row["roots_at_tolerance_1e-2"] for row in rows])
        stable = np.asarray([row["stable_roots"] for row in rows])
        x = np.log10(steps + 1)
        axis.plot(x, total, color="0.2", marker="o", linewidth=1.8,
                  label="distinct roots found")
        axis.plot(x, stable, color=color, marker="s", linewidth=1.8,
                  label="stable roots found")
        axis.set_title(fr"$\beta={beta:g}$")
        axis.set_xticks(
            np.log10(np.asarray([0, 200, 500, 1000, 2000, 3000]) + 1),
            ["0", "200", "500", "1k", "2k", "3k"],
        )
        axis.set_xlabel("optimizer step")
        axis.set_ylim(-0.15, 3.35)
        axis.set_yticks([0, 1, 2, 3])
        axis.grid(axis="y", color="0.90", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("fixed-point count (lower bound)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    figure.suptitle(
        r"Zero-input fixed-point census (orthogonal, $g=.85$, $s=1$)"
    )
    figure.tight_layout()
    output = args.analysis_dir / "fixed_point_census.png"
    figure.savefig(output, dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
