#!/usr/bin/env python3
"""Plot a simple overlaid histogram of signed spectral displacements."""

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
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import compare_displacement_encodings as encodings


LABELS = ("Remaining bulk", "Nearest 5% of bulk", "Task modes")
COLORS = ("#AFAFAF", "#4C78A8", "#7A5195")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("original_root", type=Path)
    parser.add_argument("extra_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bins", type=int, default=18)
    args = parser.parse_args()

    rows = encodings.get_groups(args.original_root, args.extra_root)
    groups = [np.asarray([row["radial"] for row in group]) for group in rows]
    extent = 1.03 * max(np.max(np.abs(group)) for group in groups)
    bins = np.linspace(-extent, extent, args.bins + 1)

    figure, axis = plt.subplots(figsize=(5.2, 3.45))
    for values, label, color in zip(groups, LABELS, COLORS):
        weights = np.ones(len(values)) / len(values)
        axis.hist(
            values,
            bins=bins,
            weights=weights,
            color=color,
            edgecolor=color,
            linewidth=1.0,
            alpha=0.46,
            label=f"{label} ($n={len(values)}$)",
        )

    axis.axvline(0, color="#333333", linewidth=1.0, linestyle="--", label="No displacement")
    axis.set_xlabel("Change in distance to nearest task pole")
    axis.set_ylabel("Fraction of modes per bin")
    axis.set_title("Selective spectral displacement")
    axis.set_xlim(-extent, extent)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=8)
    axis.legend(frameon=False, fontsize=7.5, loc="upper left")
    figure.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=320, bbox_inches="tight", facecolor="white")
    figure.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(args.output)


if __name__ == "__main__":
    main()
