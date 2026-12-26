"""Portable entry point for the paper's experimental figures and training.

Run from any directory: python /path/to/release/paper/reproduce.py --help
"""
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
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "runs_data"
GAINS = (0.3, 0.5, 0.7, 0.9, 0.99)
SEEDS = (0, 1, 2)


def gain_root():
    portable = RESULTS / "figure2_gain"
    return portable if portable.exists() else RESULTS / "figure2_bobby_n512_completed"


def check_seed_inputs():
    for gain in GAINS:
        directory = gain_root() / "runs" / f"s1_g{gain}"
        actual = {p.parent.name for p in directory.glob("seed_*/training_losses.json")}
        expected = {f"seed_{seed}" for seed in SEEDS}
        if actual != expected:
            raise ValueError(f"{directory}: expected {sorted(expected)}, found {sorted(actual)}")


def load_builder(figure, filename):
    directory = RESULTS / figure / "source"
    sys.path.insert(0, str(directory))
    return importlib.import_module(filename)


def check_cubic_inputs(base):
    """Reject inconsistent splice boundaries or validation grids before plotting."""
    import numpy as np
    common_grid = None
    for beta in base.BETAS:
        for seed in SEEDS:
            relative = f"init1_beta{beta:g}/seed_{seed}"
            steps, components, loss = base.load_run(base.ALL_CURVES / relative)
            early_steps, early_components, early_loss = base.load_run(base.EARLY_DENSE / relative)
            if len(np.unique(steps)) != len(steps) or np.any(np.diff(steps) <= 0):
                raise ValueError(f"Invalid validation grid: {relative}")
            if steps[0] != 50 or np.count_nonzero(early_steps == 50) != 1:
                raise ValueError(f"Missing expected splice boundary at step 50: {relative}")
            boundary = np.flatnonzero(early_steps == 50)[0]
            np.testing.assert_allclose(components[:, 0], early_components[:, boundary], rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(loss[0], early_loss[boundary], rtol=1e-10, atol=1e-12)
            grid = np.concatenate([early_steps[early_steps < 50], steps])
            if common_grid is not None:
                np.testing.assert_array_equal(grid, common_grid)
            common_grid = grid


def figures(selected, output):
    output.mkdir(parents=True, exist_ok=True)
    if "2" in selected:
        check_seed_inputs()
        mod = load_builder("figure2_current", "plot_figure2_six_panel_color_variant")
        mod.parse_args = lambda: argparse.Namespace(
            root=RESULTS / "figure2_current", gain_root=gain_root(),
            output=output / "figure2.pdf", preview=output / "figure2.png")
        mod.main()
    if "3" in selected:
        mod = load_builder("figure3_mse_current", "plot_figure3_reduced_scaffold_draft")
        data = RESULTS / "figure3_mse_current" / "data"
        mod.build(argparse.Namespace(
            rich_dir=data / "rich_mse",
            linear_training=data / "matched_linear" / "training_losses.json",
            wiener_baseline=data / "wiener_baseline.json",
            geometry="2d", output=output / "figure3.pdf"))
    if "cubic" in selected:
        mod = load_builder("figure4_curvature_v1", "build_figure4_curvature_compact")
        check_cubic_inputs(importlib.import_module("build_figure4_curvature_v1"))
        mod.PDF_DIR = output
        mod.PREVIEW_DIR = output
        mod.main()
        (output / "figure4_curvature_compact_v1.pdf").replace(output / "appendix_cubic.pdf")


def train(config_path, seed, device, output, smoke=False):
    import yaml
    sys.path[:0] = [str(ROOT), str(ROOT / "src/learning_dynamics")]
    from learning_dynamics import train as trainer
    config = yaml.safe_load(config_path.read_text())
    config.update(seed=seed, enable_wandb=False,
                  sweep_dir=str(output.resolve()), experiment_name=config_path.stem,
                  accelerator="cpu" if device == "cpu" else "gpu",
                  devices=1 if device == "cpu" else [int(device.split(":")[-1])])
    if smoke:
        config.update(hidden_size=8, num_time_steps=32, num_val_trajectories=4, num_workers=0,
                      batch_size=2, max_steps=4, val_every_n_steps=2,
                      save_checkpoint_every_n_steps=2, loss_burn_in_steps=8,
                      validation_schedule=None, validate_at_step_zero=True)
        for key in list(config):
            if key.startswith("track_"):
                config[key] = False
        config["experiment_name"] += "_smoke"
    result = trainer.single_seed(config)
    if smoke:
        curve = output / config["experiment_name"] / f"seed_{seed}" / "training_losses.json"
        import math
        losses = json.loads(curve.read_text())["val_losses"]
        if not losses or not all(math.isfinite(value) for value in losses):
            raise ValueError(f"Missing or nonfinite validation losses in {curve}")
        import torch
        checkpoint = torch.load(curve.parent / "checkpoints/last.ckpt", map_location="cpu", weights_only=False)
        if checkpoint["global_step"] != 4:
            raise ValueError("Smoke training did not reach four optimizer steps")
        weights = torch.load(curve.parent / f"final_model_seed{seed}.pth", map_location="cpu", weights_only=True)
        restored, _ = trainer.MODEL_FACTORIES[config["model_type"]](config)
        # The exported .pth contains model weights; Lightning prefixes these with model.
        restored.load_state_dict(weights)
        for key, value in restored.state_dict().items():
            torch.testing.assert_close(value, checkpoint["state_dict"][f"model.{key}"], rtol=0, atol=0)
    return result


def verify():
    manifest = ROOT / "paper" / "manifests" / "files.json"
    if not manifest.exists():
        raise FileNotFoundError("Export the release first; its file manifest is generated during export.")
    entries = json.loads(manifest.read_text())
    for relative, expected in entries.items():
        path = ROOT / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Missing or changed release input: {relative}")
    check_seed_inputs()
    print(f"Verified {len(entries)} release files and the explicit Figure 2 seed list.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["figures", "smoke", "train", "train-paper", "verify"])
    parser.add_argument("--figure", choices=["all", "2", "3", "cubic"], default="all")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--trace-inputs", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ.setdefault("MPLCONFIGDIR", str(args.output.resolve() / ".matplotlib"))
    opened = set()
    if args.trace_inputs:
        def audit(event, values):
            if event == "open" and isinstance(values[0], (str, bytes)):
                path = Path(os.fsdecode(values[0])).resolve()
                if path.is_relative_to(RESULTS) and path.suffix in {".json", ".npz"}:
                    opened.add(path.relative_to(ROOT).as_posix())
        sys.addaudithook(audit)
    if args.command == "figures":
        figures(["2", "3", "cubic"] if args.figure == "all" else [args.figure], args.output)
    elif args.command == "verify":
        verify()
    elif args.command == "train":
        if args.config is None:
            parser.error("train requires --config")
        train(args.config.resolve(), args.seed, args.device, args.output)
    elif args.command == "smoke":
        for name in ["figure3_linear", "figure3_tanh", "cubic_beta0.5"]:
            train(ROOT / "paper" / "configs" / f"{name}.yaml", 0, args.device, args.output, smoke=True)
    elif args.command == "train-paper":
        runs = json.loads((ROOT / "paper/manifests/experiments.json").read_text())
        for run in runs["training_runs"]:
            train(ROOT / run["config"], run["seed"], args.device, args.output)
    if args.trace_inputs:
        args.trace_inputs.parent.mkdir(parents=True, exist_ok=True)
        args.trace_inputs.write_text(json.dumps(sorted(opened), indent=2) + "\n")


if __name__ == "__main__":
    main()
