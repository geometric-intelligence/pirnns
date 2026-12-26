"""Evaluate TinyStories checkpoints with coarsened squared one-hot loss."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from learning_dynamics.language.data import TokenDataManifest, validation_batches
from learning_dynamics.language.model import (
    TinyStoriesTransformer,
    TinyStoriesTransformerConfig,
)


def _atomic_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def coarsened_brier_from_probabilities(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    *,
    kept_token_ids: torch.Tensor,
    original_to_category: torch.Tensor,
    other_category_id: int,
) -> torch.Tensor:
    """Return summed squared categorical error for each target position."""
    kept_probabilities = probabilities.index_select(-1, kept_token_ids)
    other_probability = 1.0 - kept_probabilities.sum(dim=-1)
    coarse_targets = original_to_category[targets]
    kept_target = coarse_targets.ne(other_category_id)
    safe_kept_target = coarse_targets.clamp_max(kept_token_ids.numel() - 1)
    selected_kept_probability = kept_probabilities.gather(
        -1, safe_kept_target.unsqueeze(-1)
    ).squeeze(-1)
    target_probability = torch.where(
        kept_target, selected_kept_probability, other_probability
    )
    squared_norm = kept_probabilities.square().sum(dim=-1) + other_probability.square()
    return 1.0 + squared_norm - 2.0 * target_probability


@torch.no_grad()
def evaluate_checkpoint(
    model: TinyStoriesTransformer,
    manifest: TokenDataManifest,
    *,
    batch_size: int,
    min_history: int,
    kept_token_ids: torch.Tensor,
    original_to_category: torch.Tensor,
    other_category_id: int,
    device: torch.device,
    precision: str,
) -> dict:
    model.eval()
    total_brier = 0.0
    total_tokens = 0
    autocast_enabled = device.type == "cuda" and precision == "bf16"
    for inputs, targets in validation_batches(
        manifest.data_dir / "encoded" / "validation.bin",
        sequence_length=model.config.context_length,
        batch_size=batch_size,
    ):
        inputs = inputs.pin_memory().to(device, non_blocking=True)
        targets = targets.pin_memory().to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=autocast_enabled,
        ):
            logits = model(inputs)
        logits = logits[:, min_history:, :].float()
        targets = targets[:, min_history:]
        probabilities = torch.softmax(logits, dim=-1)
        losses = coarsened_brier_from_probabilities(
            probabilities,
            targets,
            kept_token_ids=kept_token_ids,
            original_to_category=original_to_category,
            other_category_id=other_category_id,
        )
        total_brier += float(losses.double().sum())
        total_tokens += int(losses.numel())
    return {
        "validation_brier_mse": total_brier / total_tokens,
        "validation_tokens": total_tokens,
        "min_history": min_history,
    }


def _checkpoint_paths(run_dir: Path) -> list[Path]:
    checkpoints = sorted((run_dir / "checkpoints").glob("checkpoint-token=*.pt"))
    untrained = run_dir / "checkpoints" / "untrained.pt"
    return ([untrained] if untrained.exists() else []) + checkpoints


def evaluate_run(
    run_dir: Path,
    *,
    data_dir: Path,
    coarsening_path: Path,
    output_path: Path,
    batch_size: int,
    min_history: int,
    device: torch.device,
    precision: str,
) -> dict:
    manifest = TokenDataManifest.load(data_dir)
    coarsening = json.loads(coarsening_path.read_text())
    if coarsening["data_identity"] != manifest.identity:
        raise RuntimeError("coarsening and token data identities differ")
    kept_ids = [int(value) for value in coarsening["kept_original_token_ids"]]
    other_category_id = int(coarsening["other_category_id"])
    kept_token_ids = torch.tensor(kept_ids, dtype=torch.long, device=device)
    original_to_category = torch.full(
        (manifest.vocab_size,),
        other_category_id,
        dtype=torch.long,
        device=device,
    )
    original_to_category[kept_token_ids] = torch.arange(
        len(kept_ids), dtype=torch.long, device=device
    )

    records = []
    model: TinyStoriesTransformer | None = None
    for checkpoint_path in _checkpoint_paths(run_dir):
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        raw_model_config = checkpoint["config"]["model"]
        model_config = TinyStoriesTransformerConfig(**raw_model_config)
        if model is None:
            model = TinyStoriesTransformer(model_config).to(device)
        elif model.config != model_config:
            raise RuntimeError("model configuration changed between checkpoints")
        model.load_state_dict(checkpoint["model"])
        evaluation = evaluate_checkpoint(
            model,
            manifest,
            batch_size=batch_size,
            min_history=min_history,
            kept_token_ids=kept_token_ids,
            original_to_category=original_to_category,
            other_category_id=other_category_id,
            device=device,
            precision=precision,
        )
        evaluation.update(
            {
                "checkpoint": str(checkpoint_path),
                "tokens_seen": int(checkpoint.get("tokens_seen", 0)),
                "step": int(checkpoint.get("step", 0)),
            }
        )
        records.append(evaluation)
        print(
            f"{run_dir.name} tokens={evaluation['tokens_seen']:,} "
            f"brier={evaluation['validation_brier_mse']:.6f}",
            flush=True,
        )
    result = {
        "format_version": 1,
        "run_dir": str(run_dir),
        "seed": int(run_dir.name.removeprefix("seed_")),
        "data_identity": manifest.identity,
        "coarsening_path": str(coarsening_path),
        "n_categories": int(coarsening["n_categories"]),
        "context_length": model.config.context_length if model is not None else None,
        "mse_definition": "mean over selected positions of summed squared error across coarsened categories",
        "records": records,
    }
    _atomic_json(result, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--coarsening", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--min-history", type=int, default=63)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    args = parser.parse_args()
    evaluate_run(
        args.run_dir.expanduser().resolve(),
        data_dir=args.data_dir.expanduser().resolve(),
        coarsening_path=args.coarsening.expanduser().resolve(),
        output_path=args.output.expanduser().resolve(),
        batch_size=args.batch_size,
        min_history=args.min_history,
        device=torch.device(args.device),
        precision=args.precision,
    )


if __name__ == "__main__":
    main()
