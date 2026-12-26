"""Token-budgeted TinyStories training with exact single-process resume."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from learning_dynamics import provenance, run_ids
from learning_dynamics.language.data import (
    PackedTokenBlocks,
    TokenDataManifest,
    validation_batches,
)
from learning_dynamics.language.model import (
    TinyStoriesTransformer,
    TinyStoriesTransformerConfig,
    optimizer_parameter_groups,
)


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _atomic_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def _atomic_yaml(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w") as handle:
        yaml.safe_dump(payload, handle, sort_keys=True)
    os.replace(temporary, path)


def _append_jsonl(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()


def _truncate_jsonl_after_tokens(path: Path, tokens_seen: int) -> None:
    """Discard log records newer than the checkpoint being resumed."""
    if not path.exists():
        return
    kept = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if int(record.get("tokens_seen", 0)) <= tokens_seen:
            kept.append(json.dumps(record, sort_keys=True))
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w") as handle:
        if kept:
            handle.write("\n".join(kept) + "\n")
    os.replace(temporary, path)


def _rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def _learning_rate(
    tokens_after_update: int,
    *,
    peak: float,
    warmup_tokens: int,
    schedule_tokens: int,
    minimum_ratio: float,
) -> float:
    if tokens_after_update <= warmup_tokens:
        return peak * max(tokens_after_update, 1) / max(warmup_tokens, 1)
    progress = min(
        1.0,
        (tokens_after_update - warmup_tokens)
        / max(schedule_tokens - warmup_tokens, 1),
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak * (minimum_ratio + (1.0 - minimum_ratio) * cosine)


def _model_config(config: dict, manifest: TokenDataManifest) -> TinyStoriesTransformerConfig:
    return TinyStoriesTransformerConfig(
        vocab_size=int(config.get("vocab_size", manifest.vocab_size)),
        context_length=int(config.get("context_length", 256)),
        d_model=int(config.get("d_model", 256)),
        n_heads=int(config.get("n_heads", 4)),
        d_mlp=int(config.get("d_mlp", 1024)),
        n_loops=int(config.get("n_loops", 1)),
        init_std=float(config.get("init_std", 0.02)),
    )


def _system_metadata(device: torch.device) -> dict:
    metadata = {
        "hostname": platform.node(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda_runtime": (
            str(torch.version.cuda) if torch.version.cuda is not None else None
        ),
        "device": str(device),
    }
    if device.type == "cuda":
        metadata.update(
            {
                "gpu_name": torch.cuda.get_device_name(device),
                "gpu_memory_bytes": torch.cuda.get_device_properties(
                    device
                ).total_memory,
            }
        )
    return metadata


@torch.no_grad()
def evaluate(
    model: TinyStoriesTransformer,
    manifest: TokenDataManifest,
    *,
    batch_size: int,
    device: torch.device,
    precision: str,
    max_tokens: int | None,
) -> dict:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    autocast_enabled = device.type == "cuda" and precision == "bf16"
    for inputs, targets in validation_batches(
        manifest.data_dir / "encoded" / "validation.bin",
        sequence_length=model.config.context_length,
        batch_size=batch_size,
        max_tokens=max_tokens,
    ):
        inputs = inputs.pin_memory().to(device, non_blocking=True)
        targets = targets.pin_memory().to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=autocast_enabled,
        ):
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                reduction="sum",
            )
        total_loss += float(loss)
        total_tokens += int(targets.numel())
    if total_tokens == 0:
        raise RuntimeError("validation set produced no tokens")
    nll = total_loss / total_tokens
    result = {
        "validation_nll": nll,
        "validation_perplexity": math.exp(min(nll, 20.0)),
        "validation_tokens": total_tokens,
    }
    full_validation_tokens = (
        (manifest.validation_tokens - 1) // model.config.context_length
    ) * model.config.context_length
    if max_tokens is None and total_tokens == full_validation_tokens:
        result["validation_bits_per_byte"] = total_loss / (
            max(manifest.validation_bytes, 1) * math.log(2.0)
        )
    model.train()
    return result


@torch.no_grad()
def generate_samples(
    model: TinyStoriesTransformer,
    manifest: TokenDataManifest,
    *,
    prompts: list[str],
    max_new_tokens: int,
    device: torch.device,
    seed: int,
) -> list[dict]:
    if not prompts:
        return []
    try:
        from tokenizers import Tokenizer
    except ImportError as error:
        raise RuntimeError("The 'tokenizers' package is required for sampling") from error
    tokenizer = Tokenizer.from_file(
        str(manifest.data_dir / "tokenizer" / "tokenizer.json")
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    was_training = model.training
    model.eval()
    samples = []
    for prompt in prompts:
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        if not prompt_ids:
            continue
        input_ids = torch.tensor(prompt_ids, dtype=torch.long, device=device)[None]
        greedy = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=manifest.eos_token_id,
            temperature=0.0,
        )[0].tolist()
        sampled = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=manifest.eos_token_id,
            temperature=0.8,
            top_p=0.95,
            generator=generator,
        )[0].tolist()
        samples.append(
            {
                "prompt": prompt,
                "greedy": tokenizer.decode(greedy, skip_special_tokens=True),
                "temperature_0.8_top_p_0.95": tokenizer.decode(
                    sampled, skip_special_tokens=True
                ),
            }
        )
    model.train(was_training)
    return samples


def _checkpoint_payload(
    *,
    model: TinyStoriesTransformer,
    optimizer: torch.optim.Optimizer,
    config: dict,
    fingerprint: str,
    step: int,
    tokens_seen: int,
    block_cursor: int,
    best_validation_nll: float | None,
    clipped_steps: int,
    elapsed_training_seconds: float,
) -> dict:
    return {
        "format_version": 1,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": config,
        "fingerprint": fingerprint,
        "step": step,
        "tokens_seen": tokens_seen,
        "block_cursor": block_cursor,
        "best_validation_nll": best_validation_nll,
        "clipped_steps": clipped_steps,
        "elapsed_training_seconds": elapsed_training_seconds,
        "rng_state": _rng_state(),
    }


def _latest_checkpoint(checkpoint_dir: Path) -> Path | None:
    candidates = sorted(checkpoint_dir.glob("checkpoint-token=*.pt"))
    return candidates[-1] if candidates else None


def train(config: dict, run_dir: Path, *, resume: bool = True) -> dict:
    run_dir = run_dir.expanduser().resolve()
    data_dir = Path(config["data_dir"]).expanduser().resolve()
    manifest = TokenDataManifest.load(data_dir)
    resolved = dict(config)
    resolved["data_dir"] = str(data_dir)
    resolved["data_identity"] = manifest.identity
    resolved.setdefault("seed", 0)
    fingerprint = run_ids.config_fingerprint(resolved)

    marker = run_ids.load_marker(str(run_dir))
    if marker is not None and marker.get("fingerprint") == fingerprint:
        print(f"[skip] complete run: {run_dir}")
        return marker

    seed = int(resolved["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    requested_device = str(resolved.get("device", "cuda"))
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(requested_device)
    precision = str(resolved.get("precision", "bf16"))
    if precision not in {"bf16", "fp32"}:
        raise ValueError("precision must be 'bf16' or 'fp32'")

    model_config = _model_config(resolved, manifest)
    if model_config.vocab_size != manifest.vocab_size:
        raise ValueError("model and tokenizer vocabulary sizes differ")
    model = TinyStoriesTransformer(model_config).to(device)
    expected_params = int(resolved.get("expected_parameter_count", 1_904_384))
    if model.parameter_count != expected_params:
        raise RuntimeError(
            f"parameter count {model.parameter_count:,} != expected {expected_params:,}"
        )

    weight_decay = float(resolved.get("weight_decay", 0.1))
    peak_lr = float(resolved["learning_rate"])
    optimizer = torch.optim.AdamW(
        optimizer_parameter_groups(model, weight_decay),
        lr=peak_lr,
        betas=tuple(float(value) for value in resolved.get("betas", [0.9, 0.95])),
        eps=float(resolved.get("optimizer_epsilon", 1e-8)),
        fused=device.type == "cuda",
    )

    sequence_length = model_config.context_length
    batch_size = int(resolved.get("batch_size", 128))
    train_blocks = PackedTokenBlocks(
        data_dir / "encoded" / "train.bin",
        sequence_length=sequence_length,
        seed=seed,
        shuffle=True,
    )
    one_epoch_tokens = train_blocks.usable_tokens
    configured_max_tokens = resolved.get("max_tokens", "one_epoch")
    max_tokens = (
        one_epoch_tokens
        if configured_max_tokens == "one_epoch"
        else min(int(configured_max_tokens), one_epoch_tokens)
    )
    configured_schedule_tokens = resolved.get("schedule_tokens", "one_epoch")
    schedule_tokens = (
        one_epoch_tokens
        if configured_schedule_tokens == "one_epoch"
        else int(configured_schedule_tokens)
    )
    warmup_tokens = int(resolved.get("warmup_tokens", 6_553_600))
    minimum_lr_ratio = float(resolved.get("minimum_lr_ratio", 0.1))
    gradient_clip = float(resolved.get("gradient_clip", 1.0))

    resolved.update(
        {
            "model": model_config.to_dict(),
            "parameter_count": model.parameter_count,
            "one_epoch_tokens": one_epoch_tokens,
            "resolved_max_tokens": max_tokens,
            "resolved_schedule_tokens": schedule_tokens,
        }
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    _atomic_yaml(resolved, run_dir / "resolved_config.yaml")
    _atomic_json(_system_metadata(device), run_dir / "system.json")

    step = 0
    tokens_seen = 0
    block_cursor = 0
    best_validation_nll: float | None = None
    clipped_steps = 0
    elapsed_before_resume = 0.0
    latest = _latest_checkpoint(checkpoint_dir) if resume else None
    if latest is not None:
        checkpoint = torch.load(latest, map_location=device, weights_only=False)
        if checkpoint.get("fingerprint") != fingerprint:
            raise RuntimeError(f"checkpoint fingerprint mismatch: {latest}")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        step = int(checkpoint["step"])
        tokens_seen = int(checkpoint["tokens_seen"])
        block_cursor = int(checkpoint["block_cursor"])
        best_validation_nll = checkpoint.get("best_validation_nll")
        clipped_steps = int(checkpoint.get("clipped_steps", 0))
        elapsed_before_resume = float(
            checkpoint.get("elapsed_training_seconds", 0.0)
        )
        _restore_rng_state(checkpoint["rng_state"])
        for log_name in (
            "training_metrics.jsonl",
            "evaluations.jsonl",
            "samples.jsonl",
        ):
            _truncate_jsonl_after_tokens(run_dir / log_name, tokens_seen)
        print(f"Resumed {latest.name} at {tokens_seen:,} tokens")
    else:
        for log_name in (
            "training_metrics.jsonl",
            "evaluations.jsonl",
            "samples.jsonl",
        ):
            (run_dir / log_name).unlink(missing_ok=True)
        _atomic_torch_save(
            {
                "format_version": 1,
                "model": model.state_dict(),
                "config": resolved,
                "fingerprint": fingerprint,
                "step": 0,
                "tokens_seen": 0,
                "block_cursor": 0,
                "rng_state": _rng_state(),
            },
            checkpoint_dir / "untrained.pt",
        )

    evaluation_milestones = sorted(
        {
            int(value)
            for value in resolved.get(
                "evaluation_milestones",
                [2_000_000, 5_000_000, 10_000_000, 25_000_000, 50_000_000],
            )
            if int(value) <= max_tokens
        }
        | {max_tokens}
    )
    completed_milestones = {
        int(record["scheduled_tokens"])
        for record in (
            json.loads(line)
            for line in (run_dir / "evaluations.jsonl").read_text().splitlines()
        )
    } if (run_dir / "evaluations.jsonl").exists() else set()
    pending_milestones = [
        value for value in evaluation_milestones if value not in completed_milestones
    ]

    log_every_steps = int(resolved.get("log_every_steps", 50))
    validation_batch_size = int(resolved.get("validation_batch_size", batch_size))
    validation_max_tokens = resolved.get("validation_max_tokens")
    validation_max_tokens = (
        None if validation_max_tokens in {None, "all"} else int(validation_max_tokens)
    )
    prompts = list(
        resolved.get(
            "sample_prompts",
            [
                "Once upon a time, there was a little girl named Lily.",
                "Tom was afraid of the dark, but one day",
                "The small rabbit found a shiny red box.",
            ],
        )
    )
    sample_max_new_tokens = int(resolved.get("sample_max_new_tokens", 128))
    autocast_enabled = device.type == "cuda" and precision == "bf16"
    metrics_path = run_dir / "training_metrics.jsonl"
    evaluations_path = run_dir / "evaluations.jsonl"
    samples_path = run_dir / "samples.jsonl"

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start_time = time.perf_counter()
    interval_start = start_time
    interval_tokens = 0
    interval_loss_sum = 0.0
    interval_loss_tokens = 0

    while tokens_seen < max_tokens and block_cursor < train_blocks.n_blocks:
        inputs, targets, next_cursor = train_blocks.batch(block_cursor, batch_size)
        batch_tokens = int(targets.numel())
        if tokens_seen + batch_tokens > max_tokens:
            remaining_blocks = (max_tokens - tokens_seen) // sequence_length
            if remaining_blocks <= 0:
                break
            inputs = inputs[:remaining_blocks]
            targets = targets[:remaining_blocks]
            next_cursor = block_cursor + remaining_blocks
            batch_tokens = int(targets.numel())

        tokens_after = tokens_seen + batch_tokens
        lr = _learning_rate(
            tokens_after,
            peak=peak_lr,
            warmup_tokens=warmup_tokens,
            schedule_tokens=schedule_tokens,
            minimum_ratio=minimum_lr_ratio,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        inputs = inputs.pin_memory().to(device, non_blocking=True)
        targets = targets.pin_memory().to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=autocast_enabled,
        ):
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
            )
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"non-finite loss at step {step + 1}")
        loss.backward()
        gradient_norm_tensor = torch.nn.utils.clip_grad_norm_(
            model.parameters(), gradient_clip, error_if_nonfinite=True
        )
        gradient_norm = float(gradient_norm_tensor)
        clipped_steps += int(gradient_norm > gradient_clip)
        optimizer.step()

        step += 1
        tokens_seen = tokens_after
        block_cursor = next_cursor
        interval_tokens += batch_tokens
        interval_loss_sum += float(loss.detach()) * batch_tokens
        interval_loss_tokens += batch_tokens

        if step % log_every_steps == 0 or tokens_seen >= max_tokens:
            now = time.perf_counter()
            elapsed = now - interval_start
            record = {
                "type": "train",
                "step": step,
                "tokens_seen": tokens_seen,
                "training_nll": interval_loss_sum / interval_loss_tokens,
                "learning_rate": lr,
                "gradient_norm": gradient_norm,
                "clip_fraction": clipped_steps / step,
                "tokens_per_second": interval_tokens / max(elapsed, 1e-9),
                "elapsed_seconds": elapsed_before_resume + now - start_time,
            }
            if device.type == "cuda":
                record["peak_allocated_gib"] = (
                    torch.cuda.max_memory_allocated(device) / 2**30
                )
            _append_jsonl(record, metrics_path)
            print(
                f"step={step} tokens={tokens_seen:,} "
                f"loss={record['training_nll']:.4f} lr={lr:.3g} "
                f"tok/s={record['tokens_per_second']:,.0f}",
                flush=True,
            )
            interval_start = now
            interval_tokens = 0
            interval_loss_sum = 0.0
            interval_loss_tokens = 0

        due = [value for value in pending_milestones if tokens_seen >= value]
        for scheduled_tokens in due:
            evaluation = evaluate(
                model,
                manifest,
                batch_size=validation_batch_size,
                device=device,
                precision=precision,
                max_tokens=validation_max_tokens,
            )
            evaluation.update(
                {
                    "type": "evaluation",
                    "step": step,
                    "scheduled_tokens": scheduled_tokens,
                    "tokens_seen": tokens_seen,
                    "learning_rate": lr,
                    "elapsed_seconds": (
                        elapsed_before_resume + time.perf_counter() - start_time
                    ),
                }
            )
            _append_jsonl(evaluation, evaluations_path)
            if (
                best_validation_nll is None
                or evaluation["validation_nll"] < best_validation_nll
            ):
                best_validation_nll = float(evaluation["validation_nll"])
            samples = generate_samples(
                model,
                manifest,
                prompts=prompts,
                max_new_tokens=sample_max_new_tokens,
                device=device,
                seed=seed * 1_000_003 + scheduled_tokens,
            )
            _append_jsonl(
                {
                    "scheduled_tokens": scheduled_tokens,
                    "tokens_seen": tokens_seen,
                    "samples": samples,
                },
                samples_path,
            )
            checkpoint_path = checkpoint_dir / (
                f"checkpoint-token={tokens_seen:012d}.pt"
            )
            _atomic_torch_save(
                _checkpoint_payload(
                    model=model,
                    optimizer=optimizer,
                    config=resolved,
                    fingerprint=fingerprint,
                    step=step,
                    tokens_seen=tokens_seen,
                    block_cursor=block_cursor,
                    best_validation_nll=best_validation_nll,
                    clipped_steps=clipped_steps,
                    elapsed_training_seconds=(
                        elapsed_before_resume + time.perf_counter() - start_time
                    ),
                ),
                checkpoint_path,
            )
            print(
                f"validation tokens={tokens_seen:,} "
                f"nll={evaluation['validation_nll']:.4f} "
                f"ppl={evaluation['validation_perplexity']:.2f}",
                flush=True,
            )
            pending_milestones.remove(scheduled_tokens)

    if tokens_seen < max_tokens:
        raise RuntimeError(
            f"training stopped at {tokens_seen:,} tokens before {max_tokens:,}"
        )

    evaluations = [
        json.loads(line) for line in evaluations_path.read_text().splitlines()
    ]
    final_evaluation = evaluations[-1]
    final_model_path = run_dir / "final_model.pt"
    _atomic_torch_save(
        {
            "model": model.state_dict(),
            "model_config": model_config.to_dict(),
            "tokens_seen": tokens_seen,
            "fingerprint": fingerprint,
        },
        final_model_path,
    )
    result = {
        "status": "completed",
        "fingerprint": fingerprint,
        "seed": seed,
        "learning_rate": peak_lr,
        "steps": step,
        "tokens_seen": tokens_seen,
        "final_validation_nll": float(final_evaluation["validation_nll"]),
        "final_validation_perplexity": float(
            final_evaluation["validation_perplexity"]
        ),
        "best_validation_nll": best_validation_nll,
        "clip_fraction": clipped_steps / max(step, 1),
        "wall_time_seconds": (
            elapsed_before_resume + time.perf_counter() - start_time
        ),
        "data_identity": manifest.identity,
        "provenance": provenance.collect_provenance(),
        "system": _system_metadata(device),
    }
    _atomic_yaml(result, Path(run_ids.marker_path(str(run_dir))))
    print(yaml.safe_dump(result, sort_keys=True), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    with args.config.open() as handle:
        config = yaml.safe_load(handle)
    train(config, args.run_dir, resume=not args.no_resume)


if __name__ == "__main__":
    main()
