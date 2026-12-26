"""Estimate a coarsened TinyStories BCL MSE without materializing its filter."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from learning_dynamics.language.data import TokenDataManifest


def _atomic_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def _sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def token_frequencies(
    binary_path: Path, *, vocab_size: int, chunk_tokens: int = 32_000_000
) -> np.ndarray:
    tokens = np.memmap(binary_path, mode="r", dtype=np.uint16)
    counts = np.zeros(vocab_size, dtype=np.int64)
    for start in range(0, tokens.size, chunk_tokens):
        chunk = np.asarray(tokens[start : start + chunk_tokens], dtype=np.int64)
        counts += np.bincount(chunk, minlength=vocab_size)
    return counts


def make_coarsening(
    counts: np.ndarray, *, eos_token_id: int, n_categories: int
) -> tuple[np.ndarray, np.ndarray]:
    """Keep EOS plus the most frequent non-EOS tokens and one OTHER class."""
    if n_categories < 3 or n_categories > counts.size:
        raise ValueError("n_categories must lie between 3 and vocab_size")
    ranked = sorted(
        (token_id for token_id in range(counts.size) if token_id != eos_token_id),
        key=lambda token_id: (-int(counts[token_id]), token_id),
    )
    keep_ids = np.asarray(
        [eos_token_id, *ranked[: n_categories - 2]], dtype=np.int64
    )
    other_id = n_categories - 1
    lookup = np.full(counts.size, other_id, dtype=np.uint16)
    lookup[keep_ids] = np.arange(keep_ids.size, dtype=np.uint16)
    return keep_ids, lookup


def evenly_spaced_segments(
    n_tokens: int, *, n_segments: int, segment_tokens: int
) -> np.ndarray:
    if n_segments <= 0 or segment_tokens <= 0:
        raise ValueError("segment counts and lengths must be positive")
    if segment_tokens > n_tokens:
        raise ValueError("segment is longer than the token stream")
    if n_segments * segment_tokens > n_tokens:
        raise ValueError("requested segments would necessarily overlap")
    starts = np.linspace(
        0, n_tokens - segment_tokens, num=n_segments, dtype=np.int64
    )
    segments = np.stack((starts, starts + segment_tokens), axis=1)
    if np.any(segments[1:, 0] < segments[:-1, 1]):
        raise RuntimeError("evenly spaced segments overlap")
    return segments


def lag_pair_counts(
    binary_path: Path,
    *,
    lookup: np.ndarray,
    segments: np.ndarray,
    max_lag: int,
    n_categories: int,
    device: torch.device,
    chunk_positions: int,
) -> np.ndarray:
    """Count (current, past) category pairs for every nonnegative lag."""
    tokens = np.memmap(binary_path, mode="r", dtype=np.uint16)
    n_lags = max_lag + 1
    table_size = n_lags * n_categories * n_categories
    counts = torch.zeros(table_size, dtype=torch.int64, device=device)
    lag_ids = torch.arange(n_lags, dtype=torch.int64, device=device)
    lag_offsets = lag_ids * (n_categories * n_categories)
    for segment_index, (start, stop) in enumerate(segments.tolist()):
        coarse_numpy = lookup[np.asarray(tokens[start:stop], dtype=np.int64)]
        coarse = torch.from_numpy(coarse_numpy.astype(np.int64, copy=False)).to(
            device
        )
        for left in range(0, coarse.numel(), chunk_positions):
            right = min(left + chunk_positions, coarse.numel())
            current_positions = torch.arange(
                left, right, dtype=torch.int64, device=device
            )
            past_positions = current_positions[:, None] - lag_ids[None, :]
            valid = past_positions >= 0
            past = coarse[past_positions.clamp_min(0)]
            current = coarse[current_positions, None]
            codes = (
                lag_offsets[None, :]
                + current * n_categories
                + past
            )
            counts += torch.bincount(
                codes[valid], minlength=table_size
            )
        print(
            f"pair statistics: segment {segment_index + 1}/{len(segments)}",
            flush=True,
        )
    return counts.cpu().numpy().reshape(
        n_lags, n_categories, n_categories
    )


def centered_lag_covariances(
    pair_counts: np.ndarray,
    *,
    center: np.ndarray,
    denominator_tokens: int,
) -> np.ndarray:
    """Convert lag counts into biased, zero-padded centered covariances."""
    n_lags, n_categories, _ = pair_counts.shape
    gamma = np.empty((n_lags, n_categories, n_categories), dtype=np.float64)
    outer_center = np.outer(center, center)
    for lag in range(n_lags):
        pairs = pair_counts[lag].astype(np.float64)
        current_counts = pairs.sum(axis=1)
        past_counts = pairs.sum(axis=0)
        n_pairs = float(pairs.sum())
        centered_sum = (
            pairs
            - current_counts[:, None] * center[None, :]
            - center[:, None] * past_counts[None, :]
            + n_pairs * outer_center
        )
        gamma[lag] = centered_sum / float(denominator_tokens)
    return gamma


def _toeplitz_history_covariance(
    gamma: np.ndarray,
    *,
    context_length: int,
    input_dimensions: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    positive = torch.from_numpy(
        gamma[:context_length, :input_dimensions, :input_dimensions]
    ).to(device=device, dtype=dtype)
    indices = torch.arange(context_length, device=device)
    difference = indices[None, :] - indices[:, None]
    blocks = positive[difference.abs()]
    blocks = torch.where(
        (difference >= 0)[..., None, None],
        blocks,
        blocks.transpose(-1, -2),
    )
    matrix = blocks.permute(0, 2, 1, 3).contiguous().view(
        context_length * input_dimensions,
        context_length * input_dimensions,
    )
    return matrix


def _history_target_covariance(
    gamma: np.ndarray,
    *,
    context_length: int,
    input_dimensions: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    blocks = [
        gamma[lag + 1, :, :input_dimensions].T
        for lag in range(context_length)
    ]
    return torch.from_numpy(np.stack(blocks)).to(
        device=device, dtype=dtype
    ).reshape(context_length * input_dimensions, gamma.shape[1])


def _factor_with_ridge(
    covariance: torch.Tensor, ridge_candidates: list[float]
) -> tuple[torch.Tensor, float, float]:
    diagonal_scale = float(covariance.diagonal().mean())
    previous = 0.0
    for relative_ridge in ridge_candidates:
        if relative_ridge < previous:
            raise ValueError("ridge candidates must be nondecreasing")
        if relative_ridge > previous:
            covariance.diagonal().add_(
                (relative_ridge - previous) * diagonal_scale
            )
        factor, info = torch.linalg.cholesky_ex(covariance, check_errors=False)
        if int(info.max()) == 0:
            return factor, relative_ridge, diagonal_scale
        del factor
        previous = relative_ridge
    raise RuntimeError("history covariance was not positive definite")


def implicit_heldout_bcl_loss(
    gamma_train: np.ndarray,
    gamma_validation: np.ndarray,
    *,
    context_length: int,
    n_probes: int,
    probe_seed: int,
    device: torch.device,
    dtype: torch.dtype = torch.float64,
    ridge_candidates: list[float] | None = None,
) -> dict:
    """Estimate train and held-out BCL risks using randomized trace identities."""
    ridge_candidates = ridge_candidates or [0.0, 1e-12, 1e-10, 1e-8, 1e-6]
    n_categories = gamma_train.shape[1]
    input_dimensions = n_categories - 1  # drop OTHER's redundant coordinate
    history_size = context_length * input_dimensions
    start_time = time.perf_counter()

    train_covariance = _toeplitz_history_covariance(
        gamma_train,
        context_length=context_length,
        input_dimensions=input_dimensions,
        device=device,
        dtype=dtype,
    )
    factor, relative_ridge, diagonal_scale = _factor_with_ridge(
        train_covariance, ridge_candidates
    )
    del train_covariance
    if device.type == "cuda":
        torch.cuda.empty_cache()

    train_cross = _history_target_covariance(
        gamma_train,
        context_length=context_length,
        input_dimensions=input_dimensions,
        device=device,
        dtype=dtype,
    )
    validation_cross = _history_target_covariance(
        gamma_validation,
        context_length=context_length,
        input_dimensions=input_dimensions,
        device=device,
        dtype=dtype,
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(probe_seed)
    probes = torch.randint(
        0,
        2,
        (n_categories, n_probes),
        dtype=torch.int64,
        device=device,
        generator=generator,
    ).mul_(2).sub_(1).to(dtype)
    train_rhs = train_cross @ probes
    implicit_coefficients = torch.cholesky_solve(train_rhs, factor)
    train_reduction = (train_rhs * implicit_coefficients).sum(dim=0)

    validation_covariance = _toeplitz_history_covariance(
        gamma_validation,
        context_length=context_length,
        input_dimensions=input_dimensions,
        device=device,
        dtype=dtype,
    )
    validation_rhs = validation_cross @ probes
    validation_quadratic = (
        implicit_coefficients
        * (validation_covariance @ implicit_coefficients)
    ).sum(dim=0)
    validation_cross_term = (implicit_coefficients * validation_rhs).sum(dim=0)

    train_trace = float(np.trace(gamma_train[0]))
    validation_trace = float(np.trace(gamma_validation[0]))
    train_probe_losses = train_trace - train_reduction
    validation_probe_losses = (
        validation_trace
        + validation_quadratic
        - 2.0 * validation_cross_term
    )

    def summarize(values: torch.Tensor) -> dict:
        values = values.detach().cpu().double()
        standard_deviation = float(values.std(unbiased=True))
        return {
            "mean": float(values.mean()),
            "probe_standard_deviation": standard_deviation,
            "probe_standard_error": standard_deviation / math.sqrt(values.numel()),
            "minimum_probe_value": float(values.min()),
            "maximum_probe_value": float(values.max()),
        }

    return {
        "context_length": context_length,
        "n_categories": n_categories,
        "history_size": history_size,
        "n_trace_probes": n_probes,
        "probe_seed": probe_seed,
        "relative_ridge": relative_ridge,
        "absolute_ridge": relative_ridge * diagonal_scale,
        "target_variance_train": train_trace,
        "target_variance_validation": validation_trace,
        "plug_in_training_mse": summarize(train_probe_losses),
        "heldout_validation_mse": summarize(validation_probe_losses),
        "solve_seconds": time.perf_counter() - start_time,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--categories", type=int, default=256)
    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--train-segments", type=int, default=16)
    parser.add_argument("--segment-tokens", type=int, default=2_000_000)
    parser.add_argument("--trace-probes", type=int, default=128)
    parser.add_argument("--probe-seed", type=int, default=1729)
    parser.add_argument("--pair-chunk", type=int, default=200_000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force-statistics", action="store_true")
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = TokenDataManifest.load(data_dir)
    train_path = data_dir / "encoded" / "train.bin"
    validation_path = data_dir / "encoded" / "validation.bin"
    statistics_path = output_dir / "lag_statistics.npz"
    coarsening_path = output_dir / "coarsening.json"

    if statistics_path.exists() and not args.force_statistics:
        cached = np.load(statistics_path)
        pair_counts_train = cached["pair_counts_train"]
        pair_counts_validation = cached["pair_counts_validation"]
        center = cached["center"]
        keep_ids = cached["keep_ids"]
        lookup = cached["lookup"]
        train_segments = cached["train_segments"]
        print(f"Reusing {statistics_path}")
    else:
        frequencies = token_frequencies(
            train_path, vocab_size=manifest.vocab_size
        )
        keep_ids, lookup = make_coarsening(
            frequencies,
            eos_token_id=manifest.eos_token_id,
            n_categories=args.categories,
        )
        coarse_counts = np.bincount(
            lookup, weights=frequencies, minlength=args.categories
        ).astype(np.float64)
        center = coarse_counts / coarse_counts.sum()
        train_segments = evenly_spaced_segments(
            manifest.train_tokens,
            n_segments=args.train_segments,
            segment_tokens=args.segment_tokens,
        )
        validation_segments = np.asarray(
            [[0, manifest.validation_tokens]], dtype=np.int64
        )
        device = torch.device(args.device)
        pair_counts_train = lag_pair_counts(
            train_path,
            lookup=lookup,
            segments=train_segments,
            max_lag=args.context_length,
            n_categories=args.categories,
            device=device,
            chunk_positions=args.pair_chunk,
        )
        pair_counts_validation = lag_pair_counts(
            validation_path,
            lookup=lookup,
            segments=validation_segments,
            max_lag=args.context_length,
            n_categories=args.categories,
            device=device,
            chunk_positions=args.pair_chunk,
        )
        temporary = statistics_path.with_suffix(".npz.partial")
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                pair_counts_train=pair_counts_train,
                pair_counts_validation=pair_counts_validation,
                center=center,
                keep_ids=keep_ids,
                lookup=lookup,
                train_segments=train_segments,
            )
        os.replace(temporary, statistics_path)

    coarsening = {
        "format_version": 1,
        "data_identity": manifest.identity,
        "original_vocab_size": manifest.vocab_size,
        "n_categories": args.categories,
        "eos_original_token_id": manifest.eos_token_id,
        "other_category_id": args.categories - 1,
        "kept_original_token_ids": keep_ids.tolist(),
        "lookup_sha256": _sha256_array(lookup),
        "center": center.tolist(),
        "train_segments": train_segments.tolist(),
        "train_segment_tokens_total": int(
            sum(stop - start for start, stop in train_segments)
        ),
    }
    _atomic_json(coarsening, coarsening_path)

    gamma_train = centered_lag_covariances(
        pair_counts_train,
        center=center,
        denominator_tokens=coarsening["train_segment_tokens_total"],
    )
    gamma_validation = centered_lag_covariances(
        pair_counts_validation,
        center=center,
        denominator_tokens=manifest.validation_tokens,
    )
    result = implicit_heldout_bcl_loss(
        gamma_train,
        gamma_validation,
        context_length=args.context_length,
        n_probes=args.trace_probes,
        probe_seed=args.probe_seed,
        device=torch.device(args.device),
    )
    result.update(
        {
            "format_version": 1,
            "estimator": "held-out Hutchinson trace with dense Toeplitz covariance solves",
            "data_identity": manifest.identity,
            "coarsening_path": str(coarsening_path),
            "statistics_path": str(statistics_path),
            "train_segment_tokens_total": coarsening[
                "train_segment_tokens_total"
            ],
            "validation_tokens_for_statistics": manifest.validation_tokens,
            "mse_definition": "mean over positions of summed squared error across coarsened categories",
        }
    )
    result_path = output_dir / "bcl_loss.json"
    _atomic_json(result, result_path)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
