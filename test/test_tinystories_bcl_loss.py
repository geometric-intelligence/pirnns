from pathlib import Path

import numpy as np
import torch

from learning_dynamics.language.bcl_loss import (
    _history_target_covariance,
    _toeplitz_history_covariance,
    centered_lag_covariances,
    implicit_heldout_bcl_loss,
    lag_pair_counts,
    make_coarsening,
)
from learning_dynamics.language.brier import coarsened_brier_from_probabilities


def test_coarsening_retains_eos_and_uses_frequency_order():
    counts = np.asarray([5, 100, 90, 80, 1, 2])
    keep, lookup = make_coarsening(counts, eos_token_id=0, n_categories=4)
    np.testing.assert_array_equal(keep, [0, 1, 2])
    np.testing.assert_array_equal(lookup, [0, 1, 2, 3, 3, 3])


def test_lag_counts_and_centering_match_direct_computation(tmp_path: Path):
    tokens = np.asarray([0, 1, 2, 1, 0, 2, 2, 1], dtype=np.uint16)
    path = tmp_path / "tokens.bin"
    tokens.tofile(path)
    lookup = np.arange(3, dtype=np.uint16)
    counts = lag_pair_counts(
        path,
        lookup=lookup,
        segments=np.asarray([[0, tokens.size]]),
        max_lag=2,
        n_categories=3,
        device=torch.device("cpu"),
        chunk_positions=3,
    )
    for lag in range(3):
        expected = np.zeros((3, 3), dtype=np.int64)
        for current in range(lag, tokens.size):
            expected[tokens[current], tokens[current - lag]] += 1
        np.testing.assert_array_equal(counts[lag], expected)

    center = np.bincount(tokens, minlength=3) / tokens.size
    gamma = centered_lag_covariances(
        counts, center=center, denominator_tokens=tokens.size
    )
    centered = np.eye(3)[tokens] - center
    for lag in range(3):
        direct = centered[lag:].T @ centered[: tokens.size - lag]
        direct /= tokens.size
        np.testing.assert_allclose(gamma[lag], direct, atol=1e-12)


def test_implicit_bcl_loss_matches_exact_small_trace(tmp_path: Path):
    rng = np.random.default_rng(3)
    tokens = rng.integers(0, 4, size=20_000, dtype=np.uint16)
    path = tmp_path / "tokens.bin"
    tokens.tofile(path)
    counts = lag_pair_counts(
        path,
        lookup=np.arange(4, dtype=np.uint16),
        segments=np.asarray([[0, tokens.size]]),
        max_lag=3,
        n_categories=4,
        device=torch.device("cpu"),
        chunk_positions=2_000,
    )
    center = np.bincount(tokens, minlength=4) / tokens.size
    gamma = centered_lag_covariances(
        counts, center=center, denominator_tokens=tokens.size
    )
    context_length = 3
    input_dimensions = 3
    a = _toeplitz_history_covariance(
        gamma,
        context_length=context_length,
        input_dimensions=input_dimensions,
        device=torch.device("cpu"),
        dtype=torch.float64,
    ).numpy()
    b = _history_target_covariance(
        gamma,
        context_length=context_length,
        input_dimensions=input_dimensions,
        device=torch.device("cpu"),
        dtype=torch.float64,
    ).numpy()
    exact = np.trace(gamma[0]) - np.trace(b.T @ np.linalg.solve(a, b))
    estimate = implicit_heldout_bcl_loss(
        gamma,
        gamma,
        context_length=context_length,
        n_probes=4096,
        probe_seed=9,
        device=torch.device("cpu"),
    )
    assert estimate["relative_ridge"] == 0.0
    assert abs(estimate["heldout_validation_mse"]["mean"] - exact) < 2e-3


def test_coarsened_brier_matches_explicit_aggregation():
    probabilities = torch.tensor(
        [[0.1, 0.2, 0.3, 0.15, 0.25]], dtype=torch.float64
    )
    targets = torch.tensor([4])
    keep = torch.tensor([0, 2, 4])
    mapping = torch.tensor([0, 3, 1, 3, 2])
    computed = coarsened_brier_from_probabilities(
        probabilities,
        targets,
        kept_token_ids=keep,
        original_to_category=mapping,
        other_category_id=3,
    )
    coarse = torch.tensor([[0.1, 0.3, 0.25, 0.35]], dtype=torch.float64)
    target = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    expected = (coarse - target).square().sum(dim=-1)
    torch.testing.assert_close(computed, expected)
