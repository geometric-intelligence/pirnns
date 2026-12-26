import numpy as np
import pytest

from learning_dynamics.datamodules.gaussian_flip_flop_surrogate import (
    simulate_gaussian_flip_flop_surrogate,
)
from learning_dynamics.datamodules.signed_flip_flop import (
    decompose_flip_flop_functional_orders,
    flip_flop_order_r_squared,
    flip_flop_order_variance,
    simulate_signed_flip_flop_trajectories,
)


def _gate_cumulant(inputs, targets):
    x = inputs[:, 1:, 0].astype(np.float64).reshape(-1)
    y_previous = targets[:, :-1, 0].astype(np.float64).reshape(-1)
    y_current = targets[:, 1:, 0].astype(np.float64).reshape(-1)
    x -= x.mean()
    y_previous -= y_previous.mean()
    y_current -= y_current.mean()
    return (
        np.mean(x**2 * y_previous * y_current)
        - np.mean(x**2) * np.mean(y_previous * y_current)
        - 2 * np.mean(x * y_previous) * np.mean(x * y_current)
    )


@pytest.mark.parametrize("p_pulse", [0.1, 0.5])
def test_gaussian_surrogate_has_flip_flop_second_order_kernels(p_pulse):
    inputs, targets, _ = simulate_gaussian_flip_flop_surrogate(
        num_trajectories=30000,
        num_time_steps=80,
        n_bits=1,
        p_pulse=p_pulse,
        rng=np.random.RandomState(3),
    )
    x = inputs[:, 40:, 0]
    y = targets[:, 40:, 0]
    assert np.var(x) == pytest.approx(p_pulse, abs=0.008)
    assert np.var(y) == pytest.approx(1.0, abs=0.015)
    for lag in (0, 1, 3):
        empirical_yy = np.mean(y[:, : y.shape[1] - lag or None] * y[:, lag:])
        empirical_yx = np.mean(y[:, lag:] * x[:, : x.shape[1] - lag or None])
        assert empirical_yy == pytest.approx((1.0 - p_pulse) ** lag, abs=0.015)
        assert empirical_yx == pytest.approx(
            p_pulse * (1.0 - p_pulse) ** lag, abs=0.012
        )


@pytest.mark.parametrize("p_pulse", [0.1, 0.5])
def test_fourth_order_gate_cumulant_distinguishes_matched_processes(p_pulse):
    flip_inputs, flip_targets, _ = simulate_signed_flip_flop_trajectories(
        num_trajectories=20000,
        num_time_steps=70,
        n_bits=1,
        p_pulse=p_pulse,
        rng=np.random.RandomState(11),
    )
    gaussian_inputs, gaussian_targets, _ = simulate_gaussian_flip_flop_surrogate(
        num_trajectories=20000,
        num_time_steps=70,
        n_bits=1,
        p_pulse=p_pulse,
        rng=np.random.RandomState(12),
    )
    assert _gate_cumulant(
        flip_inputs[:, 30:], flip_targets[:, 30:]
    ) == pytest.approx(-p_pulse * (1.0 - p_pulse), abs=0.012)
    assert _gate_cumulant(
        gaussian_inputs[:, 30:], gaussian_targets[:, 30:]
    ) == pytest.approx(0.0, abs=0.012)


@pytest.mark.parametrize("p_pulse", [0.1, 0.5])
def test_order_components_reconstruct_and_match_stationary_variances(p_pulse):
    np.random.seed(7)
    inputs, targets, _ = simulate_signed_flip_flop_trajectories(
        num_trajectories=10000,
        num_time_steps=100,
        n_bits=1,
        p_pulse=p_pulse,
    )
    components = decompose_flip_flop_functional_orders(
        inputs, p_pulse=p_pulse, max_gate_order=8
    )
    scored_components = components[:, 50:, 0, :]
    scored_targets = targets[:, 50:, 0]
    cumulative = np.cumsum(scored_components, axis=-1)
    target_variance = np.var(scored_targets)

    for gate_order in range(4):
        assert np.var(scored_components[..., gate_order]) == pytest.approx(
            flip_flop_order_variance(p_pulse, gate_order), abs=0.012
        )
        residual = scored_targets - cumulative[..., gate_order]
        empirical_r_squared = 1.0 - np.mean(residual**2) / target_variance
        assert empirical_r_squared == pytest.approx(
            flip_flop_order_r_squared(p_pulse, gate_order), abs=0.015
        )

    flat = scored_components[..., :4].reshape(-1, 4)
    correlation = np.corrcoef(flat, rowvar=False)
    np.testing.assert_allclose(correlation, np.eye(4), atol=0.015)
    assert np.mean((scored_targets - cumulative[..., -1]) ** 2) < 0.006


def test_functional_order_argument_validation():
    with pytest.raises(ValueError, match="max_gate_order"):
        flip_flop_order_r_squared(0.1, -1)
    with pytest.raises(ValueError, match="gate_order"):
        flip_flop_order_variance(0.1, -1)
