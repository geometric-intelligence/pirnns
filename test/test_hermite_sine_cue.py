import numpy as np
import pytest

from learning_dynamics.datamodules import HermiteSineCueDataModule
from learning_dynamics.datamodules.hermite_sine_cue import (
    generate_hermite_sine_cue_trajectories,
)


def test_cue_is_an_impulse_and_targets_have_requested_amplitudes():
    inputs, targets, states = generate_hermite_sine_cue_trajectories(
        num_trajectories=8,
        num_time_steps=20,
        hermite_orders=[1, 2],
        input_feature_orders=[1],
        period=20.0,
        rng=np.random.RandomState(5),
    )
    cue = inputs[:, 0, 0]
    np.testing.assert_array_equal(inputs[:, 1:, :], 0.0)
    np.testing.assert_allclose(targets[:, 0, 0], cue)
    np.testing.assert_allclose(targets[:, 0, 1], 0.0, atol=1e-7)
    np.testing.assert_allclose(
        targets[:, 0, 2], (cue**2 - 1.0) / np.sqrt(2.0), rtol=1e-6
    )
    np.testing.assert_allclose(targets[:, 5, 0], 0.0, atol=1e-6)
    np.testing.assert_allclose(targets[:, 5, 1], cue, atol=1e-6)
    np.testing.assert_array_equal(states, targets)


def test_orders_have_matched_power_and_zero_cross_covariance():
    _, targets, _ = generate_hermite_sine_cue_trajectories(
        num_trajectories=100000,
        num_time_steps=20,
        rng=np.random.RandomState(9),
    )
    q1_amplitude = targets[:, 0, 0]
    q2_amplitude = targets[:, 0, 2]
    assert np.var(q1_amplitude) == pytest.approx(1.0, abs=0.02)
    assert np.var(q2_amplitude) == pytest.approx(1.0, abs=0.025)
    assert abs(np.corrcoef(q1_amplitude, q2_amplitude)[0, 1]) < 0.015


def test_sine_cosine_pair_has_matrix_valued_rotation_autocorrelation():
    _, targets, _ = generate_hermite_sine_cue_trajectories(
        num_trajectories=20000,
        num_time_steps=20,
        period=20.0,
        rng=np.random.RandomState(12),
    )
    lag = 3
    angle = 2.0 * np.pi * lag / 20.0
    expected_normalized = np.asarray(
        [
            [np.cos(angle), np.sin(angle)],
            [-np.sin(angle), np.cos(angle)],
        ]
    )
    for start in (0, 2):
        pair = targets[:, :, start : start + 2]
        future = np.roll(pair, shift=-lag, axis=1)
        covariance = np.einsum("nti,ntj->ij", pair, future) / (
            pair.shape[0] * pair.shape[1]
        )
        normalized = covariance / (np.trace(covariance @ covariance.T) / 2) ** 0.5
        np.testing.assert_allclose(normalized, expected_normalized, atol=2e-5)


def test_datamodule_dimensions_and_fixed_validation():
    kwargs = dict(
        hermite_orders=[1, 2],
        input_feature_orders=[1],
        period=16.0,
        num_time_steps=16,
        num_val_trajectories=10,
        batch_size=5,
        num_workers=0,
        validation_seed=4,
    )
    first = HermiteSineCueDataModule(**kwargs)
    second = HermiteSineCueDataModule(**kwargs)
    first.setup()
    second.setup()
    assert first.input_size == 1
    assert first.output_size == 4
    first_batch = next(iter(first.val_dataloader()))
    second_batch = next(iter(second.val_dataloader()))
    for left, right in zip(first_batch, second_batch, strict=True):
        np.testing.assert_array_equal(left.numpy(), right.numpy())
