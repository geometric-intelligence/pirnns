import numpy as np
import pytest
import torch
import torch.nn as nn

from learning_dynamics.datamodules import FilteredHermiteDataModule
from learning_dynamics.datamodules.filtered_hermite import (
    filtered_hermite_stationary_covariance,
    generate_filtered_hermite_trajectories,
    normalized_hermite,
)
from learning_dynamics.rnns.rnn import RNN, RNNLightning


def test_normalized_hermite_first_three_orders():
    x = np.array([-2.0, 0.0, 1.5])
    np.testing.assert_allclose(normalized_hermite(x, 1), x)
    np.testing.assert_allclose(normalized_hermite(x, 2), (x**2 - 1.0) / np.sqrt(2.0))
    np.testing.assert_allclose(
        normalized_hermite(x, 3), (x**3 - 3.0 * x) / np.sqrt(6.0)
    )


def test_targets_obey_causal_filter_recurrence():
    pole = 0.8
    inputs, targets, states = generate_filtered_hermite_trajectories(
        num_trajectories=5,
        num_time_steps=20,
        hermite_orders=[1, 2],
        pole_radii=[pole],
        rng=np.random.RandomState(7),
    )
    features = np.stack(
        [
            inputs[..., 0],
            (inputs[..., 0] ** 2 - 1.0) / np.sqrt(2.0),
        ],
        axis=-1,
    )
    previous = np.concatenate(
        [np.zeros_like(targets[:, :1]), targets[:, :-1]], axis=1
    )
    np.testing.assert_allclose(
        targets,
        pole * previous + np.sqrt(1.0 - pole**2) * features,
        rtol=2e-6,
        atol=2e-6,
    )
    np.testing.assert_array_equal(states, targets)


def test_input_feature_lift_exposes_requested_hermite_orders():
    raw_inputs, _, _ = generate_filtered_hermite_trajectories(
        4,
        12,
        input_feature_orders=[1],
        rng=np.random.RandomState(17),
    )
    lifted_inputs, _, _ = generate_filtered_hermite_trajectories(
        4,
        12,
        input_feature_orders=[1, 2],
        rng=np.random.RandomState(17),
    )
    np.testing.assert_array_equal(lifted_inputs[..., 0], raw_inputs[..., 0])
    np.testing.assert_allclose(
        lifted_inputs[..., 1],
        (raw_inputs[..., 0] ** 2 - 1.0) / np.sqrt(2.0),
        rtol=1e-6,
        atol=1e-6,
    )


def test_matched_channels_have_same_acf_and_are_cross_uncorrelated():
    pole = 0.9
    inputs, targets, _ = generate_filtered_hermite_trajectories(
        num_trajectories=20000,
        num_time_steps=80,
        hermite_orders=[1, 2],
        pole_radii=[pole],
        rng=np.random.RandomState(11),
    )
    # Discard the finite-start transient for this stationary covariance check.
    y = targets[:, 40:, :].reshape(-1, 2)
    covariance = np.cov(y, rowvar=False)
    np.testing.assert_allclose(np.diag(covariance), [1.0, 1.0], atol=0.035)
    assert abs(covariance[0, 1]) < 0.025

    for channel in range(2):
        current = targets[:, 40:-1, channel].reshape(-1)
        following = targets[:, 41:, channel].reshape(-1)
        correlation = np.corrcoef(current, following)[0, 1]
        assert correlation == pytest.approx(pole, abs=0.015)

    x = inputs[:, 40:, 0].reshape(-1)
    assert abs(np.corrcoef(x, y[:, 1])[0, 1]) < 0.015
    assert np.corrcoef(x, y[:, 0])[0, 1] > 0.4


def test_stationary_initialization_matches_correlated_output_covariance():
    orders = [1, 2]
    poles = [0.5, 0.8, 0.95, 0.99]
    _, targets, _ = generate_filtered_hermite_trajectories(
        num_trajectories=40000,
        num_time_steps=1,
        hermite_orders=orders,
        pole_radii=poles,
        stationary_initialization=True,
        rng=np.random.RandomState(29),
    )
    empirical = np.cov(targets[:, 0, :], rowvar=False)
    expected = filtered_hermite_stationary_covariance(orders, poles)
    np.testing.assert_allclose(empirical, expected, atol=0.025)


def test_stationary_initialization_is_reproducible():
    kwargs = dict(
        num_trajectories=8,
        num_time_steps=12,
        hermite_orders=[1, 2, 3, 4],
        pole_radii=[0.5, 0.8, 0.95, 0.99],
        stationary_initialization=True,
    )
    first = generate_filtered_hermite_trajectories(
        **kwargs, rng=np.random.RandomState(31)
    )
    second = generate_filtered_hermite_trajectories(
        **kwargs, rng=np.random.RandomState(31)
    )
    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hermite_orders", []),
        ("hermite_orders", [0, 1]),
        ("hermite_orders", [1, 1]),
        ("pole_radii", []),
        ("pole_radii", [1.0]),
        ("input_feature_orders", []),
    ],
)
def test_invalid_parameters_are_rejected(field, value):
    kwargs = {
        "num_trajectories": 2,
        "num_time_steps": 4,
        "hermite_orders": [1, 2],
        "pole_radii": [0.9],
        "input_feature_orders": [1],
    }
    kwargs[field] = value
    with pytest.raises(ValueError):
        generate_filtered_hermite_trajectories(**kwargs)


def test_datamodule_dimensions_and_fixed_validation_set():
    kwargs = dict(
        hermite_orders=[1, 2],
        pole_radii=[0.8, 0.95],
        num_time_steps=12,
        num_val_trajectories=6,
        batch_size=3,
        num_workers=0,
        validation_seed=5,
        input_feature_orders=[1, 2],
    )
    first = FilteredHermiteDataModule(**kwargs)
    second = FilteredHermiteDataModule(**kwargs)
    first.setup()
    second.setup()
    assert first.input_size == 2
    assert first.output_size == 4
    first_batch = next(iter(first.val_dataloader()))
    second_batch = next(iter(second.val_dataloader()))
    assert first_batch[0].shape == (3, 12, 2)
    assert first_batch[2].shape == (3, 12, 4)
    for left, right in zip(first_batch, second_batch, strict=True):
        torch.testing.assert_close(left, right)


def test_training_stream_is_reproducible_when_seeded():
    kwargs = dict(
        hermite_orders=[1, 2, 3, 4],
        pole_radii=[0.95],
        num_time_steps=8,
        num_val_trajectories=4,
        batch_size=3,
        num_workers=0,
        training_seed=23,
    )
    first = FilteredHermiteDataModule(**kwargs)
    second = FilteredHermiteDataModule(**kwargs)
    first.setup()
    second.setup()
    for left, right in zip(
        next(iter(first.train_dataloader())),
        next(iter(second.train_dataloader())),
        strict=True,
    ):
        torch.testing.assert_close(left, right)


def test_rnn_lightning_uses_mse_and_r_squared_for_task():
    model = RNN(
        input_size=1,
        hidden_size=8,
        output_size=2,
        dt=1.0,
        time_constants_config={"type": "discrete", "values": [1.0]},
        activation=nn.Identity,
        wrec_init="normal_scaled",
        zero_diag_wrec=False,
        dynamics_type="rate",
    )
    lightning = RNNLightning(
        model=model,
        learning_rate=1e-3,
        weight_decay=0.0,
        step_size=100,
        gamma=1.0,
        task="filtered_hermite",
        use_lr_scheduler=False,
    )
    _, targets, _ = generate_filtered_hermite_trajectories(
        3, 5, rng=np.random.RandomState(13)
    )
    target_tensor = torch.from_numpy(targets)
    loss, per_channel = lightning._compute_loss(target_tensor, target_tensor)
    score, per_channel_score = lightning._compute_accuracy(
        target_tensor, target_tensor
    )
    assert loss.item() == pytest.approx(0.0)
    assert set(per_channel) == {"channel_0", "channel_1"}
    assert score.item() == pytest.approx(1.0)
    assert per_channel_score == pytest.approx({"channel_0": 1.0, "channel_1": 1.0})
