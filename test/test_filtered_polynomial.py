import numpy as np
import pytest
import torch

from learning_dynamics.datamodules import FilteredPolynomialDataModule
from learning_dynamics.datamodules.filtered_polynomial import (
    generate_filtered_polynomial_trajectories,
    polynomial_hermite_decomposition,
)


def test_cubic_is_authored_as_monomial_but_decomposes_into_orders_one_and_three():
    decomposition = polynomial_hermite_decomposition([0.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(
        decomposition["hermite_coefficients"],
        np.asarray([0.0, 3.0, 0.0, 1.0]) / np.sqrt(15.0),
    )
    np.testing.assert_allclose(
        decomposition["normalized_hermite_coefficients"],
        [0.0, np.sqrt(3.0 / 5.0), 0.0, np.sqrt(2.0 / 5.0)],
    )


def test_filtered_cubic_target_is_sum_of_orthogonal_components():
    inputs, components, targets = generate_filtered_polynomial_trajectories(
        20_000,
        80,
        pole_radius=0.9,
        rng=np.random.RandomState(11),
    )
    np.testing.assert_allclose(targets[..., 0], components.sum(axis=-1), atol=1e-6)
    stationary = components[:, 40:].reshape(-1, 2)
    covariance = np.cov(stationary, rowvar=False)
    np.testing.assert_allclose(
        np.diag(covariance), [3.0 / 5.0, 2.0 / 5.0], atol=0.02
    )
    assert abs(covariance[0, 1]) < 0.015
    assert inputs.shape == (20_000, 80, 1)


def test_cubic_metadata_records_optimal_linear_error():
    datamodule = FilteredPolynomialDataModule(
        num_time_steps=12,
        num_val_trajectories=6,
        batch_size=3,
        num_workers=0,
    )
    metadata = datamodule.analysis_metadata()
    assert metadata["component_orders"] == [1, 3]
    assert metadata["optimal_linear_mse"] == pytest.approx(2.0 / 5.0)


def test_filtered_polynomial_validation_is_fixed_and_training_can_be_seeded():
    kwargs = dict(
        polynomial_coefficients=[0.0, 0.0, 0.0, 1.0],
        pole_radius=0.8,
        num_time_steps=12,
        num_val_trajectories=6,
        batch_size=3,
        num_workers=0,
        validation_seed=5,
        training_seed=23,
    )
    first = FilteredPolynomialDataModule(**kwargs)
    second = FilteredPolynomialDataModule(**kwargs)
    first.setup()
    second.setup()
    for loader_name in ("val_dataloader", "train_dataloader"):
        left = next(iter(getattr(first, loader_name)()))
        right = next(iter(getattr(second, loader_name)()))
        for left_tensor, right_tensor in zip(left, right, strict=True):
            torch.testing.assert_close(left_tensor, right_tensor)
    assert first.input_size == first.output_size == 1


def test_filtered_polynomial_online_stream_advances_across_iterators():
    datamodule = FilteredPolynomialDataModule(
        polynomial_coefficients=[0.0, 0.0, 0.0, 1.0],
        pole_radius=0.8,
        num_time_steps=12,
        num_val_trajectories=6,
        batch_size=3,
        num_workers=0,
        training_seed=23,
    )
    datamodule.setup()
    first = next(iter(datamodule.train_dataloader()))
    second = next(iter(datamodule.train_dataloader()))
    assert not torch.equal(first[0], second[0])
