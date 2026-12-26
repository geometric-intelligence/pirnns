"""Online filtered-polynomial prediction tasks with analytic Hermite structure.

The model receives a scalar standard-normal input and predicts a causal filter of
an ordinary polynomial ``p(x)``.  The task is authored in the monomial basis; its
probabilists' Hermite decomposition is computed only for analysis.  This makes
the cubic task

    p(x) = x**3 = 3 He_1(x) + He_3(x)

a natural test of whether learning passes through the optimal linear projection.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, TensorDataset

from .filtered_hermite import normalized_hermite


def _normalize_polynomial_coefficients(
    coefficients: Sequence[float],
) -> np.ndarray:
    values = np.asarray(coefficients, dtype=np.float64)
    if values.ndim != 1 or not len(values):
        raise ValueError("polynomial_coefficients must be a nonempty 1D sequence")
    if not np.all(np.isfinite(values)):
        raise ValueError("polynomial_coefficients must be finite")
    while len(values) > 1 and values[-1] == 0.0:
        values = values[:-1]
    if not np.any(values):
        raise ValueError("polynomial must not be identically zero")
    return values


def polynomial_hermite_decomposition(
    polynomial_coefficients: Sequence[float],
    *,
    center: bool = True,
    normalize_variance: bool = True,
) -> dict:
    """Express a monomial-basis polynomial in normalized Hermite coordinates.

    Returns coefficients ``b_q`` in ``p(x) = sum_q b_q phi_q(x)`` for
    ``phi_q = He_q / sqrt(q!)`` after optional centering and variance
    normalization under ``X ~ N(0, 1)``.
    """
    polynomial = _normalize_polynomial_coefficients(polynomial_coefficients)
    hermite = np.polynomial.hermite_e.poly2herme(polynomial)
    if center:
        hermite[0] = 0.0
        polynomial = np.polynomial.hermite_e.herme2poly(hermite)

    normalized = np.asarray(
        [coefficient * math.sqrt(math.factorial(order))
         for order, coefficient in enumerate(hermite)],
        dtype=np.float64,
    )
    variance = float(np.sum(normalized[1:] ** 2))
    if variance <= 0.0:
        raise ValueError("centered polynomial must have positive variance")
    scale = math.sqrt(variance) if normalize_variance else 1.0
    polynomial = polynomial / scale
    hermite = hermite / scale
    normalized = normalized / scale
    return {
        "polynomial_coefficients": polynomial,
        "hermite_coefficients": hermite,
        "normalized_hermite_coefficients": normalized,
        "pre_normalization_variance": variance,
        "normalization_scale": scale,
    }


def generate_filtered_polynomial_trajectories(
    num_trajectories: int,
    num_time_steps: int,
    polynomial_coefficients: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
    pole_radius: float = 0.9,
    center_polynomial: bool = True,
    normalize_target_variance: bool = True,
    rng=None,
    input_ar1: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate raw inputs, filtered Hermite contributions, and scalar targets.

    ``components[..., j]`` is the complete filtered contribution of one nonzero
    Hermite order to the target. Summing the component axis reconstructs the
    target up to floating-point precision.
    """
    if num_trajectories < 0 or num_time_steps < 0:
        raise ValueError("trajectory counts and lengths must be nonnegative")
    pole = float(pole_radius)
    if not abs(pole) < 1.0:
        raise ValueError("pole_radius must lie strictly in (-1, 1)")
    rng = np.random if rng is None else rng
    decomposition = polynomial_hermite_decomposition(
        polynomial_coefficients,
        center=center_polynomial,
        normalize_variance=normalize_target_variance,
    )
    normalized_coefficients = decomposition["normalized_hermite_coefficients"]
    component_orders = [
        order
        for order, coefficient in enumerate(normalized_coefficients)
        if abs(coefficient) > 1e-12
    ]

    raw = rng.standard_normal((num_trajectories, num_time_steps)).astype(np.float32)
    if not abs(input_ar1) < 1.0:
        raise ValueError("input_ar1 must lie strictly in (-1, 1)")
    if input_ar1:
        # The first sample already has the stationary marginal variance.
        innovation_std = math.sqrt(1.0 - input_ar1**2)
        for time_index in range(1, num_time_steps):
            raw[:, time_index] = (
                input_ar1 * raw[:, time_index - 1]
                + innovation_std * raw[:, time_index]
            )
    inputs = raw[..., None]
    innovations = np.stack(
        [
            normalized_coefficients[order] * normalized_hermite(raw, order)
            for order in component_orders
        ],
        axis=-1,
    ).astype(np.float32)

    components = np.empty_like(innovations)
    previous = np.zeros((num_trajectories, len(component_orders)), dtype=np.float32)
    innovation_scale = math.sqrt(1.0 - pole**2)
    for time_index in range(num_time_steps):
        previous = pole * previous + innovation_scale * innovations[:, time_index]
        components[:, time_index] = previous
    targets = components.sum(axis=-1, keepdims=True).astype(np.float32)
    return inputs, components, targets


class FilteredPolynomialOnlineDataset(IterableDataset):
    def __init__(
        self,
        *,
        polynomial_coefficients: tuple[float, ...],
        pole_radius: float,
        center_polynomial: bool,
        normalize_target_variance: bool,
        num_time_steps: int,
        batch_size: int,
        training_seed: int | None,
        input_ar1: float = 0.0,
    ) -> None:
        self.polynomial_coefficients = polynomial_coefficients
        self.pole_radius = pole_radius
        self.center_polynomial = center_polynomial
        self.normalize_target_variance = normalize_target_variance
        self.num_time_steps = num_time_steps
        self.batch_size = batch_size
        self.input_ar1 = float(input_ar1)
        self.training_seed = training_seed
        # Keep one persistent generator so a new DataLoader iterator (for
        # example, after a validation epoch) continues the online stream rather
        # than replaying the same seeded batches from the beginning.
        self._rng = np.random.RandomState(self.training_seed)

    def __iter__(self):
        while True:
            arrays = generate_filtered_polynomial_trajectories(
                self.batch_size,
                self.num_time_steps,
                self.polynomial_coefficients,
                self.pole_radius,
                self.center_polynomial,
                self.normalize_target_variance,
                self._rng,
                input_ar1=self.input_ar1,
            )
            yield tuple(torch.from_numpy(array) for array in arrays)


class FilteredPolynomialDataModule(L.LightningDataModule):
    def __init__(
        self,
        polynomial_coefficients: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
        pole_radius: float = 0.9,
        center_polynomial: bool = True,
        normalize_target_variance: bool = True,
        num_time_steps: int = 256,
        num_val_trajectories: int = 512,
        batch_size: int = 128,
        num_workers: int = 4,
        validation_seed: int = 2718,
        training_seed: int | None = None,
        input_ar1: float = 0.0,
    ) -> None:
        super().__init__()
        self.polynomial_coefficients = tuple(
            float(value)
            for value in _normalize_polynomial_coefficients(polynomial_coefficients)
        )
        self.pole_radius = float(pole_radius)
        if not abs(self.pole_radius) < 1.0:
            raise ValueError("pole_radius must lie strictly in (-1, 1)")
        self.center_polynomial = bool(center_polynomial)
        self.normalize_target_variance = bool(normalize_target_variance)
        self.num_time_steps = int(num_time_steps)
        self.num_val_trajectories = int(num_val_trajectories)
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.validation_seed = int(validation_seed)
        self.input_ar1 = float(input_ar1)
        self.training_seed = training_seed
        self.decomposition = polynomial_hermite_decomposition(
            self.polynomial_coefficients,
            center=self.center_polynomial,
            normalize_variance=self.normalize_target_variance,
        )
        self.component_orders = tuple(
            order
            for order, coefficient in enumerate(
                self.decomposition["normalized_hermite_coefficients"]
            )
            if abs(coefficient) > 1e-12
        )

    def setup(self, stage=None) -> None:
        arrays = generate_filtered_polynomial_trajectories(
            self.num_val_trajectories,
            self.num_time_steps,
            self.polynomial_coefficients,
            self.pole_radius,
            self.center_polynomial,
            self.normalize_target_variance,
            np.random.RandomState(self.validation_seed),
            input_ar1=self.input_ar1,
        )
        self.val_dataset = TensorDataset(
            *(torch.from_numpy(array) for array in arrays)
        )
        self.train_dataset = FilteredPolynomialOnlineDataset(
            polynomial_coefficients=self.polynomial_coefficients,
            pole_radius=self.pole_radius,
            center_polynomial=self.center_polynomial,
            normalize_target_variance=self.normalize_target_variance,
            num_time_steps=self.num_time_steps,
            batch_size=self.batch_size,
            training_seed=self.training_seed,
            input_ar1=self.input_ar1,
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.train_dataset, batch_size=None, num_workers=0)

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            shuffle=False,
        )

    @property
    def input_size(self) -> int:
        return 1

    @property
    def output_size(self) -> int:
        return 1

    def analysis_metadata(self) -> dict:
        b = self.decomposition["normalized_hermite_coefficients"]
        component_energy = {
            str(order): float(b[order] ** 2) for order in self.component_orders
        }
        nonlinear_energy = sum(
            value for order, value in component_energy.items() if int(order) != 1
        )
        return {
            "task": "filtered_polynomial",
            "authored_polynomial_coefficients": list(self.polynomial_coefficients),
            "normalized_polynomial_coefficients": self.decomposition[
                "polynomial_coefficients"
            ].tolist(),
            "hermite_coefficients": self.decomposition[
                "hermite_coefficients"
            ].tolist(),
            "normalized_hermite_coefficients": b.tolist(),
            "component_orders": list(self.component_orders),
            "component_energy": component_energy,
            "optimal_linear_mse": float(nonlinear_energy),
            "pole_radius": self.pole_radius,
            "center_polynomial": self.center_polynomial,
            "normalize_target_variance": self.normalize_target_variance,
        }
