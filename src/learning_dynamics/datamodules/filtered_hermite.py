"""Filtered Hermite task for separating temporal and functional structure.

For a scalar standard-normal input, each target channel filters one normalized
probabilists' Hermite feature:

    y_t^(q,r) = r y_(t-1)^(q,r) + sqrt(1-r^2) phi_q(x_t),

where phi_q(x) = He_q(x) / sqrt(q!).  Distinct Hermite orders are orthogonal,
so channels with the same pole have identical autocovariances but live at
different input--target orders.  In particular, q=1 is linearly predictable
from the input history whereas q=2 is orthogonal to every linear filter of it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, TensorDataset


def _normalize_orders(orders: Sequence[int]) -> tuple[int, ...]:
    normalized = tuple(int(order) for order in orders)
    if not normalized or any(order < 1 for order in normalized):
        raise ValueError("hermite_orders must contain positive integers")
    if len(set(normalized)) != len(normalized):
        raise ValueError("hermite_orders must not contain duplicates")
    return normalized


def _normalize_poles(poles: Sequence[float]) -> tuple[float, ...]:
    normalized = tuple(float(pole) for pole in poles)
    if not normalized or any(abs(pole) >= 1.0 for pole in normalized):
        raise ValueError("pole_radii must be nonempty and lie strictly in (-1, 1)")
    if len(set(normalized)) != len(normalized):
        raise ValueError("pole_radii must not contain duplicates")
    return normalized


def normalized_hermite(x: np.ndarray, order: int) -> np.ndarray:
    """Evaluate ``He_order(x) / sqrt(order!)`` using the Hermite recurrence."""
    if order < 0:
        raise ValueError("order must be nonnegative")
    if order == 0:
        return np.ones_like(x)
    previous = np.ones_like(x)
    current = x
    for degree in range(1, order):
        previous, current = current, x * current - degree * previous
    return current / math.sqrt(math.factorial(order))


def filtered_hermite_stationary_covariance(
    hermite_orders: Sequence[int],
    pole_radii: Sequence[float],
) -> np.ndarray:
    """Return the stationary zero-lag covariance in task channel order.

    Channels are ordered with poles outermost and Hermite orders innermost.
    Orthogonal Hermite innovations make different orders uncorrelated.  For
    two channels with the same order and poles ``r`` and ``s``, the covariance
    is

        sqrt((1-r**2) (1-s**2)) / (1-r*s).
    """
    orders = _normalize_orders(hermite_orders)
    poles = _normalize_poles(pole_radii)
    channels = [(pole, order) for pole in poles for order in orders]
    covariance = np.zeros((len(channels), len(channels)), dtype=np.float64)
    for row, (row_pole, row_order) in enumerate(channels):
        for column, (column_pole, column_order) in enumerate(channels):
            if row_order != column_order:
                continue
            covariance[row, column] = math.sqrt(
                (1.0 - row_pole**2) * (1.0 - column_pole**2)
            ) / (1.0 - row_pole * column_pole)
    return covariance


def generate_filtered_hermite_trajectories(
    num_trajectories: int,
    num_time_steps: int,
    hermite_orders: Sequence[int] = (1, 2),
    pole_radii: Sequence[float] = (0.95,),
    input_feature_orders: Sequence[int] = (1,),
    stationary_initialization: bool = False,
    rng=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate input sequences and causally filtered Hermite targets.

    Channels are ordered with poles outermost, then Hermite orders.  With
    ``stationary_initialization=True``, the filter state immediately before
    the first observed input is sampled from the exact joint stationary law.
    This removes the otherwise severe finite-start transient for poles close
    to one while keeping the RNN hidden state itself initialized at zero.
    """
    if num_trajectories < 0:
        raise ValueError("num_trajectories must be nonnegative")
    if num_time_steps < 0:
        raise ValueError("num_time_steps must be nonnegative")
    orders = _normalize_orders(hermite_orders)
    poles = _normalize_poles(pole_radii)
    input_orders = _normalize_orders(input_feature_orders)
    rng = np.random if rng is None else rng

    x = rng.standard_normal((num_trajectories, num_time_steps)).astype(np.float32)
    feature_orders = set(orders) | set(input_orders)
    features = {
        order: normalized_hermite(x, order).astype(np.float32)
        for order in feature_orders
    }
    inputs = np.stack([features[order] for order in input_orders], axis=-1)

    targets = np.empty(
        (num_trajectories, num_time_steps, len(poles) * len(orders)),
        dtype=np.float32,
    )
    previous_by_order: dict[int, np.ndarray] = {}
    if stationary_initialization:
        pole_covariance = np.empty((len(poles), len(poles)), dtype=np.float64)
        for row, row_pole in enumerate(poles):
            for column, column_pole in enumerate(poles):
                pole_covariance[row, column] = math.sqrt(
                    (1.0 - row_pole**2) * (1.0 - column_pole**2)
                ) / (1.0 - row_pole * column_pole)
        # Eigen-factor sampling is robust when nearby poles make the covariance
        # numerically semidefinite in finite precision.
        eigenvalues, eigenvectors = np.linalg.eigh(pole_covariance)
        covariance_factor = eigenvectors @ np.diag(
            np.sqrt(np.clip(eigenvalues, 0.0, None))
        )
        for order in orders:
            standard_normal = rng.standard_normal(
                (num_trajectories, len(poles))
            )
            previous_by_order[order] = (
                standard_normal @ covariance_factor.T
            ).astype(np.float32)
    else:
        for order in orders:
            previous_by_order[order] = np.zeros(
                (num_trajectories, len(poles)), dtype=np.float32
            )

    channel = 0
    for pole_index, pole in enumerate(poles):
        innovation_scale = math.sqrt(1.0 - pole**2)
        for order in orders:
            previous = previous_by_order[order][:, pole_index]
            feature = features[order]
            for time_index in range(num_time_steps):
                previous = pole * previous + innovation_scale * feature[:, time_index]
                targets[:, time_index, channel] = previous
            channel += 1

    states = targets.copy()
    return inputs, targets, states


class FilteredHermiteOnlineDataset(IterableDataset):
    """Yield a fresh batch of filtered-Hermite trajectories each step."""

    def __init__(
        self,
        hermite_orders: tuple[int, ...],
        pole_radii: tuple[float, ...],
        input_feature_orders: tuple[int, ...],
        num_time_steps: int,
        batch_size: int,
        stationary_initialization: bool,
        training_seed: int | None = None,
    ) -> None:
        self.hermite_orders = hermite_orders
        self.pole_radii = pole_radii
        self.input_feature_orders = input_feature_orders
        self.num_time_steps = num_time_steps
        self.batch_size = batch_size
        self.stationary_initialization = stationary_initialization
        self.training_seed = training_seed

    def __iter__(self):
        rng = np.random.RandomState(self.training_seed)
        while True:
            inputs, targets, states = generate_filtered_hermite_trajectories(
                num_trajectories=self.batch_size,
                num_time_steps=self.num_time_steps,
                hermite_orders=self.hermite_orders,
                pole_radii=self.pole_radii,
                input_feature_orders=self.input_feature_orders,
                stationary_initialization=self.stationary_initialization,
                rng=rng,
            )
            yield (
                torch.from_numpy(inputs),
                torch.from_numpy(states),
                torch.from_numpy(targets),
            )


class FilteredHermiteDataModule(L.LightningDataModule):
    def __init__(
        self,
        hermite_orders: Sequence[int] = (1, 2),
        pole_radii: Sequence[float] = (0.95,),
        input_feature_orders: Sequence[int] = (1,),
        num_time_steps: int = 100,
        num_val_trajectories: int = 500,
        batch_size: int = 128,
        num_workers: int = 4,
        validation_seed: int = 0,
        training_seed: int | None = None,
        stationary_initialization: bool = False,
    ) -> None:
        super().__init__()
        self.hermite_orders = _normalize_orders(hermite_orders)
        self.pole_radii = _normalize_poles(pole_radii)
        self.input_feature_orders = _normalize_orders(input_feature_orders)
        self.num_time_steps = num_time_steps
        self.num_val_trajectories = num_val_trajectories
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.validation_seed = validation_seed
        self.training_seed = training_seed
        self.stationary_initialization = bool(stationary_initialization)

        print(
            "Filtered Hermite: "
            f"orders={list(self.hermite_orders)}, "
            f"poles={list(self.pole_radii)}, T={num_time_steps}, "
            f"input_orders={list(self.input_feature_orders)}, "
            f"channels={self.output_size}"
        )

    def setup(self, stage=None) -> None:
        inputs, targets, states = generate_filtered_hermite_trajectories(
            num_trajectories=self.num_val_trajectories,
            num_time_steps=self.num_time_steps,
            hermite_orders=self.hermite_orders,
            pole_radii=self.pole_radii,
            input_feature_orders=self.input_feature_orders,
            stationary_initialization=self.stationary_initialization,
            rng=np.random.RandomState(self.validation_seed),
        )
        self.val_dataset = TensorDataset(
            torch.from_numpy(inputs),
            torch.from_numpy(states),
            torch.from_numpy(targets),
        )
        self.train_dataset = FilteredHermiteOnlineDataset(
            hermite_orders=self.hermite_orders,
            pole_radii=self.pole_radii,
            input_feature_orders=self.input_feature_orders,
            num_time_steps=self.num_time_steps,
            batch_size=self.batch_size,
            stationary_initialization=self.stationary_initialization,
            training_seed=self.training_seed,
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
        return len(self.input_feature_orders)

    @property
    def output_size(self) -> int:
        return len(self.hermite_orders) * len(self.pole_radii)

    def analysis_metadata(self) -> dict:
        channels = []
        for pole in self.pole_radii:
            for order in self.hermite_orders:
                channels.append({"hermite_order": order, "pole_radius": pole})
        return {
            "channel_order": channels,
            "input_feature_orders": list(self.input_feature_orders),
            "stationary_initialization": self.stationary_initialization,
            "stationary_covariance": filtered_hermite_stationary_covariance(
                self.hermite_orders, self.pole_radii
            ).tolist(),
        }
