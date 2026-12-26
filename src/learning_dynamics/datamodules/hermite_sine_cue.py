"""Cue-conditioned sine generation at distinct functional orders.

A scalar Gaussian cue is presented only at the first timestep.  Each target
pair is a persistent oscillator whose amplitude is one normalized Hermite
feature of that cue.  The q=1 and q=2 targets therefore have the same complex
temporal poles while only q=1 is accessible to a linear map of the raw cue.
"""

from __future__ import annotations

from collections.abc import Sequence

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, TensorDataset

from .filtered_hermite import _normalize_orders, normalized_hermite


def generate_hermite_sine_cue_trajectories(
    num_trajectories: int,
    num_time_steps: int,
    hermite_orders: Sequence[int] = (1, 2),
    input_feature_orders: Sequence[int] = (1,),
    period: float = 20.0,
    dt: float = 1.0,
    rng=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate impulse cues and Hermite-amplitude sine/cosine targets."""
    if num_trajectories < 0:
        raise ValueError("num_trajectories must be nonnegative")
    if num_time_steps <= 0:
        raise ValueError("num_time_steps must be positive")
    if period <= 0.0:
        raise ValueError("period must be positive")
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    orders = _normalize_orders(hermite_orders)
    input_orders = _normalize_orders(input_feature_orders)
    rng = np.random if rng is None else rng

    cue = rng.standard_normal(num_trajectories).astype(np.float32)
    feature_orders = set(orders) | set(input_orders)
    features = {
        order: normalized_hermite(cue, order).astype(np.float32)
        for order in feature_orders
    }

    inputs = np.zeros(
        (num_trajectories, num_time_steps, len(input_orders)), dtype=np.float32
    )
    inputs[:, 0, :] = np.stack(
        [features[order] for order in input_orders], axis=-1
    )

    phase = 2.0 * np.pi * dt * np.arange(num_time_steps) / period
    base_oscillator = np.stack([np.cos(phase), np.sin(phase)], axis=-1)
    target_pairs = [
        features[order][:, np.newaxis, np.newaxis]
        * base_oscillator[np.newaxis, :, :]
        for order in orders
    ]
    targets = np.concatenate(target_pairs, axis=-1).astype(np.float32)
    states = targets.copy()
    return inputs, targets, states


class HermiteSineCueOnlineDataset(IterableDataset):
    def __init__(
        self,
        hermite_orders: tuple[int, ...],
        input_feature_orders: tuple[int, ...],
        period: float,
        dt: float,
        num_time_steps: int,
        batch_size: int,
    ) -> None:
        self.hermite_orders = hermite_orders
        self.input_feature_orders = input_feature_orders
        self.period = period
        self.dt = dt
        self.num_time_steps = num_time_steps
        self.batch_size = batch_size

    def __iter__(self):
        rng = np.random.RandomState()
        while True:
            inputs, targets, states = generate_hermite_sine_cue_trajectories(
                num_trajectories=self.batch_size,
                num_time_steps=self.num_time_steps,
                hermite_orders=self.hermite_orders,
                input_feature_orders=self.input_feature_orders,
                period=self.period,
                dt=self.dt,
                rng=rng,
            )
            yield (
                torch.from_numpy(inputs),
                torch.from_numpy(states),
                torch.from_numpy(targets),
            )


class HermiteSineCueDataModule(L.LightningDataModule):
    def __init__(
        self,
        hermite_orders: Sequence[int] = (1, 2),
        input_feature_orders: Sequence[int] = (1,),
        period: float = 20.0,
        dt: float = 1.0,
        num_time_steps: int = 60,
        num_val_trajectories: int = 512,
        batch_size: int = 128,
        num_workers: int = 4,
        validation_seed: int = 0,
    ) -> None:
        super().__init__()
        self.hermite_orders = _normalize_orders(hermite_orders)
        self.input_feature_orders = _normalize_orders(input_feature_orders)
        self.period = float(period)
        self.dt = float(dt)
        self.num_time_steps = num_time_steps
        self.num_val_trajectories = num_val_trajectories
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.validation_seed = validation_seed
        print(
            "Hermite sine cue: "
            f"orders={list(self.hermite_orders)}, "
            f"input_orders={list(self.input_feature_orders)}, "
            f"period={period}, T={num_time_steps}"
        )

    def setup(self, stage=None) -> None:
        inputs, targets, states = generate_hermite_sine_cue_trajectories(
            num_trajectories=self.num_val_trajectories,
            num_time_steps=self.num_time_steps,
            hermite_orders=self.hermite_orders,
            input_feature_orders=self.input_feature_orders,
            period=self.period,
            dt=self.dt,
            rng=np.random.RandomState(self.validation_seed),
        )
        self.val_dataset = TensorDataset(
            torch.from_numpy(inputs),
            torch.from_numpy(states),
            torch.from_numpy(targets),
        )
        self.train_dataset = HermiteSineCueOnlineDataset(
            hermite_orders=self.hermite_orders,
            input_feature_orders=self.input_feature_orders,
            period=self.period,
            dt=self.dt,
            num_time_steps=self.num_time_steps,
            batch_size=self.batch_size,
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
        return 2 * len(self.hermite_orders)

    def analysis_metadata(self) -> dict:
        return {
            "hermite_orders": list(self.hermite_orders),
            "input_feature_orders": list(self.input_feature_orders),
            "period": self.period,
            "complex_poles": {
                "real": float(np.cos(2.0 * np.pi * self.dt / self.period)),
                "imaginary_magnitude": float(
                    np.sin(2.0 * np.pi * self.dt / self.period)
                ),
            },
        }
