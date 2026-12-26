"""Jointly Gaussian process matched to signed flip-flop at second order."""

from __future__ import annotations

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, TensorDataset


def simulate_gaussian_flip_flop_surrogate(
    num_trajectories: int,
    num_time_steps: int,
    n_bits: int,
    p_pulse: float,
    rng=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate the Gaussian process with flip-flop-matched covariance kernels.

    For t>=1, x_t ~ N(0,p) and
        y_t = (1-p)y_{t-1} + x_t + epsilon_t,
        epsilon_t ~ N(0,p(1-p)).
    The t=0 boundary mirrors the signed task's forced initial pulse; scoring
    after burn-in removes this shared finite-trajectory initialization.
    """
    if num_trajectories < 0:
        raise ValueError("num_trajectories must be nonnegative")
    if num_time_steps <= 0:
        raise ValueError("num_time_steps must be positive")
    if n_bits <= 0:
        raise ValueError("n_bits must be positive")
    if not 0.0 < p_pulse <= 1.0:
        raise ValueError("p_pulse must lie in (0, 1]")
    rng = np.random if rng is None else rng

    inputs = np.zeros((num_trajectories, num_time_steps, n_bits), dtype=np.float32)
    states = np.zeros_like(inputs)
    initial = rng.standard_normal((num_trajectories, n_bits)).astype(np.float32)
    inputs[:, 0, :] = initial
    states[:, 0, :] = initial

    q = 1.0 - p_pulse
    input_std = np.sqrt(p_pulse)
    innovation_std = np.sqrt(p_pulse * q)
    for time_index in range(1, num_time_steps):
        current_input = (
            input_std * rng.standard_normal((num_trajectories, n_bits))
        ).astype(np.float32)
        innovation = (
            innovation_std * rng.standard_normal((num_trajectories, n_bits))
        ).astype(np.float32)
        inputs[:, time_index, :] = current_input
        states[:, time_index, :] = (
            q * states[:, time_index - 1, :] + current_input + innovation
        )
    return inputs, states.copy(), states


class GaussianFlipFlopSurrogateOnlineDataset(IterableDataset):
    def __init__(
        self,
        n_bits: int,
        p_pulse: float,
        num_time_steps: int,
        batch_size: int,
    ) -> None:
        self.n_bits = n_bits
        self.p_pulse = p_pulse
        self.num_time_steps = num_time_steps
        self.batch_size = batch_size

    def __iter__(self):
        rng = np.random.RandomState()
        while True:
            inputs, targets, states = simulate_gaussian_flip_flop_surrogate(
                num_trajectories=self.batch_size,
                num_time_steps=self.num_time_steps,
                n_bits=self.n_bits,
                p_pulse=self.p_pulse,
                rng=rng,
            )
            yield (
                torch.from_numpy(inputs),
                torch.from_numpy(states),
                torch.from_numpy(targets),
            )


class GaussianFlipFlopSurrogateDataModule(L.LightningDataModule):
    def __init__(
        self,
        n_bits: int = 1,
        p_pulse: float = 0.1,
        num_time_steps: int = 120,
        num_val_trajectories: int = 512,
        batch_size: int = 128,
        num_workers: int = 4,
        validation_seed: int = 0,
    ) -> None:
        super().__init__()
        self.n_bits = n_bits
        self.p_pulse = float(p_pulse)
        self.num_time_steps = num_time_steps
        self.num_val_trajectories = num_val_trajectories
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.validation_seed = validation_seed

    def setup(self, stage=None) -> None:
        inputs, targets, states = simulate_gaussian_flip_flop_surrogate(
            num_trajectories=self.num_val_trajectories,
            num_time_steps=self.num_time_steps,
            n_bits=self.n_bits,
            p_pulse=self.p_pulse,
            rng=np.random.RandomState(self.validation_seed),
        )
        self.val_dataset = TensorDataset(
            torch.from_numpy(inputs),
            torch.from_numpy(states),
            torch.from_numpy(targets),
        )
        self.train_dataset = GaussianFlipFlopSurrogateOnlineDataset(
            n_bits=self.n_bits,
            p_pulse=self.p_pulse,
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
        return self.n_bits

    @property
    def output_size(self) -> int:
        return self.n_bits

    def analysis_metadata(self) -> dict:
        p = self.p_pulse
        return {
            "process": "jointly_gaussian_flip_flop_surrogate",
            "p_pulse": p,
            "target_pole_radius": 1.0 - p,
            "innovation_variance": p * (1.0 - p),
            "analytic_bayes_r_squared": 1.0 / (2.0 - p),
        }
