"""Input-driven damped resonator bank with an analytic linear predictor."""

from __future__ import annotations

import math
from collections.abc import Sequence

import lightning as L
import numpy as np
import torch
from scipy.linalg import solve_discrete_lyapunov
from torch.utils.data import DataLoader, IterableDataset, TensorDataset


def resonator_systems(
    radii: Sequence[float], frequencies: Sequence[float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radii = np.asarray(radii, dtype=np.float64)
    frequencies = np.asarray(frequencies, dtype=np.float64)
    if radii.ndim != 1 or not len(radii) or len(radii) != len(frequencies):
        raise ValueError("radii and frequencies must be nonempty and equally sized")
    if np.any(np.abs(radii) >= 1.0) or np.any(radii <= 0.0):
        raise ValueError("radii must lie strictly in (0, 1)")
    if not np.all(np.isfinite(frequencies)):
        raise ValueError("frequencies must be finite")

    matrices = []
    drives = []
    readouts = []
    base_drive = np.asarray([1.0, 0.0], dtype=np.float64)
    base_readout = np.asarray([1.0, 0.0], dtype=np.float64)
    for radius, frequency in zip(radii, frequencies, strict=True):
        rotation = np.asarray(
            [
                [math.cos(frequency), -math.sin(frequency)],
                [math.sin(frequency), math.cos(frequency)],
            ],
            dtype=np.float64,
        )
        transition = radius * rotation
        covariance = solve_discrete_lyapunov(
            transition, np.outer(base_drive, base_drive)
        )
        output_variance = float(base_readout @ covariance @ base_readout)
        readout = base_readout / math.sqrt(output_variance)
        matrices.append(transition)
        drives.append(base_drive.copy())
        readouts.append(readout)
    return np.stack(matrices), np.stack(drives), np.stack(readouts)


def generate_driven_resonator_trajectories(
    num_trajectories: int,
    num_time_steps: int,
    radii: Sequence[float] = (0.75, 0.88, 0.96),
    frequencies: Sequence[float] = (math.pi / 12, math.pi / 6, math.pi / 3),
    input_std: float = 1.0,
    observation_noise_std: float = 0.0,
    rng=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate trajectories using the same current-input timing as the RNN.

    The latent update is ``s_t = A s_{t-1} + b x_t`` and the target is
    ``y_t = c^T s_t``. Consequently the target Markov coefficients are
    ``H_k = c^T A^k b`` for ``k >= 0``.
    """
    if num_trajectories < 0 or num_time_steps < 0:
        raise ValueError("trajectory counts and lengths must be nonnegative")
    if input_std <= 0.0 or observation_noise_std < 0.0:
        raise ValueError("input_std must be positive and noise nonnegative")
    transitions, drives, readouts = resonator_systems(radii, frequencies)
    rng = np.random if rng is None else rng
    scalar_inputs = (
        input_std * rng.standard_normal((num_trajectories, num_time_steps))
    ).astype(np.float32)
    inputs = scalar_inputs[..., None]
    states = np.zeros(
        (num_trajectories, len(transitions), 2), dtype=np.float64
    )
    state_history = np.empty(
        (num_trajectories, num_time_steps, len(transitions) * 2),
        dtype=np.float32,
    )
    targets = np.empty(
        (num_trajectories, num_time_steps, len(transitions)), dtype=np.float32
    )
    for time_index in range(num_time_steps):
        drive = scalar_inputs[:, time_index].astype(np.float64)
        states = np.einsum("mij,bmj->bmi", transitions, states)
        states += drive[:, None, None] * drives[None, :, :]
        state_history[:, time_index] = states.reshape(num_trajectories, -1)
        targets[:, time_index] = np.einsum("bmi,mi->bm", states, readouts)
    if observation_noise_std:
        targets += (
            observation_noise_std * rng.standard_normal(targets.shape)
        ).astype(np.float32)
    return inputs, state_history, targets


class DrivenResonatorOnlineDataset(IterableDataset):
    def __init__(
        self,
        *,
        radii: tuple[float, ...],
        frequencies: tuple[float, ...],
        input_std: float,
        observation_noise_std: float,
        num_time_steps: int,
        batch_size: int,
        training_seed: int | None,
    ) -> None:
        self.radii = radii
        self.frequencies = frequencies
        self.input_std = input_std
        self.observation_noise_std = observation_noise_std
        self.num_time_steps = num_time_steps
        self.batch_size = batch_size
        self.training_seed = training_seed

    def __iter__(self):
        rng = np.random.RandomState(self.training_seed)
        while True:
            arrays = generate_driven_resonator_trajectories(
                self.batch_size,
                self.num_time_steps,
                self.radii,
                self.frequencies,
                self.input_std,
                self.observation_noise_std,
                rng,
            )
            yield tuple(torch.from_numpy(array) for array in arrays)


class DrivenResonatorDataModule(L.LightningDataModule):
    def __init__(
        self,
        radii: Sequence[float] = (0.75, 0.88, 0.96),
        frequencies: Sequence[float] = (
            math.pi / 12,
            math.pi / 6,
            math.pi / 3,
        ),
        input_std: float = 1.0,
        observation_noise_std: float = 0.0,
        num_time_steps: int = 256,
        num_val_trajectories: int = 512,
        batch_size: int = 128,
        num_workers: int = 4,
        validation_seed: int = 31415,
        training_seed: int | None = None,
    ) -> None:
        super().__init__()
        self.radii = tuple(float(value) for value in radii)
        self.frequencies = tuple(float(value) for value in frequencies)
        resonator_systems(self.radii, self.frequencies)
        self.input_std = float(input_std)
        self.observation_noise_std = float(observation_noise_std)
        self.num_time_steps = int(num_time_steps)
        self.num_val_trajectories = int(num_val_trajectories)
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.validation_seed = int(validation_seed)
        self.training_seed = training_seed

    def setup(self, stage=None) -> None:
        arrays = generate_driven_resonator_trajectories(
            self.num_val_trajectories,
            self.num_time_steps,
            self.radii,
            self.frequencies,
            self.input_std,
            self.observation_noise_std,
            np.random.RandomState(self.validation_seed),
        )
        self.val_dataset = TensorDataset(
            *(torch.from_numpy(array) for array in arrays)
        )
        self.train_dataset = DrivenResonatorOnlineDataset(
            radii=self.radii,
            frequencies=self.frequencies,
            input_std=self.input_std,
            observation_noise_std=self.observation_noise_std,
            num_time_steps=self.num_time_steps,
            batch_size=self.batch_size,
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
        return 1

    @property
    def output_size(self) -> int:
        return len(self.radii)

    def analysis_metadata(self, impulse_horizon: int = 256) -> dict:
        transitions, drives, readouts = resonator_systems(
            self.radii, self.frequencies
        )
        markov = np.empty((impulse_horizon, self.output_size), dtype=np.float64)
        states = drives.copy()
        for lag in range(impulse_horizon):
            markov[lag] = np.einsum("mi,mi->m", states, readouts)
            states = np.einsum("mij,mj->mi", transitions, states)
        return {
            "task": "driven_resonator",
            "state_output_timing": "s_t=A s_{t-1}+b x_t; y_t=c^T s_t",
            "radii": list(self.radii),
            "frequencies": list(self.frequencies),
            "target_poles": [
                {
                    "real": float(radius * math.cos(frequency)),
                    "imag_abs": float(radius * abs(math.sin(frequency))),
                }
                for radius, frequency in zip(
                    self.radii, self.frequencies, strict=True
                )
            ],
            "transitions": transitions.tolist(),
            "drives": drives.tolist(),
            "readouts": readouts.tolist(),
            "markov_parameters": markov.tolist(),
            "input_std": self.input_std,
            "observation_noise_std": self.observation_noise_std,
        }
