"""Context-gated dual-memory task with an exact linear/quadratic split.

Two independent Gaussian memories obey

    m[i,t] = q[i] m[i,t-1] + sqrt(1-q[i]^2) u[i,t].

An observed Markov context c[t] in {-1,+1} selects the target memory:

    y[t] = (m[1,t] + m[2,t])/2 + c[t] (m[1,t] - m[2,t])/2.

The first term is the optimal causal linear predictor from the input history.
The second is an orthogonal quadratic routing term. With stationary unit-
variance memories, each contributes one half of the target variance.
"""

from __future__ import annotations

from collections.abc import Sequence

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, TensorDataset


def _normalize_memory_poles(memory_poles: Sequence[float]) -> tuple[float, float]:
    poles = tuple(float(value) for value in memory_poles)
    if len(poles) != 2:
        raise ValueError("memory_poles must contain exactly two values")
    if any(abs(value) >= 1.0 for value in poles):
        raise ValueError("memory poles must lie strictly inside the unit circle")
    return poles


def _validate_context_correlation(context_correlation: float) -> float:
    value = float(context_correlation)
    if not -1.0 < value < 1.0:
        raise ValueError("context_correlation must lie strictly in (-1, 1)")
    return value


def context_gated_memory_components(
    inputs: np.ndarray,
    memory_poles: Sequence[float],
) -> np.ndarray:
    """Return the exact linear and quadratic target components.

    The result has shape ``[batch, time, 2]``. Component zero is linear in
    the innovation history; component one multiplies that history by context.
    """
    if inputs.ndim != 3 or inputs.shape[-1] != 3:
        raise ValueError("inputs must have shape [batch, time, 3]")
    poles = _normalize_memory_poles(memory_poles)
    batch_size, num_time_steps, _ = inputs.shape
    memories = np.zeros((batch_size, 2), dtype=np.float64)
    components = np.empty((batch_size, num_time_steps, 2), dtype=np.float64)
    innovations = np.asarray(inputs[..., :2], dtype=np.float64)
    context = np.asarray(inputs[..., 2], dtype=np.float64)
    scales = np.sqrt(1.0 - np.asarray(poles) ** 2)
    for time_index in range(num_time_steps):
        memories = np.asarray(poles) * memories + scales * innovations[:, time_index]
        components[:, time_index, 0] = 0.5 * (memories[:, 0] + memories[:, 1])
        components[:, time_index, 1] = (
            0.5 * context[:, time_index] * (memories[:, 0] - memories[:, 1])
        )
    return components.astype(np.float32)


def context_gated_target_autocorrelation(
    lags: np.ndarray | Sequence[int],
    memory_poles: Sequence[float],
    context_correlation: float,
) -> np.ndarray:
    """Stationary target autocorrelation at nonnegative integer lags."""
    poles = _normalize_memory_poles(memory_poles)
    context_pole = _validate_context_correlation(context_correlation)
    lag_array = np.asarray(lags, dtype=int)
    if np.any(lag_array < 0):
        raise ValueError("lags must be nonnegative")
    first = poles[0] ** lag_array
    second = poles[1] ** lag_array
    return 0.25 * (first + second) * (1.0 + context_pole**lag_array)


def generate_context_gated_memory_trajectories(
    num_trajectories: int,
    num_time_steps: int,
    memory_poles: Sequence[float] = (0.9, 0.98),
    context_correlation: float = 0.95,
    rng=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate innovations, observed context, latent states, and targets."""
    if num_trajectories < 0 or num_time_steps < 0:
        raise ValueError("trajectory counts and lengths must be nonnegative")
    poles = _normalize_memory_poles(memory_poles)
    context_pole = _validate_context_correlation(context_correlation)
    rng = np.random if rng is None else rng

    innovations = rng.standard_normal((num_trajectories, num_time_steps, 2))
    context = np.empty((num_trajectories, num_time_steps), dtype=np.float64)
    if num_time_steps:
        context[:, 0] = 2 * rng.randint(0, 2, size=num_trajectories) - 1
        switch_probability = 0.5 * (1.0 - context_pole)
        for time_index in range(1, num_time_steps):
            switches = rng.random(num_trajectories) < switch_probability
            context[:, time_index] = context[:, time_index - 1]
            context[switches, time_index] *= -1.0

    inputs = np.concatenate([innovations, context[..., None]], axis=-1).astype(
        np.float32
    )
    components = context_gated_memory_components(inputs, poles)
    targets = components.sum(axis=-1, keepdims=True).astype(np.float32)

    # Auxiliary state records both memories and the observed context.
    linear = components[..., 0]
    routed = components[..., 1]
    signed_difference = np.divide(
        2.0 * routed,
        context,
        out=np.zeros_like(routed, dtype=np.float64),
        where=context != 0,
    )
    memories = np.stack(
        [linear + 0.5 * signed_difference, linear - 0.5 * signed_difference],
        axis=-1,
    )
    states = np.concatenate([memories, context[..., None]], axis=-1).astype(np.float32)
    return inputs, targets, states


class ContextGatedMemoryOnlineDataset(IterableDataset):
    def __init__(
        self,
        memory_poles: tuple[float, float],
        context_correlation: float,
        num_time_steps: int,
        batch_size: int,
    ) -> None:
        self.memory_poles = memory_poles
        self.context_correlation = context_correlation
        self.num_time_steps = num_time_steps
        self.batch_size = batch_size

    def __iter__(self):
        rng = np.random.RandomState()
        while True:
            inputs, targets, states = generate_context_gated_memory_trajectories(
                num_trajectories=self.batch_size,
                num_time_steps=self.num_time_steps,
                memory_poles=self.memory_poles,
                context_correlation=self.context_correlation,
                rng=rng,
            )
            yield (
                torch.from_numpy(inputs),
                torch.from_numpy(states),
                torch.from_numpy(targets),
            )


class ContextGatedMemoryDataModule(L.LightningDataModule):
    def __init__(
        self,
        memory_poles: Sequence[float] = (0.9, 0.98),
        context_correlation: float = 0.95,
        num_time_steps: int = 300,
        num_val_trajectories: int = 512,
        batch_size: int = 128,
        num_workers: int = 4,
        validation_seed: int = 0,
    ) -> None:
        super().__init__()
        self.memory_poles = _normalize_memory_poles(memory_poles)
        self.context_correlation = _validate_context_correlation(
            context_correlation
        )
        self.num_time_steps = int(num_time_steps)
        self.num_val_trajectories = int(num_val_trajectories)
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.validation_seed = int(validation_seed)
        print(
            "Context-gated memory: "
            f"memory_poles={list(self.memory_poles)}, "
            f"context_pole={self.context_correlation:g}, T={self.num_time_steps}"
        )

    def setup(self, stage=None) -> None:
        inputs, targets, states = generate_context_gated_memory_trajectories(
            num_trajectories=self.num_val_trajectories,
            num_time_steps=self.num_time_steps,
            memory_poles=self.memory_poles,
            context_correlation=self.context_correlation,
            rng=np.random.RandomState(self.validation_seed),
        )
        self.val_dataset = TensorDataset(
            torch.from_numpy(inputs),
            torch.from_numpy(states),
            torch.from_numpy(targets),
        )
        self.train_dataset = ContextGatedMemoryOnlineDataset(
            memory_poles=self.memory_poles,
            context_correlation=self.context_correlation,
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
        return 3

    @property
    def output_size(self) -> int:
        return 1

    def analysis_metadata(self) -> dict:
        target_poles = [
            self.memory_poles[0],
            self.memory_poles[1],
            self.context_correlation * self.memory_poles[0],
            self.context_correlation * self.memory_poles[1],
        ]
        return {
            "memory_poles": list(self.memory_poles),
            "context_correlation": self.context_correlation,
            "target_poles": target_poles,
            "target_mode_weights": [0.25, 0.25, 0.25, 0.25],
            "one_sided_z_transform_residues": [
                0.25 * pole for pole in target_poles
            ],
            "functional_components": [
                {"name": "linear average", "polynomial_order": 1},
                {"name": "contextual routing", "polynomial_order": 2},
            ],
            "linear_r_squared": 0.5,
        }
