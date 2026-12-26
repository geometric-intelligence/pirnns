"""Categorical multiscale hidden-Markov next-token prediction.

Each latent component is an independent persistent binary state observed
through its own binary symmetric channel.  The observed bit vector is encoded
as a single categorical token, so a model sees token IDs and is trained with
ordinary next-token cross entropy.  Because the latent components and
observation channels factorize, the exact Bayesian next-token distribution and
its per-component entropy can be evaluated cheaply.

The data module supports both an online stream and a finite, reproducible
training set.  The latter is the important mode for data-scaling experiments:
``num_train_tokens`` is the number of distinct next-token targets available to
the learner, while optimization epochs can be varied independently.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, TensorDataset

from .multiscale_hmm import _normalize_timescales, timescale_to_pole


def _normalize_probabilities(
    probabilities: float | Iterable[float], n_components: int
) -> list[float]:
    if isinstance(probabilities, (int, float)):
        values = [float(probabilities)] * n_components
    else:
        values = [float(value) for value in probabilities]
    if len(values) != n_components:
        raise ValueError(
            f"len(observation_flip_probabilities)={len(values)} does not "
            f"match n_components={n_components}"
        )
    if any(value < 0.0 or value > 0.5 for value in values):
        raise ValueError("observation flip probabilities must lie in [0, 0.5]")
    return values


def signs_to_token_ids(signs: np.ndarray) -> np.ndarray:
    """Encode trailing -1/+1 components as little-endian token IDs."""
    signs = np.asarray(signs)
    if signs.ndim < 1 or signs.shape[-1] == 0:
        raise ValueError("signs must have a nonempty component dimension")
    if signs.shape[-1] > 62:
        raise ValueError("at most 62 components can be packed into int64 tokens")
    positive = signs > 0
    powers = np.left_shift(np.int64(1), np.arange(signs.shape[-1], dtype=np.int64))
    return np.sum(positive.astype(np.int64) * powers, axis=-1, dtype=np.int64)


def token_ids_to_bits(token_ids: np.ndarray, n_components: int) -> np.ndarray:
    """Decode token IDs into trailing little-endian zero/one bits."""
    if n_components <= 0 or n_components > 62:
        raise ValueError("n_components must lie in [1, 62]")
    token_ids = np.asarray(token_ids, dtype=np.int64)
    shifts = np.arange(n_components, dtype=np.int64)
    return ((token_ids[..., None] >> shifts) & 1).astype(np.float32)


def evaluate_bayes_cross_entropy_on_sequences(
    input_tokens: np.ndarray,
    target_tokens: np.ndarray,
    timescales: Iterable[float],
    observation_flip_probabilities: float | Iterable[float],
) -> np.ndarray:
    """Evaluate exact-filter NLL on a fixed validation sample.

    The result has shape ``[T, K]`` and averages only over trajectories.  Using
    the identical realized targets as the neural validation loss removes most
    of the otherwise avoidable Monte Carlo mismatch in excess-loss estimates.
    """
    input_tokens = np.asarray(input_tokens, dtype=np.int64)
    target_tokens = np.asarray(target_tokens, dtype=np.int64)
    if input_tokens.ndim != 2 or input_tokens.shape != target_tokens.shape:
        raise ValueError("input and target tokens must be aligned [B, T] arrays")
    tau = np.asarray(list(timescales), dtype=np.float64)
    epsilon = np.asarray(
        _normalize_probabilities(observation_flip_probabilities, int(tau.size)),
        dtype=np.float64,
    )
    rho = np.exp(-1.0 / tau)
    reliability = 1.0 - 2.0 * epsilon
    input_bits = token_ids_to_bits(input_tokens, int(tau.size))
    target_bits = token_ids_to_bits(target_tokens, int(tau.size))
    posterior = np.full((input_tokens.shape[0], tau.size), 0.5, dtype=np.float64)
    losses = np.empty((input_tokens.shape[1], tau.size), dtype=np.float64)

    for time_index in range(input_tokens.shape[1]):
        prior = (
            posterior
            if time_index == 0
            else rho[None, :] * posterior + 0.5 * (1.0 - rho)[None, :]
        )
        observation_positive = input_bits[:, time_index, :] > 0.5
        likelihood_plus = np.where(
            observation_positive, 1.0 - epsilon[None, :], epsilon[None, :]
        )
        likelihood_minus = np.where(
            observation_positive, epsilon[None, :], 1.0 - epsilon[None, :]
        )
        denominator = (
            prior * likelihood_plus + (1.0 - prior) * likelihood_minus
        )
        posterior = np.divide(
            prior * likelihood_plus,
            denominator,
            out=np.full_like(prior, 0.5),
            where=denominator > 0.0,
        )
        next_latent_probability = (
            rho[None, :] * posterior + 0.5 * (1.0 - rho)[None, :]
        )
        probability = np.clip(
            epsilon[None, :] + reliability[None, :] * next_latent_probability,
            1e-12,
            1.0 - 1e-12,
        )
        positive_target = target_bits[:, time_index, :] > 0.5
        losses[time_index] = -np.where(
            positive_target, np.log(probability), np.log1p(-probability)
        ).mean(axis=0)
    return losses


def generate_categorical_hmm_sequences(
    num_trajectories: int,
    num_time_steps: int,
    timescales: Iterable[float],
    observation_flip_probabilities: float | Iterable[float] = 0.15,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate categorical input tokens and next-token targets.

    Returns:
        inputs: observed token IDs at time ``t``, shape ``[B, T]``.
        latent_targets: latent signs at ``t + 1``, shape ``[B, T, K]``.
        targets: observed token IDs at ``t + 1``, shape ``[B, T]``.
    """
    if num_trajectories <= 0 or num_time_steps <= 0:
        raise ValueError("num_trajectories and num_time_steps must be positive")
    tau = np.asarray(list(timescales), dtype=np.float64)
    if tau.ndim != 1 or tau.size == 0 or np.any(tau <= 0.0):
        raise ValueError("timescales must be a non-empty sequence of positives")
    epsilon = np.asarray(
        _normalize_probabilities(observation_flip_probabilities, int(tau.size)),
        dtype=np.float64,
    )
    if rng is None:
        rng = np.random.default_rng()

    batch_size = int(num_trajectories)
    sequence_length = int(num_time_steps) + 1
    n_components = int(tau.size)
    resample_probability = 1.0 - np.exp(-1.0 / tau)

    latent = np.empty(
        (batch_size, sequence_length, n_components), dtype=np.float32
    )
    latent[:, 0, :] = rng.choice(
        np.asarray([-1.0, 1.0], dtype=np.float32),
        size=(batch_size, n_components),
    )
    for time_index in range(1, sequence_length):
        previous = latent[:, time_index - 1, :]
        resample = rng.random((batch_size, n_components)) < resample_probability
        fresh_signs = rng.choice(
            np.asarray([-1.0, 1.0], dtype=np.float32),
            size=(batch_size, n_components),
        )
        latent[:, time_index, :] = np.where(resample, fresh_signs, previous)

    flips = rng.random(latent.shape) < epsilon[None, None, :]
    observations = latent * np.where(flips, -1.0, 1.0)
    tokens = signs_to_token_ids(observations)
    return tokens[:, :-1], latent[:, 1:, :], tokens[:, 1:]


@lru_cache(maxsize=128)
def estimate_bayes_entropy_curve(
    timescales: tuple[float, ...],
    observation_flip_probabilities: tuple[float, ...],
    *,
    max_context_length: int,
    n_trajectories: int = 8192,
    seed: int = 0,
) -> np.ndarray:
    """Estimate exact-filter conditional entropies ``H_n`` by Monte Carlo.

    Filtering and predictive probabilities are exact.  Monte Carlo is used
    only for the expectation over finite observation histories.  The returned
    array has shape ``[max_context_length, n_components]`` and is measured in
    nats.
    """
    if max_context_length <= 0 or n_trajectories <= 0:
        raise ValueError("reference dimensions must be positive")
    tau = np.asarray(timescales, dtype=np.float64)
    epsilon = np.asarray(observation_flip_probabilities, dtype=np.float64)
    if tau.ndim != 1 or tau.size == 0 or tau.shape != epsilon.shape:
        raise ValueError("timescales and probabilities must be aligned vectors")

    rho = np.exp(-1.0 / tau)
    reliability = 1.0 - 2.0 * epsilon
    rng = np.random.default_rng(seed)
    latent = rng.choice(
        np.asarray([-1.0, 1.0]), size=(n_trajectories, tau.size)
    )
    posterior = np.full((n_trajectories, tau.size), 0.5, dtype=np.float64)
    entropies = np.empty((max_context_length, tau.size), dtype=np.float64)

    for context_index in range(max_context_length):
        if context_index == 0:
            prior = posterior
        else:
            resample = rng.random(latent.shape) < (1.0 - rho)[None, :]
            fresh = rng.choice(np.asarray([-1.0, 1.0]), size=latent.shape)
            latent = np.where(resample, fresh, latent)
            prior = rho[None, :] * posterior + 0.5 * (1.0 - rho)[None, :]

        flips = rng.random(latent.shape) < epsilon[None, :]
        observation = latent * np.where(flips, -1.0, 1.0)
        likelihood_plus = np.where(
            observation > 0.0, 1.0 - epsilon[None, :], epsilon[None, :]
        )
        likelihood_minus = np.where(
            observation > 0.0, epsilon[None, :], 1.0 - epsilon[None, :]
        )
        denominator = (
            prior * likelihood_plus + (1.0 - prior) * likelihood_minus
        )
        posterior = np.divide(
            prior * likelihood_plus,
            denominator,
            out=np.full_like(prior, 0.5),
            where=denominator > 0.0,
        )

        next_latent_probability = (
            rho[None, :] * posterior + 0.5 * (1.0 - rho)[None, :]
        )
        next_observation_probability = (
            epsilon[None, :] + reliability[None, :] * next_latent_probability
        )
        probability = np.clip(next_observation_probability, 1e-12, 1.0 - 1e-12)
        conditional_entropy = -(
            probability * np.log(probability)
            + (1.0 - probability) * np.log1p(-probability)
        )
        entropies[context_index] = conditional_entropy.mean(axis=0)

    return entropies


def _power_law_fit(x: np.ndarray, y: np.ndarray) -> dict[str, float | int | None]:
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    if int(mask.sum()) < 3:
        return {"exponent": None, "intercept": None, "r_squared": None, "n": 0}
    log_x = np.log(x[mask])
    log_y = np.log(y[mask])
    slope, intercept = np.polyfit(log_x, log_y, 1)
    fitted = slope * log_x + intercept
    denominator = np.sum((log_y - log_y.mean()) ** 2)
    r_squared = 1.0 - np.sum((log_y - fitted) ** 2) / denominator
    return {
        "exponent": float(-slope),
        "intercept": float(intercept),
        "r_squared": float(r_squared),
        "n": int(mask.sum()),
    }


class CategoricalHMMOnlineDataset(IterableDataset):
    """Yield fresh categorical HMM batches forever."""

    def __init__(
        self,
        *,
        num_time_steps: int,
        batch_size: int,
        timescales: list[float],
        observation_flip_probabilities: list[float],
        seed: int,
    ) -> None:
        self.num_time_steps = int(num_time_steps)
        self.batch_size = int(batch_size)
        self.timescales = list(timescales)
        self.observation_flip_probabilities = list(
            observation_flip_probabilities
        )
        self.seed = int(seed)
        self._iterator_count = 0

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        worker_offset = 0 if worker is None else worker.id
        iterator_seed = self.seed + worker_offset + 1_000_003 * self._iterator_count
        self._iterator_count += 1
        rng = np.random.default_rng(iterator_seed)
        while True:
            arrays = generate_categorical_hmm_sequences(
                num_trajectories=self.batch_size,
                num_time_steps=self.num_time_steps,
                timescales=self.timescales,
                observation_flip_probabilities=self.observation_flip_probabilities,
                rng=rng,
            )
            yield tuple(torch.from_numpy(array) for array in arrays)


class CategoricalMultiscaleHMMDataModule(L.LightningDataModule):
    """Finite- or infinite-data categorical HMM language task."""

    def __init__(
        self,
        n_components: int = 3,
        timescales: float | list[float] = (8.0, 32.0, 128.0),
        observation_flip_probabilities: float | list[float] = 0.15,
        num_time_steps: int = 128,
        num_train_tokens: int | None = None,
        nested_pool_num_tokens: int | None = None,
        num_val_trajectories: int = 1024,
        batch_size: int = 64,
        num_workers: int = 0,
        seed: int = 0,
        validation_seed: int = 1,
        prediction_mode: str = "all",
        bayes_reference_context_length: int | None = None,
        bayes_reference_trajectories: int = 8192,
        statistic_fit_min_lag: int = 2,
        statistic_fit_max_lag: int | None = None,
        entropy_fit_min_context: int | None = None,
        entropy_fit_max_context: int | None = None,
    ) -> None:
        super().__init__()
        self.n_components = int(n_components)
        if self.n_components <= 0 or self.n_components > 16:
            raise ValueError("n_components must lie in [1, 16]")
        self.timescales = _normalize_timescales(timescales, self.n_components)
        self.observation_flip_probabilities = _normalize_probabilities(
            observation_flip_probabilities, self.n_components
        )
        self.num_time_steps = int(num_time_steps)
        self.num_train_tokens = (
            None if num_train_tokens is None else int(num_train_tokens)
        )
        self.nested_pool_num_tokens = (
            self.num_train_tokens
            if nested_pool_num_tokens is None
            else int(nested_pool_num_tokens)
        )
        self.num_val_trajectories = int(num_val_trajectories)
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.seed = int(seed)
        self.validation_seed = int(validation_seed)
        if prediction_mode not in {"all", "last"}:
            raise ValueError("prediction_mode must be 'all' or 'last'")
        self.prediction_mode = prediction_mode
        self.bayes_reference_context_length = int(
            bayes_reference_context_length
            or max(512, 4 * self.num_time_steps)
        )
        self.bayes_reference_trajectories = int(bayes_reference_trajectories)
        self.statistic_fit_min_lag = int(statistic_fit_min_lag)
        self.statistic_fit_max_lag = int(
            statistic_fit_max_lag or max(4, self.num_time_steps // 2)
        )
        self.entropy_fit_min_context = int(
            entropy_fit_min_context or self.statistic_fit_min_lag
        )
        self.entropy_fit_max_context = int(
            entropy_fit_max_context
            or min(
                self.statistic_fit_max_lag,
                max(8, self.num_time_steps // 4),
            )
        )

        if self.num_time_steps <= 0:
            raise ValueError("num_time_steps must be positive")
        for name, value in (
            ("num_train_tokens", self.num_train_tokens),
            ("nested_pool_num_tokens", self.nested_pool_num_tokens),
        ):
            if value is not None and (
                value <= 0 or value % self.num_time_steps != 0
            ):
                raise ValueError(
                    f"{name} must be a positive multiple of num_time_steps"
                )
        if (
            self.num_train_tokens is not None
            and self.nested_pool_num_tokens is not None
            and self.nested_pool_num_tokens < self.num_train_tokens
        ):
            raise ValueError("nested_pool_num_tokens cannot be smaller than the dataset")

    def setup(self, stage=None) -> None:
        validation_arrays = generate_categorical_hmm_sequences(
            num_trajectories=self.num_val_trajectories,
            num_time_steps=self.num_time_steps,
            timescales=self.timescales,
            observation_flip_probabilities=self.observation_flip_probabilities,
            rng=np.random.default_rng(self.validation_seed),
        )
        self.val_dataset = TensorDataset(
            *(torch.from_numpy(array) for array in validation_arrays)
        )

        if self.num_train_tokens is None:
            self.train_dataset = CategoricalHMMOnlineDataset(
                num_time_steps=self.num_time_steps,
                batch_size=self.batch_size,
                timescales=self.timescales,
                observation_flip_probabilities=self.observation_flip_probabilities,
                seed=self.seed,
            )
            self._finite_training = False
            return

        pool_tokens = int(self.nested_pool_num_tokens or self.num_train_tokens)
        pool_trajectories = pool_tokens // self.num_time_steps
        train_trajectories = self.num_train_tokens // self.num_time_steps
        pool_arrays = generate_categorical_hmm_sequences(
            num_trajectories=pool_trajectories,
            num_time_steps=self.num_time_steps,
            timescales=self.timescales,
            observation_flip_probabilities=self.observation_flip_probabilities,
            rng=np.random.default_rng(self.seed),
        )
        self.train_dataset = TensorDataset(
            *(torch.from_numpy(array[:train_trajectories]) for array in pool_arrays)
        )
        self._finite_training = True

    def train_dataloader(self) -> DataLoader:
        if not self._finite_training:
            return DataLoader(self.train_dataset, batch_size=None, num_workers=0)
        generator = torch.Generator().manual_seed(self.seed + 17)
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )

    @property
    def vocabulary_size(self) -> int:
        return 2**self.n_components

    @property
    def input_size(self) -> int:
        return self.vocabulary_size

    @property
    def output_size(self) -> int:
        return self.vocabulary_size

    def analysis_metadata(self) -> dict:
        reference_length = max(
            self.num_time_steps, self.bayes_reference_context_length
        )
        entropy_curve = estimate_bayes_entropy_curve(
            tuple(self.timescales),
            tuple(self.observation_flip_probabilities),
            max_context_length=reference_length,
            n_trajectories=self.bayes_reference_trajectories,
            seed=self.validation_seed + 10_000,
        )
        tail_length = min(64, max(8, reference_length // 8))
        entropy_rate_per_component = entropy_curve[-tail_length:].mean(axis=0)
        finite_curve = entropy_curve[: self.num_time_steps]
        if hasattr(self, "val_dataset"):
            validation_inputs, _validation_latents, validation_targets = (
                tensor.numpy() for tensor in self.val_dataset.tensors
            )
        else:
            (
                validation_inputs,
                _validation_latents,
                validation_targets,
            ) = generate_categorical_hmm_sequences(
                num_trajectories=self.num_val_trajectories,
                num_time_steps=self.num_time_steps,
                timescales=self.timescales,
                observation_flip_probabilities=(
                    self.observation_flip_probabilities
                ),
                rng=np.random.default_rng(self.validation_seed),
            )
        validation_bayes_losses = evaluate_bayes_cross_entropy_on_sequences(
            validation_inputs,
            validation_targets,
            self.timescales,
            self.observation_flip_probabilities,
        )
        if self.prediction_mode == "all":
            reference_per_component = validation_bayes_losses.mean(axis=0)
            population_reference_per_component = finite_curve.mean(axis=0)
        else:
            reference_per_component = validation_bayes_losses[-1]
            population_reference_per_component = finite_curve[-1]

        fit_min = max(1, self.statistic_fit_min_lag)
        fit_max = min(self.statistic_fit_max_lag, self.num_time_steps)
        fit_lags = np.arange(fit_min, fit_max + 1, dtype=np.float64)

        rho = np.exp(-1.0 / np.asarray(self.timescales, dtype=np.float64))
        reliability = 1.0 - 2.0 * np.asarray(
            self.observation_flip_probabilities, dtype=np.float64
        )
        amplitudes = reliability**2
        correlations = amplitudes[:, None] * rho[:, None] ** fit_lags[None, :]
        covariance_operator_proxy = correlations.max(axis=0) / self.vocabulary_size
        beta_fit = _power_law_fit(fit_lags, covariance_operator_proxy)

        joint_entropy_curve = finite_curve.sum(axis=1)
        entropy_rate = float(entropy_rate_per_component.sum())
        entropy_fit_min = max(1, self.entropy_fit_min_context)
        entropy_fit_max = min(
            self.entropy_fit_max_context, self.num_time_steps
        )
        entropy_fit_contexts = np.arange(
            entropy_fit_min, entropy_fit_max + 1, dtype=np.float64
        )
        gamma_fit = _power_law_fit(
            entropy_fit_contexts,
            joint_entropy_curve[
                entropy_fit_min - 1 : entropy_fit_max
            ] - entropy_rate,
        )
        beta = beta_fit["exponent"]
        gamma = gamma_fit["exponent"]
        predicted_alpha = (
            None
            if beta is None or gamma is None or beta <= 0.0
            else float(gamma / (2.0 * beta))
        )

        characteristic_lags = np.maximum(
            1, np.rint(np.asarray(self.timescales)).astype(int)
        )
        characteristic_signals = (
            amplitudes * rho**characteristic_lags / self.vocabulary_size
        )
        threshold_proxies = 1.0 / np.maximum(characteristic_signals, 1e-15) ** 2

        return {
            "task": "categorical_multiscale_hmm",
            "description": "factorial noisy-state categorical next-token prediction",
            "n_components": self.n_components,
            "vocabulary_size": self.vocabulary_size,
            "component_names": [f"tau_{value:g}" for value in self.timescales],
            "component_groups": [[index] for index in range(self.n_components)],
            "timescales": self.timescales,
            "task_poles_z": [timescale_to_pole(value) for value in self.timescales],
            "observation_flip_probabilities": self.observation_flip_probabilities,
            "correlation_amplitudes": amplitudes.tolist(),
            "context_length": self.num_time_steps,
            "prediction_mode": self.prediction_mode,
            "num_train_tokens": self.num_train_tokens,
            "num_train_trajectories": (
                None
                if self.num_train_tokens is None
                else self.num_train_tokens // self.num_time_steps
            ),
            "nested_pool_num_tokens": self.nested_pool_num_tokens,
            "bayes_reference_loss": float(reference_per_component.sum()),
            "bayes_reference_losses_per_component": reference_per_component.tolist(),
            "population_bayes_reference_loss": float(
                population_reference_per_component.sum()
            ),
            "population_bayes_reference_losses_per_component": (
                population_reference_per_component.tolist()
            ),
            "bayes_final_position_loss": float(finite_curve[-1].sum()),
            "bayes_entropy_rate": entropy_rate,
            "bayes_entropy_rates_per_component": entropy_rate_per_component.tolist(),
            "bayes_joint_entropy_curve": joint_entropy_curve.tolist(),
            "bayes_entropy_curves_per_component": finite_curve.T.tolist(),
            "statistic_fit_lags": fit_lags.astype(int).tolist(),
            "covariance_operator_proxy": covariance_operator_proxy.tolist(),
            "entropy_fit_contexts": entropy_fit_contexts.astype(int).tolist(),
            "beta_fit": beta_fit,
            "gamma_fit": gamma_fit,
            "predicted_data_scaling_exponent": predicted_alpha,
            "characteristic_signal_strengths": characteristic_signals.tolist(),
            "detectability_token_threshold_proxies": threshold_proxies.tolist(),
            "bayes_reference_method": (
                "exact binary filtering with Monte Carlo expectation over histories"
            ),
            "bayes_reference_trajectories": self.bayes_reference_trajectories,
        }
