import numpy as np

from learning_dynamics.datamodules import DrivenResonatorDataModule
from learning_dynamics.datamodules.driven_resonator import (
    generate_driven_resonator_trajectories,
    resonator_systems,
)


def test_impulse_response_matches_analytic_markov_parameters():
    radii = [0.8, 0.95]
    frequencies = [0.2, 0.7]
    transitions, drives, readouts = resonator_systems(radii, frequencies)
    rng = np.random.RandomState(7)
    inputs, _, targets = generate_driven_resonator_trajectories(
        1, 24, radii, frequencies, rng=rng
    )
    # Regenerate with a deterministic impulse by recovering linear responses
    # directly from the analytic state-space system.
    impulse = np.empty((24, 2))
    states = drives.copy()
    for lag in range(24):
        impulse[lag] = np.einsum("mi,mi->m", states, readouts)
        states = np.einsum("mij,mj->mi", transitions, states)
    reconstructed = np.zeros_like(targets[0], dtype=np.float64)
    for time_index in range(24):
        for lag in range(time_index + 1):
            reconstructed[time_index] += inputs[0, time_index - lag, 0] * impulse[lag]
    np.testing.assert_allclose(targets[0], reconstructed, rtol=2e-6, atol=2e-6)


def test_each_resonator_is_scaled_to_unit_stationary_variance():
    _, _, targets = generate_driven_resonator_trajectories(
        20_000, 100, rng=np.random.RandomState(13)
    )
    variances = targets[:, 60:].reshape(-1, targets.shape[-1]).var(axis=0)
    np.testing.assert_allclose(variances, np.ones(3), atol=0.035)


def test_driven_resonator_datamodule_dimensions_and_metadata():
    datamodule = DrivenResonatorDataModule(
        radii=[0.8, 0.9],
        frequencies=[0.2, 0.7],
        num_time_steps=10,
        num_val_trajectories=6,
        batch_size=3,
        num_workers=0,
    )
    datamodule.setup()
    inputs, states, targets = next(iter(datamodule.val_dataloader()))
    assert inputs.shape == (3, 10, 1)
    assert states.shape == (3, 10, 4)
    assert targets.shape == (3, 10, 2)
    metadata = datamodule.analysis_metadata(impulse_horizon=12)
    assert len(metadata["target_poles"]) == 2
    assert np.asarray(metadata["markov_parameters"]).shape == (12, 2)

