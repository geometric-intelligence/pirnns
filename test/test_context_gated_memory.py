import numpy as np
import pytest

from learning_dynamics.datamodules.context_gated_memory import (
    ContextGatedMemoryDataModule,
    context_gated_memory_components,
    context_gated_target_autocorrelation,
    generate_context_gated_memory_trajectories,
)


def test_components_reconstruct_target_and_linear_ceiling():
    inputs, targets, _ = generate_context_gated_memory_trajectories(
        num_trajectories=5000,
        num_time_steps=240,
        memory_poles=(0.9, 0.98),
        context_correlation=0.95,
        rng=np.random.RandomState(7),
    )
    components = context_gated_memory_components(inputs, (0.9, 0.98))
    np.testing.assert_allclose(components.sum(axis=-1), targets[..., 0], atol=2e-6)

    scored = components[:, 140:]
    target = targets[:, 140:, 0]
    assert np.var(scored[..., 0]) == pytest.approx(0.5, abs=0.018)
    assert np.var(scored[..., 1]) == pytest.approx(0.5, abs=0.018)
    assert np.corrcoef(scored.reshape(-1, 2), rowvar=False)[0, 1] == pytest.approx(
        0.0, abs=0.012
    )
    linear_r_squared = 1.0 - np.mean((target - scored[..., 0]) ** 2) / np.var(
        target
    )
    assert linear_r_squared == pytest.approx(0.5, abs=0.018)


def test_target_autocorrelation_and_input_target_cross_correlation():
    poles = (0.9, 0.98)
    context_pole = 0.95
    inputs, targets, _ = generate_context_gated_memory_trajectories(
        num_trajectories=6000,
        num_time_steps=260,
        memory_poles=poles,
        context_correlation=context_pole,
        rng=np.random.RandomState(12),
    )
    x = inputs[:, 160:]
    y = targets[:, 160:, 0]
    for lag in (0, 1, 5, 20):
        empirical = np.mean(y[:, lag:] * y[:, : y.shape[1] - lag or None])
        theoretical = context_gated_target_autocorrelation(
            [lag], poles, context_pole
        )[0]
        assert empirical == pytest.approx(theoretical, abs=0.025)

    for component, pole in enumerate(poles):
        for lag in (0, 3, 10):
            empirical = np.mean(
                y[:, lag:] * x[:, : x.shape[1] - lag or None, component]
            )
            theoretical = 0.5 * np.sqrt(1.0 - pole**2) * pole**lag
            assert empirical == pytest.approx(theoretical, abs=0.018)


def test_datamodule_shapes_and_metadata():
    module = ContextGatedMemoryDataModule(
        memory_poles=(0.8, 0.97),
        context_correlation=0.9,
        num_time_steps=20,
        num_val_trajectories=8,
        batch_size=4,
        num_workers=0,
        validation_seed=3,
    )
    module.setup()
    inputs, states, targets = next(iter(module.val_dataloader()))
    assert inputs.shape == (4, 20, 3)
    assert states.shape == (4, 20, 3)
    assert targets.shape == (4, 20, 1)
    assert module.input_size == 3
    assert module.output_size == 1
    metadata = module.analysis_metadata()
    assert metadata["target_poles"] == pytest.approx(
        [0.8, 0.97, 0.72, 0.873]
    )
    assert metadata["target_mode_weights"] == pytest.approx([0.25] * 4)
    assert metadata["one_sided_z_transform_residues"] == pytest.approx(
        [0.2, 0.2425, 0.18, 0.21825]
    )


@pytest.mark.parametrize(
    "poles,context",
    [((0.9,), 0.9), ((0.9, 1.0), 0.9), ((0.9, 0.98), 1.0)],
)
def test_invalid_task_parameters_raise(poles, context):
    with pytest.raises(ValueError):
        generate_context_gated_memory_trajectories(2, 5, poles, context)
