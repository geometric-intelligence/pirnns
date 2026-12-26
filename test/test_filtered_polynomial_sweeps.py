from pathlib import Path

from learning_dynamics.sweep import generate_experiment_configs, load_sweep_config


ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    return load_sweep_config(
        str(ROOT / "src/learning_dynamics" / "sweep_configs" / "rnn" / name)
    )


def test_filtered_cubic_phase_grid_has_expected_cells():
    configs = dict(
        generate_experiment_configs(_load("filtered_cubic_phase_pilot.yaml"))
    )
    assert len(configs) == 25
    condition = configs["init0.03_beta0"]
    assert condition["global_init_scale"] == 0.03
    assert condition["activation_kwargs"]["beta"] == 0.0


def test_filtered_polynomial_controls_cross_targets_and_scales():
    configs = dict(
        generate_experiment_configs(
            _load("filtered_polynomial_controls_pilot.yaml")
        )
    )
    assert len(configs) == 6
    assert configs["linear_init0.1"]["polynomial_coefficients"] == [0.0, 1.0]
    assert configs["cubic_residual_init1"]["polynomial_coefficients"] == [
        0.0,
        -3.0,
        0.0,
        1.0,
    ]


def test_driven_resonator_grid_has_four_gain_conditions():
    configs = dict(
        generate_experiment_configs(_load("driven_resonator_pilot.yaml"))
    )
    assert [config["recurrent_gain"] for config in configs.values()] == [
        0.3,
        0.5,
        0.7,
        0.95,
    ]
