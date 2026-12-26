from pathlib import Path

from learning_dynamics.sweep import generate_experiment_configs, load_sweep_config


SWEEP_DIR = (
    Path(__file__).parents[1]
    / "src/learning_dynamics"
    / "sweep_configs"
    / "rnn"
)


def _configs(filename):
    sweep = load_sweep_config(str(SWEEP_DIR / filename))
    return sweep, dict(generate_experiment_configs(sweep))


def test_main_grid_has_linear_and_six_nonlinear_conditions():
    sweep, configs = _configs("filtered_hermite_2d_main.yaml")
    assert sweep["n_seeds"] == 5
    assert len(configs) == 7
    assert configs["linear"]["activation"] == "Identity"
    assert configs["residual_quadratic_voltage"]["activation_kwargs"] == {
        "coefficient": 0.5
    }
    for config in configs.values():
        assert config["hermite_orders"] == [1, 2, 3, 4]
        assert config["pole_radii"] == [0.5, 0.8, 0.95, 0.99]
        assert config["stationary_initialization"] is True
        assert config["loss_burn_in_steps"] == 256


def test_gain_and_sgd_audits_have_expected_counts():
    gain_sweep, gain_configs = _configs("filtered_hermite_2d_gain.yaml")
    sgd_sweep, sgd_configs = _configs("filtered_hermite_2d_sgd.yaml")
    assert len(gain_configs) * gain_sweep["n_seeds"] == 20
    assert len(sgd_configs) * sgd_sweep["n_seeds"] == 6
    assert {config["optimizer_name"] for config in sgd_configs.values()} == {
        "sgd"
    }


def test_relu_stability_audit_reruns_every_relu_seed_at_lower_lr():
    sweep, configs = _configs("filtered_hermite_2d_relu_stability.yaml")
    assert len(configs) * sweep["n_seeds"] == 10
    assert set(configs) == {"relu_rate", "relu_voltage"}
    assert {config["activation"] for config in configs.values()} == {"ReLU"}
    assert {config["learning_rate"] for config in configs.values()} == {0.0003}
    assert {config["gradient_clip_val"] for config in configs.values()} == {1.0}


def test_pilot_is_one_short_run_per_main_condition():
    _, main_configs = _configs("filtered_hermite_2d_main.yaml")
    pilot_sweep, pilot_configs = _configs("filtered_hermite_2d_pilot.yaml")
    assert set(pilot_configs) == set(main_configs)
    assert pilot_sweep["n_seeds"] == 1
    assert {config["max_steps"] for config in pilot_configs.values()} == {300}


def test_quadratic_pilot_has_both_dynamics():
    sweep, configs = _configs("filtered_hermite_2d_quadratic_pilot.yaml")
    assert sweep["n_seeds"] == 1
    assert set(configs) == {
        "residual_quadratic_rate",
        "residual_quadratic_voltage",
    }
