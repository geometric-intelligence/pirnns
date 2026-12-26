import math

import numpy as np

from scripts.run_cubic_finite_data_scaling import (
    TARGET_B1,
    TARGET_B3,
    cross_moment_thresholds,
    fit_hermite_controls,
    make_nested_dataset,
    metric_schedule,
    population_metrics,
    total_training_steps,
)
from scripts.run_cubic_hermite_learning import (
    gaussian_quadrature,
    normalized_hermite_values,
)


def test_nested_dataset_prefixes_and_noise_pairing():
    x_large, y_large, noise_large = make_nested_dataset(128, seed=7, sigma=1.0)
    x_small, y_small, noise_small = make_nested_dataset(32, seed=7, sigma=1.0)
    np.testing.assert_array_equal(x_large[:32], x_small)
    np.testing.assert_array_equal(y_large[:32], y_small)
    np.testing.assert_array_equal(noise_large[:32], noise_small)
    np.testing.assert_allclose(y_small, x_small**3 + noise_small)


def test_population_decomposition_recovers_cubic_landmarks():
    nodes, weights = gaussian_quadrature(96)
    features = normalized_hermite_values(nodes, max_order=12)
    exact = population_metrics(nodes**3, nodes, weights, features, sigma=1.0)
    assert exact["population_excess_mse"] < 1e-20
    assert np.isclose(exact["population_total_mse"], 1.0)
    assert np.isclose(exact["h1_coefficient"], TARGET_B1, atol=1e-10)
    assert np.isclose(exact["h3_coefficient"], TARGET_B3, atol=1e-10)

    linear = population_metrics(3.0 * nodes, nodes, weights, features, sigma=1.0)
    assert np.isclose(linear["population_excess_mse"], 6.0, atol=1e-10)
    assert np.isclose(linear["h1_error"], 0.0, atol=1e-10)
    assert np.isclose(linear["h3_error"], 6.0, atol=1e-10)


def test_noiseless_hermite_ols_exactly_recovers_target():
    nodes, weights = gaussian_quadrature(96)
    features = normalized_hermite_values(nodes, max_order=12)
    inputs = np.asarray([-2.1, -1.2, -0.4, 0.3, 0.9, 1.7, 2.4])
    controls = fit_hermite_controls(
        inputs,
        inputs**3,
        nodes,
        weights,
        features,
        sigma=0.0,
    )
    ols = controls["hermite_ols"]
    assert ols["population_excess_mse"] < 1e-24
    assert np.isclose(ols["fitted_b1"], 3.0, atol=1e-12)
    assert np.isclose(ols["fitted_b3"], math.sqrt(6.0), atol=1e-12)


def test_cross_moment_thresholds_put_h3_after_h1():
    thresholds = cross_moment_thresholds(sigma=1.0, quadrature_points=128)
    assert thresholds["h1"]["snr_one_P"] > 1.0
    assert thresholds["h3"]["snr_one_P"] > thresholds["h1"]["snr_one_P"]


def test_training_schedule_and_metrics_include_endpoints():
    assert total_training_steps(16, 1024, 50.0, 1500, 5000) == 1500
    assert total_training_steps(16384, 1024, 50.0, 1500, 5000) == 1500
    assert total_training_steps(16384, 256, 50.0, 1500, 5000) == 3200
    selected = metric_schedule(1500, checkpoints=80)
    assert selected[0] == 0
    assert selected[-1] == 1500
    assert np.all(np.diff(selected) > 0)
