import copy
import math

import numpy as np
import pytest
import torch

from scripts.analyze_cubic_hermite_learning import (
    coefficient_progress,
    first_persistent_crossing,
)
from scripts.run_cubic_hermite_learning import (
    CubicMLP,
    ResidualQuadratic,
    gaussian_quadrature,
    hermite_values,
    initialize_model,
    normalized_hermite_values,
    project_function,
    validate_numerics,
    weighted_mse,
)


def test_analytic_numerical_validation_passes():
    result = validate_numerics(quadrature_points=64, max_order=12)
    assert abs(result["zero_model_cubic_loss"] - 15.0) < 1e-10
    assert abs(result["linear_model_cubic_loss"] - 6.0) < 1e-10


def test_cubic_projection_and_loss_landmarks():
    nodes, weights = gaussian_quadrature(64)
    normalized = normalized_hermite_values(nodes, max_order=8)
    a_values, b_values = project_function(nodes**3, normalized, weights)
    assert np.isclose(a_values[1], 3.0, atol=1e-10)
    assert np.isclose(a_values[3], 1.0, atol=1e-10)
    inactive = np.delete(a_values, [1, 3])
    assert np.max(np.abs(inactive)) < 1e-10
    assert np.isclose(b_values[3], math.sqrt(6.0), atol=1e-10)
    assert np.isclose(weighted_mse(np.zeros_like(nodes), nodes**3, weights), 15.0)
    assert np.isclose(weighted_mse(3.0 * nodes, nodes**3, weights), 6.0)


def test_hermite_monomial_conversion_identity():
    x = np.linspace(-3.0, 3.0, 31)
    hermites = hermite_values(x, max_order=3)
    a1, a3 = 1.7, -0.4
    hermite_form = a1 * hermites[:, 1] + a3 * hermites[:, 3]
    monomial_form = (a1 - 3.0 * a3) * x + a3 * x**3
    np.testing.assert_allclose(hermite_form, monomial_form)


def test_bias_free_model_is_odd_and_initialization_is_reproducible():
    first = CubicMLP(width=16, bias=False)
    second = CubicMLP(width=16, bias=False)
    initialize_model(first, seed=7, init_scale=1.0)
    initialize_model(second, seed=7, init_scale=1.0)
    for left, right in zip(first.parameters(), second.parameters(), strict=True):
        torch.testing.assert_close(left, right)
    x = torch.linspace(-3.0, 3.0, 101)[:, None]
    torch.testing.assert_close(first(-x), -first(x), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("activation", ["tanh", "relu", "residual_quadratic"])
def test_supported_activations_have_expected_shape(activation):
    model = CubicMLP(width=16, bias=True, activation=activation)
    inputs = torch.linspace(-2.0, 2.0, 21)[:, None]
    assert model(inputs).shape == (21, 1)


def test_unknown_activation_is_rejected():
    with pytest.raises(ValueError, match="Unknown activation"):
        CubicMLP(width=8, activation="gelu")


def test_residual_quadratic_matches_project_formula():
    activation = ResidualQuadratic(coefficient=0.5)
    inputs = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
    expected = inputs + 0.5 * inputs.square() / (1.0 + inputs.square())
    torch.testing.assert_close(activation(inputs), expected)


def test_target_runs_can_clone_identical_initial_state():
    model = CubicMLP(width=8, bias=False)
    initialize_model(model, seed=11, init_scale=0.3)
    state = copy.deepcopy(model.state_dict())
    first = CubicMLP(width=8, bias=False)
    second = CubicMLP(width=8, bias=False)
    first.load_state_dict(state)
    second.load_state_dict(state)
    for left, right in zip(first.parameters(), second.parameters(), strict=True):
        torch.testing.assert_close(left, right)


def test_persistent_acquisition_logic():
    steps = np.arange(0, 50, 5)
    values = np.asarray([0.0, 0.4, 0.6, 0.49, 0.7, 0.8, 0.9, 0.92, 0.95, 1.0])
    assert first_persistent_crossing(steps, values, 0.5, consecutive=3) == 20
    coefficient_values = np.asarray([0.0, 1.5, 2.7, 3.0])
    np.testing.assert_allclose(
        coefficient_progress(coefficient_values, 3.0), [0.0, 0.5, 0.9, 1.0]
    )
