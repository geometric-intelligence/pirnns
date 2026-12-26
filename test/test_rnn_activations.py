import torch

from learning_dynamics.rnns.activations import (
    NormalizedTanh,
    ResidualQuadratic,
    resolve_activation,
)


def test_residual_quadratic_value_and_origin_derivative():
    activation = ResidualQuadratic(coefficient=0.25)
    inputs = torch.tensor([-2.0, 0.0, 3.0], requires_grad=True)
    outputs = activation(inputs)
    expected = inputs + 0.25 * inputs.square() / (1.0 + inputs.square())
    torch.testing.assert_close(outputs, expected)
    derivative_at_origin = torch.autograd.grad(outputs[1], inputs)[0][1]
    torch.testing.assert_close(derivative_at_origin, torch.tensor(1.0))


def test_activation_resolver_passes_custom_arguments():
    activation = resolve_activation(
        "ResidualQuadratic", {"coefficient": 0.125}
    )()
    assert isinstance(activation, ResidualQuadratic)
    assert activation.coefficient == 0.125


def test_residual_quadratic_is_finite_for_large_inputs():
    activation = ResidualQuadratic(coefficient=0.5)
    inputs = torch.tensor([-1e10, 1e10])
    assert torch.isfinite(activation(inputs)).all()


def test_normalized_tanh_has_unit_origin_derivative_and_identity_limit():
    inputs = torch.tensor([-0.5, 0.0, 0.5], requires_grad=True)
    activation = NormalizedTanh(beta=2.0)
    outputs = activation(inputs)
    torch.testing.assert_close(outputs, torch.tanh(2.0 * inputs) / 2.0)
    derivative_at_origin = torch.autograd.grad(outputs[1], inputs)[0][1]
    torch.testing.assert_close(derivative_at_origin, torch.tensor(1.0))
    torch.testing.assert_close(NormalizedTanh(beta=0.0)(inputs), inputs)


def test_activation_resolver_builds_normalized_tanh():
    activation = resolve_activation("NormalizedTanh", {"beta": 0.25})()
    assert isinstance(activation, NormalizedTanh)
    assert activation.beta == 0.25
