"""Small activation modules used by controlled RNN experiments."""

from __future__ import annotations

import torch
import torch.nn as nn


class ResidualQuadratic(nn.Module):
    """A stabilized quadratic residual with a non-vanishing linear path.

    ``phi(x) = x + coefficient * x**2 / (1 + x**2)`` has local expansion
    ``x + coefficient*x**2 + O(x**4)`` and therefore exposes an explicit
    second-order operation without the zero derivative of a pure square at the
    origin.  Saturating only the quadratic residual avoids the finite-time
    blow-up of an unbounded quadratic recurrence while retaining a linear path.
    """

    def __init__(self, coefficient: float = 0.5) -> None:
        super().__init__()
        self.coefficient = float(coefficient)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        squared = inputs.square()
        return inputs + self.coefficient * squared / (1.0 + squared)


class NormalizedTanh(nn.Module):
    """Tanh family with unit derivative at the origin for every curvature.

    ``beta=0`` is implemented as an exact identity rather than through a
    numerically unstable limiting division.
    """

    def __init__(self, beta: float = 1.0) -> None:
        super().__init__()
        if beta < 0.0:
            raise ValueError("beta must be nonnegative")
        self.beta = float(beta)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.beta == 0.0:
            return inputs
        return torch.tanh(self.beta * inputs) / self.beta


def resolve_activation(name: str, kwargs: dict | None = None):
    """Resolve a configured activation to a zero-argument module factory."""
    kwargs = dict(kwargs or {})
    if name == "ResidualQuadratic":
        return lambda: ResidualQuadratic(**kwargs)
    if name == "NormalizedTanh":
        return lambda: NormalizedTanh(**kwargs)
    if kwargs:
        activation_type = getattr(nn, name)
        return lambda: activation_type(**kwargs)
    return getattr(nn, name)
