"""Minimal multiplicative state-space model for flip-flop gating."""

from __future__ import annotations

import torch
import torch.nn as nn


class GatedFlipFlopPredictor(nn.Module):
    """One state per bit with an explicit centered update-gate interaction.

    h_t = a h_{t-1} + b x_t + c (x_t^2 - p) h_{t-1}.

    For signed flip-flop the exact parameters are (a,b,c)=(1-p,1,-1).
    For the matched Gaussian surrogate the conditional mean uses c=0.
    """

    def __init__(
        self,
        n_bits: int,
        p_pulse: float,
        pulse_amplitude: float = 1.0,
        init_a: float | None = None,
        init_b: float = 1.0,
        init_c: float = 0.0,
    ) -> None:
        super().__init__()
        if n_bits <= 0:
            raise ValueError("n_bits must be positive")
        if not 0.0 < p_pulse <= 1.0:
            raise ValueError("p_pulse must lie in (0, 1]")
        if pulse_amplitude <= 0.0:
            raise ValueError("pulse_amplitude must be positive")
        self.hidden_size = n_bits
        self.output_size = n_bits
        self.p_pulse = float(p_pulse)
        self.pulse_amplitude = float(pulse_amplitude)
        self.output_coupling_gamma = None
        initial_a = 1.0 - p_pulse if init_a is None else init_a
        self.a = nn.Parameter(torch.full((n_bits,), float(initial_a)))
        self.b = nn.Parameter(torch.full((n_bits,), float(init_b)))
        self.c = nn.Parameter(torch.full((n_bits,), float(init_c)))

    def forward(
        self,
        inputs: torch.Tensor,
        init_context: torch.Tensor | None = None,
        init_hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if init_context is not None:
            raise ValueError("GatedFlipFlopPredictor does not use init_context")
        batch_size, num_time_steps, n_bits = inputs.shape
        if n_bits != self.hidden_size:
            raise ValueError(
                f"Expected {self.hidden_size} input bits, received {n_bits}"
            )
        if init_hidden is None:
            hidden = torch.zeros(
                batch_size,
                self.hidden_size,
                dtype=inputs.dtype,
                device=inputs.device,
            )
        else:
            hidden = init_hidden

        states = []
        normalized_inputs = inputs / self.pulse_amplitude
        for time_index in range(num_time_steps):
            current_input = normalized_inputs[:, time_index, :]
            centered_gate = current_input.square() - self.p_pulse
            hidden = (
                self.a * hidden
                + self.b * current_input
                + self.c * centered_gate * hidden
            )
            states.append(hidden)
        hidden_states = torch.stack(states, dim=1)
        return hidden_states, hidden_states
