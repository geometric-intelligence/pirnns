import numpy as np
import torch

from learning_dynamics.datamodules.signed_flip_flop import (
    apply_wiener_flip_flop_filter,
    simulate_signed_flip_flop_trajectories,
)
from learning_dynamics.rnns import GatedFlipFlopPredictor


def test_exact_gate_parameters_reproduce_flip_flop():
    np.random.seed(1)
    inputs, targets, _ = simulate_signed_flip_flop_trajectories(
        num_trajectories=32,
        num_time_steps=50,
        n_bits=1,
        p_pulse=0.1,
    )
    model = GatedFlipFlopPredictor(
        n_bits=1,
        p_pulse=0.1,
        init_a=0.9,
        init_b=1.0,
        init_c=-1.0,
    )
    _, outputs = model(torch.from_numpy(inputs))
    torch.testing.assert_close(outputs, torch.from_numpy(targets))


def test_zero_gate_is_the_wiener_filter():
    inputs = np.asarray([[[1.0], [0.0], [-1.0], [0.0]]], dtype=np.float32)
    model = GatedFlipFlopPredictor(
        n_bits=1,
        p_pulse=0.2,
        init_a=0.8,
        init_b=1.0,
        init_c=0.0,
    )
    _, outputs = model(torch.from_numpy(inputs))
    expected = apply_wiener_flip_flop_filter(inputs, p_pulse=0.2)
    torch.testing.assert_close(outputs, torch.from_numpy(expected))
