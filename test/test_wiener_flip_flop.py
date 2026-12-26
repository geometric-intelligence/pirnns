import numpy as np
import pytest
import torch
import torch.nn as nn

from learning_dynamics.datamodules.signed_flip_flop import (
    apply_wiener_flip_flop_filter,
    simulate_signed_flip_flop_trajectories,
    wiener_flip_flop_r_squared,
)
from learning_dynamics.rnns.rnn import RNN, RNNLightning


@pytest.mark.parametrize("p_pulse", [0.1, 0.5])
def test_empirical_wiener_filter_matches_analytic_r_squared(p_pulse):
    np.random.seed(23)
    inputs, targets, _ = simulate_signed_flip_flop_trajectories(
        num_trajectories=12000,
        num_time_steps=160,
        n_bits=1,
        p_pulse=p_pulse,
    )
    predictions = apply_wiener_flip_flop_filter(inputs, p_pulse)
    burn_in = 40
    residual = targets[:, burn_in:] - predictions[:, burn_in:]
    empirical_r_squared = 1.0 - np.mean(residual**2) / np.var(
        targets[:, burn_in:]
    )
    assert empirical_r_squared == pytest.approx(
        wiener_flip_flop_r_squared(p_pulse), abs=0.012
    )


def test_wiener_filter_uses_target_autocorrelation_pole():
    inputs = np.zeros((1, 5, 1), dtype=np.float32)
    inputs[0, 0, 0] = 2.0
    prediction = apply_wiener_flip_flop_filter(
        inputs, p_pulse=0.2, pulse_amplitude=2.0
    )
    np.testing.assert_allclose(
        prediction[0, :, 0], [1.0, 0.8, 0.8**2, 0.8**3, 0.8**4]
    )


def test_burn_in_is_applied_to_loss_and_r_squared():
    model = RNN(
        input_size=1,
        hidden_size=4,
        output_size=1,
        dt=1.0,
        time_constants_config={"type": "discrete", "values": [1.0]},
        activation=nn.Identity,
        wrec_init="normal_scaled",
        zero_diag_wrec=False,
        dynamics_type="rate",
    )
    lightning = RNNLightning(
        model=model,
        learning_rate=1e-3,
        weight_decay=0.0,
        step_size=100,
        gamma=1.0,
        task="wiener_flip_flop",
        use_lr_scheduler=False,
        loss_burn_in_steps=2,
    )
    targets = torch.tensor([[[-1.0], [1.0], [-1.0], [1.0]]])
    outputs = targets.clone()
    outputs[:, :2] = 100.0
    loss, _ = lightning._compute_loss(outputs, targets)
    score, _ = lightning._compute_accuracy(outputs, targets)
    assert loss.item() == pytest.approx(0.0)
    assert score.item() == pytest.approx(1.0)


def test_invalid_burn_in_is_rejected():
    model = RNN(
        input_size=1,
        hidden_size=4,
        output_size=1,
        dt=1.0,
        time_constants_config={"type": "discrete", "values": [1.0]},
        activation=nn.Identity,
    )
    with pytest.raises(ValueError):
        RNNLightning(
            model=model,
            learning_rate=1e-3,
            weight_decay=0.0,
            step_size=100,
            gamma=1.0,
            task="wiener_flip_flop",
            loss_burn_in_steps=-1,
        )
