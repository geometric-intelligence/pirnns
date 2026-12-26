from types import SimpleNamespace

import torch
import torch.nn as nn

from learning_dynamics.callbacks import LocalDynamicsTrajectoryCallback
from learning_dynamics.rnns.rnn import RNN


def test_local_dynamics_callback_records_exact_origin_jacobian(tmp_path):
    model = RNN(
        input_size=1,
        hidden_size=4,
        output_size=1,
        dt=1.0,
        time_constants_config={"type": "discrete", "values": [1.0]},
        activation=nn.Tanh,
        wrec_init="orthogonal",
        recurrent_gain=0.5,
        use_biases=True,
        alpha_parameterization="linear",
        dynamics_type="rate",
    )
    trainer = SimpleNamespace(global_step=0, current_epoch=0)
    callback = LocalDynamicsTrajectoryCallback(str(tmp_path))
    callback._record(trainer, SimpleNamespace(model=model), tag="init")
    record = callback.records[0]
    assert record["origin_residual_l2"] == 0.0
    assert record["fixed_point_converged"]
    assert record["origin_spectral_radius"] <= 0.500001
    assert (tmp_path / "local_dynamics_trajectory.pt").is_file()
