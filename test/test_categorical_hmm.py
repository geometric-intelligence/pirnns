"""Tests for the finite-data categorical HMM language task."""

import numpy as np
import pytest
import torch

from learning_dynamics.datamodules.categorical_hmm import (
    CategoricalMultiscaleHMMDataModule,
    estimate_bayes_entropy_curve,
    evaluate_bayes_cross_entropy_on_sequences,
    generate_categorical_hmm_sequences,
    signs_to_token_ids,
    token_ids_to_bits,
)
from learning_dynamics.transformers import (
    TransformerSequenceLightning,
    create_sequence_model,
)
from learning_dynamics.rnns.rnn import RNN, RNNLightning


def test_token_encoding_round_trip():
    signs = np.asarray(
        [[-1.0, -1.0, -1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0]]
    )
    tokens = signs_to_token_ids(signs)
    np.testing.assert_array_equal(tokens, [0, 5, 7])
    np.testing.assert_array_equal(token_ids_to_bits(tokens, 3), signs > 0)


def test_categorical_generator_shapes_and_alignment_without_noise():
    inputs, latent_targets, targets = generate_categorical_hmm_sequences(
        num_trajectories=7,
        num_time_steps=19,
        timescales=[4.0, 12.0, 32.0],
        observation_flip_probabilities=0.0,
        rng=np.random.default_rng(4),
    )
    assert inputs.shape == targets.shape == (7, 19)
    assert latent_targets.shape == (7, 19, 3)
    np.testing.assert_array_equal(
        token_ids_to_bits(targets, 3), latent_targets > 0
    )


def test_finite_datasets_are_nested_prefixes():
    common = dict(
        n_components=3,
        timescales=[4.0, 8.0, 16.0],
        observation_flip_probabilities=[0.1, 0.2, 0.3],
        num_time_steps=8,
        nested_pool_num_tokens=256,
        num_val_trajectories=4,
        batch_size=4,
        num_workers=0,
        seed=9,
    )
    small = CategoricalMultiscaleHMMDataModule(
        **common, num_train_tokens=64
    )
    large = CategoricalMultiscaleHMMDataModule(
        **common, num_train_tokens=128
    )
    small.setup()
    large.setup()
    for small_tensor, large_tensor in zip(
        small.train_dataset.tensors, large.train_dataset.tensors, strict=True
    ):
        np.testing.assert_array_equal(
            small_tensor.numpy(), large_tensor[: len(small_tensor)].numpy()
        )


def test_bayes_entropy_curve_is_bounded_and_improves_with_context():
    curve = estimate_bayes_entropy_curve(
        (4.0, 16.0),
        (0.1, 0.25),
        max_context_length=32,
        n_trajectories=8192,
        seed=3,
    )
    assert curve.shape == (32, 2)
    assert np.all(curve >= 0.0)
    assert np.all(curve <= np.log(2.0) + 1e-8)
    assert np.all(curve[-8:].mean(axis=0) < curve[0])


def test_fixed_sample_bayes_loss_is_finite_and_componentwise():
    inputs, _, targets = generate_categorical_hmm_sequences(
        num_trajectories=128,
        num_time_steps=24,
        timescales=[4.0, 12.0],
        observation_flip_probabilities=[0.1, 0.25],
        rng=np.random.default_rng(8),
    )
    losses = evaluate_bayes_cross_entropy_on_sequences(
        inputs, targets, [4.0, 12.0], [0.1, 0.25]
    )
    assert losses.shape == (24, 2)
    assert np.isfinite(losses).all()
    assert np.all(losses > 0.0)
    assert np.all(losses < np.log(2.0) + 0.1)


def test_multiscale_metadata_recovers_correlation_exponent():
    timescales = np.asarray([2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
    requested_beta = 0.8
    amplitudes = 0.81 * (timescales / timescales[0]) ** (-requested_beta)
    flip_probabilities = (1.0 - np.sqrt(amplitudes)) / 2.0
    datamodule = CategoricalMultiscaleHMMDataModule(
        n_components=6,
        timescales=timescales.tolist(),
        observation_flip_probabilities=flip_probabilities.tolist(),
        num_time_steps=64,
        num_train_tokens=4096,
        num_val_trajectories=8,
        batch_size=4,
        num_workers=0,
        bayes_reference_context_length=128,
        bayes_reference_trajectories=2048,
        statistic_fit_min_lag=2,
        statistic_fit_max_lag=32,
    )
    metadata = datamodule.analysis_metadata()
    assert metadata["beta_fit"]["exponent"] == pytest.approx(
        requested_beta, abs=0.02
    )
    assert metadata["beta_fit"]["r_squared"] > 0.99
    assert metadata["gamma_fit"]["exponent"] > 0.0
    assert metadata["predicted_data_scaling_exponent"] > 0.0


def test_sequence_model_and_cross_entropy_accept_token_ids():
    model = create_sequence_model(
        architecture="softmax_tanh",
        input_size=8,
        output_size=8,
        d_model=12,
        n_heads=3,
        max_context_length=8,
        d_mlp=24,
        output_coupling_gamma=None,
    )
    module = TransformerSequenceLightning(
        model=model,
        learning_rate=1e-3,
        clark_loss_scaling=False,
        prediction_mode="all",
        loss_function="cross_entropy",
        n_components=3,
    )
    inputs = torch.randint(0, 8, (4, 8))
    targets = torch.randint(0, 8, (4, 8))
    logits = model(inputs)
    assert logits.shape == (4, 8, 8)
    loss, per_component = module._losses(logits, targets)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert per_component.shape == (3,)
    assert torch.isfinite(per_component).all()


def test_tanh_rate_rnn_and_cross_entropy_accept_token_ids():
    model = RNN(
        input_size=8,
        hidden_size=12,
        output_size=8,
        dt=1.0,
        time_constants_config={"type": "discrete", "values": [1.0]},
        activation=torch.nn.Tanh,
        learn_time_constants=False,
        shared_time_constant=False,
        normalize_hidden=False,
        zero_diag_wrec=False,
        recurrent_gain=1.0,
        noise_std=0.0,
        wrec_init="orthogonal",
        alpha_parameterization="linear",
        dynamics_type="rate",
    )
    module = RNNLightning(
        model=model,
        learning_rate=1e-3,
        weight_decay=0.0,
        step_size=100,
        gamma=1.0,
        task="categorical_multiscale_hmm",
        use_lr_scheduler=False,
        clark_loss_scaling=False,
        n_components=3,
    )
    inputs = torch.randint(0, 8, (4, 8))
    targets = torch.randint(0, 8, (4, 8))
    dense_inputs = module._prepare_inputs(inputs)
    _, logits = model(dense_inputs)
    assert dense_inputs.shape == (4, 8, 8)
    assert logits.shape == (4, 8, 8)
    loss, per_component = module._compute_loss(logits, targets)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert per_component is not None and len(per_component) == 3
    assert all(torch.isfinite(value) for value in per_component.values())
