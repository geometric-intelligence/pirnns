import numpy as np
import pytest
import torch
import torch.nn as nn

from learning_dynamics.datamodules.sequential_mnist import (
    SequentialMNISTDataModule,
    centered_one_hot,
)
from learning_dynamics.rnns.rnn import RNN, RNNLightning


def _write_fake_mnist(path):
    rng = np.random.RandomState(7)
    x_train = rng.randint(0, 256, size=(30, 28, 28), dtype=np.uint8)
    y_train = np.arange(30, dtype=np.int64) % 10
    x_test = rng.randint(0, 256, size=(20, 28, 28), dtype=np.uint8)
    y_test = np.arange(20, dtype=np.int64) % 10
    path.mkdir(parents=True)
    np.savez(
        path / "mnist.npz",
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
    )


def test_centered_one_hot_has_zero_sum():
    targets = centered_one_hot(np.array([0, 4, 9]))
    np.testing.assert_allclose(targets.sum(axis=1), 0.0, atol=1e-7)
    np.testing.assert_array_equal(targets.argmax(axis=1), [0, 4, 9])


def test_row_sequential_datamodule_shapes_and_reproducibility(tmp_path):
    data_dir = tmp_path / "mnist"
    _write_fake_mnist(data_dir)
    kwargs = dict(
        data_dir=data_dir,
        batch_size=5,
        num_workers=0,
        data_seed=11,
        train_subset=20,
        val_subset=10,
        download=False,
    )
    first = SequentialMNISTDataModule(**kwargs)
    second = SequentialMNISTDataModule(**kwargs)
    first.setup()
    second.setup()
    first_batch = next(iter(first.train_dataloader()))
    second_batch = next(iter(second.train_dataloader()))
    assert first.input_size == 28
    assert first.output_size == 10
    assert first.num_time_steps == 28
    assert first_batch[0].shape == (5, 28, 28)
    assert first_batch[1].shape == (5,)
    assert first_batch[2].shape == (5, 28, 10)
    for left, right in zip(first_batch, second_batch, strict=True):
        torch.testing.assert_close(left, right)


def test_sequential_mnist_loss_and_accuracy_use_final_step_only():
    model = RNN(
        input_size=28,
        hidden_size=8,
        output_size=10,
        dt=1.0,
        time_constants_config={"type": "discrete", "values": [1.0]},
        activation=nn.Identity,
        wrec_init="orthogonal",
        zero_diag_wrec=False,
        dynamics_type="rate",
    )
    lightning = RNNLightning(
        model=model,
        learning_rate=1e-3,
        weight_decay=0.0,
        step_size=100,
        gamma=1.0,
        task="sequential_mnist",
        use_lr_scheduler=False,
    )
    labels = np.array([2, 7])
    final_targets = torch.from_numpy(centered_one_hot(labels))
    targets = final_targets[:, None, :].repeat(1, 4, 1)
    outputs = torch.randn_like(targets)
    outputs[:, -1, :] = final_targets
    loss, per_channel = lightning._compute_loss(outputs, targets)
    accuracy, per_class = lightning._compute_accuracy(outputs, targets)
    assert loss.item() == pytest.approx(0.0)
    assert len(per_channel) == 10
    assert accuracy.item() == pytest.approx(1.0)
    assert per_class["channel_2"] == pytest.approx(1.0)
    assert per_class["channel_7"] == pytest.approx(1.0)
