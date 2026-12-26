import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from learning_dynamics.language.data import PackedTokenBlocks, validation_batches
from learning_dynamics.language.model import (
    TinyStoriesTransformer,
    TinyStoriesTransformerConfig,
    optimizer_parameter_groups,
)
from learning_dynamics.language.train import _learning_rate
from learning_dynamics.language import train as train_module


def test_proposed_model_has_exact_parameter_count():
    model = TinyStoriesTransformer(TinyStoriesTransformerConfig())
    assert model.parameter_count == 1_904_384


def test_logits_use_the_tied_token_embedding():
    torch.manual_seed(0)
    model = TinyStoriesTransformer(
        TinyStoriesTransformerConfig(
            vocab_size=32,
            context_length=8,
            d_model=16,
            n_heads=4,
            d_mlp=32,
        )
    )
    tokens = torch.randint(0, 32, (2, 8))
    logits, hidden = model(tokens, return_hidden=True)
    expected = F.linear(hidden, model.token_embedding.weight)
    torch.testing.assert_close(logits, expected)


def test_model_is_causal():
    torch.manual_seed(1)
    model = TinyStoriesTransformer(
        TinyStoriesTransformerConfig(
            vocab_size=32,
            context_length=12,
            d_model=24,
            n_heads=4,
            d_mlp=48,
        )
    ).eval()
    original = torch.randint(0, 32, (2, 12))
    changed = original.clone()
    changed[:, 7:] = torch.randint(0, 32, changed[:, 7:].shape)
    first = model(original)
    second = model(changed)
    torch.testing.assert_close(first[:, :7], second[:, :7], rtol=0, atol=0)


def test_loop_count_reuses_the_same_parameters():
    one = TinyStoriesTransformer(TinyStoriesTransformerConfig(n_loops=1))
    four = TinyStoriesTransformer(TinyStoriesTransformerConfig(n_loops=4))
    assert one.parameter_count == four.parameter_count == 1_904_384


def test_optimizer_groups_do_not_decay_embeddings_or_norms():
    model = TinyStoriesTransformer(TinyStoriesTransformerConfig())
    groups = optimizer_parameter_groups(model, 0.1)
    decayed = {id(parameter) for parameter in groups[0]["params"]}
    not_decayed = {id(parameter) for parameter in groups[1]["params"]}
    assert id(model.token_embedding.weight) in not_decayed
    assert id(model.position_embedding.weight) in not_decayed
    assert id(model.block.attention.qkv.weight) in decayed
    assert id(model.block.attention_norm.weight) in not_decayed
    assert not decayed.intersection(not_decayed)


def test_packed_blocks_are_deterministic_and_shift_targets(tmp_path: Path):
    path = tmp_path / "tokens.bin"
    np.arange(101, dtype=np.uint16).tofile(path)
    first = PackedTokenBlocks(path, sequence_length=8, seed=7, shuffle=True)
    second = PackedTokenBlocks(path, sequence_length=8, seed=7, shuffle=True)
    np.testing.assert_array_equal(first.block_order, second.block_order)
    inputs, targets, cursor = first.batch(0, 3)
    assert cursor == 3
    torch.testing.assert_close(inputs[:, 1:], targets[:, :-1])


def test_schedule_warmup_and_cosine_endpoints():
    peak = 1e-3
    assert _learning_rate(
        100, peak=peak, warmup_tokens=100, schedule_tokens=1000, minimum_ratio=0.1
    ) == peak
    assert abs(
        _learning_rate(
            1000,
            peak=peak,
            warmup_tokens=100,
            schedule_tokens=1000,
            minimum_ratio=0.1,
        )
        - 1e-4
    ) < 1e-12


def test_tiny_model_can_overfit_one_batch():
    torch.manual_seed(3)
    model = TinyStoriesTransformer(
        TinyStoriesTransformerConfig(
            vocab_size=16,
            context_length=8,
            d_model=16,
            n_heads=4,
            d_mlp=32,
        )
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    inputs = torch.randint(0, 16, (4, 8))
    targets = torch.roll(inputs, shifts=-1, dims=1)
    losses = []
    for _ in range(80):
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < 0.1 * losses[0]


def test_validation_token_limit_is_not_exceeded(tmp_path: Path):
    path = tmp_path / "tokens.bin"
    np.arange(1001, dtype=np.uint16).tofile(path)
    batches = list(
        validation_batches(
            path,
            sequence_length=8,
            batch_size=16,
            max_tokens=80,
        )
    )
    assert sum(targets.numel() for _, targets in batches) == 80


def test_checkpoint_resume_matches_uninterrupted_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    data_dir = tmp_path / "data"
    encoded_dir = data_dir / "encoded"
    encoded_dir.mkdir(parents=True)
    train_tokens = np.random.default_rng(11).integers(
        0, 16, size=257, dtype=np.uint16
    )
    validation_tokens = np.random.default_rng(12).integers(
        0, 16, size=129, dtype=np.uint16
    )
    train_tokens.tofile(encoded_dir / "train.bin")
    validation_tokens.tofile(encoded_dir / "validation.bin")
    manifest = {
        "vocab_size": 16,
        "eos_token_id": 0,
        "tokenizer_sha256": "tokenizer-fixture",
        "train": {
            "tokens": train_tokens.size,
            "source_bytes": train_tokens.size,
            "binary_sha256": "train-fixture",
        },
        "validation": {
            "tokens": validation_tokens.size,
            "source_bytes": validation_tokens.size,
            "binary_sha256": "validation-fixture",
        },
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest))

    model_config = TinyStoriesTransformerConfig(
        vocab_size=16,
        context_length=8,
        d_model=16,
        n_heads=4,
        d_mlp=32,
    )
    config = {
        "data_dir": str(data_dir),
        "vocab_size": 16,
        "context_length": 8,
        "d_model": 16,
        "n_heads": 4,
        "d_mlp": 32,
        "n_loops": 1,
        "expected_parameter_count": TinyStoriesTransformer(
            model_config
        ).parameter_count,
        "device": "cpu",
        "precision": "fp32",
        "seed": 5,
        "batch_size": 2,
        "validation_batch_size": 2,
        "validation_max_tokens": 32,
        "learning_rate": 0.001,
        "warmup_tokens": 16,
        "schedule_tokens": 64,
        "max_tokens": 64,
        "evaluation_milestones": [32, 64],
        "sample_prompts": [],
        "log_every_steps": 1,
    }

    uninterrupted_dir = tmp_path / "uninterrupted"
    train_module.train(config, uninterrupted_dir)

    resumed_dir = tmp_path / "resumed"
    original_save = train_module._atomic_torch_save
    interrupted = False

    def interrupt_after_first_checkpoint(payload: dict, path: Path) -> None:
        nonlocal interrupted
        original_save(payload, path)
        if path.name == "checkpoint-token=000000000032.pt" and not interrupted:
            interrupted = True
            raise RuntimeError("intentional test interruption")

    with monkeypatch.context() as context:
        context.setattr(
            train_module, "_atomic_torch_save", interrupt_after_first_checkpoint
        )
        with pytest.raises(RuntimeError, match="intentional test interruption"):
            train_module.train(config, resumed_dir)

    # Simulate a record written after the durable checkpoint; resume must discard it.
    with (resumed_dir / "evaluations.jsonl").open("a") as handle:
        handle.write(json.dumps({"tokens_seen": 999, "scheduled_tokens": 999}) + "\n")
    train_module.train(config, resumed_dir)

    uninterrupted = torch.load(
        uninterrupted_dir / "final_model.pt", map_location="cpu", weights_only=True
    )["model"]
    resumed = torch.load(
        resumed_dir / "final_model.pt", map_location="cpu", weights_only=True
    )["model"]
    assert uninterrupted.keys() == resumed.keys()
    for name in uninterrupted:
        torch.testing.assert_close(uninterrupted[name], resumed[name], rtol=0, atol=0)
    evaluation_records = [
        json.loads(line)
        for line in (resumed_dir / "evaluations.jsonl").read_text().splitlines()
    ]
    assert [record["scheduled_tokens"] for record in evaluation_records] == [32, 64]
