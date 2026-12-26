"""Memory-mapped packed-token batches with deterministic block ordering."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class TokenDataManifest:
    data_dir: Path
    vocab_size: int
    eos_token_id: int
    train_tokens: int
    validation_tokens: int
    train_bytes: int
    validation_bytes: int
    tokenizer_sha256: str
    train_binary_sha256: str
    validation_binary_sha256: str

    @classmethod
    def load(cls, data_dir: str | Path) -> "TokenDataManifest":
        data_path = Path(data_dir).expanduser().resolve()
        with (data_path / "manifest.json").open() as handle:
            raw = json.load(handle)
        return cls(
            data_dir=data_path,
            vocab_size=int(raw["vocab_size"]),
            eos_token_id=int(raw["eos_token_id"]),
            train_tokens=int(raw["train"]["tokens"]),
            validation_tokens=int(raw["validation"]["tokens"]),
            train_bytes=int(raw["train"]["source_bytes"]),
            validation_bytes=int(raw["validation"]["source_bytes"]),
            tokenizer_sha256=str(raw["tokenizer_sha256"]),
            train_binary_sha256=str(raw["train"]["binary_sha256"]),
            validation_binary_sha256=str(raw["validation"]["binary_sha256"]),
        )

    @property
    def identity(self) -> str:
        return (
            f"v{self.vocab_size}-"
            f"{self.tokenizer_sha256[:12]}-"
            f"{self.train_binary_sha256[:12]}"
        )


class PackedTokenBlocks:
    """A flat uint16 token stream viewed as shifted fixed-length blocks."""

    def __init__(
        self,
        binary_path: str | Path,
        *,
        sequence_length: int,
        seed: int,
        shuffle: bool,
    ) -> None:
        self.binary_path = Path(binary_path)
        self.sequence_length = int(sequence_length)
        self.tokens = np.memmap(self.binary_path, mode="r", dtype=np.uint16)
        if self.tokens.size <= self.sequence_length:
            raise ValueError(f"not enough tokens in {self.binary_path}")
        self.n_blocks = int((self.tokens.size - 1) // self.sequence_length)
        if shuffle:
            self.block_order = np.random.default_rng(seed).permutation(
                self.n_blocks
            )
        else:
            self.block_order = np.arange(self.n_blocks, dtype=np.int64)

    @property
    def usable_tokens(self) -> int:
        return self.n_blocks * self.sequence_length

    def batch(
        self,
        cursor: int,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        if cursor < 0 or cursor >= self.n_blocks:
            raise IndexError(f"cursor {cursor} outside {self.n_blocks} blocks")
        stop = min(cursor + int(batch_size), self.n_blocks)
        block_ids = self.block_order[cursor:stop]
        offsets = block_ids[:, None] * self.sequence_length
        positions = offsets + np.arange(self.sequence_length + 1)[None, :]
        packed = np.asarray(self.tokens[positions], dtype=np.int64)
        inputs = torch.from_numpy(packed[:, :-1].copy())
        targets = torch.from_numpy(packed[:, 1:].copy())
        return inputs, targets, stop


def validation_batches(
    binary_path: str | Path,
    *,
    sequence_length: int,
    batch_size: int,
    max_tokens: int | None = None,
):
    blocks = PackedTokenBlocks(
        binary_path,
        sequence_length=sequence_length,
        seed=0,
        shuffle=False,
    )
    cursor = 0
    emitted = 0
    while cursor < blocks.n_blocks:
        inputs, targets, next_cursor = blocks.batch(cursor, batch_size)
        if max_tokens is not None:
            remaining_blocks = (max_tokens - emitted) // sequence_length
            if remaining_blocks <= 0:
                break
            if inputs.shape[0] > remaining_blocks:
                inputs = inputs[:remaining_blocks]
                targets = targets[:remaining_blocks]
                next_cursor = cursor + remaining_blocks
        batch_tokens = int(targets.numel())
        yield inputs, targets
        emitted += batch_tokens
        cursor = next_cursor
