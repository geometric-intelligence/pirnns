"""Download, tokenize, and encode the canonical TinyStories corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import urllib.request
from pathlib import Path
from typing import Iterator

import numpy as np


DATASET_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
BASE_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/"
    f"{DATASET_REVISION}"
)
FILES = {
    "train": "TinyStories-train.txt",
    "validation": "TinyStories-valid.txt",
}
EXPECTED_SOURCE_SHA256 = {
    "train": "c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f",
    "validation": "94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4",
}
EOS_TOKEN = "<|endoftext|>"


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "timescales-tinystories/1.0"},
    )
    downloaded = 0
    with urllib.request.urlopen(request) as response, temporary.open("wb") as output:
        while chunk := response.read(8 << 20):
            output.write(chunk)
            downloaded += len(chunk)
            if downloaded % (256 << 20) < len(chunk):
                print(f"  downloaded {downloaded / 2**30:.2f} GiB", flush=True)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, destination)


def iter_documents(path: Path, chunk_size: int = 4 << 20) -> Iterator[str]:
    """Yield stories without materializing the multi-gigabyte corpus."""
    buffer = ""
    with path.open("r", encoding="utf-8") as handle:
        while chunk := handle.read(chunk_size):
            buffer += chunk
            pieces = buffer.split(EOS_TOKEN)
            buffer = pieces.pop()
            for piece in pieces:
                document = piece.strip()
                if document:
                    yield document
    document = buffer.strip()
    if document:
        yield document


def iter_document_batches(
    path: Path, batch_size: int = 1024
) -> Iterator[list[str]]:
    batch: list[str] = []
    for document in iter_documents(path):
        batch.append(document)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def train_tokenizer(train_path: Path, tokenizer_path: Path, vocab_size: int) -> None:
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    except ImportError as error:
        raise RuntimeError(
            "The 'tokenizers' package is required for TinyStories preparation"
        ) from error

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=True
    )
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        show_progress=True,
        special_tokens=[EOS_TOKEN],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    print("Training byte-level BPE tokenizer...", flush=True)
    tokenizer.train_from_iterator(iter_document_batches(train_path), trainer=trainer)
    if tokenizer.get_vocab_size() != vocab_size:
        raise RuntimeError(
            f"tokenizer vocabulary is {tokenizer.get_vocab_size()}, expected {vocab_size}"
        )
    if tokenizer.token_to_id(EOS_TOKEN) is None:
        raise RuntimeError("EOS token is missing from the trained tokenizer")
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tokenizer_path.with_suffix(".json.partial")
    tokenizer.save(str(temporary))
    os.replace(temporary, tokenizer_path)


def encode_corpus(source: Path, output: Path, tokenizer_path: Path) -> dict:
    try:
        from tokenizers import Tokenizer
    except ImportError as error:
        raise RuntimeError(
            "The 'tokenizers' package is required for TinyStories preparation"
        ) from error

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    eos_token_id = tokenizer.token_to_id(EOS_TOKEN)
    if eos_token_id is None:
        raise RuntimeError("EOS token is missing from tokenizer")
    temporary = output.with_suffix(output.suffix + ".partial")
    output.parent.mkdir(parents=True, exist_ok=True)
    n_documents = 0
    n_tokens = 0
    with temporary.open("wb") as handle:
        for document in iter_documents(source):
            token_ids = tokenizer.encode(document, add_special_tokens=False).ids
            token_ids.append(eos_token_id)
            array = np.asarray(token_ids, dtype=np.uint16)
            if int(array.max(initial=0)) >= 2**16:
                raise RuntimeError("token ID cannot be represented by uint16")
            array.tofile(handle)
            n_documents += 1
            n_tokens += int(array.size)
            if n_documents % 100_000 == 0:
                print(
                    f"  encoded {n_documents:,} documents / {n_tokens:,} tokens",
                    flush=True,
                )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, output)
    return {
        "documents": n_documents,
        "tokens": n_tokens,
        "source_bytes": source.stat().st_size,
        "source_sha256": sha256_file(source),
        "binary_bytes": output.stat().st_size,
        "binary_sha256": sha256_file(output),
    }


def prepare(data_dir: Path, vocab_size: int, download: bool) -> dict:
    data_dir = data_dir.expanduser().resolve()
    raw_dir = data_dir / "raw"
    tokenizer_dir = data_dir / "tokenizer"
    encoded_dir = data_dir / "encoded"
    tokenizer_path = tokenizer_dir / "tokenizer.json"
    manifest_path = data_dir / "manifest.json"

    source_paths = {name: raw_dir / filename for name, filename in FILES.items()}
    for split, path in source_paths.items():
        if not path.exists():
            if not download:
                raise FileNotFoundError(
                    f"missing {path}; rerun with --download or place the file there"
                )
            print(f"Downloading {split}: {BASE_URL}/{FILES[split]}", flush=True)
            atomic_download(f"{BASE_URL}/{FILES[split]}?download=true", path)
        digest = sha256_file(path)
        expected = EXPECTED_SOURCE_SHA256.get(split)
        if expected is not None and digest != expected:
            raise RuntimeError(
                f"{split} SHA-256 mismatch: got {digest}, expected {expected}"
            )
        print(f"{split}: {path.stat().st_size:,} bytes, sha256={digest}")

    if not tokenizer_path.exists():
        train_tokenizer(source_paths["train"], tokenizer_path, vocab_size)
    else:
        print(f"Reusing tokenizer: {tokenizer_path}")

    try:
        import tokenizers
        from tokenizers import Tokenizer
    except ImportError as error:
        raise RuntimeError("The 'tokenizers' package is required") from error
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size() != vocab_size:
        raise RuntimeError("existing tokenizer has the wrong vocabulary size")
    eos_token_id = tokenizer.token_to_id(EOS_TOKEN)
    if eos_token_id is None:
        raise RuntimeError("existing tokenizer has no EOS token")

    split_metadata = {}
    for split, source in source_paths.items():
        output = encoded_dir / f"{split}.bin"
        if output.exists():
            print(f"Re-encoding {split} to verify a complete atomic artifact")
        else:
            print(f"Encoding {split}...", flush=True)
        split_metadata[split] = encode_corpus(source, output, tokenizer_path)

    manifest = {
        "format_version": 1,
        "dataset": "roneneldan/TinyStories",
        "dataset_revision": DATASET_REVISION,
        "vocab_size": vocab_size,
        "eos_token": EOS_TOKEN,
        "eos_token_id": eos_token_id,
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "tokenizers_version": tokenizers.__version__,
        "python_version": platform.python_version(),
        "byte_order": sys.byteorder,
        "dtype": "uint16",
        "train": split_metadata["train"],
        "validation": split_metadata["validation"],
    }
    data_dir.mkdir(parents=True, exist_ok=True)
    temporary_manifest = manifest_path.with_suffix(".json.partial")
    with temporary_manifest.open("w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary_manifest, manifest_path)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    prepare(args.data_dir, args.vocab_size, args.download)


if __name__ == "__main__":
    main()
