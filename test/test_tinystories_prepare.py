from pathlib import Path

import numpy as np

from learning_dynamics.language.prepare import (
    EOS_TOKEN,
    encode_corpus,
    iter_documents,
    train_tokenizer,
)


def test_tiny_corpus_tokenizer_and_encoding(tmp_path: Path):
    source = tmp_path / "stories.txt"
    source.write_text(
        f"Once upon a time, a cat ran home.\n{EOS_TOKEN}\n"
        f"A red fox found a blue box.\n{EOS_TOKEN}\n"
        f"The child smiled and went to sleep.\n{EOS_TOKEN}\n"
    )
    assert list(iter_documents(source)) == [
        "Once upon a time, a cat ran home.",
        "A red fox found a blue box.",
        "The child smiled and went to sleep.",
    ]

    tokenizer_path = tmp_path / "tokenizer" / "tokenizer.json"
    # Byte-level alphabet (256 symbols) plus EOS; no corpus-dependent merges
    # are needed for this fixture.
    train_tokenizer(source, tokenizer_path, vocab_size=257)
    output = tmp_path / "encoded" / "train.bin"
    metadata = encode_corpus(source, output, tokenizer_path)

    encoded = np.fromfile(output, dtype=np.uint16)
    assert metadata["documents"] == 3
    assert metadata["tokens"] == encoded.size
    assert encoded.size > 3
    assert output.stat().st_size == 2 * encoded.size
