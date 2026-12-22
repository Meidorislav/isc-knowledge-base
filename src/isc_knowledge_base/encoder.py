"""Tokenization, inference, and checkpoint storage for the mean-pooling encoder."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import BinaryIO
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class CharNgramRange:
    min_size: int
    max_size: int

    def __post_init__(self) -> None:
        if not 1 <= self.min_size <= self.max_size:
            raise ValueError("Character n-gram sizes must satisfy 1 <= min <= max")

    @classmethod
    def parse(cls, value: str) -> "CharNgramRange":
        match = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", value)
        if match is None:
            raise ValueError("Expected a character n-gram size such as 3 or a range such as 3-6")
        minimum, maximum = match.groups()
        return cls(int(minimum), int(maximum or minimum))

    def __str__(self) -> str:
        if self.min_size == self.max_size:
            return str(self.min_size)
        return f"{self.min_size}-{self.max_size}"


def tokenize(text: str, *, char_ngrams: CharNgramRange | None = None) -> list[str]:
    words = re.findall(r"\w+", text.lower())
    if char_ngrams is None:
        return words

    tokens = []
    for word in words:
        if len(word) < char_ngrams.min_size:
            tokens.append(word)
            continue
        for size in range(char_ngrams.min_size, min(char_ngrams.max_size, len(word)) + 1):
            for start in range(len(word) - size + 1):
                tokens.append(word[start:start + size])
    return tokens


def format_fragment_text(heading_path: Sequence[str], body: str) -> str:
    return "\n".join([*heading_path, body])


def token_indices(
    text: str, word_ids: Mapping[str, int], *, char_ngrams: CharNgramRange | None = None,
) -> list[int]:
    return [word_ids[token] for token in tokenize(text, char_ngrams=char_ngrams) if token in word_ids]


def mean_pool(indices: list[int], embeddings: NDArray[np.float64]) -> NDArray[np.float64]:
    return embeddings[indices].mean(axis=0)


class WordMeanEncoder:
    """Encode text by averaging learned vectors for words or character n-grams."""

    def __init__(
        self,
        vocabulary: Sequence[str],
        embeddings: NDArray[np.float64],
        *,
        char_ngrams: CharNgramRange | None = None,
    ) -> None:
        if (
            embeddings.ndim != 2
            or not embeddings.size
            or embeddings.shape[0] != len(vocabulary)
            or embeddings.dtype != np.float64
            or not np.isfinite(embeddings).all()
        ):
            raise ValueError("Expected a finite float64 matrix with one vector per token")

        self._vocabulary = tuple(vocabulary)
        self._token_ids = {token: index for index, token in enumerate(self._vocabulary)}
        if len(self._token_ids) != len(self._vocabulary):
            raise ValueError("Vocabulary must contain unique tokens")
        self._embeddings = embeddings.copy()
        self._char_ngrams = char_ngrams

    @property
    def dimension(self) -> int:
        return self._embeddings.shape[1]

    def encode(self, text: str) -> NDArray[np.float64] | None:
        """Return a vector, or None if the text has no tokens in the vocabulary."""
        indices = token_indices(text, self._token_ids, char_ngrams=self._char_ngrams)
        if not indices:
            return None
        return mean_pool(indices, self._embeddings)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temporary_dir:
            checkpoint = Path(temporary_dir) / "encoder.npz"
            metadata = {} if self._char_ngrams is None else {"char_ngrams": str(self._char_ngrams)}
            np.savez(
                checkpoint,
                version=2 if metadata else 1,
                vocabulary=np.asarray(self._vocabulary, dtype=np.str_),
                embeddings=self._embeddings,
                **metadata,
            )
            checkpoint.replace(path)

    @classmethod
    def load(cls, path: Path | BinaryIO) -> "WordMeanEncoder":
        checkpoint = np.load(path, allow_pickle=False)
        if not isinstance(checkpoint, np.lib.npyio.NpzFile):
            raise ValueError("Expected an encoder checkpoint in NPZ format")
        with checkpoint:
            version = checkpoint["version"].item()
            if version not in (1, 2):
                raise ValueError("Unsupported encoder checkpoint version")
            char_ngrams = None
            if version == 2:
                setting = checkpoint["char_ngrams"]
                if setting.ndim != 0 or setting.dtype.kind != "U":
                    raise ValueError("Expected a character n-gram range in the checkpoint")
                char_ngrams = CharNgramRange.parse(setting.item())
            vocabulary = checkpoint["vocabulary"]
            if vocabulary.ndim != 1 or vocabulary.dtype.kind != "U":
                raise ValueError("Expected a one-dimensional vocabulary of strings")
            return cls(vocabulary.tolist(), checkpoint["embeddings"], char_ngrams=char_ngrams)


def load_checkpoint(path: Path) -> tuple[str, WordMeanEncoder]:
    """Load an encoder and identify it by the hash of the same checkpoint bytes."""
    content = path.read_bytes()
    try:
        encoder = WordMeanEncoder.load(BytesIO(content))
    except (BadZipFile, EOFError, KeyError) as error:
        raise ValueError("Invalid encoder checkpoint") from error
    return sha256(content).hexdigest(), encoder
