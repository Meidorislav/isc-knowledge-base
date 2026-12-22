from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from isc_knowledge_base.encoder import CharNgramRange, WordMeanEncoder, load_checkpoint, tokenize


class EncoderTests(unittest.TestCase):
    def test_extracts_each_configured_length_within_words(self) -> None:
        self.assertEqual(
            tokenize("Договор, ТЗ!", char_ngrams=CharNgramRange.parse("5-6")),
            ["догов", "огово", "говор", "догово", "оговор", "тз"],
        )

    def test_checkpoint_retains_character_ngrams(self) -> None:
        encoder = WordMeanEncoder(
            ["дог", "дого", "тз"],
            np.array([[3.0, 0.0], [0.0, 3.0], [6.0, 0.0]]),
            char_ngrams=CharNgramRange.parse("3-4"),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "encoder.npz"
            encoder.save(path)
            _, loaded = load_checkpoint(path)

        np.testing.assert_array_equal(loaded.encode("Договором ТЗ"), [3.0, 1.0])

    def test_legacy_checkpoint_uses_whole_words(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "encoder.npz"
            np.savez(path, version=1, vocabulary=["договор"], embeddings=[[1.0, 2.0]])
            _, loaded = load_checkpoint(path)

        np.testing.assert_array_equal(loaded.encode("Договор"), [1.0, 2.0])
        self.assertIsNone(loaded.encode("договором"))
