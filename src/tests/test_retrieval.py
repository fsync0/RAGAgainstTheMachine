"""Tests for retrieval tokenization."""

import unittest

from src.retrieval.tokenizer import tokenize


class TokenizerTest(unittest.TestCase):
    """Check stop-word removal, identifier splitting, and stemming."""

    def test_tokenize_handles_identifiers_stopwords_and_stems(self) -> None:
        """Split snake/camel identifiers, drop stopwords, and add stems."""
        tokens = tokenize("How is PagedAttention_v2 reranking?")

        self.assertNotIn("how", tokens)
        self.assertNotIn("is", tokens)
        self.assertIn("pagedattention_v2", tokens)
        self.assertIn("paged", tokens)
        self.assertIn("attention", tokens)
        self.assertIn("v2", tokens)
        self.assertIn("reranking", tokens)
        self.assertIn("rerank", tokens)

    def test_tokenize_splits_common_identifier_styles(self) -> None:
        """Split camel, Pascal, snake, and acronym identifiers."""
        tokens = tokenize(
            "camelCaseExample PascalCaseExample snake_case_example "
            "kebab-case-example some-mixed_string HTTPResponseCode"
        )

        for part in (
            "camel", "case", "example", "pascal", "snake", "kebab",
            "mixed", "string", "http", "response", "code",
        ):
            self.assertIn(part, tokens)

    def test_tokenize_returns_empty_for_empty_or_stopwords(self) -> None:
        """Return no tokens for empty text or stop-word-only queries."""
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("What is this for?"), [])
