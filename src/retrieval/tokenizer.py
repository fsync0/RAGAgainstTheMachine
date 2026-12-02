"""Convert text into tokens for BM25."""

import string

_PUNCT_TO_SPACE = str.maketrans(
    {char: " " for char in string.punctuation if char != "_"}
)


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase tokens."""
    cleaned = text.lower().translate(_PUNCT_TO_SPACE)
    tokens: list[str] = []
    for token in cleaned.split():
        tokens.append(token)
        if "_" in token:
            tokens.extend(part for part in token.split("_") if part)
    return tokens
