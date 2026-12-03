"""Convert text into tokens for BM25."""

import string

from caseutil import to_lower
from nltk.stem import PorterStemmer
from stopwords import get_stopwords

_PUNCT_TO_SPACE = str.maketrans(
    {char: " " for char in string.punctuation if char != "_"}
)
_STEMMER = PorterStemmer()
_STOPWORDS = frozenset(get_stopwords("english"))


def tokenize(text: str) -> list[str]:
    """Convert text into normalized lowercase tokens."""
    tokens: list[str] = []
    for raw in text.translate(_PUNCT_TO_SPACE).split():
        low = raw.lower()
        if low not in _STOPWORDS:
            tokens.append(low)

        for part in to_lower(raw).split():
            part = part.lower()
            if part != low and part not in _STOPWORDS:
                tokens.append(part)

        if len(low) > 4 and "_" not in low:
            stem = str(_STEMMER.stem(low))
            if stem != low and stem not in _STOPWORDS:
                tokens.append(stem)
    return tokens
