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
    """Split text into short lowercase words for BM25."""
    tokens: list[str] = []
    for raw in text.translate(_PUNCT_TO_SPACE).split():
        words = [raw.lower(), *to_lower(raw).split()]
        for word in dict.fromkeys(words):  # removes doubles
            if word not in _STOPWORDS:
                tokens.append(str(_STEMMER.stem(word)))
    return tokens
