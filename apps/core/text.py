"""Small, dependency-light text utilities shared by indexing, retrieval and offline reasoning."""

import re
from collections.abc import Mapping
from functools import lru_cache

from py_rust_stemmers import SnowballStemmer

_STEMMER = SnowballStemmer("english")

STOPWORDS = frozenset(
    [
        "a",
        "about",
        "after",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "for",
        "from",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "more",
        "most",
        "my",
        "no",
        "nor",
        "not",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "out",
        "over",
        "own",
        "per",
        "please",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "us",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
    ]
)

# Keeps "14.2", "HX-200", "CHG-4471" and "2025/118" in one piece: exact references are what
# keyword search is for, so the tokenizer must not break them apart.
_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")

_ABBREVIATIONS = (
    "e.g.",
    "i.e.",
    "etc.",
    "vs.",
    "approx.",
    "no.",
    "dr.",
    "mr.",
    "ms.",
    "inc.",
    "ltd.",
    "co.",
    "fig.",
)
_SENTENCE_GAP = re.compile(r"[.!?][\"')\]]*(\s+)(?=[\"'(\[]?[A-Z0-9])")


@lru_cache(maxsize=50_000)
def stem(token: str) -> str:
    return token if any(c.isdigit() for c in token) else _STEMMER.stem_word(token)


def tokenize(text: str) -> list[str]:
    """Lower-cased, stemmed content words. References such as "14.2" survive unchanged."""
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences. Each line is its own unit, so table rows and list items stay whole."""
    sentences: list[str] = []
    for line in text.splitlines():
        line = line.strip().lstrip("-*•").strip()
        if not line:
            continue
        start = 0
        for gap in _SENTENCE_GAP.finditer(line):
            if line[start : gap.start(1)].lower().endswith(_ABBREVIATIONS):
                continue
            sentences.append(line[start : gap.start(1)])
            start = gap.end(1)
        sentences.append(line[start:])
    return sentences


def in_context(sentence: str, metadata: Mapping) -> str:
    """A sentence with its document title and heading, which is how a model should judge it.

    "Invoices are payable within 45 days." only answers a question about Nordwind if it is clear that it
    comes from the Nordwind agreement.
    """
    place = ", ".join(filter(None, [metadata.get("title"), metadata.get("section")]))
    return f"{place}: {sentence}" if place else sentence


def normalise(name: str) -> str:
    """Key for comparing names: case, punctuation and leading articles do not matter."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    return re.sub(r"^(?:the|a|an) ", "", cleaned)
