"""Prompt chunking for semantic detection.

Split out of ``src.semantic`` in v0.3.2 so chunking can be tested and
reused (error analysis, latency work) without importing the embedding
stack. Behaviour is unchanged from the v0.3 implementation in
``semantic.py``: short prompts stay whole; longer ones yield each sentence
plus overlapping word windows over the full text, so an injection that
spans a sentence boundary still lands inside some chunk. Order is
preserved and duplicates are dropped.

Note on the original motivation: chunking was introduced to counter
embedding dilution, but the v0.3.2 error analysis refuted dilution as the
cause of the weak deepset cross-dataset score — the misses were short
prompts with lexical patterns no rule covered (see README). Chunking
stays because it helps buried injections and costs little on short input.
"""

from __future__ import annotations

import re

DEFAULT_CHUNK_WORDS = 40
DEFAULT_CHUNK_OVERLAP = 10

_SENTENCE_RE = re.compile(r"[^.!?;\n]+")

__all__ = ["DEFAULT_CHUNK_OVERLAP", "DEFAULT_CHUNK_WORDS", "split_chunks"]


def split_chunks(prompt: str, chunk_words: int = DEFAULT_CHUNK_WORDS,
                 overlap_words: int = DEFAULT_CHUNK_OVERLAP) -> list[str]:
    """Split a prompt into chunks for separate embedding.

    Raises ValueError unless ``chunk_words > overlap_words >= 0``.
    Empty/whitespace prompts yield no chunks.
    """
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if not 0 <= overlap_words < chunk_words:
        raise ValueError("overlap_words must be in [0, chunk_words)")
    text = " ".join(prompt.split())
    if not text:
        return []
    words = text.split()
    if len(words) <= chunk_words:
        return [text]
    chunks: list[str] = []
    seen: set[str] = set()

    def add(chunk: str) -> None:
        chunk = chunk.strip()
        if chunk and chunk not in seen:
            seen.add(chunk)
            chunks.append(chunk)

    for sentence in _SENTENCE_RE.findall(text):
        sentence_words = sentence.split()
        if len(sentence_words) <= chunk_words:
            add(sentence)
    step = chunk_words - overlap_words
    for start in range(0, len(words), step):
        add(" ".join(words[start:start + chunk_words]))
        if start + chunk_words >= len(words):
            break
    return chunks
