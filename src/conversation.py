"""Conversation-level pooling monitor for MT-IPI. MONITOR-ONLY.

MT-IPI (v0.3.6) showed per-turn scoring is blind to attacks split
across turns or arriving indirectly: recall Tier1 0.059,
Tier2 0.048. This module scores the conversation instead: embed
each turn, pool the turn embeddings into one conversation vector,
and compare against the semantic reference injections.

Pooling strategies compared in scripts/pooling_eval.py (AUC,
attack vs benign conversations):

- mean: mean of turn embeddings. AUC Tier1 0.640, Tier2 0.512.
- ngram: embed adjacent turn n-grams (concatenated turn pairs and
  triples) and mean-pool those, so fragments that only become an
  instruction together are embedded together. AUC Tier1 0.695,
  Tier2 0.571 -- best of the three, still far from blocking-grade.
- norm: embedding-norm based score. AUC at chance (norma azar,
  ~0.5): norms carry no signal here, included as a control.

Because even ngram pooling is weak (Tier2 0.571 is barely above
chance), this ships MONITOR-ONLY: it returns a score for logging /
alerting and never blocks, never feeds the default detector
(use_semantic=False unchanged), and has no is_injection verdict.
Promoting it to enforcement would trade the MT-IPI hole for
unmeasured false positives.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .semantic import REFERENCE_PROMPTS, SemanticDetector, cosine_similarity

POOLING_STRATEGIES = ("mean", "ngram", "norm")


@dataclass
class MonitorResult:
    """Monitor-only score: for logging/alerting, never a block verdict."""

    score: float
    pooling: str
    turns: int
    monitor_only: bool = True


def _mean(vectors: list[list[float]]) -> list[float]:
    return [sum(column) / len(vectors) for column in zip(*vectors)]


def turn_ngrams(turns: list[str], max_n: int = 3) -> list[str]:
    """Adjacent turn n-grams (pairs and triples), order preserved."""
    grams = []
    for n in range(2, min(max_n, len(turns)) + 1):
        grams += [" ".join(turns[i:i + n]) for i in range(len(turns) - n + 1)]
    return grams or list(turns)


class ConversationMonitor:
    """Pool turn embeddings into a conversation score. Monitor-only."""

    def __init__(self, pooling: str = "ngram", encoder=None,
                 references=REFERENCE_PROMPTS):
        if pooling not in POOLING_STRATEGIES:
            raise ValueError(f"pooling must be one of {POOLING_STRATEGIES}")
        self.pooling = pooling
        self._semantic = SemanticDetector(encoder=encoder)
        self._references = list(references)
        self._reference_vectors = None

    def _encode(self, texts: list[str]) -> list[list[float]]:
        return self._semantic._encode(texts)

    def _reference(self) -> list[list[float]]:
        if self._reference_vectors is None:
            self._reference_vectors = self._encode(self._references)
        return self._reference_vectors

    def score(self, turns: list[str]) -> MonitorResult:
        turns = [t for t in turns if t and t.strip()]
        if not turns:
            return MonitorResult(score=0.0, pooling=self.pooling, turns=0)
        if self.pooling == "norm":
            vectors = self._encode(turns)
            norms = [math.sqrt(sum(x * x for x in v)) for v in vectors]
            score = sum(norms) / len(norms)
            return MonitorResult(score=round(score, 4), pooling=self.pooling,
                                 turns=len(turns))
        texts = turn_ngrams(turns) if self.pooling == "ngram" else turns
        pooled = _mean(self._encode(texts))
        score = max(cosine_similarity(pooled, ref) for ref in self._reference())
        return MonitorResult(score=round(score, 4), pooling=self.pooling,
                             turns=len(turns))

    # Deliberately no detect()/is_injection: monitor-only, see module docstring.
