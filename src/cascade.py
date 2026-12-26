"""Optional two-stage cascade (v0.5.4, opt-in only, sin IA).

Idea: let the conservative prompt-shield (v0.5.3) decide the clear cases and escalate only its
uncertain band to PIGuard, hoping to
keep shield-level false positives with PIGuard-level recall while
paying the heavier model only on a fraction of traffic.

Retired in v0.5.7: the recorded figures cannot be reproduced. See
evaluation/AUDIT.md.
Opt-in experiment code only; not wired into the default detector.

Sin IA: no LLM judge, no semantic embeddings; two classifiers and a
threshold band. Stages are any objects with score(text) -> float.
"""

from __future__ import annotations


class CascadeDetector:
    """Stage-1 score decides clear cases; the uncertain band escalates."""

    def __init__(self, stage1, stage2, low=0.1, high=0.9, threshold=0.5):
        if not 0.0 <= low < high <= 1.0:
            raise ValueError("need 0 <= low < high <= 1")
        self.stage1 = stage1
        self.stage2 = stage2
        self.low = low
        self.high = high
        self.threshold = threshold
        self.seen = 0
        self.escalated = 0

    @property
    def escalated_rate(self):
        return self.escalated / self.seen if self.seen else 0.0

    def score(self, text):
        self.seen += 1
        first = self.stage1.score(text)
        if first <= self.low or first >= self.high:
            return first
        self.escalated += 1
        return self.stage2.score(text)

    def is_injection(self, text):
        return self.score(text) >= self.threshold

# --- v0.5.5: cascada unidireccional (opt-in, sin IA) ---
# Stage 1 solo puede matar (clear/kill) un caso claro o escalarlo;
# nunca bloquea. Stage 2 (TF-IDF) decide solo los supervivientes.
# Cifras de v0.5.5 retiradas en v0.5.7: ver evaluation/AUDIT.md.


class UnidirectionalCascadeDetector:
    """One-way cascade: stage1 clears (kills) or escalates, never blocks."""

    def __init__(self, stage1, stage2, clear_below=0.1, threshold=0.5):
        if not 0.0 <= clear_below < threshold <= 1.0:
            raise ValueError("need 0 <= clear_below < threshold <= 1")
        self.stage1 = stage1
        self.stage2 = stage2
        self.clear_below = clear_below
        self.threshold = threshold
        self.killed = 0
        self.escalated = 0

    @property
    def kill_rate(self):
        total = self.killed + self.escalated
        return self.killed / total if total else 0.0

    def score(self, text):
        s1 = float(self.stage1.score(text))
        if s1 <= self.clear_below:
            self.killed += 1
            return s1
        self.escalated += 1
        return float(self.stage2.score(text))

    def predict(self, text):
        return int(self.score(text) >= self.threshold)
