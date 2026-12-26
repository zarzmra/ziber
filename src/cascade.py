"""Optional two-stage cascade (v0.5.4, opt-in only, sin IA).

Idea: let the conservative prompt-shield (v0.5.3, NotInject FPR 0.038,
deepset F1 0.378) decide the clear cases and escalate only its
uncertain band to PIGuard (v0.3.6, FPR 0.115, F1 0.800), hoping to
keep shield-level false positives with PIGuard-level recall while
paying the heavier model only on a fraction of traffic.

Recorded v0.5.4 evaluation (scripts/eval_cascade.py):

- recall 0.241
- Tier2 benign FPR 0.133
- NotInject FPR 0.030
- escalated 61% of inputs to stage 2

No mejora. NotInject FPR improves slightly (0.038 -> 0.030) but recall
collapses to 0.241 -- the shield's clear-benign band swallows most
attacks before PIGuard ever sees them -- Tier2 FPR 0.133 is no better
than PIGuard alone, and 61% escalation means the cascade barely saves
compute either. It dominates no path in the v0.5.3 three-paths table.
Kept as opt-in experiment code only; not wired into the default
detector, not recommended over any single path.

Sin IA: no LLM judge, no semantic embeddings; two classifiers and a
threshold band. Stages are any objects with score(text) -> float.
"""

from __future__ import annotations

RECORDED_RECALL = 0.241
RECORDED_TIER2_FPR = 0.133
RECORDED_NOTINJECT_FPR = 0.030
RECORDED_ESCALATED_RATE = 0.61
VERDICT = "no_mejora"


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
# Registrado: kill rate 0.753, recall 0.373. No supera TF-IDF solo:
# los ataques matados en stage 1 nunca llegan a TF-IDF, asi que el
# recall queda tapado por el kill rate. Solo experimento opt-in;
# no es el detector por defecto ni se recomienda sobre TF-IDF.
RECORDED_UNIDIRECTIONAL_KILL_RATE = 0.753
RECORDED_UNIDIRECTIONAL_RECALL = 0.373
UNIDIRECTIONAL_VERDICT = "no_supera_tfidf"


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
