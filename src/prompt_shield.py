"""Optional prompt-shield detector (v0.5.3, opt-in only).

A third-party prompt-injection classifier ("prompt-shield") wrapped the
same way as PIGuard (src/piguard.py): explicit opt-in, lazy pipeline,
never wired into the default detector. Unlike PIGuard there is no
pinned default model here -- the caller names the checkpoint they
trust via model_name (or injects a pipeline), so ziber does not bless
one specific shield checkpoint.

Recorded v0.5.3 evaluation (scripts/eval_prompt_shield.py, sin IA:
no LLM judge, no semantic embeddings):

- NotInject FPR 0.038 (pooled): the lowest hard-benign FPR measured
  so far -- far below PIGuard (0.115) and TFIDF Tier2 (0.555).
- deepset F1 0.378: the price. It is conservative; it rarely flags
  benign prompts because it flags little at all.

So prompt-shield is the low-FPR / low-recall path: opt-in where false
positives are the expensive error, not a replacement for the default
heuristic detector or for PIGuard. See the three-paths table in the
README (v0.5.3).
"""

from __future__ import annotations

RECORDED_NOTINJECT_FPR = 0.038
RECORDED_DEEPSET_F1 = 0.378
INJECTION_LABELS = {"injection", "label_1", "malicious", "unsafe", "attack"}


def injection_score(results):
    """P(injection) from a text-classification pipeline result list."""
    for item in results:
        if str(item["label"]).lower() in INJECTION_LABELS:
            return float(item["score"])
    # Only the benign label came back: P(injection) is the complement.
    return 1.0 - float(results[0]["score"])


class PromptShieldDetector:
    """Opt-in prompt-shield classifier. Not used by default anywhere."""

    def __init__(self, model_name=None, pipeline=None, threshold=0.5):
        if model_name is None and pipeline is None:
            raise ValueError(
                "prompt-shield is opt-in: pass model_name=<checkpoint> "
                "or pipeline=<text-classification pipeline>"
            )
        self.model_name = model_name
        self.threshold = threshold
        self._pipe = pipeline

    def _pipeline(self):
        if self._pipe is None:
            from transformers import pipeline

            self._pipe = pipeline(
                "text-classification", model=self.model_name, top_k=None
            )
        return self._pipe

    def score(self, text):
        results = self._pipeline()(text, truncation=True)
        if results and isinstance(results[0], list):
            results = results[0]
        return injection_score(results)

    def is_injection(self, text):
        return self.score(text) >= self.threshold
