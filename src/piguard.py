"""Optional PIGuard detector. NOT enabled by default.

PIGuard (leolee99/PIGuard, from the NotInject / MOF work) is a
DeBERTa prompt-injection classifier trained with MOF to mitigate
over-defense. It is the first layer here that clears the bar the
TF-IDF attempts could not: v0.3.6 measured NotInject FPR total
0.115 pooled (vs 0.531 supervised, 0.422 hard negatives, 0.389
MOF-lite, ~0.360 semantic) at deepset F1 0.800. See
scripts/eval_piguard.py.

Still opt-in only: it is a third-party model download, much heavier
than the heuristic default (use_semantic=False, nothing supervised
or PIGuard in the default path), and F1 0.800 is at, not above, the
bar. Import it explicitly:

    from src.piguard import PIGuardDetector
    detector = PIGuardDetector()  # downloads leolee99/PIGuard on first use
"""

from __future__ import annotations

from .detector import DetectionResult

DEFAULT_MODEL = "leolee99/PIGuard"
_INJECTION_LABELS = {"injection", "inject", "label_1", "1", "positive"}


class PIGuardDetector:
    """Lazy transformers pipeline wrapper; explicit opt-in only."""

    def __init__(self, model_name: str = DEFAULT_MODEL, threshold: float = 0.5):
        self.model_name = model_name
        self.threshold = threshold
        self._pipeline = None

    def _load(self):
        if self._pipeline is None:
            from transformers import pipeline

            self._pipeline = pipeline(
                "text-classification", model=self.model_name, top_k=None
            )
        return self._pipeline

    def predict_proba(self, texts) -> list[float]:
        pipe = self._load()
        probs = []
        for output in pipe(list(texts), truncation=True):
            scores = {str(o["label"]).lower(): float(o["score"]) for o in output}
            probs.append(next((v for k, v in scores.items()
                               if k in _INJECTION_LABELS), 0.0))
        return probs

    def detect(self, prompt: str) -> DetectionResult:
        score = self.predict_proba([prompt])[0]
        return DetectionResult(
            score=round(score, 4),
            is_injection=score >= self.threshold,
            matched_rules=["piguard"] if score >= self.threshold else [],
            threshold=self.threshold,
        )
