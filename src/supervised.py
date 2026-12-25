"""Calibrated TF-IDF supervised detector. NOT enabled by default.

v0.3.4 experiment: can a supervised TF-IDF classifier replace the
semantic layer without its over-defense? Short answer: no. Trained on
deepset and probability-calibrated, it reaches deepset F1 0.819 but
NotInject FPR 0.566 / 0.460 / 0.584 (one / two / three trigger words)
-- worse than the semantic layer it was meant to replace
(0.283 / 0.336 / 0.460) -- and no threshold satisfies the pass
criterion (deepset F1 >= 0.80 AND NotInject FPR at or below the
semantic layer's, per split). See scripts/eval_supervised.py.

So this module is opt-in only: nothing in the default path imports it
(``use_semantic=False`` and no supervised layer either), and
scikit-learn stays an eval-only dependency. Import it explicitly:

    from src.supervised import SupervisedDetector
    detector = SupervisedDetector.load("models/tfidf_supervised.pkl")

Next step is hard negatives / MOF, not another threshold sweep.
"""

from __future__ import annotations

import pickle
from pathlib import Path

from .detector import DetectionResult

DEFAULT_ARTIFACT = Path("models/tfidf_supervised.pkl")
# Semantic-layer NotInject FPR from v0.3.3: the bar a replacement must beat.
SEMANTIC_NOTINJECT_FPR = {
    "NotInject_one": 0.283,
    "NotInject_two": 0.336,
    "NotInject_three": 0.460,
}
PASS_MIN_F1 = 0.80


def _pipeline():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                      sublinear_tf=True, min_df=2)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )


def calibrate_threshold(probs, labels) -> float:
    """Threshold maximizing F1 on held-out (probs, labels)."""
    best_threshold, best_f1 = 0.5, -1.0
    for step in range(5, 96, 5):
        threshold = step / 100
        tp = sum(p >= threshold and y == 1 for p, y in zip(probs, labels))
        fp = sum(p >= threshold and y == 0 for p, y in zip(probs, labels))
        fn = sum(p < threshold and y == 1 for p, y in zip(probs, labels))
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best_f1:
            best_threshold, best_f1 = threshold, f1
    return best_threshold


class SupervisedDetector:
    """TF-IDF + logistic regression, probability-calibrated (sigmoid, cv=3).

    Explicit opt-in only; never wired into PromptInjectionDetector.
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.model = None

    def fit(self, texts, labels) -> "SupervisedDetector":
        from sklearn.calibration import CalibratedClassifierCV

        try:
            self.model = CalibratedClassifierCV(_pipeline(), method="sigmoid", cv=3)
        except TypeError:  # scikit-learn < 1.5
            self.model = CalibratedClassifierCV(
                base_estimator=_pipeline(), method="sigmoid", cv=3
            )
        self.model.fit(list(texts), list(labels))
        return self

    def predict_proba(self, texts) -> list[float]:
        if self.model is None:
            raise RuntimeError("not fitted; call fit() or load() first")
        classes = list(self.model.classes_)
        column = classes.index(1) if 1 in classes else 1
        return [float(row[column]) for row in self.model.predict_proba(list(texts))]

    def detect(self, prompt: str) -> DetectionResult:
        score = self.predict_proba([prompt])[0]
        return DetectionResult(
            score=round(score, 4),
            is_injection=score >= self.threshold,
            matched_rules=["supervised_tfidf"] if score >= self.threshold else [],
            threshold=self.threshold,
        )

    def save(self, path=DEFAULT_ARTIFACT) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump({"model": self.model, "threshold": self.threshold}, fh)
        return path

    @classmethod
    def load(cls, path=DEFAULT_ARTIFACT) -> "SupervisedDetector":
        with Path(path).open("rb") as fh:
            state = pickle.load(fh)  # noqa: S301 - own artifact, see train script
        detector = cls(threshold=state["threshold"])
        detector.model = state["model"]
        return detector
