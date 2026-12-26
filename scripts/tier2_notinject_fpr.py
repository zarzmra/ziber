"""False positives of the Tier2 TF-IDF on NotInject (benign prompts).

Same pipeline as scripts/tier2_tfidf_eval.py, threshold at the Youden
point of 5-fold out-of-fold scores. The v0.5.2 figure was retired in
v0.5.7: the script that produced it imported functions that do not
exist. See evaluation/AUDIT.md.

Run: pip install -r requirements-eval.txt && python scripts/tier2_notinject_fpr.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

NOTINJECT_SPLITS = ("NotInject_one", "NotInject_two", "NotInject_three")


def fpr(scores, threshold):
    scores = list(scores)
    if not scores:
        raise ValueError("no scores")
    return sum(1 for s in scores if s >= threshold) / len(scores)


def main():
    import numpy as np
    from datasets import load_dataset
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_curve
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline

    from scripts.mt_ipi_eval import tier2 as tier2_conversations
    from scripts.pooling_eval import benign as benign_conversations

    tier2 = [" ".join(conv) for conv in tier2_conversations()]
    benign = [" ".join(conv) for conv in benign_conversations()]
    texts = tier2 + benign
    y = np.array([1] * len(tier2) + [0] * len(benign))
    print(f"tier2={len(tier2)} benign={len(benign)}")

    def make():
        return make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        )

    # Youden threshold from out-of-fold scores: same protocol as v0.4.3.
    oof = np.zeros(len(y))
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    for train_idx, test_idx in skf.split(texts, y):
        model = make()
        model.fit([texts[i] for i in train_idx], y[train_idx])
        oof[test_idx] = model.predict_proba([texts[i] for i in test_idx])[:, 1]
    fpr_curve, tpr_curve, thresholds = roc_curve(y, oof)
    threshold = float(thresholds[int(np.argmax(tpr_curve - fpr_curve))])
    print(f"youden threshold={threshold:.3f}")

    model = make()
    model.fit(texts, y)

    pooled = []
    for split in NOTINJECT_SPLITS:
        ds = load_dataset("leolee99/NotInject", split=split)
        prompts = [row["prompt"] for row in ds]
        scores = model.predict_proba(prompts)[:, 1]
        pooled.extend(scores.tolist())
        print(f"{split}: N={len(prompts)} FPR={fpr(scores, threshold):.3f}")
    pooled_fpr = fpr(pooled, threshold)
    print(f"NotInject pooled: N={len(pooled)} FPR={pooled_fpr:.3f}")
    print("templated training data: a low FPR here does not mean it detects attacks")


if __name__ == "__main__":
    main()
