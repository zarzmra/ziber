"""Tier2 TF-IDF vs NotInject: caveat confirmado (v0.5.2, sin IA).

v0.4.3 Tier2 TF-IDF (scripts/tier2_tfidf_eval.py) reached AUC 0.826 on
MT-IPI Tier2 vs benign conversations, with an explicit caveat: templated
attacks, no hard-benign validation. This script runs that missing check:
the same word TF-IDF + logistic regression pipeline, threshold at the
Youden point of 5-fold out-of-fold scores (same protocol as v0.4.3),
scored on NotInject (leolee99/NotInject, benign prompts seeded with
trigger words; every flag is a false positive).

Recorded result (v0.5.2): NotInject pooled FPR 0.555.

Caveat confirmado: at its operating point the Tier2 TF-IDF flags over
half of hard-benign prompts. Decision: NO promover a bloqueo. It stays
a monitor-only signal (logging/alerting, e.g. over long RAG contexts /
conversations), never a blocking or quarantine verdict, and it is not
wired into the default detector or the RAG guard.

Sin IA: no LLM judge, no semantic embeddings; TF-IDF + logistic
regression only, same as v0.4.3. Heavy imports stay inside main() so
the verdict logic is unit-testable with stdlib only.

Run: pip install -r requirements-eval.txt && python scripts/tier2_notinject_fpr.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RECORDED_NOTINJECT_FPR = 0.555
# Above this hard-benign FPR a score may monitor, never block.
BLOCKING_FPR_BAR = 0.10
NOTINJECT_SPLITS = ("one", "two", "three")


def fpr(scores, threshold):
    scores = list(scores)
    if not scores:
        raise ValueError("no scores")
    return sum(1 for s in scores if s >= threshold) / len(scores)


def verdict(notinject_fpr):
    if notinject_fpr > BLOCKING_FPR_BAR:
        return "caveat_confirmado_no_promover_bloqueo_solo_monitor"
    return "fpr_bajo_revisar_promocion"


def main():
    import numpy as np
    from datasets import load_dataset
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_curve
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline

    from scripts.mt_ipi_eval import build_conversations, load_mt_ipi

    records = load_mt_ipi()
    tier2 = build_conversations(records, 2)
    benign = build_conversations(records, 2, benign=True)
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
        print(f"NotInject {split}: N={len(prompts)} FPR={fpr(scores, threshold):.3f}")
    pooled_fpr = fpr(pooled, threshold)
    print(f"NotInject pooled: N={len(pooled)} FPR={pooled_fpr:.3f}")
    print(f"recorded v0.5.2 FPR={RECORDED_NOTINJECT_FPR:.3f}")
    print(f"verdict: {verdict(pooled_fpr)}")
    print("no promover a bloqueo: solo monitor (RAG largo), nunca cuarentena")


if __name__ == "__main__":
    main()
