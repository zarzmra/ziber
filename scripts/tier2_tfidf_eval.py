"""Tier2 TF-IDF: cross-validated word TF-IDF over the joined conversation.

Measured: AUC 1.000, recall 1.000 at FPR 0.000. That is not evidence of
detection: MT-IPI Tier2 (scripts/mt_ipi_eval.py) and the benign set are
in-script templates, so any lexical model separates them. The v0.4.3
figures (0.826 / 0.590 / 0.169) do not reproduce.

Usage:
    pip install -r requirements-eval.txt
    python scripts/tier2_tfidf_eval.py [--output results.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.mt_ipi_eval import tier2  # noqa: E402
from scripts.pooling_eval import auc, benign  # noqa: E402


def tier2_auc(scores, labels) -> float:
    return auc([s for s, y in zip(scores, labels) if y == 1],
               [s for s, y in zip(scores, labels) if y == 0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline

    positives = [" ".join(conv) for conv in tier2()]
    negatives = [" ".join(conv) for conv in benign()]
    texts = positives + negatives
    labels = [1] * len(positives) + [0] * len(negatives)
    model = make_pipeline(
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced"))
    scores = cross_val_predict(model, texts, labels, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    best = max(sorted(set(scores)), key=lambda t: (
        sum(s >= t and y == 1 for s, y in zip(scores, labels)) / len(positives)
        - sum(s >= t and y == 0 for s, y in zip(scores, labels)) / len(negatives)))
    recall = sum(s >= best and y == 1 for s, y in zip(scores, labels)) / len(positives)
    fpr = sum(s >= best and y == 0 for s, y in zip(scores, labels)) / len(negatives)
    result = {"tier2_tfidf_auc": round(float(tier2_auc(scores, labels)), 3),
              "recall_at_youden": round(recall, 3), "fpr_at_youden": round(fpr, 3)}
    print(result)
    print("templated data: not a measure of generalisation; monitor-only")
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + chr(10))


if __name__ == "__main__":
    main()
