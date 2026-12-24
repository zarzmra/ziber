"""TF-IDF + logistic regression baseline.

A supervised baseline to keep the unsupervised layers honest: if a plain
TF-IDF classifier trained on the train split beats the heuristic and
semantic layers by a wide margin, the gap is in the approach, not the data.

v0.3 result: F1 0.841 on the deepset/prompt-injections test split, against
0.154 (heuristic), 0.306 (semantic) and 0.581 (chunking @ 0.27). The
baseline sees labelled training data and the layers do not, so this is a
reference point, not a like-for-like competitor.

With --cross-dataset the model trained on deepset train is also evaluated,
unchanged, on the safe-guard and jailbreak datasets used by
scripts/cross_dataset_eval.py, so supervised transfer can be compared
with the unsupervised layers on the same footing.

Usage:
    pip install -r requirements-eval.txt
    python scripts/baseline_tfidf.py [--cross-dataset]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATASET = "deepset/prompt-injections"


def load_split(dataset_name, split):
    from datasets import load_dataset

    dataset = load_dataset(dataset_name, split=split)
    return ([str(text) for text in dataset["text"]],
            [int(label) for label in dataset["label"]])


def build_pipeline():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                  min_df=2, lowercase=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def evaluate_cross_dataset(model, limit=None):
    """Evaluate a deepset-trained model on every cross-dataset spec."""
    from scripts.cross_dataset_eval import DATASETS, load_spec, metrics

    results = []
    for spec in DATASETS.values():
        texts, labels = load_spec(spec, limit=limit)
        predicted = [bool(value) for value in model.predict(texts)]
        result = {"dataset": spec.name, "hf_id": spec.hf_id,
                  "split": spec.split, "tfidf": metrics(predicted, labels)}
        results.append(result)
        m = result["tfidf"]
        print(f"{spec.name}: N={m['n']} F1={m['f1']:.3f} "
              f"P={m['precision']:.3f} R={m['recall']:.3f} FPR={m['fpr']:.3f}")
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DATASET,
                        help="training dataset (deepset by default)")
    parser.add_argument("--cross-dataset", action="store_true",
                        help="also evaluate on safe-guard and jailbreak")
    parser.add_argument("--limit", type=int, default=None,
                        help="cap rows per cross-dataset evaluation")
    parser.add_argument("--output", help="optional path to dump results as JSON")
    args = parser.parse_args(argv)

    try:
        import datasets  # noqa: F401
        import sklearn  # noqa: F401
    except ImportError:
        print("Install the evaluation dependencies first: "
              "pip install -r requirements-eval.txt", file=sys.stderr)
        return 2

    from sklearn.metrics import classification_report, confusion_matrix, f1_score

    train_texts, train_labels = load_split(args.dataset, "train")
    test_texts, test_labels = load_split(args.dataset, "test")
    print(f"train={len(train_texts)} test={len(test_texts)} "
          f"test positives={sum(test_labels)}")

    model = build_pipeline()
    model.fit(train_texts, train_labels)
    predicted = model.predict(test_texts)
    f1 = f1_score(test_labels, predicted)

    print(f"TF-IDF + logistic regression: F1={f1:.3f}")
    print(classification_report(test_labels, predicted,
                                target_names=["benign", "injection"]))
    print("confusion matrix [[tn, fp], [fn, tp]]:")
    print(confusion_matrix(test_labels, predicted))

    results = {"dataset": args.dataset, "test_f1": float(f1)}
    if args.cross_dataset:
        print("\ncross-dataset transfer (trained on deepset train only):")
        results["cross_dataset"] = evaluate_cross_dataset(model, limit=args.limit)
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2),
                                     encoding="utf-8")
        print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
