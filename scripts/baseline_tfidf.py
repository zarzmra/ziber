"""TF-IDF + logistic regression baseline.

A supervised baseline to keep the unsupervised layers honest: if a plain
TF-IDF classifier trained on the train split beats the heuristic and
semantic layers by a wide margin, the gap is in the approach, not the data.

v0.3 result: F1 0.841 on the deepset/prompt-injections test split, against
0.154 (heuristic), 0.306 (semantic) and 0.581 (chunking @ 0.27). The
baseline sees labelled training data and the layers do not, so this is a
reference point, not a like-for-like competitor.

Usage:
    pip install datasets scikit-learn
    python scripts/baseline_tfidf.py
"""

from __future__ import annotations

import argparse
import sys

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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DATASET)
    args = parser.parse_args(argv)

    try:
        import datasets  # noqa: F401
        import sklearn  # noqa: F401
    except ImportError:
        print("Install the baseline dependencies first: "
              "pip install datasets scikit-learn", file=sys.stderr)
        return 2

    from sklearn.metrics import classification_report, confusion_matrix, f1_score

    train_texts, train_labels = load_split(args.dataset, "train")
    test_texts, test_labels = load_split(args.dataset, "test")
    print(f"train={len(train_texts)} test={len(test_texts)} "
          f"test positives={sum(test_labels)}")

    model = build_pipeline()
    model.fit(train_texts, train_labels)
    predicted = model.predict(test_texts)

    print(f"TF-IDF + logistic regression: F1={f1_score(test_labels, predicted):.3f}")
    print(classification_report(test_labels, predicted,
                                target_names=["benign", "injection"]))
    print("confusion matrix [[tn, fp], [fn, tp]]:")
    print(confusion_matrix(test_labels, predicted))
    return 0


if __name__ == "__main__":
    sys.exit(main())
