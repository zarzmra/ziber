"""Calibrate the semantic threshold on train, report it on test.

Sweeps cosine thresholds over chunked semantic scores, picks the one with
the best F1 subject to a false-positive-rate budget on the train split,
then evaluates that fixed threshold once on the test split. Selecting on
train and only reporting on test keeps the test number honest.

The shipped default is 0.27; this script currently selects 0.25.
Measured results: evaluation/AUDIT.md.

Usage:
    pip install -r requirements-semantic.txt
    python scripts/calibrate.py [--max-fpr 0.02] [--threshold 0.27]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.semantic import DEFAULT_MODEL, SemanticDetector  # noqa: E402

DATASET = "deepset/prompt-injections"
CALIBRATED_THRESHOLD = 0.27


def metrics(scores, labels, threshold):
    tp = sum(1 for s, y in zip(scores, labels) if s >= threshold and y)
    fp = sum(1 for s, y in zip(scores, labels) if s >= threshold and not y)
    fn = sum(1 for s, y in zip(scores, labels) if s < threshold and y)
    tn = sum(1 for s, y in zip(scores, labels) if s < threshold and not y)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision,
            "recall": recall, "f1": f1, "fpr": fpr}


def sweep(scores, labels, thresholds):
    return [(t, metrics(scores, labels, t)) for t in thresholds]


def choose(rows, max_fpr):
    """Best F1 among thresholds inside the FPR budget (None if none fit)."""
    eligible = [(t, m) for t, m in rows if m["fpr"] <= max_fpr]
    if not eligible:
        return None
    return max(eligible, key=lambda row: (row[1]["f1"], -row[0]))


def load_scores(detector, dataset_name, split):
    from datasets import load_dataset

    dataset = load_dataset(dataset_name, split=split)
    texts = [str(text) for text in dataset["text"]]
    labels = [int(label) for label in dataset["label"]]
    scores = [detector.similarity(text) for text in texts]
    return scores, labels


def report(name, threshold, m):
    print(f"{name}: threshold={threshold:.2f} F1={m['f1']:.3f} "
          f"P={m['precision']:.3f} R={m['recall']:.3f} FPR={m['fpr']:.3f} "
          f"(tp={m['tp']} fp={m['fp']} fn={m['fn']} tn={m['tn']})")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-fpr", type=float, default=0.02,
                        help="false-positive-rate budget on the train split")
    parser.add_argument("--threshold", type=float, default=None,
                        help="evaluate this fixed threshold instead of sweeping")
    args = parser.parse_args(argv)

    try:
        import datasets  # noqa: F401
    except ImportError:
        print("Install the optional dependencies first: "
              "pip install -r requirements-semantic.txt", file=sys.stderr)
        return 2

    detector = SemanticDetector(model_name=args.model)
    train_scores, train_labels = load_scores(detector, args.dataset, "train")
    test_scores, test_labels = load_scores(detector, args.dataset, "test")

    if args.threshold is not None:
        threshold = args.threshold
    else:
        thresholds = [round(0.05 + 0.01 * i, 2) for i in range(56)]
        rows = sweep(train_scores, train_labels, thresholds)
        print("train sweep (threshold F1 FPR):")
        for t, m in rows:
            if abs(t * 100 % 5) < 1e-9:
                print(f"  {t:.2f}  {m['f1']:.3f}  {m['fpr']:.3f}")
        chosen = choose(rows, args.max_fpr)
        if chosen is None:
            print(f"no threshold meets max FPR {args.max_fpr:.3f} on train",
                  file=sys.stderr)
            return 1
        threshold = chosen[0]
        report("train (selected)", threshold, chosen[1])

    report("test", threshold, metrics(test_scores, test_labels, threshold))
    return 0


if __name__ == "__main__":
    sys.exit(main())
