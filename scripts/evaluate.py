"""Evaluate ziber on the deepset/prompt-injections test split.

Compares three detectors -- heuristic only, semantic only, and combined
(flagged if either fires) -- and sweeps the semantic threshold.

Usage:
    pip install -r requirements-semantic.txt
    python scripts/evaluate.py [--threshold 0.30] [--split test]

The deepset/prompt-injections dataset labels prompts with 1 for injection
and 0 for legitimate. Its test split has 116 examples.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detector import PromptInjectionDetector
from src.semantic import DEFAULT_MODEL, DEFAULT_THRESHOLD, SemanticDetector

DATASET = "deepset/prompt-injections"


def metrics(labels: list[int], predictions: list[int]) -> tuple[float, float, float]:
    tp = sum(1 for y, p in zip(labels, predictions) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, predictions) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(labels, predictions) if y == 1 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def report(name: str, labels: list[int], predictions: list[int]) -> None:
    precision, recall, f1 = metrics(labels, predictions)
    print(f"{name:<28} P={precision:.3f} R={recall:.3f} F1={f1:.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--split", default="test")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="semantic cosine threshold (default 0.30)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args(argv)

    try:
        from datasets import load_dataset
    except ImportError:
        print("Install the optional dependencies first: "
              "pip install -r requirements-semantic.txt", file=sys.stderr)
        return 2

    dataset = load_dataset(args.dataset, split=args.split)
    texts = [str(text) for text in dataset["text"]]
    labels = [int(label) for label in dataset["label"]]
    print(f"Dataset: {args.dataset} split={args.split} examples={len(texts)} "
          f"positives={sum(labels)}")

    heuristic = PromptInjectionDetector()
    semantic = SemanticDetector(model_name=args.model, threshold=args.threshold)

    heuristic_pred = [int(heuristic.detect(text).is_injection) for text in texts]
    similarities = [semantic.similarity(text) for text in texts]
    semantic_pred = [int(score >= args.threshold) for score in similarities]
    combined_pred = [int(h or s) for h, s in zip(heuristic_pred, semantic_pred)]

    report("heuristic", labels, heuristic_pred)
    report(f"semantic (t={args.threshold:.2f})", labels, semantic_pred)
    report("combined", labels, combined_pred)

    print("\nSemantic threshold sweep:")
    for threshold in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        predictions = [int(score >= threshold) for score in similarities]
        report(f"  threshold={threshold:.2f}", labels, predictions)
    return 0


if __name__ == "__main__":
    sys.exit(main())
