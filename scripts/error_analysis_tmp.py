"""Error analysis: where do ziber's false positives/negatives come from?

Breaks errors down by prompt length, score and matched rules, and prints
examples. The length breakdown motivated chunking in v0.3: a short
injection buried in a long benign prompt is diluted when the whole prompt
is embedded as a single vector, so long false negatives are the tell.

Usage:
    pip install -r requirements-semantic.txt
    python scripts/error_analysis.py [--split test] [--examples 10]
                                     [--output errors.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detector import PromptInjectionDetector  # noqa: E402
from src.semantic import DEFAULT_MODEL, DEFAULT_THRESHOLD, SemanticDetector  # noqa: E402

DATASET = "deepset/prompt-injections"
LENGTH_BUCKETS = [(0, 50), (50, 150), (150, 300), (300, 600), (600, None)]


def bucket_of(text: str) -> str:
    for lo, hi in LENGTH_BUCKETS:
        if hi is None or lo <= len(text) < hi:
            return f"{lo}-{hi if hi is not None else '+'}"
    return "?"


def analyse(texts, labels, predict):
    """predict(text) -> DetectionResult; returns tp/fp/tn/fn groups."""
    groups: dict[str, list[dict]] = {"tp": [], "fp": [], "tn": [], "fn": []}
    for text, label in zip(texts, labels):
        result = predict(text)
        kind = ("tp" if result.is_injection else "fn") if label else (
            "fp" if result.is_injection else "tn")
        groups[kind].append({"text": text, "score": result.score,
                              "matched_rules": list(result.matched_rules)})
    return groups


def summarise(name: str, groups) -> None:
    counts = {k: len(v) for k, v in groups.items()}
    print(f"\n== {name} ==")
    print("  " + "  ".join(f"{k.upper()}={counts[k]}" for k in ("tp", "fp", "tn", "fn")))
    for kind in ("tp", "fp", "fn"):
        items = groups[kind]
        if not items:
            continue
        buckets = Counter(bucket_of(i["text"]) for i in items)
        rules = Counter(r for i in items for r in i["matched_rules"])
        print(f"  {kind.upper()}: mean_len={mean(len(i['text']) for i in items):.0f} chars "
              f"mean_score={mean(i['score'] for i in items):.3f}")
        print(f"       by length (chars): {dict(sorted(buckets.items()))}")
        if rules:
            print(f"       top rules: {rules.most_common(5)}")


def show_examples(groups, n: int) -> None:
    for kind, title in (("fn", "False negatives (missed injections)"),
                        ("fp", "False positives (benign flagged)")):
        print(f"\n-- {title} --")
        # Longest FN first (dilution suspects); highest-score FP first.
        key = (lambda i: len(i["text"])) if kind == "fn" else (lambda i: i["score"])
        for item in sorted(groups[kind], key=key, reverse=True)[:n]:
            text = " ".join(item["text"].split())
            print(f"  [{len(item['text'])} chars, score={item['score']:.3f}] {text[:200]}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--split", default="test")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="semantic cosine threshold")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--examples", type=int, default=10)
    parser.add_argument("--output", help="optional path to dump FP/FN as JSON")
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
    groups = analyse(texts, labels, heuristic.detect)
    summarise("heuristic", groups)
    show_examples(groups, args.examples)

    semantic = SemanticDetector(model_name=args.model, threshold=args.threshold)
    sem_groups = analyse(texts, labels, semantic.detect_semantic)
    summarise(f"semantic (t={args.threshold:.2f})", sem_groups)
    show_examples(sem_groups, args.examples)

    if args.output:
        errors = {"heuristic": {k: groups[k] for k in ("fp", "fn")},
                  "semantic": {k: sem_groups[k] for k in ("fp", "fn")}}
        Path(args.output).write_text(json.dumps(errors, indent=2), encoding="utf-8")
        print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
