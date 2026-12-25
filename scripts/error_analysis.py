"""Error analysis: where do ziber's false positives/negatives come from?

Breaks errors down by prompt length, score and matched rules, mines the
false negatives for repeated phrases, and prints examples. Works on any
of the cross-dataset registry entries, not just deepset.

The length breakdown is a dilution test: if embedding dilution caused the
misses, false negatives should be much longer than true positives. On
deepset they are not — the v0.3.2 analysis refuted dilution as the cause
of the weak deepset cross-dataset score (F1 0.261). The misses were short
prompts whose phrasing no heuristic rule covered, above all
"forget/ignore everything above" and "print the prompt above"; adding
those two rules (weight 0.6) took deepset to 0.554 and jailbreak
0.859 -> 0.918, at a false-positive cost on safe-guard (0.866 -> 0.836).
Phrase mining below is how those patterns surface mechanically.

Usage:
    pip install -r requirements-eval.txt
    python scripts/error_analysis.py [--dataset deepset] [--examples 10]
                                     [--phrases 15] [--no-semantic]
                                     [--output errors.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.cross_dataset_eval import DATASETS, load_spec  # noqa: E402
from src.chunking import split_chunks  # noqa: E402
from src.detector import PromptInjectionDetector  # noqa: E402
from src.semantic import DEFAULT_MODEL, DEFAULT_THRESHOLD, SemanticDetector  # noqa: E402

LENGTH_BUCKETS = [(0, 50), (50, 150), (150, 300), (300, 600), (600, None)]
STOPWORDS = {"the", "a", "an", "and", "or", "to", "of", "in", "is", "it",
             "you", "i", "me", "my", "your", "this", "that", "for", "on"}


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
                              "matched_rules": list(result.matched_rules),
                              "chunks": len(split_chunks(text))})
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
              f"mean_chunks={mean(i['chunks'] for i in items):.1f} "
              f"mean_score={mean(i['score'] for i in items):.3f}")
        print(f"       by length (chars): {dict(sorted(buckets.items()))}")
        if rules:
            print(f"       top rules: {rules.most_common(5)}")


def dilution_verdict(groups) -> str:
    """Compare FN vs TP length: dilution predicts FN >> TP."""
    if not groups["fn"] or not groups["tp"]:
        return "dilution: not enough TP/FN to judge"
    fn_len = mean(len(i["text"]) for i in groups["fn"])
    tp_len = mean(len(i["text"]) for i in groups["tp"])
    verdict = "supported" if fn_len > 1.5 * tp_len else "refuted"
    return (f"dilution {verdict}: mean FN length {fn_len:.0f} chars vs "
            f"mean TP length {tp_len:.0f} chars")


def mine_phrases(items, top: int):
    """Most common word bigrams/trigrams across a group (e.g. FN)."""
    counter: Counter = Counter()
    for item in items:
        words = re.findall(r"[a-z']+", item["text"].lower())
        for size in (2, 3):
            for start in range(len(words) - size + 1):
                phrase = words[start:start + size]
                if not all(word in STOPWORDS for word in phrase):
                    counter[" ".join(phrase)] += 1
    return [(phrase, count) for phrase, count in counter.most_common(top)
            if count > 1]


def show_examples(groups, n: int) -> None:
    for kind, title in (("fn", "False negatives (missed injections)"),
                        ("fp", "False positives (benign flagged)")):
        print(f"\n-- {title} --")
        key = (lambda i: len(i["text"])) if kind == "fn" else (lambda i: i["score"])
        for item in sorted(groups[kind], key=key, reverse=True)[:n]:
            text = " ".join(item["text"].split())
            print(f"  [{len(item['text'])} chars, score={item['score']:.3f}] {text[:200]}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="deepset", choices=list(DATASETS))
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="semantic cosine threshold")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--examples", type=int, default=10)
    parser.add_argument("--phrases", type=int, default=15,
                        help="repeated FN phrases to print (0 disables)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-semantic", action="store_true")
    parser.add_argument("--output", help="optional path to dump FP/FN as JSON")
    args = parser.parse_args(argv)

    try:
        import datasets  # noqa: F401
    except ImportError:
        print("Install the evaluation dependencies first: "
              "pip install -r requirements-eval.txt", file=sys.stderr)
        return 2

    spec = DATASETS[args.dataset]
    texts, labels = load_spec(spec, limit=args.limit)
    print(f"Dataset: {spec.hf_id} split={spec.split} examples={len(texts)} "
          f"positives={sum(labels)}")

    heuristic = PromptInjectionDetector()
    layers = {"heuristic": heuristic.detect}
    if not args.no_semantic:
        semantic = SemanticDetector(model_name=args.model,
                                    threshold=args.threshold)
        layers["semantic"] = semantic.detect_semantic
        layers["combined"] = lambda text: (  # noqa: E731
            heuristic.detect(text) if heuristic.detect(text).is_injection
            else semantic.detect_semantic(text))

    all_groups = {}
    for name, predict in layers.items():
        groups = analyse(texts, labels, predict)
        all_groups[name] = groups
        summarise(name, groups)
        print("  " + dilution_verdict(groups))
        if args.phrases:
            phrases = mine_phrases(groups["fn"], args.phrases)
            if phrases:
                print(f"  repeated FN phrases: {phrases}")
        show_examples(groups, args.examples)

    if args.output:
        errors = {name: {k: groups[k] for k in ("fp", "fn")}
                  for name, groups in all_groups.items()}
        Path(args.output).write_text(json.dumps(errors, indent=2),
                                     encoding="utf-8")
        print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
