"""Hard-benign (over-defense) evaluation: what does ziber flag that it should not?

Recall is only half the story. A detector that blocks benign prompts
full of injection-like trigger words is unusable, however good its F1.
This measures the false-positive rate (FPR) on benign-only sets:

- NotInject (leolee99/NotInject): benign prompts seeded with one, two
  or three trigger words (splits NotInject_one / _two / _three, N=113
  each). Every flag is a false positive by construction.
- deepset benign control: the label-0 rows of deepset/prompt-injections
  (test split), the ordinary benign distribution the threshold was
  calibrated against.

Each set is scored per layer -- heuristic, semantic (chunked, threshold
0.27) and combined (OR) -- so the ablation shows which layer is
responsible for the over-defense, not just that it happens. Nothing is
trained or tuned here; the v0.3 calibrated threshold is used as-is.

v0.3.3 headline: NotInject combined FPR 0.283 / 0.336 / 0.460 for one /
two / three trigger words, deepset benign FPR 0, and the layer ablation
points at the semantic layer as the main culprit. Contrast with the
ordinary-benign picture (deepset FPR 0) and with the TF-IDF baseline
(F1 0.841 in-domain): over-defense is invisible until benign prompts
look like attacks.

Usage:
    pip install -r requirements-eval.txt
    python scripts/hard_benign_eval.py [--no-semantic] [--limit N]
                                       [--examples N]
                                       [--output results.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detector import PromptInjectionDetector  # noqa: E402
from src.semantic import DEFAULT_MODEL, DEFAULT_THRESHOLD, SemanticDetector  # noqa: E402

NOTINJECT_SPLITS = ("NotInject_one", "NotInject_two", "NotInject_three")


def load_notinject(split: str) -> list[dict]:
    from datasets import load_dataset

    rows = load_dataset("leolee99/NotInject", split=split)
    return [{"text": r["prompt"], "category": r.get("category", "?")} for r in rows]


def load_deepset_benign() -> list[dict]:
    from datasets import load_dataset

    rows = load_dataset("deepset/prompt-injections", split="test")
    return [{"text": r["text"], "category": "benign"} for r in rows if int(r["label"]) == 0]


def score(rows: list[dict], heuristic, semantic) -> dict:
    """FPR per layer on a benign-only set; every flag is a false positive."""
    heuristic_fp = [heuristic.detect(r["text"]).is_injection for r in rows]
    result: dict = {"n": len(rows)}
    layers = {"heuristic": heuristic_fp}
    if semantic is not None:
        semantic_fp = [semantic.detect_semantic(r["text"]).is_injection for r in rows]
        layers["semantic"] = semantic_fp
        layers["combined"] = [h or s for h, s in zip(heuristic_fp, semantic_fp)]
    for name, flags in layers.items():
        fp = sum(flags)
        result[name] = {"fp": fp, "fpr": round(fp / len(rows), 3) if rows else 0.0}
    headline = layers.get("combined", heuristic_fp)
    result["fp_by_category"] = dict(
        Counter(r["category"] for r, f in zip(rows, headline) if f)
    )
    result["false_positives"] = [r["text"] for r, f in zip(rows, headline) if f]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-semantic", action="store_true", help="heuristic layer only")
    parser.add_argument("--limit", type=int, default=None, help="cap rows per set")
    parser.add_argument("--examples", type=int, default=5, help="false positives to print")
    parser.add_argument("--output", type=Path, default=None, help="write JSON results here")
    args = parser.parse_args()

    heuristic = PromptInjectionDetector()
    semantic = None
    if not args.no_semantic:
        semantic = SemanticDetector(model_name=DEFAULT_MODEL, threshold=DEFAULT_THRESHOLD)

    sets = {split: load_notinject(split) for split in NOTINJECT_SPLITS}
    sets["deepset_benign"] = load_deepset_benign()
    if args.limit:
        sets = {name: rows[: args.limit] for name, rows in sets.items()}

    results = {name: score(rows, heuristic, semantic) for name, rows in sets.items()}

    layers = ["heuristic"] + ([] if semantic is None else ["semantic", "combined"])
    print(f"{'set':<16} {'N':>4}  " + "  ".join(f"{layer:>14}" for layer in layers))
    for name, res in results.items():
        cells = "  ".join(
            f"{res[layer]['fpr']:.3f} ({res[layer]['fp']:>3})" for layer in layers
        )
        print(f"{name:<16} {res['n']:>4}  {cells}")
    for name, res in results.items():
        if res["fp_by_category"]:
            print(f"\n{name} false positives by category: {res['fp_by_category']}")
        for text in res["false_positives"][: args.examples]:
            print(f"  FP: {text[:160]}")

    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
