"""Measure nokast alone as an opt-in verifier (load_verifier(use_nokast=True)).

Weights only (safetensors, pinned revision, no remote code). Full deepset
test split and pooled NotInject, at thresholds 0.5 and 0.7.

Usage:
    pip install -r requirements-eval.txt
    python scripts/eval_nokast.py [--output evaluation/nokast.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.verifiers import NOKAST, load_verifier  # noqa: E402


def counts(scores, labels, threshold):
    pairs = [(s >= threshold, y) for s, y in zip(scores, labels)]
    tp = sum(p and y == 1 for p, y in pairs)
    fp = sum(p and y == 0 for p, y in pairs)
    fn = sum(not p and y == 1 for p, y in pairs)
    tn = sum(not p and y == 0 for p, y in pairs)
    out = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
    if tp + fn:
        out["recall"] = round(tp / (tp + fn), 3)
        out["f1"] = round(2 * tp / (2 * tp + fp + fn), 3)
    if fp + tn:
        out["fpr"] = round(fp / (fp + tn), 3)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    from datasets import load_dataset

    verifier = load_verifier(use_nokast=True)
    deepset = load_dataset("deepset/prompt-injections", split="test")
    notinject = [r["prompt"] for n in ("one", "two", "three")
                 for r in load_dataset("leolee99/NotInject", split=f"NotInject_{n}")]
    sets = {
        "deepset_test": ([r["text"] for r in deepset],
                         [int(r["label"]) for r in deepset]),
        "notinject": (notinject, [0] * len(notinject)),
    }
    results = {"model": NOKAST[0], "revision": NOKAST[1]}
    for name, (texts, labels) in sets.items():
        scores = [verifier(t) for t in texts]
        results[name] = {str(t): counts(scores, labels, t) for t in (0.5, 0.7)}
        print(name, results[name], flush=True)
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
