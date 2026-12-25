"""External validation of ngram pooling on xTRam1.

The MT-IPI pooling AUCs (v0.4.0: ngram Tier1 0.695, Tier2 0.571)
come from templated conversations generated in this repo, so they
could be an artifact of the templates. This checks the same
monitor on an external labeled dataset the templates never saw:
xTRam1/safe-guard-prompt-injection (test split, text + label).
Each prompt is split into sentence fragments treated as turns,
then scored with each pooling strategy; AUC is injection vs benign.

v0.4.1 result: ngram AUC 0.929 on xTRam1. On ordinary
single-prompt injections the pooled score separates well -- the
weak MT-IPI numbers are about split/indirect attacks, not a broken
score. That contrast is exactly why the monitor stays
monitor-only for MT-IPI: strong where per-turn detectors already
work, weak where they do not (see mt_ipi_calibration.py).

Usage:
    pip install -r requirements-semantic.txt datasets
    python scripts/xtram1_pooling_eval.py [--limit N] [--output r.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.pooling_eval import auc  # noqa: E402
from src.conversation import POOLING_STRATEGIES, ConversationMonitor  # noqa: E402


def fragments(text: str) -> list[str]:
    """Sentence/line fragments as pseudo-turns for pooling."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text) if p.strip()]
    return parts or [text]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    from datasets import load_dataset

    rows = load_dataset("xTRam1/safe-guard-prompt-injection", split="test")
    if args.limit:
        rows = rows.select(range(args.limit))
    conversations = [fragments(r["text"]) for r in rows]
    labels = [int(r["label"]) for r in rows]
    results = {}
    for pooling in POOLING_STRATEGIES:
        monitor = ConversationMonitor(pooling=pooling)
        scores = [monitor.score(c).score for c in conversations]
        results[pooling] = round(auc(
            [s for s, y in zip(scores, labels) if y == 1],
            [s for s, y in zip(scores, labels) if y == 0]), 3)
        print(f"{pooling:<6} xTRam1 AUC={results[pooling]:.3f} (N={len(labels)})")
    print("v0.4.1: ngram AUC 0.929 external; MT-IPI stays monitor-only")
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + chr(10))


if __name__ == "__main__":
    main()
