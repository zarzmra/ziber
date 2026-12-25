"""Full-history scoring AUC (v0.5.0), heuristic only -- sin IA.

Question: does scoring the whole conversation history, pooled into
one text, separate injected from benign conversations? Measured
answer: full-history AUC 0.500 -- chance. That negative result is
why v0.5.0 invests in provenance (taint flow + TaintWarden RAG
guard) instead of pooled-history scoring.

Input: JSONL rows {"label": 0|1, "turns": [str, ...]}. Each
conversation is scored once, over its full joined history, by the
default heuristic detector across multi-view; AUC is Mann-Whitney
with ties counting half.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detector import PromptInjectionDetector  # noqa: E402
from src.normalize import views  # noqa: E402


def auc(scores, labels) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = sum(
        1.0 if p > n else 0.5 if p == n else 0.0
        for p in pos
        for n in neg
    )
    return round(wins / (len(pos) * len(neg)), 3)


def full_history_score(detector, turns) -> float:
    joined = chr(10).join(turns)
    return max(detector.detect(v).score for v in views(joined))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSONL conversations")
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.input.read_text().splitlines()
        if line.strip()
    ]
    detector = PromptInjectionDetector()  # heuristic default, sin IA
    scores = [full_history_score(detector, r["turns"]) for r in rows]
    labels = [int(r["label"]) for r in rows]
    print(f"full-history AUC={auc(scores, labels):.3f} (chance is 0.500)")


if __name__ == "__main__":
    main()
