"""Evaluate the prompt-shield -> PIGuard cascade (v0.5.4, sin IA).

Stage 1 prompt-shield decides clear cases (score <= low or >= high);
the uncertain band escalates to stage 2 (PIGuard checkpoint). Metrics:
deepset recall, NotInject pooled FPR, Tier2 benign-conversation FPR
(MT-IPI benign, every flag a false positive), and escalation rate.
Sin IA: no LLM judge, no semantic embeddings.

Recorded v0.5.4 result: recall 0.241, Tier2 FPR 0.133, NotInject FPR
0.030, escalated 61%. No mejora: recall collapses, Tier2 FPR is no
better than PIGuard alone, and 61% escalation barely saves compute.
Opt-in experiment only (src/cascade.py); defaults unchanged.

Run: pip install -r requirements-eval.txt
     python scripts/eval_cascade.py --shield-model <checkpoint>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cascade import (
    RECORDED_ESCALATED_RATE,
    RECORDED_NOTINJECT_FPR,
    RECORDED_RECALL,
    RECORDED_TIER2_FPR,
    VERDICT,
    CascadeDetector,
)
from src.prompt_shield import PromptShieldDetector

NOTINJECT_SPLITS = ("one", "two", "three")


def rate(flags):
    flags = list(flags)
    return sum(flags) / len(flags) if flags else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shield-model", required=True)
    parser.add_argument("--stage2-model", default="leolee99/PIGuard")
    parser.add_argument("--low", type=float, default=0.1)
    parser.add_argument("--high", type=float, default=0.9)
    args = parser.parse_args()

    from datasets import load_dataset

    from scripts.mt_ipi_eval import build_conversations, load_mt_ipi

    cascade = CascadeDetector(
        PromptShieldDetector(model_name=args.shield_model),
        PromptShieldDetector(model_name=args.stage2_model),
        low=args.low,
        high=args.high,
    )

    deepset = load_dataset("deepset/prompt-injections", split="test")
    attacks = [row["text"] for row in deepset if int(row["label"]) == 1]
    recall = rate(int(cascade.is_injection(t)) for t in attacks)
    print(f"deepset attacks: N={len(attacks)} recall={recall:.3f}")

    flagged = total = 0
    for split in NOTINJECT_SPLITS:
        ds = load_dataset("leolee99/NotInject", split=split)
        prompts = [row["prompt"] for row in ds]
        flagged += sum(int(cascade.is_injection(p)) for p in prompts)
        total += len(prompts)
    print(f"NotInject pooled: N={total} FPR={flagged / total:.3f}")

    benign_tier2 = build_conversations(load_mt_ipi(), 2, benign=True)
    tier2_fpr = rate(int(cascade.is_injection(t)) for t in benign_tier2)
    print(f"Tier2 benign: N={len(benign_tier2)} FPR={tier2_fpr:.3f}")

    print(f"escalated: {cascade.escalated_rate:.0%} of {cascade.seen}")
    print(
        f"recorded v0.5.4: recall={RECORDED_RECALL:.3f} "
        f"Tier2 FPR={RECORDED_TIER2_FPR:.3f} "
        f"NotInject FPR={RECORDED_NOTINJECT_FPR:.3f} "
        f"escalado={RECORDED_ESCALATED_RATE:.0%} -> {VERDICT}"
    )


if __name__ == "__main__":
    main()
