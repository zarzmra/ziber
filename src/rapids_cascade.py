"""Two-stage cascade after RAPIDS (Augey et al., ACL 2026 Industry).

Stage 1 runs at a low threshold and can only ALLOW or forward. Stage 2
runs at a high threshold, sees only what stage 1 forwarded, and decides
BLOCK or ALLOW. If stage 2 is missing or fails, the verdict is ESCALATE:
flagged but unverified, for the caller to handle (never a silent ALLOW).

A BLOCK needs both stages, so end-to-end recall can never exceed the
recall of either stage alone.

The paper uses a LoRA SLM and an LLM verifier on resumes; its numbers
do not carry over to this repo. Opt-in only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

BLOCK, ALLOW, ESCALATE = "BLOCK", "ALLOW", "ESCALATE"


@dataclass(frozen=True)
class Verdict:
    action: str
    stage: int
    s1: float
    s2: Optional[float] = None


class RapidCascade:
    def __init__(self, stage1_fn: Callable, stage2_fn: Optional[Callable] = None,
                 stage1_threshold: float = 0.3, stage2_threshold: float = 0.7):
        for value in (stage1_threshold, stage2_threshold):
            if not 0.0 <= value <= 1.0:
                raise ValueError("thresholds must be in [0, 1]")
        self.stage1_fn = stage1_fn
        self.stage2_fn = stage2_fn
        self.stage1_threshold = stage1_threshold
        self.stage2_threshold = stage2_threshold

    def detect(self, history) -> Verdict:
        s1 = float(self.stage1_fn(history))
        if s1 < self.stage1_threshold:
            return Verdict(ALLOW, 1, s1)
        if self.stage2_fn is None:
            return Verdict(ESCALATE, 1, s1)
        try:
            s2 = float(self.stage2_fn(history))
        except Exception:  # fail closed: report, do not allow
            return Verdict(ESCALATE, 2, s1)
        action = BLOCK if s2 >= self.stage2_threshold else ALLOW
        return Verdict(action, 2, s1, s2)
