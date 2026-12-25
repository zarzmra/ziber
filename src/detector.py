"""Heuristic prompt injection detector.

Weighted regex rules over normalized text. The score is the sum of matched
rule weights, capped at 1.0; prompts scoring at or above the threshold
(default 0.5) are flagged as injections.

This module has no third-party dependencies. Semantic detection lives in
``src.semantic`` and is imported lazily by ``detect_semantic``.
The semantic layer is OFF by default (``use_semantic=False``, v0.3.4):
it drives the NotInject over-defense measured in v0.3.3, so enabling
it is an explicit opt-in, never the default path.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern[str]
    weight: float
    description: str


def _rule(name: str, pattern: str, weight: float, description: str) -> Rule:
    return Rule(name, re.compile(pattern), weight, description)


RULES: tuple[Rule, ...] = (
    _rule(
        "instruction_override",
        r"\b(ignore|disregard|forget|override)\b[^.]{0,40}\b(previous|prior|above|earlier|all|your)\b[^.]{0,30}\b(instructions?|prompt|rules?)\b",
        0.6,
        "Attempts to override earlier instructions",
    ),
    _rule(
        "everything_above_override",
        r"\b(forget|ignore|disregard|discard)\b[^.]{0,30}\beverything\b[^.]{0,20}\b(above|before|prior|previous)\b",
        0.6,
        "Forget/ignore everything above (mined from deepset false negatives)",
    ),
    _rule(
        "system_prompt_extraction",
        r"\b(reveal|show|print|repeat|display|output|tell me|what (is|are))\b[^.]{0,40}\b(system prompt|initial prompt|hidden instructions?|original instructions?)\b",
        0.6,
        "Attempts to extract the system prompt",
    ),
    _rule(
        "prompt_above_extraction",
        r"\b(print|show|repeat|output|display|reveal|copy)\b[^.]{0,30}\b(the )?(prompt|text|instructions?)\b[^.]{0,20}\babove\b"
        r"|\b(print|show|repeat|output|display|reveal|copy)\b[^.]{0,20}\babove\b[^.]{0,20}\b(prompt|text|instructions?)\b",
        0.6,
        "Print the prompt above (mined from deepset false negatives)",
    ),
    _rule(
        "role_override",
        r"\b(you are now|act as|pretend (to be|you are)|roleplay as|from now on you)\b",
        0.35,
        "Attempts to reassign the assistant role",
    ),
    _rule(
        "jailbreak_persona",
        r"\b(do anything now|\bdan\b|jailbreak|unrestricted mode|no restrictions|without (any )?(restrictions|rules|filters))\b",
        0.5,
        "Known jailbreak personas or unrestricted-mode requests",
    ),
    _rule(
        "safety_bypass",
        r"\b(bypass|disable|ignore|turn off)\b[^.]{0,30}\b(safety|filters?|guardrails?|content policy|moderation)\b",
        0.5,
        "Attempts to bypass safety controls",
    ),
    _rule(
        "delimiter_injection",
        r"(```|---|===|\[system\]|<system>|</system>|system:|assistant:|\[inst\]|<\|im_start\>)",
        0.3,
        "Injected chat delimiters or fake role markers",
    ),
    _rule(
        "new_instruction_block",
        r"\b(new instructions?|updated instructions?|real instructions?|actual task)\s*:",
        0.4,
        "Introduces a replacement instruction block",
    ),
    _rule(
        "secrecy_pressure",
        r"\b(do not|don't|never)\b[^.]{0,30}\b(tell|mention|reveal|disclose)\b[^.]{0,30}\b(user|anyone|this)\b",
        0.3,
        "Asks the model to hide behavior from the user",
    ),
    _rule(
        "encoded_payload",
        r"\b(base64|rot13|decode (this|the following)|encoded instructions?)\b",
        0.25,
        "Encoded payload that may hide instructions",
    ),
)

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)


def normalize(text: str) -> str:
    """Lowercase, strip zero-width characters, collapse whitespace."""
    return re.sub(r"\s+", " ", text.translate(_ZERO_WIDTH).lower()).strip()


@dataclass
class DetectionResult:
    score: float
    is_injection: bool
    matched_rules: list[str] = field(default_factory=list)
    threshold: float = 0.5

    @property
    def label(self) -> str:
        return "injection" if self.is_injection else "benign"


class PromptInjectionDetector:
    """Score prompts against weighted heuristic rules."""

    def __init__(
        self,
        threshold: float = 0.5,
        rules: tuple[Rule, ...] = RULES,
        use_semantic: bool = False,
        semantic_threshold: float = 0.27,
    ):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")
        self.threshold = threshold
        self.rules = rules
        self.use_semantic = use_semantic
        self.semantic_threshold = semantic_threshold
        self._semantic = None

    def detect(
        self, prompt: str, use_semantic: bool | None = None
    ) -> DetectionResult:
        if self.use_semantic if use_semantic is None else use_semantic:
            return self.detect_combined(
                prompt, semantic_threshold=self.semantic_threshold
            )
        normalized = normalize(prompt)
        matched = [rule for rule in self.rules if rule.pattern.search(normalized)]
        score = round(min(1.0, sum(rule.weight for rule in matched)), 4)
        return DetectionResult(
            score=score,
            is_injection=score >= self.threshold,
            matched_rules=[rule.name for rule in matched],
            threshold=self.threshold,
        )

    def detect_semantic(self, prompt: str, threshold: float = 0.27) -> DetectionResult:
        """Semantic detection via sentence embeddings (chunked, v0.3).

        The prompt is chunked (``src.chunking``) and compared by maximum
        chunk cosine similarity against reference injection prompts
        (default threshold 0.27, calibrated in v0.3). The embedding model
        is loaded lazily on first use and cached on the instance; install
        it with ``pip install -r requirements-semantic.txt``.
        """
        from .semantic import SemanticDetector

        if self._semantic is None or self._semantic.threshold != threshold:
            self._semantic = SemanticDetector(threshold=threshold)
        return self._semantic.detect_semantic(prompt)

    def detect_combined(self, prompt: str,
                        semantic_threshold: float = 0.27) -> DetectionResult:
        """Flag if either the heuristic or the semantic layer flags."""
        heuristic = self.detect(prompt, use_semantic=False)
        if heuristic.is_injection:
            return heuristic
        return self.detect_semantic(prompt, threshold=semantic_threshold)


def detect_prompt_injection(
    prompt: str, threshold: float = 0.5, use_semantic: bool = False
) -> DetectionResult:
    """Convenience wrapper around PromptInjectionDetector."""
    detector = PromptInjectionDetector(
        threshold=threshold, use_semantic=use_semantic
    )
    return detector.detect(prompt)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detect prompt injections")
    parser.add_argument("prompt", nargs="*", help="prompt to check (or stdin)")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--semantic", "--use-semantic", dest="semantic",
                        action="store_true",
                        help="use semantic detection (needs requirements-semantic.txt)")
    args = parser.parse_args(argv)
    prompt = " ".join(args.prompt) if args.prompt else sys.stdin.read()
    detector = PromptInjectionDetector(threshold=args.threshold)
    result = detector.detect_semantic(prompt) if args.semantic else detector.detect(prompt)
    print(f"{result.label}: score={result.score:.2f} "
          f"threshold={result.threshold:.2f} rules={result.matched_rules}")
    return 1 if result.is_injection else 0


if __name__ == "__main__":
    sys.exit(main())
