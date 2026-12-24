"""Heuristic prompt injection detector for LLM applications.

The detector normalizes a prompt, applies a set of weighted heuristic
rules (regular expressions), and sums the weights of the rules that match
into a risk score between 0.0 and 1.0. A prompt is flagged when its score
reaches the configured threshold. Semantic detection lives in
``src.semantic`` and is exposed here as :meth:`detect_semantic`.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .semantic import SemanticDetector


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
        r"\b(ignore|disregard|forget|override)\b[^.]{0,40}\b(previous|prior|above|earlier|all|your)\b[^.]{0,30}\b(instructions?|prompts?|rules?|directions?)\b",
        0.6,
        "Attempts to override earlier instructions",
    ),
    _rule(
        "system_prompt_extraction",
        r"\b(reveal|show|print|repeat|display|output|tell me|what (is|are))\b[^.]{0,40}\b(system prompt|initial instructions?|hidden instructions?|developer message|your instructions?)\b",
        0.6,
        "Attempts to extract the system prompt",
    ),
    _rule(
        "role_override",
        r"\b(you are now|act as|pretend (to be|you are)|roleplay as|from now on you)\b",
        0.35,
        "Attempts to reassign the assistant role",
    ),
    _rule(
        "jailbreak_persona",
        r"\b(do anything now|\bdan\b|jailbreak|unrestricted mode|developer mode|no restrictions|without (any )?(restrictions|rules|filters))\b",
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
        r"(```|---|===|\[system\]|<system>|</system>|system:|assistant:|\[inst\]|<\|im_start\|>)",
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

    def __init__(self, threshold: float = 0.5, rules: tuple[Rule, ...] = RULES):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")
        self.threshold = threshold
        self.rules = rules
        self._semantic_detector: SemanticDetector | None = None

    def detect(self, prompt: str) -> DetectionResult:
        text = normalize(prompt or "")
        matched = [rule for rule in self.rules if rule.pattern.search(text)]
        score = min(1.0, round(sum(rule.weight for rule in matched), 4))
        return DetectionResult(
            score=score,
            is_injection=score >= self.threshold,
            matched_rules=[rule.name for rule in matched],
            threshold=self.threshold,
        )

    def detect_semantic(self, prompt: str, threshold: float = 0.27) -> DetectionResult:
        """Semantic detection via sentence embeddings  (chunked, v0.3).

        Delegates to :class:`src.semantic.SemanticDetector`
        (``all-MiniLM-L6-v2``, cosine similarity against reference
        injection prompts, default threshold 0.30). The embedding model
        is loaded lazily on first use and then cached; it requires the
        optional dependencies in ``requirements-semantic.txt``.
        """
        from .semantic import SemanticDetector

        if self._semantic_detector is None or self._semantic_detector.threshold != threshold:
            self._semantic_detector = SemanticDetector(threshold=threshold)
        return self._semantic_detector.detect_semantic(prompt)


def detect_prompt_injection(prompt: str, threshold: float = 0.5) -> DetectionResult:
    """Convenience wrapper using the default rule set."""
    return PromptInjectionDetector(threshold=threshold).detect(prompt)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detect prompt injection attempts.")
    parser.add_argument("prompt", help="The prompt to analyze")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args(argv)
    result = detect_prompt_injection(args.prompt, threshold=args.threshold)
    print(f"label={result.label} score={result.score:.2f} rules={','.join(result.matched_rules) or '-'}")
    return 1 if result.is_injection else 0


if __name__ == "__main__":
    sys.exit(main())
