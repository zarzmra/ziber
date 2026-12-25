"""Opt-in RAG guard (v0.5.0): TaintWarden, heuristic only -- sin IA.

Defense in depth, third layer. The multi-view heuristic detector
(v0.4.3/v0.4.4) screens retrieved chunks; taint flow (src.taint)
tracks where each chunk came from and what it influenced; this guard
enforces both. It is opt-in: nothing here is wired into the default
detector, whose defaults stay heuristic-only.

TaintWarden threshold is 0.7, and it is real, not monitor-only:
retrieved chunks scoring >= 0.7 across any view are quarantined
(never reach the prompt), and a privileged sink influenced by
retrieved/tool content is refused with monitor_only=False.

Why not score the full conversation history instead? Measured
full-history AUC is 0.500 -- chance. Provenance (taint flow) carries
the signal that pooled history scoring does not.
"""

from dataclasses import dataclass, field

from .detector import PromptInjectionDetector
from .normalize import views
from .taint import SinkVerdict, Taint, TaintTracker, check_sink

TAINTWARDEN_THRESHOLD = 0.7


@dataclass
class ChunkVerdict:
    text: str
    score: float
    kept: bool
    source: str


@dataclass
class GuardResult:
    kept: list[str] = field(default_factory=list)
    quarantined: list[ChunkVerdict] = field(default_factory=list)
    verdicts: list[ChunkVerdict] = field(default_factory=list)

    @property
    def allowed(self) -> bool:
        return not self.quarantined


@dataclass(frozen=True)
class FlowStep:
    source: str
    taint: Taint
    parents: tuple[str, ...] = ()


class TaintWarden:
    """Real RAG guard at threshold 0.7; construct it to opt in."""

    def __init__(self, threshold: float = TAINTWARDEN_THRESHOLD):
        self.threshold = threshold
        self.detector = PromptInjectionDetector()  # heuristic, sin IA
        self.tracker = TaintTracker()
        self._flow: list[FlowStep] = []

    def score(self, text: str) -> float:
        """Worst heuristic score across raw/deobfuscated/ROT13 views."""
        return max(self.detector.detect(v).score for v in views(text))

    def guard_retrieved(self, chunks, source: str = "retrieved"):
        """Quarantine retrieved chunks scoring >= threshold (0.7)."""
        result = GuardResult()
        for i, chunk in enumerate(chunks):
            name = f"{source}[{i}]"
            score = self.score(chunk)
            kept = score < self.threshold
            verdict = ChunkVerdict(chunk, score, kept, name)
            result.verdicts.append(verdict)
            if kept:
                self.tracker.add(chunk, Taint.RETRIEVED, name)
                self._flow.append(FlowStep(name, Taint.RETRIEVED))
                result.kept.append(chunk)
            else:
                result.quarantined.append(verdict)
        return result

    def derive(self, source: str, parents, text: str = ""):
        """Record taint flow: derived content inherits parent taint."""
        span = self.tracker.derive(text, list(parents), source)
        self._flow.append(
            FlowStep(source, span.taint, tuple(p.source for p in parents))
        )
        return span

    def flow(self) -> list[FlowStep]:
        """Taint flow trace, in the order spans entered the tracker."""
        return list(self._flow)

    def check_sink(self, span, sink: str) -> SinkVerdict:
        """Enforce at the sink: real refusal, monitor_only=False."""
        verdict = check_sink(sink, [span])
        return SinkVerdict(
            action=verdict.action, allowed=verdict.allowed,
            worst_taint=verdict.worst_taint, reasons=verdict.reasons,
            monitor_only=False,
        )
