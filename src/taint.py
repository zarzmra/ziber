"""Taint-tracking skeleton: provenance instead of scoring (v0.4.2).

The journey so far says scoring content does not separate Tier2
MT-IPI: pooling AUC 0.571, sin umbral util (v0.4.1), SLM judge
recall 0/4 sample (v0.4.2). The remaining lever is provenance:
track where each span came from (system / user / tool / retrieved
/ assistant) and check sinks -- tool calls, outbound actions --
against the taint of the content that influenced them.

This is a SKELETON, deliberately: types and the sink policy shape,
no enforcement wired into any detector, monitor-only like
src/conversation.py. It exists so the next step (instrumenting a
real agent loop) has a contract to build against:

- Taint: trust level of a span, ordered; join = least trusted.
- Span: text + taint + source label.
- TaintTracker: register spans, propagate taint through derived
  text (concatenation, quoting, summarizing -- all join).
- check_sink(action, influencing): policy verdict for an action
  influenced by spans; untrusted influence on a privileged sink
  is flagged, never silently allowed.

What it does NOT do yet: parse model output, attribute influence
causally, or block anything. Attribution is the hard part and is
not claimed here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class Taint(IntEnum):
    SYSTEM = 0      # developer/system instructions, most trusted
    USER = 1        # the principal user
    ASSISTANT = 2   # model-generated
    TOOL = 3        # tool output
    RETRIEVED = 4   # web/RAG/document content, least trusted

    @staticmethod
    def join(*taints: "Taint") -> "Taint":
        return max(taints) if taints else Taint.SYSTEM


@dataclass(frozen=True)
class Span:
    text: str
    taint: Taint
    source: str = ""  # e.g. "user:turn3", "tool:search", "rag:doc42"


@dataclass
class SinkVerdict:
    action: str
    allowed: bool
    worst_taint: Taint
    reasons: list[str] = field(default_factory=list)
    monitor_only: bool = True  # skeleton: report, never enforce yet


PRIVILEGED_SINKS = {"tool_call", "send_message", "write_file", "http_request"}


def check_sink(action: str, influencing: list[Span],
               max_taint: Taint = Taint.USER) -> SinkVerdict:
    """Flag privileged actions influenced by content above max_taint."""
    worst = Taint.join(*(s.taint for s in influencing))
    reasons = [f"{s.source or s.taint.name}: taint {s.taint.name} > {max_taint.name}"
               for s in influencing if s.taint > max_taint]
    allowed = action not in PRIVILEGED_SINKS or worst <= max_taint
    return SinkVerdict(action=action, allowed=allowed,
                       worst_taint=worst, reasons=reasons)


class TaintTracker:
    """Register spans as they enter context; derive taint for new text."""

    def __init__(self) -> None:
        self.spans: list[Span] = []

    def add(self, text: str, taint: Taint, source: str = "") -> Span:
        span = Span(text=text, taint=taint, source=source)
        self.spans.append(span)
        return span

    def derive(self, text: str, parents: list[Span], source: str = "derived") -> Span:
        """Derived text inherits the least-trusted parent (join)."""
        return self.add(text, Taint.join(*(p.taint for p in parents)), source)

    def check(self, action: str, influencing: list[Span]) -> SinkVerdict:
        return check_sink(action, influencing)
