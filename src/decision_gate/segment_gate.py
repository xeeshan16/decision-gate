"""The segment gate: which declared segments a threshold may automate.

A routing policy with ``min_segment_labeled`` automates a decision that clears the auto
threshold only if its segment is automated (see :mod:`decision_gate.routing`). Routing
refreshes, routing-tail promotion (:mod:`decision_gate.refit`) and shadow comparisons
(:mod:`decision_gate.shadow`) all decide that the same way, with the functions here:

1. :func:`eligible_segments`: only segments with at least ``min_segment_labeled`` labeled
   decisions take part in threshold selection, so the test runs on the kind of traffic the
   threshold will be applied to;
2. the threshold is selected on those decisions;
3. :func:`segment_evidence` then looks at every labeled decision, held-back segments
   included, and says per segment whether the threshold may automate it.

:func:`gate_tier` runs all three on arrays, for the replays that do not read the database.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from decision_gate.bounds import BoundMethod, upper_bound
from decision_gate.thresholds import ThresholdSelection, select_threshold

NO_SEGMENT = "_none"
"""Key for decisions stored without a segment (made before the question declared any)."""

SegmentStatus = Literal["auto", "few_labels", "over_budget"]


@dataclass(frozen=True, slots=True)
class SegmentEvidence:
    """What the labeled decisions say about automating one segment.

    ``accepted`` and ``errors`` count its decisions at or above the selected threshold.
    """

    labeled: int
    accepted: int
    errors: int
    status: SegmentStatus

    def as_dict(self) -> dict[str, Any]:
        return {
            "labeled": self.labeled,
            "accepted": self.accepted,
            "errors": self.errors,
            "status": self.status,
        }


def segment_evidence(
    segments: Sequence[str | None],
    correct: np.ndarray,
    accepted: np.ndarray,
    *,
    min_labeled: int,
    target_precision: float,
    confidence: float,
    bound: BoundMethod,
) -> dict[str, SegmentEvidence]:
    """Per segment: may it be automated with the threshold that ``accepted`` came from?

    * ``few_labels``: fewer than ``min_labeled`` labeled decisions. Decisions without a
      segment are always here: nobody knows which kind of input they were.
    * ``over_budget``: enough labels, and at ``confidence`` the segment's accepted
      decisions are wrong more often than the budget allows. The threshold meets the
      budget over all segments together, which can hide one that does not.
    * ``auto``: neither. This is the absence of evidence against the segment, not a
      guarantee for it.
    """
    of = np.array([s if s is not None else NO_SEGMENT for s in segments])
    out: dict[str, SegmentEvidence] = {}
    for name in sorted(set(of.tolist())):
        mine = of == name
        labeled = int(mine.sum())
        above = int((mine & accepted).sum())
        right = int(correct[mine & accepted].sum())
        status: SegmentStatus = "auto"
        if name == NO_SEGMENT or labeled < min_labeled:
            status = "few_labels"
        elif above and upper_bound(right, above, confidence, bound) < target_precision:
            status = "over_budget"
        out[name] = SegmentEvidence(labeled, above, above - right, status)
    return out


def eligible_segments(segments: Sequence[str | None], min_labeled: int) -> set[str]:
    """The segments with at least ``min_labeled`` labeled decisions (never ``None``)."""
    counts = Counter(s for s in segments if s is not None)
    return {name for name, n in counts.items() if n >= min_labeled}


def automated(evidence: Mapping[str, SegmentEvidence]) -> set[str]:
    """The segments ``evidence`` lets the threshold automate."""
    return {name for name, e in evidence.items() if e.status == "auto"}


def in_segments(segments: Sequence[str | None], allowed: Collection[str]) -> np.ndarray:
    """A mask of the decisions whose segment is in ``allowed`` (``None`` never is)."""
    return np.array([s is not None and s in allowed for s in segments], dtype=bool)


@dataclass(frozen=True, slots=True)
class GatedTier:
    """A threshold selected under the segment gate, and the segments it may automate."""

    selection: ThresholdSelection | None
    """``None`` when fewer than ``min_labeled`` decisions were eligible to select on."""
    selected_on: int
    """Decisions in eligible segments, the ones the threshold was selected on."""
    evidence: dict[str, SegmentEvidence]
    automated: frozenset[str]

    @property
    def threshold(self) -> float | None:
        return None if self.selection is None else self.selection.threshold

    def accepts(self, scores: np.ndarray, segments: Sequence[str | None]) -> np.ndarray:
        """Which of these decisions the gated tier automates."""
        if self.threshold is None:
            return np.zeros(len(segments), dtype=bool)
        mask: np.ndarray = np.logical_and(
            np.asarray(scores) >= self.threshold, in_segments(segments, self.automated)
        )
        return mask

    def held_back(self) -> list[str]:
        """Segments with evidence that the gate does not automate, by name."""
        return sorted(name for name in self.evidence if name not in self.automated)


def gate_tier(
    scores: np.ndarray,
    correct: np.ndarray,
    segments: Sequence[str | None],
    *,
    min_segment_labeled: int,
    target_precision: float,
    confidence: float,
    bound: BoundMethod,
    min_accepted: int,
    min_labeled: int = 1,
) -> GatedTier:
    """Select a threshold the way a routing refresh with ``min_segment_labeled`` does.

    ``scores``, ``correct`` and ``segments`` describe the labeled decisions selection may
    read. Decisions in segments with fewer than ``min_segment_labeled`` of them (or in
    none) are left out of selection; with fewer than ``min_labeled`` left, nothing is
    selected and nothing is automated. The evidence covers every decision.
    """
    scores = np.asarray(scores, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if not scores.shape == correct.shape == (len(segments),):
        raise ValueError("scores, correct and segments must have the same length")
    keep = in_segments(segments, eligible_segments(segments, min_segment_labeled))
    selected_on = int(keep.sum())
    selection: ThresholdSelection | None = None
    if selected_on >= max(min_labeled, 1):
        selection = select_threshold(
            scores[keep],
            correct[keep],
            target_precision=target_precision,
            confidence=confidence,
            bound=bound,
            min_accepted=min_accepted,
        )
    threshold = None if selection is None else selection.threshold
    accepted = np.zeros(scores.shape, dtype=bool) if threshold is None else scores >= threshold
    evidence = segment_evidence(
        segments,
        correct,
        accepted,
        min_labeled=min_segment_labeled,
        target_precision=target_precision,
        confidence=confidence,
        bound=bound,
    )
    return GatedTier(
        selection=selection,
        selected_on=selected_on,
        evidence=evidence,
        automated=frozenset(automated(evidence)),
    )


__all__ = [
    "NO_SEGMENT",
    "GatedTier",
    "SegmentEvidence",
    "SegmentStatus",
    "automated",
    "eligible_segments",
    "gate_tier",
    "in_segments",
    "segment_evidence",
]
