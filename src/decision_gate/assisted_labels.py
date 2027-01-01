"""Labels given with the model's answer in view: leaving them out, or correcting them.

A ``human`` review item is decided from scratch, and its answer becomes a calibration
label. When the reviewer asked to see the model's answer first (``answer_exposure`` is
``revealed``), the label is *assisted*: people shown a suggestion tend to agree with it,
so assisted labels make the model look more often right than it is. Calibrators fitted on
them come out overconfident, and thresholds selected on them automate more than the error
budget allows.

A routing policy's ``revealed_labels`` decides what everything that learns from labels on
the policy's behalf does with them: threshold selection, the worker's refits, and the
drift monitor's label checks and re-selection.

``exclude``
    Leaves every assisted label out. Safe, but the gate then needs more blind reviews
    before it automates.

``correct``
    Keeps the part of the assisted labels that carries blind evidence. The model:
    a reviewer who revealed the answer *defers* to it (takes it as their own) with some
    probability ``d``, and otherwise decides as a blind reviewer would. So

    * an assisted label that **disagrees** with the model is a genuine disagreement: the
      reviewer did not defer. It is always kept;
    * an assisted label that **agrees** is either deference or a blind reviewer agreeing.
      Of the agreements at a decision whose blind error rate is ``e``, a share
      ``pi = (1 - d)(1 - e) / (d + (1 - d)(1 - e))`` are expected to be blind ones, so each
      is kept with that probability.

    The kept labels then look, in distribution, like the reviews of the reviewers who did
    not defer: the same error rate at every confidence as blind labels, on about
    ``1 - d`` of the assisted decisions.

    ``e`` comes from an isotonic fit of correctness on raw confidence over every label
    that is *not* assisted (the reference). ``d`` is estimated by comparing the
    disagreements the assisted labels show (``O``) with the errors blind reviewers would
    have found on the same decisions (``X``, the sum of ``e``): ``d = 1 - O / X``.
    The correction uses a one-sided upper confidence bound on ``d`` (from a
    Clopper-Pearson lower bound on ``O``, at :data:`DEFERENCE_CONFIDENCE`), so with few
    assisted labels it keeps few agreements and behaves like ``exclude``; a larger ``d``
    only makes the kept labels err more, never less. Without enough reference labels to
    fit ``e`` (:data:`MIN_REFERENCE_LABELS`) it falls back to ``exclude``.

    Which agreements are kept is decided by a hash of the decision id, not a random draw,
    so a refresh over the same labels keeps the same ones, and as ``pi`` grows the kept
    set only gains labels.

    Assumptions: whether a reviewer defers does not depend on whether the model is right
    (given its confidence), and reviewers who don't defer are as accurate as blind ones.
    A reviewer who defers more when the model is wrong would make ``d`` look smaller than
    it is; the calibration report split by exposure is how to look for that.

Every other label stays in both modes: reviews where the answer was ``withheld`` (the API
never sent it) or ``sent`` (nobody asked to see it), ``verify`` confirmations, and outcomes
recorded from business events or Kafka.

The decision itself is not unlabeled: its outcome stays recorded and counted in reports.
``GET /v1/calibration/metrics?group_by=exposure`` (``dgate calibration report --by
exposure``) shows whether assisted labels look different from the rest.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

import numpy as np
import numpy.typing as npt

from decision_gate.bounds import lower_bound
from decision_gate.calibrators import CalibrationData, IsotonicCalibrator
from decision_gate.db.repository import LabeledRow

RevealedLabels = Literal["use", "exclude", "correct"]
"""What a policy does with labels from reviewers who revealed the model's answer."""

REVEALED = "revealed"

DEFERENCE_CONFIDENCE = 0.95
"""Confidence of the upper bound on the deference rate that ``correct`` uses. Fixed, so a
refit, a threshold selection and a drift check over the same labels keep the same ones."""

MIN_REFERENCE_LABELS = 50
"""Labels that are not assisted needed to estimate blind error rates; with fewer,
``correct`` leaves every assisted label out, as ``exclude`` does."""


@dataclass(frozen=True, slots=True)
class DeferenceEstimate:
    """How much reviewers who revealed the model's answer deferred to it."""

    revealed: int
    """Assisted labels read."""
    reference: int
    """Labels that were not assisted, which the blind error rates were fitted on."""
    disagreements: int
    """Assisted labels that disagree with the model (``O``)."""
    expected: float
    """Disagreements blind reviewers would have given on the same decisions (``X``)."""
    deference: float | None
    """The point estimate ``1 - O / X``, within ``[0, 1]``; ``None`` when not estimated."""
    upper: float
    """The upper confidence bound on deference the correction used (1 when not
    estimated: every agreement is left out)."""
    kept: int
    """Assisted labels kept: every disagreement and the sampled agreements."""
    reason: str

    @property
    def left_out(self) -> int:
        return self.revealed - self.kept

    def as_dict(self) -> dict[str, Any]:
        return {
            "revealed": self.revealed,
            "reference": self.reference,
            "disagreements": self.disagreements,
            "expected": round(self.expected, 6),
            "deference": None if self.deference is None else round(self.deference, 6),
            "upper": round(self.upper, 6),
            "confidence": DEFERENCE_CONFIDENCE,
            "kept": self.kept,
            "reason": self.reason,
        }

    def describe(self) -> str:
        """One line for the CLI and stored reasons."""
        if self.deference is None:
            return f"{self.revealed} assisted, {self.reason}; all left out"
        return (
            f"{self.revealed} assisted, deference {self.deference:.0%} "
            f"(<= {self.upper:.0%} at {DEFERENCE_CONFIDENCE:.0%}), {self.kept} kept"
        )


class KeptLabels(NamedTuple):
    rows: list[LabeledRow]
    """The rows a fit or selection reads, order kept."""
    left_out: int
    """Assisted labels left out."""
    deference: DeferenceEstimate | None
    """Set by ``correct`` when there were assisted labels."""


def without_revealed(rows: Sequence[LabeledRow]) -> tuple[list[LabeledRow], int]:
    """``(rows without assisted labels, how many were left out)``, order kept."""
    kept = [row for row in rows if row.answer_exposure != REVEALED]
    return kept, len(rows) - len(kept)


def _uniform(row: LabeledRow, index: int) -> float:
    """A stable number in ``[0, 1)`` for a row: from its decision id when it has one."""
    key = str(row.decision_id) if row.decision_id is not None else f"{index}:{row.created_at}"
    digest = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2.0**64


def _blind_error(
    reference: Sequence[LabeledRow], rows: Sequence[LabeledRow]
) -> npt.NDArray[np.float64]:
    """Each row's error rate by the reference labels: an isotonic fit on raw confidence."""
    fit = IsotonicCalibrator.fit(
        CalibrationData.from_pairs(
            np.array([r.confidence for r in reference], dtype=np.float64),
            np.array([r.correct for r in reference], dtype=np.float64),
        )
    )
    confidences = np.array([r.confidence for r in rows], dtype=np.float64)
    return np.asarray(1.0 - fit.transform(confidences), dtype=np.float64)


def estimate_deference(rows: Sequence[LabeledRow]) -> DeferenceEstimate | None:
    """The deference estimate ``correct`` would use on these rows (``None``: no assisted
    labels). Keeps nothing by itself; see :func:`correct_revealed`."""
    return _correct(rows)[1]


def _correct(
    rows: Sequence[LabeledRow],
) -> tuple[list[LabeledRow], DeferenceEstimate | None]:
    indexed = list(enumerate(rows))
    assisted = [(i, r) for i, r in indexed if r.answer_exposure == REVEALED]
    if not assisted:
        return list(rows), None
    reference = [r for r in rows if r.answer_exposure != REVEALED]
    disagreements = sum(1 for _, r in assisted if not r.correct)
    if len(reference) < MIN_REFERENCE_LABELS:
        estimate = DeferenceEstimate(
            revealed=len(assisted),
            reference=len(reference),
            disagreements=disagreements,
            expected=0.0,
            deference=None,
            upper=1.0,
            kept=0,
            reason=f"fewer than {MIN_REFERENCE_LABELS} other labels to compare with",
        )
        return reference, estimate
    error = _blind_error(reference, [r for _, r in assisted])
    expected = float(error.sum())
    n = len(assisted)
    # O is a sum of independent Bernoulli((1 - d) e_i); a binomial with the same mean is at
    # least as spread, so its Clopper-Pearson lower bound is a safe one for O.
    low = lower_bound(disagreements, n, DEFERENCE_CONFIDENCE) * n
    share = min(1.0, disagreements / expected) if expected > 0 else 1.0
    share_low = min(1.0, low / expected) if expected > 0 else 1.0
    deference, upper = 1.0 - share, 1.0 - share_low
    keep_share = 1.0 - upper
    keep: set[int] = set()
    for (i, r), e in zip(assisted, error, strict=True):
        if not r.correct:
            keep.add(i)
            continue
        blind_right = keep_share * (1.0 - float(e))
        pi = blind_right / (upper + blind_right) if upper + blind_right > 0 else 1.0
        if _uniform(r, i) < pi:
            keep.add(i)
    kept_rows = [r for i, r in indexed if r.answer_exposure != REVEALED or i in keep]
    estimate = DeferenceEstimate(
        revealed=n,
        reference=len(reference),
        disagreements=disagreements,
        expected=expected,
        deference=deference,
        upper=upper,
        kept=len(keep),
        reason=(f"{disagreements} disagreements where blind reviewers would give {expected:.1f}"),
    )
    return kept_rows, estimate


def correct_revealed(
    rows: Sequence[LabeledRow],
) -> tuple[list[LabeledRow], DeferenceEstimate | None]:
    """``(rows with assisted labels corrected for deference, the estimate)``, order kept.

    The estimate is ``None`` when there were no assisted labels (the rows come back
    unchanged)."""
    return _correct(rows)


def keep_labels(
    rows: Sequence[LabeledRow], *, revealed_labels: RevealedLabels | None
) -> KeptLabels:
    """The rows a fit or selection reads under a policy's ``revealed_labels``."""
    if revealed_labels == "exclude":
        kept, left_out = without_revealed(rows)
        return KeptLabels(kept, left_out, None)
    if revealed_labels == "correct":
        kept, estimate = _correct(rows)
        return KeptLabels(kept, len(rows) - len(kept), estimate)
    return KeptLabels(list(rows), 0, None)


def resolve_mode(
    revealed_labels: RevealedLabels | None, exclude_revealed: bool
) -> RevealedLabels | None:
    """One setting from a request's ``revealed_labels`` and the older ``exclude_revealed``.

    Raises ``ValueError`` when they disagree."""
    if exclude_revealed:
        if revealed_labels not in (None, "exclude"):
            raise ValueError(
                f"exclude_revealed contradicts revealed_labels={revealed_labels!r}: give one"
            )
        return "exclude"
    return revealed_labels


def describe_mode(revealed_labels: RevealedLabels | None) -> str | None:
    """How a score source names the setting (``None`` when labels are used as given)."""
    if revealed_labels == "exclude":
        return "labels given with the model's answer revealed left out"
    if revealed_labels == "correct":
        return "labels given with the model's answer revealed corrected for deference"
    return None


__all__ = [
    "DEFERENCE_CONFIDENCE",
    "MIN_REFERENCE_LABELS",
    "REVEALED",
    "DeferenceEstimate",
    "KeptLabels",
    "RevealedLabels",
    "correct_revealed",
    "describe_mode",
    "estimate_deference",
    "keep_labels",
    "resolve_mode",
    "without_revealed",
]
