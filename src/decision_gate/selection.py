"""Threshold selection and conformal calibration over the labeled decisions in the database.

Both analyses use the *calibrated* view of each decision when a calibrator is active. A
score function fitted on a decision can look better on it than it will on new traffic,
which would make the threshold or the conformal quantile optimistic, so by default only
decisions made after the calibrator's training window (``trained_until``) are eligible.

The exception is a calibrator that cannot change *which* decisions an analysis groups
together, only the numbers attached to them. Threshold selection accepts the decisions
above a cut-off, so a strictly increasing calibrator (Platt scaling with a positive
slope, temperature scaling on a two-label question) selects exactly the same accepted
set as the raw scores would, and the fixed-sequence test is the same test. Conformal
sets only read the distributions, which only temperature scaling changes, and on two
labels it changes them monotonically. In those cases the training decisions are reused
(``DataBasis.reused_training``) instead of thrown away. Isotonic regression pools
neighbouring scores into steps chosen from the labels, temperature scaling over three or
more labels can reorder decisions, and a segmented calibrator maps each segment
differently, so all three keep the exclusion.

The eligible decisions, oldest first, are then split by time: the older part selects the
threshold (or calibrates the conformal quantile) and the newer ``holdout`` part checks
what it actually achieves. With ``holdout=0`` everything is used for selection and there
is no check.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import numpy as np

from decision_gate.assisted_labels import keep_labels
from decision_gate.backends.base import answer_key
from decision_gate.bounds import BoundMethod, upper_bound
from decision_gate.calibrators import (
    AnyCalibrator,
    CalibrationData,
    CalibrationError,
    PlattCalibrator,
    TemperatureScaler,
    load_calibrator,
)
from decision_gate.conformal import (
    DEFAULT_ALPHA,
    ConformalError,
    ConformalEvaluation,
    ConformalMethod,
    ConformalPredictor,
    distribution_matrix,
    evaluate,
    fit_conformal,
    min_calibration_size,
)
from decision_gate.db.models import CalibratorRecord
from decision_gate.db.repository import CalibratorRepository, LabeledRow, OutcomeRepository
from decision_gate.questions import ChoiceQuestion, PredicateQuestion, ScoreQuestion
from decision_gate.refit import calibration_data
from decision_gate.thresholds import (
    DEFAULT_CONFIDENCE,
    DEFAULT_MIN_ACCEPTED,
    DEFAULT_TARGET_PRECISION,
    ThresholdCheck,
    ThresholdError,
    ThresholdSelection,
    apply_threshold,
    select_threshold,
)

AnyQuestion = PredicateQuestion | ChoiceQuestion | ScoreQuestion
DEFAULT_SELECTION_HOLDOUT = 0.3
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


class SelectionError(ValueError):
    """The request cannot be served with this question or data."""


@dataclass(frozen=True, slots=True)
class DataBasis:
    """Which decisions an analysis used and how they were scored."""

    question_id: str
    question_version: int
    labeled: int
    """Labeled decisions in the requested window."""
    excluded_training: int
    """Of those, decisions skipped because the calibrator was trained on them."""
    selection_count: int
    holdout_count: int
    calibrator: CalibratorRecord | None
    reused_training: int = 0
    """Calibrator training decisions kept because the calibrator preserves their order."""
    excluded_segments: int = 0
    """Eligible decisions left out because their segment is not automated."""
    excluded_revealed: int = 0
    """Labeled decisions left out because the reviewer had revealed the model's answer
    (``exclude_revealed``; see :mod:`decision_gate.assisted_labels`)."""

    @property
    def question_key(self) -> str:
        return f"{self.question_id}@v{self.question_version}"

    @property
    def score_source(self) -> str:
        if self.calibrator is None:
            return "raw"
        return f"calibrator v{self.calibrator.version} ({self.calibrator.method})"


@dataclass(frozen=True, slots=True)
class ThresholdReport:
    basis: DataBasis
    selection: ThresholdSelection | None
    """``None`` when there were no decisions to select on."""
    check: ThresholdCheck | None
    """The selected threshold on the held-out decisions, when both exist."""
    segments: dict[str, SegmentEvidence] | None = None
    """Evidence per segment, when ``min_segment_labeled`` was given."""


@dataclass(frozen=True, slots=True)
class ConformalReport:
    basis: DataBasis
    predictor: ConformalPredictor | None
    evaluation: ConformalEvaluation | None
    reason: str


def split_point(count: int, holdout: float) -> int:
    """How many of ``count`` chronologically ordered decisions are used for selection."""
    if not 0.0 <= holdout < 1.0:
        raise SelectionError("holdout must be within [0, 1)")
    if holdout == 0.0 or count == 0:
        return count
    return count - max(1, math.ceil(count * holdout))


def calibrated_distributions(
    rows: Sequence[LabeledRow], calibrator: AnyCalibrator | None
) -> list[dict[str, float]]:
    """Each row's distribution, temperature-scaled when the calibrator rescales them.

    The other calibrators only recalibrate the decided answer's probability, not the
    distribution, so the raw distribution is used with them.
    """
    result: list[dict[str, float]] = []
    for row in rows:
        if row.probabilities is None:
            raise SelectionError(
                "conformal prediction needs a probability distribution on every decision"
            )
        distribution = dict(row.probabilities)
        if isinstance(calibrator, TemperatureScaler):
            distribution = calibrator.scale(distribution)
        result.append(distribution)
    return result


Purpose = Literal["thresholds", "conformal"]


def reuses_training_data(
    calibrator: AnyCalibrator, question: AnyQuestion, purpose: Purpose
) -> bool:
    """Whether an analysis can use the calibrator's own training decisions without bias."""
    two_labels = isinstance(question, PredicateQuestion) or (
        isinstance(question, ChoiceQuestion) and len(question.options) == 2
    )
    if isinstance(calibrator, TemperatureScaler):
        return two_labels
    if purpose == "conformal":
        return True  # The other calibrators leave the distributions untouched.
    if isinstance(calibrator, PlattCalibrator):
        return calibrator.a > 0.0
    return False


@dataclass(frozen=True, slots=True)
class _Counts:
    """Labeled decisions an analysis left out (or kept although trained on)."""

    training: int = 0
    reused: int = 0
    revealed: int = 0


class GateAnalyzer:
    def __init__(self, outcomes: OutcomeRepository, calibrators: CalibratorRepository) -> None:
        self._outcomes = outcomes
        self._calibrators = calibrators

    async def _rows(
        self,
        question: AnyQuestion,
        *,
        since: datetime | None,
        until: datetime | None,
        use_calibrator: bool,
        purpose: Purpose,
        exclude_revealed: bool = False,
    ) -> tuple[list[LabeledRow], _Counts, CalibratorRecord | None, AnyCalibrator | None]:
        """``(eligible rows, what was left out or reused, calibrator record, calibrator)``."""
        every_row = await self._outcomes.labeled_rows(
            question_id=question.id,
            question_version=question.version,
            since=since,
            until=until,
        )
        rows, revealed = keep_labels(every_row, exclude_revealed=exclude_revealed)
        record = (
            await self._calibrators.active(question.id, question.version)
            if use_calibrator
            else None
        )
        if record is None:
            return rows, _Counts(revealed=revealed), None, None
        try:
            calibrator = load_calibrator(record.method, record.params)
        except CalibrationError as exc:
            raise SelectionError(f"the active calibrator cannot be loaded: {exc}") from exc
        if record.trained_until is None:  # pragma: no cover - the refit job records it
            return rows, _Counts(revealed=revealed), record, calibrator
        cutoff = record.trained_until
        after = [r for r in rows if r.created_at is None or r.created_at > cutoff]
        if reuses_training_data(calibrator, question, purpose):
            counts = _Counts(reused=len(rows) - len(after), revealed=revealed)
            return rows, counts, record, calibrator
        counts = _Counts(training=len(rows) - len(after), revealed=revealed)
        return after, counts, record, calibrator

    async def thresholds(
        self,
        question: AnyQuestion,
        *,
        target_precision: float = DEFAULT_TARGET_PRECISION,
        confidence: float = DEFAULT_CONFIDENCE,
        bound: BoundMethod = "clopper-pearson",
        min_accepted: int = DEFAULT_MIN_ACCEPTED,
        holdout: float = DEFAULT_SELECTION_HOLDOUT,
        since: datetime | None = None,
        until: datetime | None = None,
        use_calibrator: bool = True,
        min_segment_labeled: int | None = None,
        only_segments: Collection[str] | None = None,
        exclude_revealed: bool = False,
    ) -> ThresholdReport:
        """Select the automation threshold for one question version.

        With ``min_segment_labeled``, segments with fewer eligible labeled decisions are
        left out before anything is selected, so the test runs on the kind of traffic the
        threshold will be applied to, and the report says which segments the labels allow
        automating (see :func:`segment_evidence`). ``only_segments`` leaves out every
        other segment instead: the drift monitor re-selects for the segments a rule
        already automates. ``exclude_revealed`` leaves out labels a reviewer gave after
        revealing the model's answer (see :mod:`decision_gate.assisted_labels`).
        """
        if min_segment_labeled is not None and holdout:
            raise SelectionError("segment evidence needs every label: use holdout=0")
        rows, left, record, calibrator = await self._rows(
            question,
            since=since,
            until=until,
            use_calibrator=use_calibrator,
            purpose="thresholds",
            exclude_revealed=exclude_revealed,
        )
        every_row = rows
        if min_segment_labeled is not None:
            counts = Counter(r.segment for r in rows if r.segment is not None)
            only_segments = [s for s, n in counts.items() if n >= min_segment_labeled]
        if only_segments is not None:
            rows = [r for r in rows if r.segment in only_segments]
        left_out = len(every_row) - len(rows)
        n_select = split_point(len(rows), holdout)
        basis = DataBasis(
            question_id=question.id,
            question_version=question.version,
            labeled=len(every_row) + left.training + left.revealed,
            excluded_training=left.training,
            selection_count=n_select,
            holdout_count=len(rows) - n_select,
            calibrator=record,
            reused_training=left.reused,
            excluded_segments=left_out,
            excluded_revealed=left.revealed,
        )
        if n_select == 0:
            return ThresholdReport(
                basis=basis,
                selection=None,
                check=None,
                segments=None
                if min_segment_labeled is None
                else self._evidence(
                    every_row, None, None, min_segment_labeled, target_precision, confidence, bound
                ),
            )
        data = calibration_data(rows)
        scores = self._scores(data, calibrator)
        try:
            selection = select_threshold(
                scores[:n_select],
                data.correct[:n_select],
                target_precision=target_precision,
                confidence=confidence,
                bound=bound,
                min_accepted=min_accepted,
            )
        except ThresholdError as exc:
            raise SelectionError(str(exc)) from exc
        check = None
        if selection.threshold is not None and n_select < len(rows):
            check = apply_threshold(selection.threshold, scores[n_select:], data.correct[n_select:])
        segments = None
        if min_segment_labeled is not None:
            segments = self._evidence(
                every_row,
                calibrator,
                selection.threshold,
                min_segment_labeled,
                target_precision,
                confidence,
                bound,
            )
        return ThresholdReport(basis=basis, selection=selection, check=check, segments=segments)

    @staticmethod
    def _scores(data: CalibrationData, calibrator: AnyCalibrator | None) -> np.ndarray:
        if calibrator is None:
            return data.confidences
        try:
            return calibrator.predict(data)
        except CalibrationError as exc:
            raise SelectionError(
                f"the active calibrator cannot score these decisions: {exc}"
            ) from exc

    @classmethod
    def _evidence(
        cls,
        rows: Sequence[LabeledRow],
        calibrator: AnyCalibrator | None,
        threshold: float | None,
        min_labeled: int,
        target_precision: float,
        confidence: float,
        bound: BoundMethod,
    ) -> dict[str, SegmentEvidence]:
        """Evidence over every eligible row, the left-out segments included."""
        if not rows:
            return {}
        data = calibration_data(rows)
        accepted = np.zeros(len(rows), dtype=bool)
        if threshold is not None:
            accepted = cls._scores(data, calibrator) >= threshold
        return segment_evidence(
            [r.segment for r in rows],
            data.correct,
            accepted,
            min_labeled=min_labeled,
            target_precision=target_precision,
            confidence=confidence,
            bound=bound,
        )

    async def conformal(
        self,
        question: AnyQuestion,
        *,
        alpha: float = DEFAULT_ALPHA,
        method: ConformalMethod = "lac",
        holdout: float = DEFAULT_SELECTION_HOLDOUT,
        since: datetime | None = None,
        until: datetime | None = None,
        use_calibrator: bool = True,
        exclude_revealed: bool = False,
    ) -> ConformalReport:
        """Calibrate a split-conformal predictor for a choice or predicate question."""
        if isinstance(question, ScoreQuestion):
            raise SelectionError(
                "conformal prediction sets need a label set; score questions have none"
            )
        if not 0.0 < alpha < 1.0:
            raise SelectionError("alpha must be strictly between 0 and 1")
        labels: tuple[str, ...] = (
            question.options if isinstance(question, ChoiceQuestion) else ("false", "true")
        )
        rows, left, record, calibrator = await self._rows(
            question,
            since=since,
            until=until,
            use_calibrator=use_calibrator,
            purpose="conformal",
            exclude_revealed=exclude_revealed,
        )
        n_fit = split_point(len(rows), holdout)
        basis = DataBasis(
            question_id=question.id,
            question_version=question.version,
            labeled=len(rows) + left.training + left.revealed,
            excluded_training=left.training,
            selection_count=n_fit,
            holdout_count=len(rows) - n_fit,
            # Only a temperature scaler changes the distributions conformal sets use.
            calibrator=record if isinstance(calibrator, TemperatureScaler) else None,
            reused_training=left.reused if isinstance(calibrator, TemperatureScaler) else 0,
            excluded_revealed=left.revealed,
        )
        if n_fit == 0:
            return ConformalReport(
                basis=basis, predictor=None, evaluation=None, reason="no labeled decisions"
            )
        try:
            matrix = distribution_matrix(
                calibrated_distributions(rows, calibrator),
                labels,
            )
            index = {label: i for i, label in enumerate(labels)}
            truths = np.array([index[answer_key(row.outcome)] for row in rows], dtype=np.intp)
            predictor = fit_conformal(
                matrix[:n_fit], truths[:n_fit], labels, alpha=alpha, method=method
            )
        except (ConformalError, KeyError) as exc:
            raise SelectionError(f"cannot build prediction sets: {exc}") from exc
        evaluation = (
            evaluate(predictor, matrix[n_fit:], truths[n_fit:]) if n_fit < len(rows) else None
        )
        if predictor.is_trivial:
            reason = (
                f"{n_fit} calibration decisions are too few for alpha={alpha} "
                f"(need {min_calibration_size(alpha)}); every label is in every set"
            )
        else:
            reason = (
                f"{method} sets with quantile {predictor.quantile:.4f} cover the true label "
                f"with probability >= {1 - alpha:.0%}"
            )
        return ConformalReport(
            basis=basis, predictor=predictor, evaluation=evaluation, reason=reason
        )


__all__ = [
    "DEFAULT_SELECTION_HOLDOUT",
    "NO_SEGMENT",
    "ConformalReport",
    "DataBasis",
    "GateAnalyzer",
    "SegmentEvidence",
    "SelectionError",
    "ThresholdReport",
    "calibrated_distributions",
    "reuses_training_data",
    "segment_evidence",
    "split_point",
]
