"""The refit job: fit calibrators on labeled decisions and promote one only if it helps.

For one question version the job:

1. loads every labeled decision (optionally within a decision-time window, and with
   ``label_maturity_hours`` only decisions old enough for their slow labels to have
   arrived; see :mod:`decision_gate.label_delay`), oldest first;
2. splits them by time: the oldest ``1 - holdout`` fraction trains, the newest fraction is
   held out. A chronological split is deliberately pessimistic: it measures how well a
   calibrator fitted on the past does on decisions it has never seen, which is how it
   will be used;
3. fits every candidate method on the training split (for a question with declared
   segments also ``segmented``: the best of the others plus a correction per segment)
   and scores each, the raw scores and the currently active calibrator on the held-out
   split (ECE, Brier, log loss);
4. picks the candidate with the lowest held-out log loss (a proper scoring rule; Brier
   breaks ties; ``segmented`` must beat the best pooled one clearly, with 95% confidence
   on the paired difference) and stores it. It becomes ``active`` only if it beats the
   raw scores and clears the incumbent (the active calibrator, or the raw scores when none
   is active) on that same held-out data; otherwise it is stored as ``rejected`` (or
   ``candidate`` when activation was not requested) with the reason.

"Clears the incumbent" is a paired comparison, stored with every fit. On each held-out
decision the job takes the incumbent's log loss minus the candidate's. By default the
candidate clears the incumbent when the mean of those differences is positive, which is
the same as a lower held-out log loss (Brier breaks exact ties). Every activation changes
the scores the routing thresholds were selected on, so to avoid churn from negligible
gains, ``min_improvement`` (nats per decision) raises the bar, and
``improvement_confidence`` compares the one-sided lower confidence bound of the mean
instead of the mean itself. Both are waived when the active calibrator no longer beats the
raw scores on the held-out data: it has no gain left to protect.

The stored calibrator is the one fitted on the training split, i.e. exactly the model the
held-out numbers describe. Nothing is stored when there are too few labels.

Every fit also stores what it was computed from (``evaluation["inputs"]``): a digest of
the labeled decisions, the options that change the result and the calibrator that was
active. Fitting and scoring are deterministic, so when the newest fit was computed from
exactly those inputs and the same calibrator is still active (or the newest fit itself
is), a refit could only store a copy of it: the job reports ``unchanged`` and stores
nothing. That keeps an idle question from adding a rejected fit to the registry on every
worker pass, and it keeps a calibrator an operator rolled back to from being replaced
again before new labels arrive. ``force=True`` refits anyway.

**Promotion on the routing tail** (opt-in, ``routing_tail``). Log loss averages over
every score, but routing only reads the scores near the auto threshold. With a routing
tail (the auto-tier budget of the question's routing policy), the job replays threshold
selection for both calibrators as the next routing refresh would run it: each selects
its auto threshold with the policy's own fixed-sequence test on the labeled decisions
routing would let it use (a calibrator that can reorder decisions loses its own training
decisions, so a fresh isotonic fit selects on far fewer than one fitted long ago), up to
the newer half of the held-out split, where both thresholds are measured. Each decision
there is worth 1 if it is automated and correct, ``1 - 1/budget`` if it is automated and
wrong (-19 at a 5% budget), and 0 if it goes to a person, so the mean, the *net
coverage*, is ``coverage * (1 - error_rate / budget)``: automating at exactly the budget
is worth nothing and erring above it costs.

A few hundred labeled decisions measure that noisily, so the tail only overrules the
log-loss rule on clear evidence, at the policy's own confidence: the candidate is
promoted (it must still beat the raw scores on log loss) when the one-sided lower bound
of its paired net-coverage gain is above zero, and rejected when the upper bound is below
zero. Otherwise (inconclusive, or a tie: two strictly increasing calibrators always make
the same auto decisions) the log-loss rule above decides. Without an active calibrator
the incumbent is the raw scores, or, when the policy requires a calibrator, a tier that
automates nothing.

When the policy gates segments (``min_segment_labeled``) and the decisions have them, the
replay gates them too: each side selects only on segments with enough labels in its own
selection window, and automates a measured decision only if that window's evidence lets
its segment be automated, exactly as a routing refresh would decide. A calibrator that
pushes one segment's errors over the threshold then pays for it with that segment's
coverage instead of hiding it in the pooled tier.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from statistics import NormalDist
from typing import Any, Literal, get_args

import numpy as np

from decision_gate.assisted_labels import DeferenceEstimate, RevealedLabels, keep_labels
from decision_gate.backends.base import answer_key
from decision_gate.bounds import BOUND_METHODS, BoundMethod
from decision_gate.calibrators import (
    METHODS,
    SEGMENT_MIN_TRAIN,
    AnyCalibrator,
    CalibrationData,
    CalibrationError,
    Method,
    PlattCalibrator,
    SegmentedCalibrator,
    TemperatureScaler,
    correctable_segments,
    fit_calibrator,
    load_calibrator,
)
from decision_gate.db.models import CalibratorRecord
from decision_gate.db.repository import CalibratorRepository, LabeledRow, OutcomeRepository
from decision_gate.label_delay import earlier, maturity_cutoff
from decision_gate.metrics import calibration_metrics, log_losses
from decision_gate.segment_gate import gate_tier
from decision_gate.thresholds import DEFAULT_CONFIDENCE, DEFAULT_MIN_ACCEPTED, select_threshold

MethodChoice = Literal["auto", "platt", "isotonic", "temperature", "segmented"]
METHOD_CHOICES: tuple[MethodChoice, ...] = get_args(MethodChoice)
RefitOutcome = Literal["activated", "candidate", "rejected", "skipped", "unchanged"]

DEFAULT_HOLDOUT = 0.3
DEFAULT_MIN_COUNT = 100
# By default a new calibrator only has to beat the active one on held-out log loss (Brier
# breaks exact ties). A paired test (a one-sided confidence, e.g. 0.95) and a margin in
# nats per decision are opt-in: in the seed-7 simulation the test kept a calibrator whose
# auto tier then erred more, because log loss averages over every score while routing
# depends on the few above the threshold (docs/STATISTICS.md, section 3).
DEFAULT_IMPROVEMENT_CONFIDENCE: float | None = None
DEFAULT_MIN_IMPROVEMENT = 0.0
# Float noise when comparing a mean or bound with the margin.
_TOLERANCE = 1e-12
# Isotonic regression has as many free steps as the data allow; below this many training
# decisions it mostly memorises noise, so "auto" leaves it out.
ISOTONIC_MIN_TRAIN = 200
EVAL_BINS = 10
# "auto" takes per-segment corrections only when their paired held-out gain over the best
# pooled candidate is clear at this confidence. On "whichever has the lower log loss", a
# segment that says nothing about correctness still won 25-32% of simulated refits
# (docs/STATISTICS.md, section 10).
SEGMENTED_CONFIDENCE = 0.95


def _utc_now() -> datetime:
    return datetime.now(UTC)


def calibration_data(rows: Sequence[LabeledRow]) -> CalibrationData:
    """Arrays for the calibrators. Distributions are kept only if every row has one."""
    confidences = np.array([row.confidence for row in rows], dtype=np.float64)
    correct = np.array([float(row.correct) for row in rows], dtype=np.float64)
    segments = tuple(row.segment for row in rows) if any(r.segment for r in rows) else None
    if rows and all(
        row.probabilities is not None
        and isinstance(row.outcome, bool | str)
        and isinstance(row.answer, bool | str)
        for row in rows
    ):
        return CalibrationData(
            confidences,
            correct,
            distributions=tuple(row.probabilities or {} for row in rows),
            answers=tuple(answer_key(row.answer) for row in rows),
            truths=tuple(answer_key(row.outcome) for row in rows),
            segments=segments,
        )
    return CalibrationData(confidences, correct, segments=segments)


def labels_digest(rows: Sequence[LabeledRow]) -> str:
    """A SHA-256 over everything a fit reads from the labeled decisions, in order.

    Two row lists with the same digest give the same training split, the same held-out
    split and therefore the same fit. Times are normalised to UTC (SQLite returns naive
    ones) and JSON keys are sorted, so the digest does not depend on the database.
    """
    digest = hashlib.sha256()
    for row in rows:
        created = row.created_at
        if created is not None and created.tzinfo is None:
            created = created.replace(tzinfo=UTC)
        item = [
            created.isoformat() if created else None,
            row.confidence,
            row.correct,
            row.probabilities,
            row.answer,
            row.outcome,
        ]
        if row.segment is not None:
            # Only when set, so digests stored before segments existed still compare equal.
            item.append(row.segment)
        digest.update(json.dumps(item, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _same_inputs(latest: CalibratorRecord, inputs: dict[str, Any]) -> bool:
    """Whether ``latest`` was fitted on ``inputs`` against what is active now.

    The incumbent the fit was compared with must still be active, or the fit itself must
    be: once it was activated, a refit would only compare it with itself and reject the
    copy. If an operator rolled back to the old incumbent, that is respected too.
    """
    stored = (latest.evaluation or {}).get("inputs")
    if not isinstance(stored, dict):
        return False  # fitted before inputs were recorded
    active_id = inputs["incumbent_id"]
    same = {k: v for k, v in stored.items() if k != "incumbent_id"} == {
        k: v for k, v in inputs.items() if k != "incumbent_id"
    }
    return same and active_id in (stored.get("incumbent_id"), str(latest.id))


def score(predicted: np.ndarray, correct: np.ndarray) -> dict[str, float]:
    """Held-out metrics for one set of probabilities."""
    m = calibration_metrics(predicted, correct, n_bins=EVAL_BINS)
    return {
        "ece": m.ece,
        "brier": m.brier,
        "log_loss": m.log_loss,
        "mean_confidence": m.mean_confidence,
        "accuracy": m.accuracy,
    }


def candidate_methods(choice: MethodChoice, train: CalibrationData) -> list[Method]:
    """The methods to fit. ``segmented`` comes on top of the best of the pooled ones."""
    if choice == "segmented":
        if not correctable_segments(train):
            raise CalibrationError(
                "segmented calibration needs a question that declares segments (segment_by) "
                f"and at least {SEGMENT_MIN_TRAIN} labeled training decisions in one of them"
            )
        return candidate_methods("auto", train)
    if choice != "auto":
        if choice == "temperature" and not train.has_distributions:
            raise CalibrationError(
                "temperature scaling needs a probability distribution on every decision; "
                "score questions and backends without distributions can use platt or isotonic"
            )
        return [choice]
    methods: list[Method] = ["platt"]
    if len(train) >= ISOTONIC_MIN_TRAIN:
        methods.append("isotonic")
    if train.has_distributions:
        methods.append("temperature")
    if correctable_segments(train):
        methods.append("segmented")
    return methods


def _better(a: dict[str, float], b: dict[str, float]) -> bool:
    """Strictly lower held-out log loss, or equal log loss and lower Brier."""
    if not math.isclose(a["log_loss"], b["log_loss"], rel_tol=0.0, abs_tol=1e-12):
        return a["log_loss"] < b["log_loss"]
    return a["brier"] < b["brier"] - 1e-12


@dataclass(frozen=True, slots=True)
class Comparison:
    """The paired held-out comparison of the best candidate against the incumbent.

    ``mean_improvement`` is the incumbent's mean log loss minus the candidate's
    (positive: the candidate is better); ``brier_improvement`` is the same for the Brier
    score, and ``std_error`` the standard error of the mean log-loss difference (``None``
    with fewer than two decisions). ``lower_bound`` is the one-sided normal-theory lower
    confidence bound of the mean, ``None`` when no confidence was asked for. ``waived``
    means a margin or confidence was asked for but did not apply, because the incumbent
    no longer beats the raw scores.
    """

    n: int
    mean_improvement: float
    brier_improvement: float
    std_error: float | None
    confidence: float | None
    lower_bound: float | None
    min_improvement: float
    waived: bool
    cleared: bool

    @property
    def basis(self) -> float:
        """What is compared with the margin: the lower bound, or the mean without one."""
        return self.mean_improvement if self.lower_bound is None else self.lower_bound

    def as_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "mean_improvement": self.mean_improvement,
            "brier_improvement": self.brier_improvement,
            "std_error": self.std_error,
            "confidence": self.confidence,
            "lower_bound": self.lower_bound,
            "min_improvement": self.min_improvement,
            "waived": self.waived,
            "cleared": self.cleared,
        }


def compare_with_incumbent(
    candidate: np.ndarray,
    incumbent: np.ndarray,
    correct: np.ndarray,
    *,
    min_improvement: float = DEFAULT_MIN_IMPROVEMENT,
    confidence: float | None = DEFAULT_IMPROVEMENT_CONFIDENCE,
    incumbent_beats_raw: bool = True,
) -> Comparison:
    """Whether ``candidate`` probabilities clear ``incumbent`` ones on the same decisions.

    The per-decision log-loss differences are paired, so the large decision-to-decision
    variation that both calibrators share cancels out; what is left is the variation of
    the improvement itself. The bound uses the normal approximation to the mean, which is
    reasonable for the hundreds of held-out decisions a refit normally has. With fewer
    than two decisions there is no spread to estimate and the bound is minus infinity.

    Without a confidence and a margin this is the plain rule "lower mean log loss, Brier
    breaks exact ties". ``incumbent_beats_raw=False`` waives the margin and the bound: the
    candidate then only has to be no worse than the incumbent (the refit job separately
    requires it to beat the raw scores).
    """
    diffs = log_losses(incumbent, correct) - log_losses(candidate, correct)
    n = int(diffs.size)
    mean = float(np.mean(diffs))
    y = np.asarray(correct, dtype=np.float64)
    brier_gain = float(np.mean((incumbent - y) ** 2) - np.mean((candidate - y) ** 2))
    std_error = float(np.std(diffs, ddof=1) / math.sqrt(n)) if n >= 2 else None
    lower: float | None = None
    if confidence is not None:
        z = NormalDist().inv_cdf(confidence)
        lower = -math.inf if std_error is None else mean - z * std_error
    basis = mean if lower is None else lower
    cleared = basis > min_improvement + _TOLERANCE
    plain = lower is None and min_improvement == 0.0
    if plain and abs(mean) <= _TOLERANCE:
        cleared = brier_gain > _TOLERANCE
    waived = not incumbent_beats_raw and not plain
    return Comparison(
        n=n,
        mean_improvement=mean,
        brier_improvement=brier_gain,
        std_error=std_error,
        confidence=confidence,
        lower_bound=lower,
        min_improvement=min_improvement,
        waived=waived,
        # Waived: no margin and no bound, only "not worse than the active calibrator".
        cleared=mean >= -_TOLERANCE if waived else cleared,
    )


def _bound_text(comparison: Comparison) -> str:
    assert comparison.confidence is not None
    assert comparison.lower_bound is not None
    percent = round(comparison.confidence * 100, 4)
    return f"{percent:g}% lower bound {comparison.lower_bound:.4f}"


def _not_cleared(best: str, ll: float, against: str, c: Comparison) -> str:
    if c.mean_improvement <= _TOLERANCE:
        return f"{best} held-out log loss {ll:.4f} does not beat {against}"
    gain = f"{best} held-out log loss {ll:.4f} improves on {against} by {c.mean_improvement:.4f}"
    margin = f"the minimum improvement {c.min_improvement:g}"
    if c.lower_bound is None:
        return f"{gain}, not more than {margin}"
    if math.isinf(c.lower_bound):
        return f"{gain}, but {c.n} held-out decision is too few to bound the improvement"
    return f"{gain}, but its {_bound_text(c)} does not clear {margin}"


def _cleared(c: Comparison, incumbent: dict[str, Any] | None) -> str:
    if c.waived:
        assert incumbent is not None
        return f" (active v{incumbent['version']} no longer beats raw: no minimum improvement)"
    if c.lower_bound is None:
        if c.min_improvement == 0.0:
            return ""  # the plain rule: "beats active vN" already says it
        return f" (improvement {c.mean_improvement:.4f} > {c.min_improvement:g})"
    return f" (improvement {c.mean_improvement:.4f}, {_bound_text(c)} > {c.min_improvement:g})"


@dataclass(frozen=True, slots=True)
class RoutingTail:
    """The auto-tier rule a calibrator is judged against: a routing policy's budget.

    ``RoutingPolicy.auto_tail()`` builds one from a policy; the fields mean what they
    mean there. ``confidence`` is also the confidence the tail needs before it overrules
    the log-loss rule.
    """

    max_error_rate: float
    confidence: float = DEFAULT_CONFIDENCE
    bound: BoundMethod = "clopper-pearson"
    min_labeled: int = 1
    min_accepted: int = DEFAULT_MIN_ACCEPTED
    require_calibrator: bool = True
    min_segment_labeled: int | None = None
    """The policy's segment gate: when set, and the decisions have segments, each side
    automates a decision only if its segment is automated (see
    :mod:`decision_gate.segment_gate`)."""

    def __post_init__(self) -> None:
        if not 0.0 < self.max_error_rate < 1.0:
            raise CalibrationError("the routing tail's max_error_rate must be within (0, 1)")
        if not 0.0 < self.confidence < 1.0:
            raise CalibrationError("the routing tail's confidence must be within (0, 1)")
        if self.bound not in BOUND_METHODS:
            raise CalibrationError(
                f"unknown bound {self.bound!r}; choose from {list(BOUND_METHODS)}"
            )
        if self.min_labeled < 1 or self.min_accepted < 1:
            raise CalibrationError("the routing tail's min_labeled and min_accepted must be >= 1")
        if self.min_segment_labeled is not None and self.min_segment_labeled < 1:
            raise CalibrationError("the routing tail's min_segment_labeled must be >= 1")

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "max_error_rate": self.max_error_rate,
            "confidence": self.confidence,
            "bound": self.bound,
            "min_labeled": self.min_labeled,
            "min_accepted": self.min_accepted,
            "require_calibrator": self.require_calibrator,
        }
        if self.min_segment_labeled is not None:
            # Only when set: a refit's inputs hold this, and fits stored before the gate
            # reached the tail must still compare as unchanged.
            out["min_segment_labeled"] = self.min_segment_labeled
        return out


TailVerdict = Literal["better", "worse", "inconclusive", "tie"]


@dataclass(frozen=True, slots=True)
class TailSide:
    """One calibrator's auto tier, selected on older decisions and measured on newer ones."""

    threshold: float | None
    """``None`` when nothing could be automated."""
    selected_on: int
    """Labeled decisions the threshold was selected on (see :func:`compare_on_routing_tail`)."""
    total: int
    """Decisions it was measured on."""
    accepted: int
    errors: int
    max_error_rate: float
    held_back: tuple[str, ...] | None = None
    """Under the segment gate, the segments with evidence that it does not automate
    (``None`` when segments are not gated)."""

    @property
    def coverage(self) -> float:
        return self.accepted / self.total if self.total else 0.0

    @property
    def error_rate(self) -> float | None:
        return self.errors / self.accepted if self.accepted else None

    @property
    def net_coverage(self) -> float:
        """Coverage with every error priced at ``1 / max_error_rate`` automated decisions."""
        if not self.total:
            return 0.0
        return (self.accepted - self.errors / self.max_error_rate) / self.total

    def as_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "selected_on": self.selected_on,
            "total": self.total,
            "accepted": self.accepted,
            "errors": self.errors,
            "coverage": self.coverage,
            "error_rate": self.error_rate,
            "net_coverage": self.net_coverage,
            **({"held_back": list(self.held_back)} if self.held_back is not None else {}),
        }

    def describe(self) -> str:
        if self.threshold is None:
            return f"automates nothing (selected on {self.selected_on})"
        rate = "-" if self.error_rate is None else f"{self.error_rate:.1%}"
        text = (
            f"auto >= {self.threshold:.4f}: {self.coverage:.1%} automated, {rate} wrong "
            f"({self.errors}/{self.accepted})"
        )
        if self.held_back:
            text += f", held back: {', '.join(self.held_back)}"
        return text


@dataclass(frozen=True, slots=True)
class TailComparison:
    """The candidate against the incumbent on the routing tail (see the module docstring).

    ``mean_gain`` is the candidate's net coverage minus the incumbent's on the same
    decisions and ``std_error`` the standard error of the per-decision differences;
    ``lower_bound`` and ``upper_bound`` are the one-sided bounds at the rule's confidence.
    """

    rule: RoutingTail
    candidate: TailSide
    incumbent: TailSide
    mean_gain: float
    std_error: float | None
    lower_bound: float
    upper_bound: float
    verdict: TailVerdict

    @property
    def decisive(self) -> bool:
        return self.verdict in ("better", "worse")

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule.as_dict(),
            "check_count": self.candidate.total,
            "candidate": self.candidate.as_dict(),
            "incumbent": self.incumbent.as_dict(),
            "mean_gain": self.mean_gain,
            "std_error": self.std_error,
            "lower_bound": _finite(self.lower_bound),
            "upper_bound": _finite(self.upper_bound),
            "verdict": self.verdict,
        }

    def summary(self, against: str) -> str:
        """``routing tail inconclusive against active v3 (gain +0.047, 95% bounds ...)``."""
        if self.verdict == "tie":
            return (
                f"routing tail ties with {against} "
                f"(net coverage {self.incumbent.net_coverage:.1%} each)"
            )
        return (
            f"routing tail {self.verdict} against {against} (net coverage gain "
            f"{self.mean_gain:+.3f}, {self._bounds()})"
        )

    def describe(self, against: str, name: str = "candidate") -> str:
        """``net coverage 41.2% vs active v3 38.0%, ... (isotonic auto >= ...; active ...)``."""
        return (
            f"net coverage {self.candidate.net_coverage:.1%} vs {against} "
            f"{self.incumbent.net_coverage:.1%}, {self._bounds()} ({name} "
            f"{self.candidate.describe()}; {against} {self.incumbent.describe()})"
        )

    def _bounds(self) -> str:
        level = f"{round(self.rule.confidence * 100, 4):g}%"
        return f"{level} bounds {_signed(self.lower_bound)}..{_signed(self.upper_bound)}"


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _signed(value: float) -> str:
    if math.isinf(value):
        return "-inf" if value < 0 else "+inf"
    return f"{value:+.3f}"


def keeps_order(calibrator: AnyCalibrator, data: CalibrationData) -> bool:
    """Whether threshold selection may reuse the calibrator's own training decisions.

    The same rule as :func:`decision_gate.selection.reuses_training_data`: a strictly
    increasing map (Platt with a positive slope, temperature scaling over two labels)
    accepts exactly the decisions the raw scores would. Here the number of labels is read
    from the decisions' distributions, since a refit has no question object. A segmented
    calibrator maps each segment differently, so it never keeps the order.
    """
    if isinstance(calibrator, PlattCalibrator):
        return calibrator.a > 0.0
    if isinstance(calibrator, TemperatureScaler):
        return data.distributions is not None and all(len(d) <= 2 for d in data.distributions)
    return False


def _tail_side(
    scores: np.ndarray | None,
    correct: np.ndarray,
    first: int,
    check_start: int,
    rule: RoutingTail,
    segments: Sequence[str | None] | None = None,
) -> tuple[TailSide, np.ndarray]:
    """Select on ``[first, check_start)`` as routing would, measure on ``[check_start, n)``.

    ``scores=None`` is a tier that automates nothing (no calibrator, when the policy
    requires one). With ``segments`` (each decision's segment) the rule's segment gate
    applies: selection reads only segments with enough labels in the window, and the tier
    automates only the segments the window's evidence allows (see
    :func:`decision_gate.segment_gate.gate_tier`). Returns the side and the per-decision
    values it is worth on the measured decisions (see the module docstring).
    """
    first = min(first, check_start)
    threshold: float | None = None
    held_back: tuple[str, ...] | None = None
    check_correct = correct[check_start:]
    accepted = np.zeros(check_correct.shape, dtype=bool)
    if segments is not None and rule.min_segment_labeled is not None:
        held_back = ()
        selected_on = 0
        if scores is not None:
            tier = gate_tier(
                scores[first:check_start],
                correct[first:check_start],
                segments[first:check_start],
                min_segment_labeled=rule.min_segment_labeled,
                target_precision=1.0 - rule.max_error_rate,
                confidence=rule.confidence,
                bound=rule.bound,
                min_accepted=rule.min_accepted,
                min_labeled=rule.min_labeled,
            )
            threshold, selected_on = tier.threshold, tier.selected_on
            accepted = tier.accepts(scores[check_start:], segments[check_start:])
            if threshold is not None:
                held_back = tuple(tier.held_back())
    else:
        selected_on = 0 if scores is None else check_start - first
        if scores is not None and selected_on >= rule.min_labeled:
            threshold = select_threshold(
                scores[first:check_start],
                correct[first:check_start],
                target_precision=1.0 - rule.max_error_rate,
                confidence=rule.confidence,
                bound=rule.bound,
                min_accepted=rule.min_accepted,
            ).threshold
        if scores is not None and threshold is not None:
            accepted = scores[check_start:] >= threshold
    wrong = accepted & (check_correct == 0.0)
    values = accepted.astype(np.float64) - wrong.astype(np.float64) / rule.max_error_rate
    side = TailSide(
        threshold=threshold,
        selected_on=selected_on,
        total=int(check_correct.size),
        accepted=int(accepted.sum()),
        errors=int(wrong.sum()),
        max_error_rate=rule.max_error_rate,
        held_back=held_back,
    )
    return side, values


def compare_on_routing_tail(
    candidate: np.ndarray,
    incumbent: np.ndarray | None,
    correct: np.ndarray,
    rule: RoutingTail,
    *,
    check_start: int | None = None,
    candidate_from: int = 0,
    incumbent_from: int = 0,
    segments: Sequence[str | None] | None = None,
) -> TailComparison:
    """Replay the routing policy's threshold selection for both sets of probabilities.

    The decisions are in time order. From ``check_start`` on (default: the newer half)
    both auto tiers are measured, paired decision by decision. Each threshold is selected
    with the routing policy's own test on the decisions before ``check_start`` that
    routing would let it use: from ``candidate_from`` and ``incumbent_from`` on. A
    calibrator that can reorder decisions cannot select on the decisions it was trained
    on (see :mod:`decision_gate.selection`), so a new one starts with fewer eligible
    decisions than an incumbent fitted long ago, and the replay prices that in.
    ``incumbent=None`` is an incumbent that automates nothing.

    ``segments`` gives each decision's segment. When the rule has a segment gate
    (``min_segment_labeled``), both sides then automate only the segments their own
    selection window allows, as routing would; without it, or without segments, the
    gate does not apply.

    The verdict, at the rule's confidence: ``tie`` when both tiers make the same
    decisions (or their net coverages are equal), ``better`` when the one-sided lower
    bound of the paired gain is above zero, ``worse`` when the upper bound is below zero,
    and ``inconclusive`` otherwise (including fewer than two measured decisions).
    """
    y = np.asarray(correct, dtype=np.float64)
    if check_start is None:
        check_start = y.size - y.size // 2
    if not 0 <= check_start <= y.size or candidate_from < 0 or incumbent_from < 0:
        raise CalibrationError("check_start and the selection starts must lie within the data")
    if segments is not None and len(segments) != y.size:
        raise CalibrationError("segments must be given for every decision, or not at all")
    cand_side, cand_values = _tail_side(
        np.asarray(candidate), y, candidate_from, check_start, rule, segments
    )
    inc_side, inc_values = _tail_side(
        None if incumbent is None else np.asarray(incumbent),
        y,
        incumbent_from,
        check_start,
        rule,
        segments,
    )
    diffs = cand_values - inc_values
    n = int(diffs.size)
    mean = float(np.mean(diffs)) if n else 0.0
    std_error = float(np.std(diffs, ddof=1) / math.sqrt(n)) if n >= 2 else None
    if std_error is None:
        lower, upper = -math.inf, math.inf
    else:
        z = NormalDist().inv_cdf(rule.confidence)
        lower, upper = mean - z * std_error, mean + z * std_error
    verdict: TailVerdict
    if not np.any(diffs) or abs(mean) <= _TOLERANCE:
        verdict = "tie"
    elif lower > _TOLERANCE:
        verdict = "better"
    elif upper < -_TOLERANCE:
        verdict = "worse"
    else:
        verdict = "inconclusive"
    return TailComparison(
        rule=rule,
        candidate=cand_side,
        incumbent=inc_side,
        mean_gain=mean,
        std_error=std_error,
        lower_bound=lower,
        upper_bound=upper,
        verdict=verdict,
    )


def _utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment


def first_after(rows: Sequence[LabeledRow], moment: datetime | None) -> int:
    """Index of the first row (oldest first) decided after ``moment`` (0 without one)."""
    if moment is None:
        return 0
    cutoff = _utc(moment)
    for i, row in enumerate(rows):
        if row.created_at is None or _utc(row.created_at) > cutoff:
            return i
    return len(rows)


@dataclass(frozen=True, slots=True)
class RefitResult:
    question_id: str
    question_version: int
    outcome: RefitOutcome
    reason: str
    labeled: int
    record: CalibratorRecord | None = None
    revealed_excluded: int = 0
    """Labels left out because the reviewer had revealed the model's answer; ``labeled``
    counts only the labels the fit read."""
    deference: DeferenceEstimate | None = None
    """How ``revealed_labels="correct"`` corrected the assisted labels, when there were any."""

    @property
    def question_key(self) -> str:
        return f"{self.question_id}@v{self.question_version}"


class RefitJob:
    def __init__(
        self,
        outcomes: OutcomeRepository,
        calibrators: CalibratorRepository,
        *,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._outcomes = outcomes
        self._calibrators = calibrators
        self._clock = clock

    async def refit(
        self,
        question_id: str,
        question_version: int,
        *,
        method: MethodChoice = "auto",
        holdout: float = DEFAULT_HOLDOUT,
        min_count: int = DEFAULT_MIN_COUNT,
        since: datetime | None = None,
        until: datetime | None = None,
        activate: bool = True,
        min_improvement: float = DEFAULT_MIN_IMPROVEMENT,
        improvement_confidence: float | None = DEFAULT_IMPROVEMENT_CONFIDENCE,
        force: bool = False,
        label_maturity_hours: float | None = None,
        routing_tail: RoutingTail | None = None,
        revealed_labels: RevealedLabels | None = None,
    ) -> RefitResult:
        """Fit, compare and store one question version's calibrator.

        Returns ``skipped`` (too few labels), ``unchanged`` (the newest fit already used
        these labels and options against the calibrator active now; unless ``force``) or
        the stored fit's outcome. ``label_maturity_hours`` reads only decisions at least
        that old (an earlier ``until`` still applies), so the newest, still partly
        labeled decisions neither train nor judge a calibrator. ``routing_tail`` promotes
        on the auto tier the candidate would give instead (see the module docstring).
        ``revealed_labels`` leaves out (``exclude``) or corrects for deference
        (``correct``) the labels a reviewer gave after revealing the model's answer, in
        training and held-out data alike (see :mod:`decision_gate.assisted_labels`).
        """
        if method not in METHOD_CHOICES:
            raise CalibrationError(f"unknown method {method!r}; choose from {METHOD_CHOICES}")
        if not 0.0 < holdout < 1.0:
            raise CalibrationError("holdout must be strictly between 0 and 1")
        if min_count < 2:
            raise CalibrationError("min_count must be at least 2")
        if not (math.isfinite(min_improvement) and min_improvement >= 0.0):
            raise CalibrationError("min_improvement must be a non-negative number of nats")
        if improvement_confidence is not None and not 0.0 < improvement_confidence < 1.0:
            raise CalibrationError(
                "improvement_confidence must be strictly between 0 and 1, or None to compare "
                "the plain mean improvement"
            )
        if label_maturity_hours is not None and not (
            math.isfinite(label_maturity_hours) and label_maturity_hours > 0
        ):
            raise CalibrationError("label_maturity_hours must be a positive number of hours")
        until = earlier(until, maturity_cutoff(self._clock(), label_maturity_hours))
        rows, revealed, deference = keep_labels(
            await self._outcomes.labeled_rows(
                question_id=question_id,
                question_version=question_version,
                since=since,
                until=until,
            ),
            revealed_labels=revealed_labels,
        )
        # labeled_rows orders by question then decision time, so one question version's
        # rows are already oldest first.
        result_base: dict[str, Any] = {
            "question_id": question_id,
            "question_version": question_version,
            "labeled": len(rows),
            "revealed_excluded": revealed,
            "deference": deference,
        }
        left_out = f" ({revealed} with the model's answer revealed left out)" if revealed else ""
        if deference is not None:
            left_out = (
                f" ({revealed} of {deference.revealed} with the model's answer revealed left out)"
            )
        if len(rows) < min_count:
            return RefitResult(
                **result_base,
                outcome="skipped",
                reason=(
                    f"{len(rows)} labeled decisions{left_out}, fewer than min_count={min_count}"
                ),
            )
        incumbent_record = await self._calibrators.active(question_id, question_version)
        inputs: dict[str, Any] = {
            "labels_sha256": labels_digest(rows),
            "method": method,
            "holdout": holdout,
            "activate": activate,
            "min_improvement": min_improvement,
            "improvement_confidence": improvement_confidence,
            "incumbent_id": str(incumbent_record.id) if incumbent_record else None,
        }
        if label_maturity_hours is not None:
            # Only when set, so fits stored before the option existed still compare equal.
            # The moving cutoff itself is not an input: the digest covers the rows it lets
            # through, so a pass where no decision crossed it is still "unchanged".
            inputs["label_maturity_hours"] = label_maturity_hours
        if routing_tail is not None:
            inputs["routing_tail"] = routing_tail.as_dict()
        if revealed_labels == "exclude":
            # Only when set, like the options above. The digest already covers which rows
            # were left out; this keeps a fit that left none out from matching one that
            # would have used them.
            inputs["exclude_revealed"] = True
        elif revealed_labels == "correct":
            inputs["revealed_labels"] = "correct"
        if not force:
            newest = await self._calibrators.find(
                question_id=question_id, question_version=question_version, limit=1
            )
            if newest and _same_inputs(newest[0], inputs):
                fit = newest[0]
                return RefitResult(
                    **result_base,
                    outcome="unchanged",
                    reason=(
                        f"v{fit.version} ({fit.status}) was fitted on these {len(rows)} labeled "
                        "decisions with the same options and active calibrator; nothing new to fit"
                    ),
                )
        n_holdout = max(1, math.ceil(len(rows) * holdout))
        n_train = len(rows) - n_holdout
        data = calibration_data(rows)
        train, test = data.subset(slice(0, n_train)), data.subset(slice(n_train, None))
        methods = candidate_methods(method, train)

        raw = score(test.confidences, test.correct)
        fitted: dict[Method, AnyCalibrator] = {}
        scores: dict[str, dict[str, float]] = {}

        def rank(name: Method) -> tuple[float, float]:
            return scores[name]["log_loss"], scores[name]["brier"]

        for name in methods:
            if name != "segmented":
                fitted[name] = fit_calibrator(name, train)
                scores[name] = score(fitted[name].predict(test), test.correct)
        best: Method = min(fitted, key=rank)
        segment_gain: dict[str, Any] | None = None
        if "segmented" in methods:
            pooled = fitted[best]
            assert not isinstance(pooled, SegmentedCalibrator)
            segmented = SegmentedCalibrator.fit(train, pooled=pooled)
            predicted = segmented.predict(test)
            fitted["segmented"] = segmented
            scores["segmented"] = score(predicted, test.correct)
            gain = compare_with_incumbent(
                predicted, pooled.predict(test), test.correct, confidence=SEGMENTED_CONFIDENCE
            )
            segment_gain = {"pooled": best, **gain.as_dict()}
            if method == "segmented" or gain.cleared:
                best = "segmented"

        incumbent: dict[str, Any] | None = None
        comparison: Comparison | None = None
        against = f"raw {raw['log_loss']:.4f}"
        candidate_predicted = fitted[best].predict(test)
        current: AnyCalibrator | None = None
        if incumbent_record is not None:
            try:
                current = load_calibrator(incumbent_record.method, incumbent_record.params)
                incumbent_predicted = current.predict(test)
                incumbent = {
                    "id": str(incumbent_record.id),
                    "version": incumbent_record.version,
                    "method": incumbent_record.method,
                    **score(incumbent_predicted, test.correct),
                }
                against = (
                    f"active v{incumbent['version']} ({incumbent['method']}) "
                    f"{incumbent['log_loss']:.4f}"
                )
                comparison = compare_with_incumbent(
                    candidate_predicted,
                    incumbent_predicted,
                    test.correct,
                    min_improvement=min_improvement,
                    confidence=improvement_confidence,
                    incumbent_beats_raw=_better(incumbent, raw),
                )
            except CalibrationError as exc:
                # E.g. a temperature scaler while some held-out decisions lack a
                # distribution. It cannot be compared, so it does not block a new one.
                incumbent = {
                    "id": str(incumbent_record.id),
                    "version": incumbent_record.version,
                    "method": incumbent_record.method,
                    "error": str(exc),
                }
        compared_with = "active"
        if comparison is None:
            # No active calibrator, or one that cannot be scored: the raw scores are what
            # routing would otherwise run on, so they are the incumbent.
            compared_with = "raw"
            current = None
            comparison = compare_with_incumbent(
                candidate_predicted,
                test.confidences,
                test.correct,
                min_improvement=min_improvement,
                confidence=improvement_confidence,
            )
        tail: TailComparison | None = None
        tail_against = "raw"
        if routing_tail is not None:
            # Replayed over every row: the incumbent may select on decisions older than
            # the held-out split, as routing would let it.
            incumbent_from = 0
            incumbent_all: np.ndarray | None = data.confidences
            if current is not None:
                assert incumbent is not None
                assert incumbent_record is not None
                tail_against = f"active v{incumbent['version']}"
                incumbent_all = current.predict(data)
                if not keeps_order(current, data):
                    incumbent_from = first_after(rows, incumbent_record.trained_until)
            elif routing_tail.require_calibrator:
                # Without a calibrator such a policy routes everything to a person.
                tail_against, incumbent_all = "no calibrator", None
            tail = compare_on_routing_tail(
                fitted[best].predict(data),
                incumbent_all,
                data.correct,
                routing_tail,
                check_start=n_train + (n_holdout - n_holdout // 2),
                candidate_from=0 if keeps_order(fitted[best], data) else n_train,
                incumbent_from=incumbent_from,
                segments=data.segments,
            )

        beats_raw = _better(scores[best], raw)
        ll = scores[best]["log_loss"]
        if not beats_raw:
            status, reason = (
                "rejected",
                f"{best} held-out log loss {ll:.4f} does not beat raw {raw['log_loss']:.4f}",
            )
        elif tail is not None and tail.verdict == "worse":
            status = "rejected"
            reason = f"{best} routes worse than {tail_against}: " + tail.describe(
                tail_against, best
            )
        elif tail is not None and tail.verdict == "better":
            status = "active" if activate else "candidate"
            reason = (
                f"{best} beats raw on held-out log loss ({ll:.4f} < {raw['log_loss']:.4f}) "
                f"and routes better than {tail_against}: {tail.describe(tail_against, best)}"
            )
        elif not comparison.cleared:
            status, reason = "rejected", _not_cleared(best, ll, against, comparison)
        else:
            vs = f"raw {raw['log_loss']:.4f}"
            if incumbent is not None and "log_loss" in incumbent:
                vs += f", active v{incumbent['version']} {incumbent['log_loss']:.4f}"
            status = "active" if activate else "candidate"
            reason = f"{best} held-out log loss {ll:.4f} beats {vs}"
            reason += _cleared(comparison, incumbent)
        if tail is not None and not tail.decisive:
            # Log loss decided; say what the tail found.
            reason = f"{tail.summary(tail_against)}; {reason}"

        record = CalibratorRecord(
            question_id=question_id,
            question_version=question_version,
            method=best,
            params=fitted[best].params(),
            status=status,
            reason=reason[:500],
            train_count=n_train,
            holdout_count=n_holdout,
            trained_from=rows[0].created_at,
            trained_until=rows[n_train - 1].created_at,
            evaluation={
                "split": "chronological",
                "holdout_fraction": holdout,
                "bins": EVAL_BINS,
                "raw": raw,
                "calibrated": scores[best],
                "candidates": scores,
                "incumbent": incumbent,
                "comparison": {"against": compared_with, **comparison.as_dict()},
                **({"routing_tail": tail.as_dict()} if tail is not None else {}),
                **({"segments": segment_gain} if segment_gain is not None else {}),
                **(
                    {"revealed_excluded": revealed}
                    if revealed_labels in ("exclude", "correct")
                    else {}
                ),
                **({"deference": deference.as_dict()} if deference is not None else {}),
                "inputs": inputs,
            },
        )
        stored = await self._calibrators.add(record)
        outcome: RefitOutcome = "activated" if status == "active" else status  # type: ignore[assignment]
        return RefitResult(**result_base, outcome=outcome, reason=reason, record=stored)

    async def refit_all(
        self,
        *,
        tail_for: Callable[[str], RoutingTail | None] | None = None,
        **options: Any,
    ) -> list[RefitResult]:
        """Refit every question version that has at least one labeled decision.

        ``tail_for`` gives each question its own routing tail (from its routing policy).
        """
        results: list[RefitResult] = []
        for stats in await self._outcomes.stats():
            if stats.labeled == 0:
                continue
            opts = dict(options)
            if tail_for is not None:
                opts["routing_tail"] = tail_for(stats.question_id)
            results.append(await self.refit(stats.question_id, stats.question_version, **opts))
        return results


__all__ = [
    "DEFAULT_HOLDOUT",
    "DEFAULT_IMPROVEMENT_CONFIDENCE",
    "DEFAULT_MIN_COUNT",
    "DEFAULT_MIN_IMPROVEMENT",
    "ISOTONIC_MIN_TRAIN",
    "METHODS",
    "METHOD_CHOICES",
    "Comparison",
    "MethodChoice",
    "RefitJob",
    "RefitOutcome",
    "RefitResult",
    "RoutingTail",
    "TailComparison",
    "TailSide",
    "TailVerdict",
    "calibration_data",
    "candidate_methods",
    "compare_on_routing_tail",
    "compare_with_incumbent",
    "first_after",
    "keeps_order",
    "labels_digest",
]
