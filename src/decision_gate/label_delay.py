"""Label delay: how long outcomes take to arrive, and whether the late ones are different.

Every guarantee in this package is computed from labeled decisions. Outcomes rarely
arrive at once: a reviewer answers in minutes, a chargeback or a customer reply can take
days. That matters in two ways.

* **Recent decisions are under-labeled.** The labels a recent decision already has are
  only the fast ones. The age cohorts below show the label rate rising with decision age
  until it settles; the age where it settles is how long to wait before a decision's
  labels can be read as complete.
* **Fast and slow labels can disagree.** If a wrong answer is reported quickly (a
  complaint) while a right one is only confirmed by a later audit, recent labeled
  decisions over-represent errors; the opposite pattern makes them look better than they
  are, which is the dangerous case for an auto threshold. Either way, selecting on
  recent decisions then measures the label pipeline, not the model.

The second point is tested with a **Cochran-Mantel-Haenszel test**. Fast and slow labels
usually come from different tiers (a reviewer sees the low-confidence decisions, a
delayed outcome the automated ones), so a plain comparison of their error rates mostly
measures the score difference between the tiers. The test compares early and late labels
*within* strata of the raw confidence (equal-count bins, chosen from the scores only)
and pools the strata, so it asks the question that matters: at the same score, are late
labels more (or less) often errors? The Mantel-Haenszel common odds ratio says which way:
above 1, late labels are more often errors than early ones at the same score.

What to do with the answer: set ``label_maturity_hours`` on the question's routing policy
(see :mod:`decision_gate.routing`) to the suggested maturity, so threshold selection and
refits only read decisions old enough for their labels to be complete. When the delay is
not informative, recent early labels are still a fair sample and a maturity only costs
fresh data.

Delays are ``observed_at - decision time``. ``observed_at`` is the time the outcome was
observed, which defaults to when it was recorded; a backfill that sets it to the past
shortens the measured delay accordingly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from decision_gate.bounds import interval

DEFAULT_LOOKBACK_DAYS = 28.0
DEFAULT_SETTLE_HOURS = 168.0
DEFAULT_BUCKET_HOURS = 24.0
DEFAULT_COVERAGE = 0.95
DEFAULT_STRATA = 10
DEFAULT_ALPHA = 0.05
MIN_SETTLED_LABELS = 20
"""Fewest settled labels before a maturity is suggested or the test is run."""
MIN_SOURCE_LABELS = 10
"""Fewest settled labels from one source before its delay counts toward the suggestion."""


class LabelDelayError(ValueError):
    """Invalid options for the label delay report."""


@dataclass(frozen=True, slots=True)
class TimingRow:
    """One decision, with its outcome's arrival if it has one."""

    decided_at: datetime
    confidence: float
    observed_at: datetime | None = None
    correct: bool | None = None
    source: str | None = None

    @property
    def labeled(self) -> bool:
        return self.observed_at is not None and self.correct is not None

    def delay_hours(self) -> float:
        """Hours from the decision to its outcome (never negative)."""
        assert self.observed_at is not None
        seconds = (_utc(self.observed_at) - _utc(self.decided_at)).total_seconds()
        return max(0.0, seconds / 3600.0)


@dataclass(frozen=True, slots=True)
class AgeCohort:
    """Decisions made between ``start_hours`` and ``end_hours`` before the report."""

    start_hours: float
    end_hours: float
    decisions: int
    labeled: int
    errors: int
    settled: bool
    """Old enough (at least ``settle_hours``) for its labels to be read as complete."""

    @property
    def label_rate(self) -> float | None:
        return self.labeled / self.decisions if self.decisions else None

    @property
    def error_rate(self) -> float | None:
        return self.errors / self.labeled if self.labeled else None


@dataclass(frozen=True, slots=True)
class DelayQuantiles:
    """Delay quantiles in hours over the settled decisions' labels."""

    count: int
    p50: float
    p90: float
    p95: float
    p99: float
    max: float


@dataclass(frozen=True, slots=True)
class SourceDelay:
    """The settled labels from one outcome source (``review``, ``api``, a Kafka feed)."""

    source: str
    labeled: int
    errors: int
    median_delay_hours: float
    coverage_delay_hours: float
    """The report's ``coverage`` quantile of this source's delays."""

    @property
    def error_rate(self) -> float:
        return self.errors / self.labeled


@dataclass(frozen=True, slots=True)
class LabelGroup:
    labeled: int
    errors: int
    error_rate: float | None
    interval: tuple[float, float] | None
    """95% Wilson interval on the error rate."""


@dataclass(frozen=True, slots=True)
class LateLabelTest:
    """Do labels arriving after ``split_hours`` differ from earlier ones at the same score?"""

    split_hours: float
    early: LabelGroup
    late: LabelGroup
    strata: int
    """Confidence strata that held both early and late labels (the ones that count)."""
    odds_ratio: float | None
    """Mantel-Haenszel common odds ratio of an error, late against early; ``None`` when
    undefined (no discordant information on one side)."""
    statistic: float | None
    p_value: float | None
    alpha: float
    informative: bool
    reason: str


@dataclass(frozen=True, slots=True)
class LabelDelayReport:
    question_id: str
    question_version: int
    generated_at: datetime
    lookback_hours: float
    settle_hours: float
    bucket_hours: float
    coverage: float
    decisions: int
    labeled: int
    settled_decisions: int
    settled_labeled: int
    beyond_settle: int
    """Labels that arrived more than ``settle_hours`` after their decision: when this is
    not zero, the settle period is too short for some of the label pipeline."""
    delays: DelayQuantiles | None
    sources: tuple[SourceDelay, ...]
    cohorts: tuple[AgeCohort, ...]
    test: LateLabelTest | None
    suggested_maturity_hours: float | None
    reason: str
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def question_key(self) -> str:
        return f"{self.question_id}@v{self.question_version}"


def _utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


def chi2_1df_survival(x: float) -> float:
    """P(X >= x) for a chi-square variable with one degree of freedom."""
    if x <= 0.0:
        return 1.0
    return math.erfc(math.sqrt(x / 2.0))


def score_strata(scores: np.ndarray, strata: int) -> np.ndarray:
    """Equal-count stratum index for each score. Uses the scores only, never labels.

    Ties stay together, so there can be fewer strata than asked for.
    """
    if scores.size == 0:
        return np.zeros(0, dtype=np.int64)
    inner = np.quantile(scores, np.linspace(0.0, 1.0, strata + 1)[1:-1])
    edges = np.unique(inner)
    return np.searchsorted(edges, scores, side="right").astype(np.int64)


def mantel_haenszel(
    late: np.ndarray, error: np.ndarray, stratum: np.ndarray
) -> tuple[int, float | None, float | None, float | None]:
    """``(informative strata, odds ratio, CMH statistic, p-value)`` for 2x2xK tables.

    ``late`` and ``error`` are 0/1 per labeled decision, ``stratum`` its stratum. The
    statistic has a continuity correction and one degree of freedom. Strata without both
    groups or without both outcomes carry no information and are skipped.
    """
    numerator = denominator = 0.0
    deviation = variance = 0.0
    used = 0
    for k in np.unique(stratum):
        mask = stratum == k
        lt, er = late[mask], error[mask]
        n = float(mask.sum())
        a = float(np.sum(lt * er))  # late, error
        b = float(np.sum(lt * (1 - er)))  # late, correct
        c = float(np.sum((1 - lt) * er))  # early, error
        d = float(np.sum((1 - lt) * (1 - er)))  # early, correct
        n_late, n_early = a + b, c + d
        n_err, n_ok = a + c, b + d
        if n_late == 0 or n_early == 0:
            continue
        used += 1
        numerator += a * d / n
        denominator += b * c / n
        if n_err == 0 or n_ok == 0 or n < 2:
            continue
        deviation += a - n_late * n_err / n
        variance += n_late * n_early * n_err * n_ok / (n * n * (n - 1.0))
    if used == 0:
        return 0, None, None, None
    if denominator > 0:
        odds: float | None = numerator / denominator
    else:
        odds = math.inf if numerator > 0 else None
    if variance <= 0:
        return used, odds, None, None
    statistic = max(0.0, abs(deviation) - 0.5) ** 2 / variance
    return used, odds, statistic, chi2_1df_survival(statistic)


def _group(errors: int, labeled: int) -> LabelGroup:
    if labeled == 0:
        return LabelGroup(labeled=0, errors=0, error_rate=None, interval=None)
    return LabelGroup(
        labeled=labeled,
        errors=errors,
        error_rate=errors / labeled,
        interval=interval(errors, labeled, 0.95, "wilson"),
    )


def late_label_test(
    delays: np.ndarray,
    scores: np.ndarray,
    errors: np.ndarray,
    *,
    split_hours: float | None = None,
    strata: int = DEFAULT_STRATA,
    alpha: float = DEFAULT_ALPHA,
) -> LateLabelTest:
    """Compare labels after ``split_hours`` (default: the median delay) with earlier ones."""
    split = float(np.median(delays)) if split_hours is None else split_hours
    late = (delays > split).astype(np.float64)
    error = errors.astype(np.float64)
    early_group = _group(int(np.sum((1 - late) * error)), int(np.sum(1 - late)))
    late_group = _group(int(np.sum(late * error)), int(np.sum(late)))
    used, odds, statistic, p_value = mantel_haenszel(late, error, score_strata(scores, strata))
    informative = p_value is not None and p_value < alpha
    if early_group.labeled == 0 or late_group.labeled == 0:
        reason = (
            f"every settled label arrived {'after' if early_group.labeled == 0 else 'within'} "
            f"{split:.1f}h, so there is nothing to compare; pass a split between the fast and "
            "the slow labels"
        )
    elif p_value is None:
        reason = (
            f"no confidence stratum holds both early and late labels with both outcomes "
            f"({used} with both groups), so the test has no information"
        )
    else:
        at = f"p = {p_value:.3g} over {used} confidence strata"
        if informative:
            # A finite variance needs a stratum with both groups and both outcomes, which
            # always gives the odds ratio a value (possibly 0 or infinite).
            assert odds is not None
            direction = "more often wrong than" if odds > 1 else "less often wrong than"
            reason = (
                f"labels arriving after {split:.1f}h are {direction} earlier ones at the "
                f"same score (Mantel-Haenszel odds ratio {_fmt_odds(odds)}, {at}): recent "
                "decisions' labels are a biased sample until the late ones arrive"
            )
        else:
            reason = (
                f"no evidence that labels arriving after {split:.1f}h differ from earlier ones "
                f"at the same score (odds ratio {_fmt_odds(odds)}, {at})"
            )
    return LateLabelTest(
        split_hours=split,
        early=early_group,
        late=late_group,
        strata=used,
        odds_ratio=odds,
        statistic=statistic,
        p_value=p_value,
        alpha=alpha,
        informative=informative,
        reason=reason,
    )


def _fmt_odds(odds: float | None) -> str:
    if odds is None:
        return "undefined"
    return "infinite" if math.isinf(odds) else f"{odds:.2f}"


def analyze_label_delay(
    rows: Sequence[TimingRow],
    *,
    question_id: str,
    question_version: int,
    now: datetime,
    lookback_days: float = DEFAULT_LOOKBACK_DAYS,
    settle_hours: float = DEFAULT_SETTLE_HOURS,
    bucket_hours: float = DEFAULT_BUCKET_HOURS,
    coverage: float = DEFAULT_COVERAGE,
    split_hours: float | None = None,
    strata: int = DEFAULT_STRATA,
    alpha: float = DEFAULT_ALPHA,
) -> LabelDelayReport:
    """The label delay report for one question version's decisions in the lookback.

    ``rows`` should be the decisions made in the ``lookback_days`` before ``now``; any
    outside it are ignored. Decisions at least ``settle_hours`` old are *settled*: their
    labels are read as complete, so the delay quantiles, the source breakdown, the
    suggested maturity and the late-label test use only them (younger decisions would
    only contribute their fast labels and bias every one of those numbers).
    """
    if not (math.isfinite(lookback_days) and lookback_days > 0):
        raise LabelDelayError("lookback_days must be positive")
    if not (math.isfinite(settle_hours) and settle_hours > 0):
        raise LabelDelayError("settle_hours must be positive")
    lookback_hours = lookback_days * 24.0
    if settle_hours >= lookback_hours:
        raise LabelDelayError("settle_hours must be shorter than the lookback")
    if not (math.isfinite(bucket_hours) and bucket_hours > 0):
        raise LabelDelayError("bucket_hours must be positive")
    if lookback_hours / bucket_hours > 1000:
        raise LabelDelayError("at most 1000 age cohorts; use larger buckets")
    if not 0.0 < coverage < 1.0:
        raise LabelDelayError("coverage must be strictly between 0 and 1")
    if split_hours is not None and not (math.isfinite(split_hours) and split_hours >= 0):
        raise LabelDelayError("split_hours must be a non-negative number of hours")
    if strata < 1:
        raise LabelDelayError("strata must be at least 1")
    if not 0.0 < alpha < 1.0:
        raise LabelDelayError("alpha must be strictly between 0 and 1")

    now = _utc(now)
    start = now - timedelta(hours=lookback_hours)
    window = [r for r in rows if start <= _utc(r.decided_at) < now]

    n_buckets = math.ceil(lookback_hours / bucket_hours)
    counts = np.zeros((n_buckets, 3), dtype=np.int64)  # decisions, labeled, errors
    settled_delays: list[float] = []
    settled_scores: list[float] = []
    settled_errors: list[int] = []
    sources: dict[str, list[tuple[float, int]]] = {}
    settled_decisions = beyond = labeled = 0
    for row in window:
        age = (now - _utc(row.decided_at)).total_seconds() / 3600.0
        bucket = min(int(age // bucket_hours), n_buckets - 1)
        counts[bucket, 0] += 1
        if row.labeled:
            labeled += 1
            counts[bucket, 1] += 1
            counts[bucket, 2] += 0 if row.correct else 1
            if row.delay_hours() > settle_hours:
                beyond += 1
        if age < settle_hours:
            continue
        settled_decisions += 1
        if not row.labeled:
            continue
        delay = row.delay_hours()
        error = 0 if row.correct else 1
        settled_delays.append(delay)
        settled_scores.append(row.confidence)
        settled_errors.append(error)
        sources.setdefault(row.source or "unknown", []).append((delay, error))

    cohorts = tuple(
        AgeCohort(
            start_hours=i * bucket_hours,
            end_hours=min((i + 1) * bucket_hours, lookback_hours),
            decisions=int(counts[i, 0]),
            labeled=int(counts[i, 1]),
            errors=int(counts[i, 2]),
            settled=i * bucket_hours >= settle_hours,
        )
        for i in range(n_buckets)
    )
    source_rows = tuple(
        SourceDelay(
            source=name,
            labeled=len(items),
            errors=sum(e for _, e in items),
            median_delay_hours=float(np.median([d for d, _ in items])),
            coverage_delay_hours=float(np.quantile([d for d, _ in items], coverage)),
        )
        for name, items in sorted(sources.items())
    )

    notes: list[str] = []
    if beyond:
        notes.append(
            f"{beyond} labels arrived more than {settle_hours:g}h after their decision: "
            "raise settle_hours, or the slowest part of the label pipeline is not counted"
        )
    delays = np.array(settled_delays, dtype=np.float64)
    quantiles: DelayQuantiles | None = None
    suggested: float | None = None
    test: LateLabelTest | None = None
    if delays.size:
        p50, p90, p95, p99 = (float(v) for v in np.quantile(delays, [0.5, 0.9, 0.95, 0.99]))
        quantiles = DelayQuantiles(
            count=int(delays.size), p50=p50, p90=p90, p95=p95, p99=p99, max=float(delays.max())
        )
    if delays.size < MIN_SETTLED_LABELS:
        reason = (
            f"{delays.size} labels on decisions older than {settle_hours:g}h, fewer than "
            f"{MIN_SETTLED_LABELS}; record more outcomes or lengthen the lookback"
        )
    else:
        # The coverage quantile, rounded up to a whole hour: waiting this long after a
        # decision, that share of the labels that will arrive (within the settle period)
        # has arrived. Taken per source, and the slowest source decides: reviews can
        # outnumber a slow outcome feed many times over, and the slow feed is often the
        # only one that labels the automated decisions an auto threshold is selected on.
        counted = [s for s in source_rows if s.labeled >= MIN_SOURCE_LABELS]
        if counted:
            slowest = max(s.coverage_delay_hours for s in counted)
        else:
            slowest = float(np.quantile(delays, coverage))
        suggested = float(math.ceil(slowest - 1e-9))
        sparse = [s.source for s in source_rows if s.labeled < MIN_SOURCE_LABELS]
        if counted and sparse:
            notes.append(
                f"sources with fewer than {MIN_SOURCE_LABELS} settled labels do not count "
                f"toward the suggested maturity: {', '.join(sparse)}"
            )
        test = late_label_test(
            delays,
            np.array(settled_scores, dtype=np.float64),
            np.array(settled_errors, dtype=np.int64),
            split_hours=split_hours,
            strata=strata,
            alpha=alpha,
        )
        share = f"{coverage:.0%} of settled labels from each source arrive within {suggested:g}h"
        if test.p_value is None:
            reason = f"{share}; the late-label test could not run: {test.reason}"
        elif test.informative:
            reason = (
                f"{share}, and late labels differ from early ones at the same score: set "
                f"label_maturity_hours: {suggested:g} so selection and refits wait for them"
            )
        else:
            reason = (
                f"{share}; late labels look like early ones at the same score, so recent "
                "decisions' early labels are a fair sample and a maturity is optional"
            )
    return LabelDelayReport(
        question_id=question_id,
        question_version=question_version,
        generated_at=now,
        lookback_hours=lookback_hours,
        settle_hours=settle_hours,
        bucket_hours=bucket_hours,
        coverage=coverage,
        decisions=len(window),
        labeled=labeled,
        settled_decisions=settled_decisions,
        settled_labeled=int(delays.size),
        beyond_settle=beyond,
        delays=quantiles,
        sources=source_rows,
        cohorts=cohorts,
        test=test,
        suggested_maturity_hours=suggested,
        reason=reason,
        notes=tuple(notes),
    )


def maturity_cutoff(now: datetime, label_maturity_hours: float | None) -> datetime | None:
    """Decisions made before this time are old enough to read; ``None``: no maturity."""
    if label_maturity_hours is None:
        return None
    return _utc(now) - timedelta(hours=label_maturity_hours)


def earlier(a: datetime | None, b: datetime | None) -> datetime | None:
    """The earlier of two optional bounds (``None`` is no bound)."""
    if a is None:
        return b
    if b is None:
        return a
    return min(_utc(a), _utc(b))


def report_dict(report: LabelDelayReport) -> dict[str, Any]:
    """A JSON-ready view (the API model mirrors it)."""

    def group(g: LabelGroup) -> dict[str, Any]:
        return {
            "labeled": g.labeled,
            "errors": g.errors,
            "error_rate": g.error_rate,
            "interval": list(g.interval) if g.interval else None,
        }

    test = report.test
    return {
        "question": report.question_id,
        "question_version": report.question_version,
        "generated_at": report.generated_at.isoformat(),
        "lookback_hours": report.lookback_hours,
        "settle_hours": report.settle_hours,
        "bucket_hours": report.bucket_hours,
        "coverage": report.coverage,
        "decisions": report.decisions,
        "labeled": report.labeled,
        "settled_decisions": report.settled_decisions,
        "settled_labeled": report.settled_labeled,
        "beyond_settle": report.beyond_settle,
        "delay_hours": (
            None
            if report.delays is None
            else {
                "count": report.delays.count,
                "p50": report.delays.p50,
                "p90": report.delays.p90,
                "p95": report.delays.p95,
                "p99": report.delays.p99,
                "max": report.delays.max,
            }
        ),
        "sources": [
            {
                "source": s.source,
                "labeled": s.labeled,
                "errors": s.errors,
                "error_rate": s.error_rate,
                "median_delay_hours": s.median_delay_hours,
                "coverage_delay_hours": s.coverage_delay_hours,
            }
            for s in report.sources
        ],
        "cohorts": [
            {
                "start_hours": c.start_hours,
                "end_hours": c.end_hours,
                "decisions": c.decisions,
                "labeled": c.labeled,
                "label_rate": c.label_rate,
                "errors": c.errors,
                "error_rate": c.error_rate,
                "settled": c.settled,
            }
            for c in report.cohorts
        ],
        "late_label_test": (
            None
            if test is None
            else {
                "split_hours": test.split_hours,
                "early": group(test.early),
                "late": group(test.late),
                "strata": test.strata,
                "odds_ratio": (
                    None
                    if test.odds_ratio is None or math.isinf(test.odds_ratio)
                    else test.odds_ratio
                ),
                "odds_ratio_infinite": test.odds_ratio is not None and math.isinf(test.odds_ratio),
                "statistic": test.statistic,
                "p_value": test.p_value,
                "alpha": test.alpha,
                "informative": test.informative,
                "reason": test.reason,
            }
        ),
        "suggested_maturity_hours": report.suggested_maturity_hours,
        "reason": report.reason,
        "notes": list(report.notes),
    }


__all__ = [
    "DEFAULT_ALPHA",
    "DEFAULT_BUCKET_HOURS",
    "DEFAULT_COVERAGE",
    "DEFAULT_LOOKBACK_DAYS",
    "DEFAULT_SETTLE_HOURS",
    "DEFAULT_STRATA",
    "MIN_SETTLED_LABELS",
    "MIN_SOURCE_LABELS",
    "AgeCohort",
    "DelayQuantiles",
    "LabelDelayError",
    "LabelDelayReport",
    "LabelGroup",
    "LateLabelTest",
    "SourceDelay",
    "TimingRow",
    "analyze_label_delay",
    "chi2_1df_survival",
    "earlier",
    "late_label_test",
    "mantel_haenszel",
    "maturity_cutoff",
    "report_dict",
    "score_strata",
]
