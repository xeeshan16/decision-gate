"""The maintenance worker: refit, routing refresh and drift checks, in that order, on a timer.

Each pass runs these steps over the question catalog:

1. **Refit** every question version's calibrator on its labels. A new calibrator is only
   activated when it beats the active one on held-out data. A routing policy's
   ``label_maturity_hours`` applies here too, unless the refit options set their own, and
   so does ``calibrator_promotion: routing`` (promote on the policy's auto tier).
2. **Refresh routing** for every routed question, so thresholds are selected on the
   newest active calibrator. The refresher already keeps any drift tightening in force,
   and holds the auto tier when the calibrator changed during open drift.
3. **Check drift** for every monitored question, so a tightening lands on the rule just
   stored rather than being overwritten by a refresh later in the same pass.
4. **Prune the history** (only with a :class:`Retention`): delete retired routing rules,
   rejected calibrator fits and quiet drift checks past their retention, last, so nothing
   this pass just stored or named is touched.

A refit whose newest fit already used the same labels and options against the calibrator
active now, and a refresh that selects exactly the active rule again (no new labels, same
calibrator and policy), store nothing and report ``unchanged``, so an idle question does
not add a fit and a rule to the history every pass.

A failure in one question's step is recorded and the pass moves on: one bad question must
not stop maintenance for the others. With several worker replicas on PostgreSQL, a
session-level advisory lock makes sure only one of them runs a pass at a time; the others
skip that pass. SQLite (tests, single process) needs no lock.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from decision_gate.db.repository import (
    CalibratorRepository,
    DriftCheckRepository,
    HistoryPrune,
    RoutingRuleRepository,
)
from decision_gate.drift_monitor import DriftMonitor
from decision_gate.refit import RefitJob
from decision_gate.routing import RoutingConfig, RoutingRefresher
from decision_gate.selection import AnyQuestion

logger = logging.getLogger(__name__)

# Arbitrary but fixed: "dgate" in ASCII. Every worker against one database uses the same key.
ADVISORY_LOCK_KEY = 0x6467617465


class PassLock(Protocol):
    def hold(self) -> contextlib.AbstractAsyncContextManager[bool]:
        """Yield True if this worker may run the pass, False if another one holds it."""


class NoLock:
    """For SQLite and single-process runs: every pass may run."""

    @contextlib.asynccontextmanager
    async def hold(self) -> AsyncIterator[bool]:
        yield True


class AdvisoryLock:
    """A PostgreSQL session advisory lock, taken without waiting and freed after the pass."""

    def __init__(self, engine: AsyncEngine, key: int = ADVISORY_LOCK_KEY) -> None:
        self._engine = engine
        self._key = key

    @contextlib.asynccontextmanager
    async def hold(self) -> AsyncIterator[bool]:
        async with self._engine.connect() as conn:
            got = bool(
                (
                    await conn.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": self._key})
                ).scalar_one()
            )
            # Session locks are not tied to a transaction; end the implicit one so the
            # connection does not sit "idle in transaction" for the whole pass.
            await conn.commit()
            try:
                yield got
            finally:
                if got:
                    await conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": self._key})
                    await conn.commit()


def pass_lock(engine: AsyncEngine) -> PassLock:
    return AdvisoryLock(engine) if engine.dialect.name == "postgresql" else NoLock()


@dataclass(frozen=True, slots=True)
class Retention:
    """Delete history older than ``days``: retired routing rules, rejected calibrator fits
    and quiet drift checks. The ``keep_last`` newest of each per question version stay,
    and so does anything another record still names (see the repositories' ``prune``)."""

    days: float
    keep_last: int = 10

    def __post_init__(self) -> None:
        if not self.days > 0:
            raise ValueError("retention needs a positive number of days")
        if self.keep_last < 0:
            raise ValueError("keep_last must not be negative")


@dataclass(frozen=True, slots=True)
class Histories:
    """The three histories a retention step prunes, in this order."""

    rules: RoutingRuleRepository
    calibrators: CalibratorRepository
    checks: DriftCheckRepository

    async def prune(
        self, question_id: str, question_version: int, *, before: datetime, keep_last: int
    ) -> list[HistoryPrune]:
        options: dict[str, Any] = {"before": before, "keep_last": keep_last}
        return [
            await self.rules.prune(question_id, question_version, **options),
            await self.calibrators.prune(question_id, question_version, **options),
            await self.checks.prune(question_id, question_version, **options),
        ]


_HISTORY_NOUNS = {
    "routing_rules": "retired routing rules",
    "calibrators": "rejected fits",
    "drift_checks": "quiet drift checks",
}


@dataclass(slots=True)
class StepResult:
    step: str
    """``refit``, ``routing``, ``drift`` or ``retention``."""
    question: str
    status: str
    """The step's own outcome (e.g. ``activated``, ``refreshed``, ``drift``) or ``error``."""
    detail: str
    count: int | None = None
    """Records deleted, for a ``retention`` step."""
    pruned: dict[str, int] | None = None
    """Records deleted per history, for a ``retention`` step."""


# What a step returns: its status, a one-line detail, an optional count and, for retention,
# the count per history.
StepOutcome = tuple[str, str, int | None, dict[str, int] | None]


@dataclass(slots=True)
class PassReport:
    started_at: datetime
    finished_at: datetime | None = None
    skipped: str | None = None
    """Why the pass did not run (another worker holds the lock), else ``None``."""
    steps: list[StepResult] = field(default_factory=list)

    @property
    def errors(self) -> list[StepResult]:
        return [s for s in self.steps if s.status == "error"]

    @property
    def drifting(self) -> list[str]:
        return [s.question for s in self.steps if s.step == "drift" and s.status == "drift"]

    def as_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at.isoformat(),
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "skipped": self.skipped,
            "errors": len(self.errors),
            "drifting": self.drifting,
            "steps": [
                {
                    "step": s.step,
                    "question": s.question,
                    "status": s.status,
                    "detail": s.detail,
                    **({} if s.count is None else {"count": s.count}),
                    **({} if s.pruned is None else {"pruned": s.pruned}),
                }
                for s in self.steps
            ],
        }


def _utcnow() -> datetime:
    return datetime.now(UTC)


class MaintenanceWorker:
    def __init__(
        self,
        questions: Sequence[AnyQuestion],
        routing: RoutingConfig,
        *,
        refit: RefitJob,
        refresher: RoutingRefresher,
        monitor: DriftMonitor,
        lock: PassLock | None = None,
        refit_options: dict[str, Any] | None = None,
        histories: Histories | None = None,
        retention: Retention | None = None,
        clock: Callable[[], datetime] = _utcnow,
    ) -> None:
        if retention is not None and histories is None:
            raise ValueError("retention needs the history repositories")
        self._histories = histories
        self._retention = retention
        self._questions = list(questions)
        self._routing = routing
        self._refit = refit
        self._refresher = refresher
        self._monitor = monitor
        self._lock = lock or NoLock()
        self._refit_options = dict(refit_options or {})
        self._clock = clock

    async def run_once(self) -> PassReport:
        report = PassReport(started_at=self._clock())
        async with self._lock.hold() as acquired:
            if not acquired:
                report.skipped = "another worker is running a pass"
            else:
                await self._pass(report)
        report.finished_at = self._clock()
        return report

    async def _pass(self, report: PassReport) -> None:
        for q in self._questions:
            await self._step(report, "refit", q, self._do_refit(q))
        for q in self._questions:
            if self._routing.policy_for(q.id) is not None:
                await self._step(report, "routing", q, self._do_refresh(q))
        for q in self._questions:
            if self._monitor.monitored(q):
                await self._step(report, "drift", q, self._do_drift(q))
        if self._retention is not None:
            for q in self._questions:
                await self._step(report, "retention", q, self._do_retention(q, self._retention))

    async def _step(
        self, report: PassReport, step: str, q: AnyQuestion, work: Awaitable[StepOutcome]
    ) -> None:
        count: int | None = None
        pruned: dict[str, int] | None = None
        try:
            status, detail, count, pruned = await work
        except Exception as exc:  # one question's failure must not stop the pass
            logger.exception("worker %s failed for %s", step, q.key)
            status, detail = "error", f"{type(exc).__name__}: {exc}"
        report.steps.append(StepResult(step, q.key, status, detail, count, pruned))

    async def _do_refit(self, q: AnyQuestion) -> StepOutcome:
        options = dict(self._refit_options)
        policy = self._routing.policy_for(q.id)
        if policy is not None and policy.label_maturity_hours is not None:
            # The labels a calibrator learns from settle no faster than the ones its
            # thresholds are selected on.
            options.setdefault("label_maturity_hours", policy.label_maturity_hours)
        if policy is not None and policy.revealed_labels in ("exclude", "correct"):
            # A calibrator learns from the same labels its thresholds are selected on.
            options.setdefault("revealed_labels", policy.revealed_labels)
        tail = policy.routing_tail() if policy is not None else None
        if tail is not None:
            # Promote the calibrator whose auto tier this policy would route better on.
            options.setdefault("routing_tail", tail)
        result = await self._refit.refit(q.id, q.version, **options)
        return result.outcome, result.reason, None, None

    async def _do_refresh(self, q: AnyQuestion) -> StepOutcome:
        result = await self._refresher.refresh(q)
        rule = result.rule
        auto = "none" if rule.auto_threshold is None else f"{rule.auto_threshold:.4f}"
        verify = "none" if rule.verify_threshold is None else f"{rule.verify_threshold:.4f}"
        status = "unchanged" if result.unchanged else "refreshed"
        return status, f"auto {auto}, verify {verify}: {rule.reason}", None, None

    async def _do_drift(self, q: AnyQuestion) -> StepOutcome:
        check = await self._monitor.check(q, now=self._clock())
        detail = f"action {check.action}"
        if check.action not in ("none", "skipped") and check.action_reason:
            detail += f": {check.action_reason}"
        return check.status, detail, None, None

    async def _do_retention(self, q: AnyQuestion, retention: Retention) -> StepOutcome:
        assert self._histories is not None  # checked in __init__
        before = self._clock() - timedelta(days=retention.days)
        results = await self._histories.prune(
            q.id, q.version, before=before, keep_last=retention.keep_last
        )
        pruned: dict[str, int] = {r.history: r.deleted for r in results}
        deleted = sum(pruned.values())
        parts = [f"{r.deleted} {_HISTORY_NOUNS[r.history]}" for r in results]
        detail = (
            f"deleted {', '.join(parts[:-1])} and {parts[-1]} older than {retention.days:g} "
            f"days (kept {sum(r.kept_referenced for r in results)} still referenced or newest, "
            f"{sum(r.kept_recent for r in results)} among the newest {retention.keep_last} "
            "of each)"
        )
        return ("pruned" if deleted else "kept"), detail, deleted, pruned

    async def run_forever(
        self,
        interval_s: float,
        stop: asyncio.Event,
        on_report: Callable[[PassReport], None] | None = None,
    ) -> int:
        """Run a pass, then wait ``interval_s`` (or until ``stop``), and repeat.

        Returns the number of passes started. A pass in progress is finished before
        stopping, so a rule is never half written.
        """
        passes = 0
        while not stop.is_set():
            report = await self.run_once()
            passes += 1
            if on_report is not None:
                on_report(report)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=interval_s)
        return passes


def build_worker(
    engine: AsyncEngine,
    questions: Sequence[AnyQuestion],
    routing: RoutingConfig,
    *,
    alerter: Any = None,
    refit_options: dict[str, Any] | None = None,
    retention: Retention | None = None,
    clock: Callable[[], datetime] = _utcnow,
) -> MaintenanceWorker:
    """Wire the worker to one database, the way ``dgate worker`` runs it."""
    from decision_gate.db import make_sessionmaker
    from decision_gate.db.repository import DecisionRepository, OutcomeRepository
    from decision_gate.selection import GateAnalyzer

    sessions = make_sessionmaker(engine)
    outcomes = OutcomeRepository(sessions)
    calibrators = CalibratorRepository(sessions)
    rules = RoutingRuleRepository(sessions)
    checks = DriftCheckRepository(sessions)
    analyzer = GateAnalyzer(outcomes, calibrators)
    return MaintenanceWorker(
        questions,
        routing,
        refit=RefitJob(outcomes, calibrators, clock=clock),
        refresher=RoutingRefresher(routing, analyzer, calibrators, rules, checks, clock=clock),
        monitor=DriftMonitor(
            routing,
            decisions=DecisionRepository(sessions),
            outcomes=outcomes,
            calibrators=calibrators,
            rules=rules,
            checks=checks,
            analyzer=analyzer,
            alerter=alerter,
            clock=clock,
        ),
        lock=pass_lock(engine),
        refit_options=refit_options,
        histories=Histories(rules, calibrators, checks),
        retention=retention,
        clock=clock,
    )
