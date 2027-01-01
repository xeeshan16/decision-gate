"""Data access for decisions and their outcomes."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import ColumnElement, and_, case, delete, func, not_, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from decision_gate.db.models import (
    CalibratorRecord,
    DecisionRecord,
    DriftCheckRecord,
    OutcomeRecord,
    ReviewItemRecord,
    RoutingRuleRecord,
)
from decision_gate.label_delay import TimingRow

UNRESOLVED = ("open", "claimed")
"""Review item statuses that are still in the queue."""


@dataclass(frozen=True, slots=True)
class SegmentBackfill:
    filled: int
    without_input: int
    """Decisions left without a segment because their input was not stored."""


class DecisionRepository:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def get(self, decision_id: uuid.UUID) -> DecisionRecord | None:
        async with self._sessions() as session:
            return await session.get(DecisionRecord, decision_id)

    async def get_by_idempotency_key(self, key: str) -> DecisionRecord | None:
        async with self._sessions() as session:
            result = await session.execute(
                select(DecisionRecord).where(DecisionRecord.idempotency_key == key)
            )
            return result.scalar_one_or_none()

    async def add(
        self, record: DecisionRecord, review: ReviewItemRecord | None = None
    ) -> tuple[DecisionRecord, bool]:
        """Insert a decision, and its review item if it has one. Returns ``(stored, created)``.

        Both rows commit together, so a decision a person must handle can never be stored
        without its place in the review queue. If another request already stored a decision
        with the same idempotency key (a concurrent retry), the unique constraint rejects
        this insert and the existing row is returned with ``created=False``.
        """
        async with self._sessions() as session:
            session.add(record)
            try:
                if review is not None:
                    # The review item references the decision, so the decision goes first.
                    await session.flush()
                    session.add(review)
                await session.commit()
            except IntegrityError:
                await session.rollback()
                if record.idempotency_key is None:
                    raise
                existing = await self.get_by_idempotency_key(record.idempotency_key)
                if existing is None:  # pragma: no cover - the conflicting row vanished
                    raise
                return existing, False
        return record, True

    async def confidences(
        self, question_id: str, question_version: int, *, since: datetime, until: datetime
    ) -> list[float]:
        """Raw backend confidence of every decision in ``[since, until)``, labeled or not."""
        query = select(DecisionRecord.confidence).where(
            DecisionRecord.question_id == question_id,
            DecisionRecord.question_version == question_version,
            DecisionRecord.created_at >= since,
            DecisionRecord.created_at < until,
        )
        async with self._sessions() as session:
            result = await session.execute(query)
            return [float(value) for value in result.scalars().all()]

    async def backfill_segments(
        self,
        question_id: str,
        question_version: int,
        segment_of: Callable[[Mapping[str, Any]], str | None],
        *,
        batch: int = 1000,
    ) -> SegmentBackfill:
        """Fill in the segment of decisions made before the question declared segments.

        Reads stored inputs in batches and commits each batch, so it can be interrupted
        and run again. A segment recorded at decision time is never changed, and decisions
        whose input was not stored cannot be filled in; they are counted.
        """
        filled = 0
        base = (
            DecisionRecord.question_id == question_id,
            DecisionRecord.question_version == question_version,
            DecisionRecord.segment.is_(None),
        )
        after: uuid.UUID | None = None
        missing = 0
        while True:
            query = select(DecisionRecord.id, DecisionRecord.input).where(*base)
            if after is not None:
                query = query.where(DecisionRecord.id > after)
            async with self._sessions() as session:
                rows = (await session.execute(query.order_by(DecisionRecord.id).limit(batch))).all()
                if not rows:
                    return SegmentBackfill(filled=filled, without_input=missing)
                by_segment: dict[str, list[uuid.UUID]] = {}
                for decision_id, data in rows:
                    segment = segment_of(data) if isinstance(data, dict) else None
                    if segment is None:
                        missing += 1
                    else:
                        by_segment.setdefault(segment, []).append(decision_id)
                for segment, ids in by_segment.items():
                    await session.execute(
                        update(DecisionRecord)
                        .where(DecisionRecord.id.in_(ids), DecisionRecord.segment.is_(None))
                        .values(segment=segment)
                        .execution_options(synchronize_session=False)
                    )
                    filled += len(ids)
                await session.commit()
            after = rows[-1].id

    async def window_counts(
        self, question_id: str, question_version: int, *, since: datetime, until: datetime
    ) -> dict[str, int]:
        """Decisions in ``[since, until)`` by tier, plus how many of them are labeled."""
        query = (
            select(
                DecisionRecord.tier,
                func.count(DecisionRecord.id),
                func.count(OutcomeRecord.decision_id),
            )
            .outerjoin(OutcomeRecord, OutcomeRecord.decision_id == DecisionRecord.id)
            .where(
                DecisionRecord.question_id == question_id,
                DecisionRecord.question_version == question_version,
                DecisionRecord.created_at >= since,
                DecisionRecord.created_at < until,
            )
            .group_by(DecisionRecord.tier)
        )
        counts = {"decisions": 0, "labeled": 0}
        async with self._sessions() as session:
            for tier, total, labeled in (await session.execute(query)).all():
                counts["decisions"] += int(total)
                counts["labeled"] += int(labeled)
                counts[f"tier_{tier or 'none'}"] = int(total)
        return counts


@dataclass(frozen=True, slots=True)
class LabelStats:
    """How much ground truth one question version has, and how the raw scores compare."""

    question_id: str
    question_version: int
    decisions: int
    labeled: int
    correct: int
    mean_confidence: float | None
    """Mean raw confidence over the labeled decisions only, so it compares with accuracy."""

    @property
    def label_rate(self) -> float:
        return self.labeled / self.decisions if self.decisions else 0.0

    @property
    def accuracy(self) -> float | None:
        return self.correct / self.labeled if self.labeled else None


@dataclass(frozen=True, slots=True)
class LabeledRow:
    """The columns of one labeled decision that calibration needs, without ORM overhead."""

    question_id: str
    question_version: int
    backend: str
    model_version: str
    confidence: float
    correct: bool
    probabilities: dict[str, float] | None
    outcome: Any
    answer: Any = None
    created_at: datetime | None = None
    """Decision time, so jobs can split labeled data chronologically."""
    segment: str | None = None
    """The declared segment; ``None`` when the question had none at decision time."""
    answer_exposure: str | None = None
    """For a label a reviewer gave, whether they could have seen the model's answer
    (``withheld``, ``revealed`` or ``sent``; see ``ReviewItemRecord.answer_exposure``).
    ``None`` for labels from anywhere else, and for reviews resolved before it was
    recorded."""
    decision_id: uuid.UUID | None = None
    """The decision's id, when read from the database (a stable key for sampling)."""


class OutcomeRepository:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def get(self, decision_id: uuid.UUID) -> OutcomeRecord | None:
        async with self._sessions() as session:
            return await session.get(OutcomeRecord, decision_id)

    async def add(self, record: OutcomeRecord) -> tuple[OutcomeRecord, bool]:
        """Insert an outcome. Returns ``(stored, created)``.

        The decision id is the primary key, so when two deliveries of the same outcome race,
        exactly one insert wins and the other gets the winner's row with ``created=False``.
        A review item still waiting for this decision is superseded in the same transaction:
        the truth is known, so nobody needs to review it any more.
        """
        async with self._sessions() as session:
            session.add(record)
            try:
                await session.flush()
                await session.execute(
                    update(ReviewItemRecord)
                    .where(
                        ReviewItemRecord.decision_id == record.decision_id,
                        ReviewItemRecord.status.in_(UNRESOLVED),
                    )
                    .values(
                        status="superseded",
                        resolved_at=datetime.now(UTC),
                        note=f"outcome recorded by {record.source}"[:1000],
                    )
                )
                await session.commit()
            except IntegrityError:
                await session.rollback()
                existing = await self.get(record.decision_id)
                if existing is None:
                    # Not a duplicate: the decision row does not exist (foreign key).
                    raise
                return existing, False
        return record, True

    async def labeled(
        self,
        question_id: str,
        question_version: int,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int | None = None,
    ) -> list[tuple[DecisionRecord, OutcomeRecord]]:
        """Decisions of one question version joined to their outcomes, oldest first.

        This is the training and evaluation set for calibration and drift: only decisions
        whose ground truth is known. The window applies to the decision time.
        """
        query = (
            select(DecisionRecord, OutcomeRecord)
            .join(OutcomeRecord, OutcomeRecord.decision_id == DecisionRecord.id)
            .where(
                DecisionRecord.question_id == question_id,
                DecisionRecord.question_version == question_version,
            )
            .order_by(DecisionRecord.created_at, DecisionRecord.id)
        )
        if since is not None:
            query = query.where(DecisionRecord.created_at >= since)
        if until is not None:
            query = query.where(DecisionRecord.created_at < until)
        if limit is not None:
            query = query.limit(limit)
        async with self._sessions() as session:
            result = await session.execute(query)
            return [(decision, outcome) for decision, outcome in result.all()]

    async def labeled_rows(
        self,
        *,
        question_id: str | None = None,
        question_version: int | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> list[LabeledRow]:
        """Labeled decisions as plain rows, grouped by question version, oldest first.

        Selects only the columns the metrics read, so a report over many thousands of
        decisions does not build ORM objects. The window applies to the decision time.
        """
        query = (
            select(
                DecisionRecord.question_id,
                DecisionRecord.question_version,
                DecisionRecord.backend,
                DecisionRecord.model_version,
                DecisionRecord.confidence,
                OutcomeRecord.correct,
                DecisionRecord.probabilities,
                OutcomeRecord.outcome,
                DecisionRecord.answer,
                DecisionRecord.created_at,
                DecisionRecord.segment,
                ReviewItemRecord.answer_exposure,
                DecisionRecord.id,
            )
            .join(OutcomeRecord, OutcomeRecord.decision_id == DecisionRecord.id)
            # At most one review item per decision (unique), so this adds no rows.
            .outerjoin(ReviewItemRecord, ReviewItemRecord.decision_id == DecisionRecord.id)
            .order_by(
                DecisionRecord.question_id,
                DecisionRecord.question_version,
                DecisionRecord.created_at,
                DecisionRecord.id,
            )
        )
        if question_id is not None:
            query = query.where(DecisionRecord.question_id == question_id)
        if question_version is not None:
            query = query.where(DecisionRecord.question_version == question_version)
        if since is not None:
            query = query.where(DecisionRecord.created_at >= since)
        if until is not None:
            query = query.where(DecisionRecord.created_at < until)
        async with self._sessions() as session:
            result = await session.execute(query)
            return [
                LabeledRow(
                    question_id=qid,
                    question_version=int(version),
                    backend=backend,
                    model_version=model_version,
                    confidence=float(confidence),
                    correct=bool(correct),
                    probabilities=probabilities,
                    outcome=outcome,
                    answer=answer,
                    created_at=created_at,
                    segment=segment,
                    answer_exposure=exposure,
                    decision_id=decision_id,
                )
                for (
                    qid,
                    version,
                    backend,
                    model_version,
                    confidence,
                    correct,
                    probabilities,
                    outcome,
                    answer,
                    created_at,
                    segment,
                    exposure,
                    decision_id,
                ) in result.all()
            ]

    async def timing_rows(
        self,
        *,
        question_id: str,
        question_version: int,
        since: datetime,
        until: datetime,
    ) -> list[TimingRow]:
        """Every decision of one question version in the window, with its outcome's arrival.

        Unlabeled decisions are included (the label rate is the point), so this reads the
        decisions table with an outer join, and only the columns the delay report needs.
        """
        query = (
            select(
                DecisionRecord.created_at,
                DecisionRecord.confidence,
                OutcomeRecord.observed_at,
                OutcomeRecord.correct,
                OutcomeRecord.source,
            )
            .outerjoin(OutcomeRecord, OutcomeRecord.decision_id == DecisionRecord.id)
            .where(
                DecisionRecord.question_id == question_id,
                DecisionRecord.question_version == question_version,
                DecisionRecord.created_at >= since,
                DecisionRecord.created_at < until,
            )
            .order_by(DecisionRecord.created_at, DecisionRecord.id)
        )
        async with self._sessions() as session:
            result = await session.execute(query)
            return [
                TimingRow(
                    decided_at=created_at,
                    confidence=float(confidence),
                    observed_at=observed_at,
                    correct=None if correct is None else bool(correct),
                    source=source,
                )
                for created_at, confidence, observed_at, correct, source in result.all()
            ]

    async def stats(self, question_id: str | None = None) -> list[LabelStats]:
        """Per question version: decisions, how many are labeled, and raw accuracy."""
        labeled = OutcomeRecord.decision_id.is_not(None)
        query = (
            select(
                DecisionRecord.question_id,
                DecisionRecord.question_version,
                func.count(DecisionRecord.id),
                func.count(OutcomeRecord.decision_id),
                func.coalesce(func.sum(case((OutcomeRecord.correct, 1), else_=0)), 0),
                func.avg(case((labeled, DecisionRecord.confidence), else_=None)),
            )
            .outerjoin(OutcomeRecord, OutcomeRecord.decision_id == DecisionRecord.id)
            .group_by(DecisionRecord.question_id, DecisionRecord.question_version)
            .order_by(DecisionRecord.question_id, DecisionRecord.question_version)
        )
        if question_id is not None:
            query = query.where(DecisionRecord.question_id == question_id)
        async with self._sessions() as session:
            result = await session.execute(query)
            return [
                LabelStats(
                    question_id=qid,
                    question_version=int(version),
                    decisions=int(decisions),
                    labeled=int(n_labeled),
                    correct=int(n_correct),
                    mean_confidence=None if mean_conf is None else float(mean_conf),
                )
                for qid, version, decisions, n_labeled, n_correct, mean_conf in result.all()
            ]


class ActivationConflictError(RuntimeError):
    """Another activation for the same question version won a concurrent race."""


class CalibratorRepository:
    """The versioned calibrator registry."""

    MAX_VERSION_ATTEMPTS = 5

    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def get(self, calibrator_id: uuid.UUID) -> CalibratorRecord | None:
        async with self._sessions() as session:
            return await session.get(CalibratorRecord, calibrator_id)

    async def active(self, question_id: str, question_version: int) -> CalibratorRecord | None:
        async with self._sessions() as session:
            result = await session.execute(
                select(CalibratorRecord).where(
                    CalibratorRecord.question_id == question_id,
                    CalibratorRecord.question_version == question_version,
                    CalibratorRecord.status == "active",
                )
            )
            return result.scalar_one_or_none()

    async def find(
        self,
        *,
        question_id: str | None = None,
        question_version: int | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[CalibratorRecord]:
        """Newest version first within each question version."""
        query = (
            select(CalibratorRecord)
            .order_by(
                CalibratorRecord.question_id,
                CalibratorRecord.question_version,
                CalibratorRecord.version.desc(),
            )
            .limit(limit)
        )
        if question_id is not None:
            query = query.where(CalibratorRecord.question_id == question_id)
        if question_version is not None:
            query = query.where(CalibratorRecord.question_version == question_version)
        if status is not None:
            query = query.where(CalibratorRecord.status == status)
        async with self._sessions() as session:
            result = await session.execute(query)
            return list(result.scalars().all())

    async def add(self, record: CalibratorRecord) -> CalibratorRecord:
        """Store a new fit with the next version number for its question version.

        If ``record.status`` is ``active``, the current active calibrator is retired in
        the same transaction. Version numbers are taken as ``max + 1``; when two fits race
        for the same number the unique constraint rejects one, which retries.
        """
        for _attempt in range(self.MAX_VERSION_ATTEMPTS):
            async with self._sessions() as session:
                latest = await session.scalar(
                    select(func.max(CalibratorRecord.version)).where(
                        CalibratorRecord.question_id == record.question_id,
                        CalibratorRecord.question_version == record.question_version,
                    )
                )
                record.version = int(latest or 0) + 1
                if record.status == "active":
                    record.activated_at = datetime.now(UTC)
                    await self._retire_active(session, record.question_id, record.question_version)
                session.add(record)
                try:
                    await session.commit()
                except IntegrityError:
                    # The rolled-back record is transient again and is re-added next try.
                    await session.rollback()
                    continue
                return record
        raise ActivationConflictError(  # pragma: no cover - needs repeated lost races
            f"could not store a calibrator for {record.question_key} after "
            f"{self.MAX_VERSION_ATTEMPTS} attempts (concurrent fits)"
        )

    async def activate(self, calibrator_id: uuid.UUID) -> CalibratorRecord | None:
        """Make one stored calibrator the active one for its question version.

        Works for any status, so an operator can roll back to an older calibrator.
        Returns ``None`` for an unknown id.
        """
        async with self._sessions() as session:
            record = await session.get(CalibratorRecord, calibrator_id)
            if record is None:
                return None
            if record.status == "active":
                return record
            await self._retire_active(session, record.question_id, record.question_version)
            record.status = "active"
            record.activated_at = datetime.now(UTC)
            try:
                await session.commit()
            except IntegrityError as exc:  # pragma: no cover - needs an exact race
                await session.rollback()
                raise ActivationConflictError(
                    f"another calibrator for {record.question_key} was activated concurrently"
                ) from exc
            return record

    async def prune(
        self,
        question_id: str,
        question_version: int,
        *,
        before: datetime,
        keep_last: int = 0,
        dry_run: bool = False,
    ) -> HistoryPrune:
        """Delete one question version's rejected fits created before ``before``.

        A rejected fit never routed a decision; it only records that a refit did not win.
        Active, retired (they routed decisions) and candidate (an operator may still
        activate one) fits are never deleted. Neither are the ``keep_last`` newest
        rejected fits, a fit a routing rule names, nor the newest fit of the question
        version: version numbers continue from it, and the refit job compares its inputs
        to decide whether anything changed.
        """
        async with self._sessions() as session:
            named = await session.execute(
                select(RoutingRuleRecord.calibrator_id).where(
                    RoutingRuleRecord.question_id == question_id,
                    RoutingRuleRecord.question_version == question_version,
                    RoutingRuleRecord.calibrator_id.is_not(None),
                )
            )
            newest = await session.scalar(
                select(CalibratorRecord.id)
                .where(
                    CalibratorRecord.question_id == question_id,
                    CalibratorRecord.question_version == question_version,
                )
                .order_by(CalibratorRecord.version.desc())
                .limit(1)
            )
            protected = set(named.scalars())
            if newest is not None:
                protected.add(newest)
            return await _prune(
                session,
                "calibrators",
                CalibratorRecord,
                question_id=question_id,
                question_version=question_version,
                prunable=(CalibratorRecord.status == "rejected",),
                newest_first=(CalibratorRecord.version.desc(),),
                created=CalibratorRecord.created_at,
                protected=protected,
                before=before,
                keep_last=keep_last,
                dry_run=dry_run,
            )

    @staticmethod
    async def _retire_active(session: AsyncSession, question_id: str, version: int) -> None:
        await session.execute(
            update(CalibratorRecord)
            .where(
                CalibratorRecord.question_id == question_id,
                CalibratorRecord.question_version == version,
                CalibratorRecord.status == "active",
            )
            .values(status="retired")
        )
        await session.flush()


def _utc(value: datetime) -> datetime:
    """SQLite returns naive datetimes; every stored time is UTC."""
    return value if value.tzinfo else value.replace(tzinfo=UTC)


History = Literal["routing_rules", "calibrators", "drift_checks"]
HISTORIES: tuple[History, ...] = ("routing_rules", "calibrators", "drift_checks")
PRUNE_CHUNK = 500


@dataclass(frozen=True, slots=True)
class HistoryPrune:
    """What one retention run did (or, with ``dry_run``, would do) to one history of one
    question version: retired routing rules, rejected calibrator fits or quiet drift
    checks."""

    history: History
    question_id: str
    question_version: int
    deleted: int
    kept_referenced: int
    """Old enough to delete, but still needed: named by another record (a drift check, a
    routing rule), or the newest record of its kind for the question version."""
    kept_recent: int
    """Old enough to delete, but among the ``keep_last`` newest prunable records."""
    dry_run: bool

    @property
    def question_key(self) -> str:
        return f"{self.question_id}@v{self.question_version}"


async def _prune(
    session: AsyncSession,
    history: History,
    model: Any,
    *,
    question_id: str,
    question_version: int,
    prunable: Sequence[Any],
    newest_first: Sequence[Any],
    created: Any,
    protected: set[uuid.UUID | None],
    before: datetime,
    keep_last: int,
    dry_run: bool,
) -> HistoryPrune:
    """Delete one question version's ``prunable`` records created before ``before``.

    ``prunable`` are the conditions a record must meet to be deleted (they are applied to
    the delete itself too, so a record that changed in between is left alone);
    ``newest_first`` orders them, ``created`` is their time column and ``protected`` the
    ids that must stay whatever their age. The ``keep_last`` newest prunable records stay
    too. Deletes run in chunks in the session's transaction, which is committed.
    """
    if keep_last < 0:
        raise ValueError("keep_last must not be negative")
    cutoff = before if before.tzinfo else before.replace(tzinfo=UTC)
    where = (
        model.question_id == question_id,
        model.question_version == question_version,
        *prunable,
    )
    rows = (
        await session.execute(select(model.id, created).where(*where).order_by(*newest_first))
    ).all()
    old = [record_id for record_id, at in rows[keep_last:] if _utc(at) < cutoff]
    kept_recent = sum(1 for _, at in rows[:keep_last] if _utc(at) < cutoff)
    doomed = [record_id for record_id in old if record_id not in protected]
    if doomed and not dry_run:
        for start in range(0, len(doomed), PRUNE_CHUNK):
            await session.execute(
                delete(model).where(model.id.in_(doomed[start : start + PRUNE_CHUNK]), *where)
            )
        await session.commit()
    return HistoryPrune(
        history=history,
        question_id=question_id,
        question_version=question_version,
        deleted=len(doomed),
        kept_referenced=len(old) - len(doomed),
        kept_recent=kept_recent,
        dry_run=dry_run,
    )


class RoutingRuleRepository:
    """Routing rules: the thresholds each question version is routed with, kept for audit."""

    MAX_ATTEMPTS = 5

    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def get(self, rule_id: uuid.UUID) -> RoutingRuleRecord | None:
        async with self._sessions() as session:
            return await session.get(RoutingRuleRecord, rule_id)

    async def active(self, question_id: str, question_version: int) -> RoutingRuleRecord | None:
        async with self._sessions() as session:
            result = await session.execute(
                select(RoutingRuleRecord).where(
                    RoutingRuleRecord.question_id == question_id,
                    RoutingRuleRecord.question_version == question_version,
                    RoutingRuleRecord.status == "active",
                )
            )
            return result.scalar_one_or_none()

    async def find(
        self,
        *,
        question_id: str | None = None,
        question_version: int | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[RoutingRuleRecord]:
        """Newest rule first within each question version."""
        query = (
            select(RoutingRuleRecord)
            .order_by(
                RoutingRuleRecord.question_id,
                RoutingRuleRecord.question_version,
                RoutingRuleRecord.created_at.desc(),
            )
            .limit(limit)
        )
        if question_id is not None:
            query = query.where(RoutingRuleRecord.question_id == question_id)
        if question_version is not None:
            query = query.where(RoutingRuleRecord.question_version == question_version)
        if status is not None:
            query = query.where(RoutingRuleRecord.status == status)
        async with self._sessions() as session:
            result = await session.execute(query)
            return list(result.scalars().all())

    async def add_active(self, record: RoutingRuleRecord) -> RoutingRuleRecord:
        """Store a rule as the active one, retiring the current one in the same transaction.

        Two concurrent refreshes can both retire the old rule and insert; the partial unique
        index rejects the second insert, which then retries and retires the first.
        """
        record.status = "active"
        for _attempt in range(self.MAX_ATTEMPTS):
            async with self._sessions() as session:
                await session.execute(
                    update(RoutingRuleRecord)
                    .where(
                        RoutingRuleRecord.question_id == record.question_id,
                        RoutingRuleRecord.question_version == record.question_version,
                        RoutingRuleRecord.status == "active",
                    )
                    .values(status="retired")
                )
                session.add(record)
                try:
                    await session.commit()
                except IntegrityError:  # pragma: no cover - needs an exact race
                    await session.rollback()
                    continue
                return record
        raise ActivationConflictError(  # pragma: no cover - needs repeated lost races
            f"could not store a routing rule for {record.question_key} after "
            f"{self.MAX_ATTEMPTS} attempts (concurrent refreshes)"
        )

    async def prune(
        self,
        question_id: str,
        question_version: int,
        *,
        before: datetime,
        keep_last: int = 0,
        dry_run: bool = False,
    ) -> HistoryPrune:
        """Delete one question version's retired rules created before ``before``.

        Never deleted: the active rule, the ``keep_last`` newest retired rules whatever
        their age, and any rule a drift check names (as the rule it installed or the one
        it replaced), because the drift history explains routing changes through them.
        Decisions keep their tier, calibrated score and routing reason; only their
        ``routing_rule_id`` may then name a rule that is gone.
        """
        async with self._sessions() as session:
            named = await session.execute(
                select(DriftCheckRecord.rule_id, DriftCheckRecord.previous_rule_id).where(
                    DriftCheckRecord.question_id == question_id,
                    DriftCheckRecord.question_version == question_version,
                )
            )
            return await _prune(
                session,
                "routing_rules",
                RoutingRuleRecord,
                question_id=question_id,
                question_version=question_version,
                # A rule is never re-activated, but be explicit about it.
                prunable=(RoutingRuleRecord.status == "retired",),
                newest_first=(RoutingRuleRecord.created_at.desc(), RoutingRuleRecord.id),
                created=RoutingRuleRecord.created_at,
                protected={rule_id for row in named for rule_id in row if rule_id is not None},
                before=before,
                keep_last=keep_last,
                dry_run=dry_run,
            )


class DriftCheckRepository:
    """Drift checks, and the tightened routing rules they install."""

    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def get(self, check_id: uuid.UUID) -> DriftCheckRecord | None:
        async with self._sessions() as session:
            return await session.get(DriftCheckRecord, check_id)

    async def latest(self, question_id: str, question_version: int) -> DriftCheckRecord | None:
        async with self._sessions() as session:
            result = await session.execute(
                select(DriftCheckRecord)
                .where(
                    DriftCheckRecord.question_id == question_id,
                    DriftCheckRecord.question_version == question_version,
                )
                .order_by(DriftCheckRecord.checked_at.desc(), DriftCheckRecord.id.desc())
                .limit(1)
            )
            return result.scalar_one_or_none()

    async def find(
        self,
        *,
        question_id: str | None = None,
        question_version: int | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[DriftCheckRecord]:
        """Newest check first."""
        query = (
            select(DriftCheckRecord)
            .order_by(DriftCheckRecord.checked_at.desc(), DriftCheckRecord.id.desc())
            .limit(limit)
        )
        if question_id is not None:
            query = query.where(DriftCheckRecord.question_id == question_id)
        if question_version is not None:
            query = query.where(DriftCheckRecord.question_version == question_version)
        if status is not None:
            query = query.where(DriftCheckRecord.status == status)
        async with self._sessions() as session:
            return list((await session.execute(query)).scalars().all())

    async def add(
        self, check: DriftCheckRecord, rule: RoutingRuleRecord | None = None
    ) -> tuple[DriftCheckRecord, bool]:
        """Store a check, and the tightened rule it produced. Returns ``(check, installed)``.

        The rule replaces ``check.previous_rule_id`` in the same transaction as the check is
        stored, and only if that rule is still the active one. If a refresh or another check
        replaced it in the meantime, tightening a rule that is no longer in force would
        overwrite newer thresholds, so the rule is dropped, the check records ``skipped``
        and ``installed`` is ``False``.
        """
        async with self._sessions() as session:
            installed = False
            if rule is not None:
                retired = await session.execute(
                    update(RoutingRuleRecord)
                    .where(
                        RoutingRuleRecord.id == check.previous_rule_id,
                        RoutingRuleRecord.status == "active",
                    )
                    .values(status="retired")
                )
                if retired.rowcount == 1:  # type: ignore[attr-defined]
                    rule.status = "active"
                    session.add(rule)
                    await session.flush()
                    installed = True
                else:
                    check.action = "skipped"
                    check.action_reason = (
                        "the routing rule changed while the check ran; nothing was tightened"
                    )
                    check.rule_id = None
            session.add(check)
            try:
                await session.commit()
            except IntegrityError:  # pragma: no cover - needs an exact race on the rule
                await session.rollback()
                check.action = "skipped"
                check.action_reason = "a concurrent rule change won; nothing was tightened"
                check.rule_id = None
                async with self._sessions() as retry:
                    retry.add(check)
                    await retry.commit()
                return check, False
        return check, installed

    async def prune(
        self,
        question_id: str,
        question_version: int,
        *,
        before: datetime,
        keep_last: int = 0,
        dry_run: bool = False,
    ) -> HistoryPrune:
        """Delete one question version's quiet drift checks made before ``before``.

        A quiet check found no drift (``ok`` or ``insufficient``), changed nothing
        (action ``none``) and needed no alert. Checks that found drift, acted, were
        skipped or alerted (a recovery alert included) are the drift history and are
        never deleted. Neither are the ``keep_last`` newest quiet checks, a check a
        routing rule names, nor the newest check: the next check compares itself with it
        to decide whether to alert.
        """
        async with self._sessions() as session:
            named = await session.execute(
                select(RoutingRuleRecord.drift_check_id).where(
                    RoutingRuleRecord.question_id == question_id,
                    RoutingRuleRecord.question_version == question_version,
                    RoutingRuleRecord.drift_check_id.is_not(None),
                )
            )
            latest = await session.scalar(
                select(DriftCheckRecord.id)
                .where(
                    DriftCheckRecord.question_id == question_id,
                    DriftCheckRecord.question_version == question_version,
                )
                .order_by(DriftCheckRecord.checked_at.desc(), DriftCheckRecord.id.desc())
                .limit(1)
            )
            protected = set(named.scalars())
            if latest is not None:
                protected.add(latest)
            return await _prune(
                session,
                "drift_checks",
                DriftCheckRecord,
                question_id=question_id,
                question_version=question_version,
                prunable=(
                    DriftCheckRecord.status != "drift",
                    DriftCheckRecord.action == "none",
                    DriftCheckRecord.alert.is_(None),
                ),
                newest_first=(DriftCheckRecord.checked_at.desc(), DriftCheckRecord.id.desc()),
                created=DriftCheckRecord.checked_at,
                protected=protected,
                before=before,
                keep_last=keep_last,
                dry_run=dry_run,
            )

    async def set_alert(
        self, check_id: uuid.UUID, *, alert: str, event: str, error: str | None = None
    ) -> None:
        async with self._sessions() as session:
            await session.execute(
                update(DriftCheckRecord)
                .where(DriftCheckRecord.id == check_id)
                .values(alert=alert, alert_event=event, alert_error=error and error[:500])
            )
            await session.commit()


class ReviewNotFoundError(LookupError):
    """No review item has this id."""


class ReviewConflictError(RuntimeError):
    """The item is not in a state that allows this action (taken, closed, resolved)."""


def _available(now: datetime) -> Any:
    """Unresolved items nobody holds: open, or claimed under a lease that has run out."""
    return or_(
        ReviewItemRecord.status == "open",
        and_(ReviewItemRecord.status == "claimed", ReviewItemRecord.claim_expires_at <= now),
    )


def exposure_for(item: ReviewItemRecord, reviewer: str) -> str:
    """What ``reviewer`` could have seen of the model's answer before resolving ``item``:
    ``revealed`` if they asked to see it, else ``withheld`` if the API never sent it, else
    ``sent``."""
    if reviewer in (item.revealed_to or []):
        return "revealed"
    return "withheld" if item.answer_withheld else "sent"


def _aware(moment: datetime | None) -> datetime | None:
    # SQLite drops the offset; values are stored in UTC.
    if moment is None or moment.tzinfo is not None:
        return moment
    return moment.replace(tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class ReviewStatRow:
    """The columns of one review item that queue statistics need."""

    question_id: str
    question_version: int
    tier: str
    status: str
    created_at: datetime
    due_at: datetime
    claim_expires_at: datetime | None
    resolved_at: datetime | None
    verdict: str | None
    agreed: bool | None
    answer_exposure: str | None = None


@dataclass(frozen=True, slots=True)
class BacklogRow:
    """Unresolved items of one question version and tier, counted by the database."""

    question_id: str
    question_version: int
    tier: str
    available: int
    claimed: int
    overdue: int
    oldest_created_at: datetime


class ReviewRepository:
    """The human review queue.

    Every state change is a single conditional ``UPDATE`` (or, for resolution, one
    transaction holding a row lock), so two reviewers racing for the same item cannot both
    win: the loser's update matches no row and is reported as a conflict.
    """

    MAX_CLAIM_ATTEMPTS = 5

    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def get(self, item_id: uuid.UUID) -> tuple[ReviewItemRecord, DecisionRecord] | None:
        async with self._sessions() as session:
            result = await session.execute(
                select(ReviewItemRecord, DecisionRecord)
                .join(DecisionRecord, DecisionRecord.id == ReviewItemRecord.decision_id)
                .where(ReviewItemRecord.id == item_id)
            )
            row = result.one_or_none()
            return None if row is None else (row[0], row[1])

    async def for_decision(self, decision_id: uuid.UUID) -> ReviewItemRecord | None:
        async with self._sessions() as session:
            result = await session.execute(
                select(ReviewItemRecord).where(ReviewItemRecord.decision_id == decision_id)
            )
            return result.scalar_one_or_none()

    async def find(
        self,
        *,
        now: datetime,
        state: str | None = None,
        question_id: str | None = None,
        tier: str | None = None,
        claimed_by: str | None = None,
        overdue: bool | None = None,
        resolved_via: str | None = None,
        answer_exposure: str | None = None,
        limit: int = 100,
    ) -> list[tuple[ReviewItemRecord, DecisionRecord]]:
        """Items with their decisions, earliest deadline first.

        ``state`` is ``available`` (open, or claimed under an expired lease), ``claimed``
        (held under a live lease), ``resolved`` or ``superseded``. ``overdue`` compares
        unresolved items with ``now`` and resolved ones with their resolution time.
        """
        query = (
            select(ReviewItemRecord, DecisionRecord)
            .join(DecisionRecord, DecisionRecord.id == ReviewItemRecord.decision_id)
            .order_by(ReviewItemRecord.due_at, ReviewItemRecord.created_at, ReviewItemRecord.id)
            .limit(limit)
        )
        if state == "available":
            query = query.where(_available(now))
        elif state == "claimed":
            query = query.where(
                ReviewItemRecord.status == "claimed", ReviewItemRecord.claim_expires_at > now
            )
        elif state is not None:
            query = query.where(ReviewItemRecord.status == state)
        if question_id is not None:
            query = query.where(ReviewItemRecord.question_id == question_id)
        if tier is not None:
            query = query.where(ReviewItemRecord.tier == tier)
        if claimed_by is not None:
            query = query.where(ReviewItemRecord.claimed_by == claimed_by)
        if resolved_via is not None:
            query = query.where(ReviewItemRecord.resolved_via == resolved_via)
        if answer_exposure is not None:
            query = query.where(ReviewItemRecord.answer_exposure == answer_exposure)
        if overdue is not None:
            late = or_(
                and_(ReviewItemRecord.status.in_(UNRESOLVED), ReviewItemRecord.due_at < now),
                and_(
                    ReviewItemRecord.status == "resolved",
                    ReviewItemRecord.resolved_at > ReviewItemRecord.due_at,
                ),
            )
            query = query.where(late if overdue else not_(late))
        async with self._sessions() as session:
            result = await session.execute(query)
            return [(item, decision) for item, decision in result.all()]

    async def claim_next(
        self,
        reviewer: str,
        *,
        now: datetime,
        lease_until: datetime,
        question_id: str | None = None,
        tier: str | None = None,
        exclude: Collection[uuid.UUID] = (),
    ) -> ReviewItemRecord | None:
        """Claim the available item with the earliest deadline, or return ``None``.

        ``exclude`` leaves out items the reviewer skipped: a released item keeps its
        deadline, so without it the next claim would hand the same one back.

        On PostgreSQL the candidate row is locked with ``SKIP LOCKED``, so concurrent
        reviewers each get a different item instead of queueing on the same one. The
        conditional update is the real guard (and the only one on SQLite): if another
        reviewer took the candidate first, it matches nothing and the next one is tried.
        """
        for _attempt in range(self.MAX_CLAIM_ATTEMPTS):
            async with self._sessions() as session:
                query = (
                    select(ReviewItemRecord.id)
                    .where(_available(now))
                    .order_by(
                        ReviewItemRecord.due_at, ReviewItemRecord.created_at, ReviewItemRecord.id
                    )
                    .limit(1)
                    .with_for_update(skip_locked=True)
                )
                if question_id is not None:
                    query = query.where(ReviewItemRecord.question_id == question_id)
                if tier is not None:
                    query = query.where(ReviewItemRecord.tier == tier)
                if exclude:
                    query = query.where(ReviewItemRecord.id.not_in(exclude))
                candidate = await session.scalar(query)
                if candidate is None:
                    return None
                if await self._take(session, candidate, reviewer, now, lease_until):
                    await session.commit()
                    return await session.get(ReviewItemRecord, candidate, populate_existing=True)
                await session.rollback()  # pragma: no cover - needs an exact race
        return None  # pragma: no cover - needs repeated lost races

    async def claim(
        self, item_id: uuid.UUID, reviewer: str, *, now: datetime, lease_until: datetime
    ) -> ReviewItemRecord:
        """Claim one item. Claiming an item you already hold renews the lease."""
        async with self._sessions() as session:
            if await self._take(session, item_id, reviewer, now, lease_until):
                await session.commit()
                item = await session.get(ReviewItemRecord, item_id, populate_existing=True)
                assert item is not None
                return item
            item = await session.get(ReviewItemRecord, item_id)
            if item is None:
                raise ReviewNotFoundError(f"unknown review item {item_id}")
            raise ReviewConflictError(_unavailable(item))

    @staticmethod
    async def _take(
        session: AsyncSession,
        item_id: uuid.UUID,
        reviewer: str,
        now: datetime,
        lease_until: datetime,
    ) -> bool:
        renew = and_(
            ReviewItemRecord.status == "claimed",
            ReviewItemRecord.claimed_by == reviewer,
        )
        result = await session.execute(
            update(ReviewItemRecord)
            .where(ReviewItemRecord.id == item_id, or_(_available(now), renew))
            .values(
                status="claimed",
                claimed_by=reviewer,
                claimed_at=now,
                claim_expires_at=lease_until,
                # A renewal by the same holder is not a new claim.
                claims=case(
                    (renew, ReviewItemRecord.claims),
                    else_=ReviewItemRecord.claims + 1,
                ),
            )
            .execution_options(synchronize_session=False)
        )
        return bool(getattr(result, "rowcount", 0))

    async def release(self, item_id: uuid.UUID, reviewer: str) -> ReviewItemRecord:
        """Give an item back to the queue. Only its current holder can release it."""
        async with self._sessions() as session:
            result = await session.execute(
                update(ReviewItemRecord)
                .where(
                    ReviewItemRecord.id == item_id,
                    ReviewItemRecord.status == "claimed",
                    ReviewItemRecord.claimed_by == reviewer,
                )
                .values(status="open", claimed_by=None, claimed_at=None, claim_expires_at=None)
                .execution_options(synchronize_session=False)
            )
            if getattr(result, "rowcount", 0):
                await session.commit()
                item = await session.get(ReviewItemRecord, item_id, populate_existing=True)
                assert item is not None
                return item
            item = await session.get(ReviewItemRecord, item_id)
            if item is None:
                raise ReviewNotFoundError(f"unknown review item {item_id}")
            raise ReviewConflictError(
                f"review item {item_id} is not claimed by {reviewer}"
                if item.status in UNRESOLVED
                else _unavailable(item)
            )

    async def reveal(
        self, item_id: uuid.UUID, reviewer: str, *, now: datetime
    ) -> tuple[ReviewItemRecord, bool]:
        """Record that ``reviewer`` asked to see the model's answer of an item they hold
        under a live lease. Returns ``(item, first)``; ``first`` is false when they had
        already revealed it. Anyone else, and an item that has left the queue, conflict."""
        async with self._sessions() as session:
            item = await session.get(ReviewItemRecord, item_id, with_for_update=True)
            if item is None:  # pragma: no cover - the service looked it up first
                raise ReviewNotFoundError(f"unknown review item {item_id}")
            if item.status not in UNRESOLVED:
                raise ReviewConflictError(_unavailable(item))
            held = _aware(item.claim_expires_at)
            live = item.status == "claimed" and held is not None and held > now
            if live and item.claimed_by != reviewer:
                raise ReviewConflictError(_unavailable(item))
            if not live:
                raise ReviewConflictError(
                    f"review item {item_id} is not claimed by {reviewer}: claim it first"
                )
            seen = list(item.revealed_to or [])
            first = reviewer not in seen
            if first:
                # A new list, so the JSON column is seen as changed.
                item.revealed_to = [*seen, reviewer]
                item.revealed_at = item.revealed_at or now
                await session.commit()
                await session.refresh(item)
            return item, first

    async def resolve(
        self,
        item_id: uuid.UUID,
        reviewer: str,
        *,
        now: datetime,
        outcome: OutcomeRecord,
        verdict: str,
        note: str | None = None,
        via: str = "client",
    ) -> tuple[ReviewItemRecord, OutcomeRecord, bool]:
        """Resolve an item and record its outcome in one transaction.

        Returns ``(item, outcome, created)``; ``created`` is false when the same reviewer
        resolves the same item with the same answer again (a retry). Anyone may resolve an
        item that nobody holds under a live lease; an item someone else holds, an item
        already resolved differently, and a superseded item are conflicts.
        """
        async with self._sessions() as session:
            item = await session.get(ReviewItemRecord, item_id, with_for_update=True)
            if item is None:
                raise ReviewNotFoundError(f"unknown review item {item_id}")
            existing = await session.get(OutcomeRecord, item.decision_id)
            if item.status == "resolved":
                if item.resolved_by == reviewer and item.resolution == outcome.outcome:
                    assert existing is not None
                    return item, existing, False
                raise ReviewConflictError(_unavailable(item))
            if item.status == "superseded":
                raise ReviewConflictError(_unavailable(item))
            held = _aware(item.claim_expires_at)
            if item.status == "claimed" and item.claimed_by != reviewer and held and held > now:
                raise ReviewConflictError(
                    f"review item {item_id} is claimed by {item.claimed_by} until "
                    f"{held.isoformat()}"
                )
            if existing is not None:  # pragma: no cover - the outcome would have superseded it
                raise ReviewConflictError(f"decision {item.decision_id} already has an outcome")
            session.add(outcome)
            item.status = "resolved"
            item.resolved_by = reviewer
            item.resolved_at = now
            item.resolution = outcome.outcome
            item.verdict = verdict
            item.agreed = outcome.correct
            item.note = note
            item.resolved_via = via
            item.answer_exposure = exposure_for(item, reviewer)
            if item.claimed_by != reviewer:
                # Resolved without a claim (or after someone's lease ran out): record who
                # actually did the work.
                item.claimed_by = reviewer
                item.claimed_at = item.claimed_at or now
                item.claims += 1
            item.claim_expires_at = None
            try:
                await session.commit()
            except IntegrityError as exc:  # pragma: no cover - needs an exact race
                await session.rollback()
                raise ReviewConflictError(
                    f"an outcome for decision {item.decision_id} was recorded concurrently"
                ) from exc
            return item, outcome, True

    async def backlog(self, *, now: datetime) -> list[BacklogRow]:
        """What is waiting right now, aggregated in SQL over unresolved items only.

        Unlike :meth:`stat_rows` this never reads resolved history, so it stays cheap
        enough for every open reviewer page to poll.
        """

        def total(condition: ColumnElement[bool]) -> ColumnElement[int]:
            return func.sum(case((condition, 1), else_=0))

        available = _available(now)
        query = (
            select(
                ReviewItemRecord.question_id,
                ReviewItemRecord.question_version,
                ReviewItemRecord.tier,
                total(available),
                total(not_(available)),
                total(ReviewItemRecord.due_at < now),
                func.min(ReviewItemRecord.created_at),
            )
            .where(ReviewItemRecord.status.in_(UNRESOLVED))
            .group_by(
                ReviewItemRecord.question_id,
                ReviewItemRecord.question_version,
                ReviewItemRecord.tier,
            )
            .order_by(
                ReviewItemRecord.question_id,
                ReviewItemRecord.question_version,
                ReviewItemRecord.tier,
            )
        )
        async with self._sessions() as session:
            result = await session.execute(query)
            rows: list[BacklogRow] = []
            for row in result.all():
                oldest = _aware(row[6])
                assert oldest is not None
                rows.append(
                    BacklogRow(
                        question_id=row[0],
                        question_version=int(row[1]),
                        tier=row[2],
                        available=int(row[3]),
                        claimed=int(row[4]),
                        overdue=int(row[5]),
                        oldest_created_at=oldest,
                    )
                )
            return rows

    async def stat_rows(
        self, *, question_id: str | None = None, since: datetime | None = None
    ) -> list[ReviewStatRow]:
        query = select(
            ReviewItemRecord.question_id,
            ReviewItemRecord.question_version,
            ReviewItemRecord.tier,
            ReviewItemRecord.status,
            ReviewItemRecord.created_at,
            ReviewItemRecord.due_at,
            ReviewItemRecord.claim_expires_at,
            ReviewItemRecord.resolved_at,
            ReviewItemRecord.verdict,
            ReviewItemRecord.agreed,
            ReviewItemRecord.answer_exposure,
        ).order_by(
            ReviewItemRecord.question_id, ReviewItemRecord.question_version, ReviewItemRecord.tier
        )
        if question_id is not None:
            query = query.where(ReviewItemRecord.question_id == question_id)
        if since is not None:
            query = query.where(ReviewItemRecord.created_at >= since)
        async with self._sessions() as session:
            result = await session.execute(query)
            rows: list[ReviewStatRow] = []
            for row in result.all():
                created, due, expires, resolved = (_aware(v) for v in row[4:8])
                assert created is not None
                assert due is not None
                rows.append(
                    ReviewStatRow(
                        question_id=row[0],
                        question_version=int(row[1]),
                        tier=row[2],
                        status=row[3],
                        created_at=created,
                        due_at=due,
                        claim_expires_at=expires,
                        resolved_at=resolved,
                        verdict=row[8],
                        agreed=row[9],
                        answer_exposure=row[10],
                    )
                )
            return rows

    async def unqueued(self, limit: int = 1000) -> list[DecisionRecord]:
        """Verify and human decisions with no review item and no outcome, oldest first.

        These were stored before the review queue existed; ``backfill`` enqueues them.
        """
        query = (
            select(DecisionRecord)
            .outerjoin(ReviewItemRecord, ReviewItemRecord.decision_id == DecisionRecord.id)
            .outerjoin(OutcomeRecord, OutcomeRecord.decision_id == DecisionRecord.id)
            .where(
                DecisionRecord.tier.in_(("verify", "human")),
                ReviewItemRecord.id.is_(None),
                OutcomeRecord.decision_id.is_(None),
            )
            .order_by(DecisionRecord.created_at, DecisionRecord.id)
            .limit(limit)
        )
        async with self._sessions() as session:
            result = await session.execute(query)
            return list(result.scalars().all())

    async def add_many(self, items: list[ReviewItemRecord]) -> int:
        """Insert items, skipping any whose decision was enqueued concurrently."""
        added = 0
        for item in items:
            async with self._sessions() as session:
                session.add(item)
                try:
                    await session.commit()
                except IntegrityError:  # pragma: no cover - needs a concurrent backfill
                    await session.rollback()
                    continue
                added += 1
        return added


def _unavailable(item: ReviewItemRecord) -> str:
    if item.status == "resolved":
        return f"review item {item.id} was already resolved by {item.resolved_by}"
    if item.status == "superseded":
        return f"review item {item.id} was superseded: {item.note or 'outcome recorded'}"
    expires = _aware(item.claim_expires_at)
    until = f" until {expires.isoformat()}" if expires else ""
    return f"review item {item.id} is claimed by {item.claimed_by}{until}"
