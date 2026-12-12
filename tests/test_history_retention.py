"""Retention for the calibrator registry and the drift check history.

Rejected fits and quiet drift checks pile up on every idle worker pass; retention deletes
the old ones and nothing that routed a decision, explains a routing change or is still
read by the next refit or check.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from typer.testing import CliRunner

from decision_gate.cli import DEFAULT_KEEP_LAST
from decision_gate.cli import app as cli
from decision_gate.db import make_engine, make_sessionmaker
from decision_gate.db.models import CalibratorRecord, DriftCheckRecord, RoutingRuleRecord
from decision_gate.db.repository import (
    CalibratorRepository,
    DriftCheckRepository,
    HistoryPrune,
)
from decision_gate.questions import QuestionCatalog
from decision_gate.routing import RoutingConfig, parse_routing
from decision_gate.worker import Retention, build_worker
from tests.conftest import EXAMPLES
from tests.test_refit import _insert, run

runner = CliRunner()
QUESTION = "refund.eligible"
NOW = datetime(2026, 12, 1, 12, tzinfo=UTC)


def _fit(version: int, status: str, age_days: float, question: str = QUESTION) -> CalibratorRecord:
    return CalibratorRecord(
        id=uuid.uuid4(),
        question_id=question,
        question_version=1,
        version=version,
        method="platt",
        params={"a": 1.0, "b": 0.0},
        status=status,
        reason=f"v{version}",
        train_count=0,
        holdout_count=0,
        evaluation={},
        created_at=NOW - timedelta(days=age_days),
    )


def _check(
    age_days: float,
    *,
    status: str = "ok",
    action: str = "none",
    alert: str | None = None,
    question: str = QUESTION,
) -> DriftCheckRecord:
    at = NOW - timedelta(days=age_days)
    return DriftCheckRecord(
        id=uuid.uuid4(),
        question_id=question,
        question_version=1,
        status=status,
        checked_at=at,
        window_start=at,
        window_end=at,
        reference_start=at,
        reference_end=at,
        policy={},
        signals=[],
        summary={},
        action=action,
        action_reason=f"{age_days} days old",
        alert=alert,
    )


def _rule(**kwargs: Any) -> RoutingRuleRecord:
    return RoutingRuleRecord(
        id=uuid.uuid4(),
        question_id=QUESTION,
        question_version=1,
        status="retired",
        policy_fingerprint="abc",
        policy={},
        labeled=0,
        eligible=0,
        reason="a rule",
        evaluation={},
        created_at=NOW,
        **kwargs,
    )


async def _with[T](database_url: str, work: Any) -> T:
    engine = make_engine(database_url)
    try:
        result: T = await work(make_sessionmaker(engine))
        return result
    finally:
        await engine.dispose()


def _prune_fits(database_url: str, **kwargs: Any) -> HistoryPrune:
    async def work(sessions: Any) -> HistoryPrune:
        return await CalibratorRepository(sessions).prune(QUESTION, 1, **kwargs)

    return run(_with(database_url, work))


def _prune_checks(database_url: str, **kwargs: Any) -> HistoryPrune:
    async def work(sessions: Any) -> HistoryPrune:
        return await DriftCheckRepository(sessions).prune(QUESTION, 1, **kwargs)

    return run(_with(database_url, work))


def _fits(database_url: str, question: str = QUESTION) -> list[CalibratorRecord]:
    async def work(sessions: Any) -> list[CalibratorRecord]:
        return await CalibratorRepository(sessions).find(question_id=question, limit=1000)

    return run(_with(database_url, work))


def _checks(database_url: str, question: str = QUESTION) -> list[DriftCheckRecord]:
    async def work(sessions: Any) -> list[DriftCheckRecord]:
        return await DriftCheckRepository(sessions).find(question_id=question, limit=1000)

    return run(_with(database_url, work))


# --- The calibrator registry -------------------------------------------------------------


@pytest.fixture
def fits(database_url: str) -> dict[str, CalibratorRecord]:
    """Seven fits of one question, newest (a rejected one) last; one is named by a rule."""
    records = {
        "retired": _fit(1, "retired", 300),  # routed decisions once: never pruned
        "rejected_200": _fit(2, "rejected", 200),
        "rejected_named": _fit(3, "rejected", 150),
        "candidate": _fit(4, "candidate", 140),  # an operator may still activate it
        "rejected_100": _fit(5, "rejected", 100),
        "active": _fit(6, "active", 90),
        "newest": _fit(7, "rejected", 60),  # versions continue from it
    }
    other = _fit(1, "rejected", 400, question="ticket.queue")  # out of scope
    run(_insert(database_url, [*records.values(), other]))
    run(_insert(database_url, [_rule(calibrator_id=records["rejected_named"].id)]))
    return records


class TestCalibratorRetention:
    def test_only_old_unreferenced_rejected_fits_go(
        self, database_url: str, fits: dict[str, CalibratorRecord]
    ) -> None:
        before = NOW - timedelta(days=30)

        dry = _prune_fits(database_url, before=before, dry_run=True)
        assert dry == HistoryPrune("calibrators", QUESTION, 1, 2, 2, 0, True)
        assert len(_fits(database_url)) == 7

        result = _prune_fits(database_url, before=before)
        assert result == HistoryPrune("calibrators", QUESTION, 1, 2, 2, 0, False)
        assert [f.version for f in _fits(database_url)] == [7, 6, 4, 3, 1]
        assert len(_fits(database_url, "ticket.queue")) == 1
        assert _prune_fits(database_url, before=before).deleted == 0

    def test_keep_last_and_age(self, database_url: str, fits: dict[str, CalibratorRecord]) -> None:
        # Rejected, newest first: v7 (60 days), v5 (100), v3 (150, named), v2 (200).
        kept = _prune_fits(database_url, before=NOW, keep_last=1)
        assert (kept.deleted, kept.kept_referenced, kept.kept_recent) == (2, 1, 1)
        young = _prune_fits(database_url, before=NOW - timedelta(days=365))
        assert young.deleted == 0

    def test_versions_continue_after_a_prune(
        self, database_url: str, fits: dict[str, CalibratorRecord]
    ) -> None:
        _prune_fits(database_url, before=NOW)

        async def work(sessions: Any) -> CalibratorRecord:
            return await CalibratorRepository(sessions).add(_fit(0, "rejected", 0))

        assert run(_with(database_url, work)).version == 8

    def test_keep_last_is_checked(self, database_url: str) -> None:
        with pytest.raises(ValueError, match="keep_last"):
            _prune_fits(database_url, before=NOW, keep_last=-1)

    def test_an_empty_registry(self, database_url: str) -> None:
        assert _prune_fits(database_url, before=NOW).deleted == 0


# --- Drift checks ------------------------------------------------------------------------


@pytest.fixture
def checks(database_url: str) -> dict[str, DriftCheckRecord]:
    records = {
        "quiet_200": _check(200),
        "insufficient_150": _check(150, status="insufficient"),
        "drift": _check(140, status="drift", action="tightened", alert="sent"),
        "recovered": _check(130, alert="unconfigured"),  # a recovery alert: history
        "skipped": _check(120, action="skipped"),
        "named": _check(110),
        "quiet_100": _check(100),
        "latest": _check(50),  # the next check compares itself with it
    }
    other = _check(400, question="ticket.queue")
    run(_insert(database_url, [*records.values(), other]))
    run(_insert(database_url, [_rule(drift_check_id=records["named"].id)]))
    return records


class TestDriftCheckRetention:
    def test_only_old_quiet_unreferenced_checks_go(
        self, database_url: str, checks: dict[str, DriftCheckRecord]
    ) -> None:
        before = NOW - timedelta(days=30)

        dry = _prune_checks(database_url, before=before, dry_run=True)
        assert dry == HistoryPrune("drift_checks", QUESTION, 1, 3, 2, 0, True)
        assert len(_checks(database_url)) == 8

        result = _prune_checks(database_url, before=before)
        assert (result.deleted, result.kept_referenced) == (3, 2)
        left = {c.action_reason for c in _checks(database_url)}
        assert left == {
            checks[name].action_reason
            for name in ("drift", "recovered", "skipped", "named", "latest")
        }
        assert len(_checks(database_url, "ticket.queue")) == 1

    def test_keep_last(self, database_url: str, checks: dict[str, DriftCheckRecord]) -> None:
        # Quiet, newest first: 50 (latest), 100, 110 (named), 150, 200.
        result = _prune_checks(database_url, before=NOW, keep_last=2)
        assert (result.deleted, result.kept_referenced, result.kept_recent) == (2, 1, 2)


# --- CLI and worker ----------------------------------------------------------------------


def test_cli(
    database_url: str, fits: dict[str, CalibratorRecord], checks: dict[str, DriftCheckRecord]
) -> None:
    options = ["-q", str(EXAMPLES / "questions.yaml"), "--url", database_url]

    result = runner.invoke(
        cli, ["calibrators", "prune", QUESTION, "--older-than-days", "0", "--dry-run", *options]
    )
    assert result.exit_code == 0, result.output
    # NOW is in the past, so everything is old; the default keep-last covers every fit.
    assert f"{QUESTION}@v1: would delete 0 rejected fits created before" in result.output
    assert f"4 among the newest {DEFAULT_KEEP_LAST})" in result.output

    result = runner.invoke(
        cli, ["calibrators", "prune", "--older-than-days", "0", "--keep-last", "0", *options]
    )
    assert result.exit_code == 0, result.output
    assert f"{QUESTION}@v1: deleted 2 rejected fits" in result.output
    assert "(kept 2 still referenced or newest, 0 among the newest 0)" in result.output
    # ticket.queue has one fit: the newest is kept.
    assert "ticket.queue@v1: deleted 0 rejected fits" in result.output

    result = runner.invoke(
        cli, ["drift", "prune", QUESTION, "--older-than-days", "0", "--keep-last", "0", *options]
    )
    assert result.exit_code == 0, result.output
    assert f"{QUESTION}@v1: deleted 3 quiet drift checks" in result.output
    assert len(_checks(database_url)) == 5

    result = runner.invoke(cli, ["drift", "prune", "nope", "--older-than-days", "1", *options])
    assert result.exit_code == 1
    assert "unknown question nope" in result.output


def test_a_worker_pass_prunes_every_history(
    database_url: str, example_catalog: QuestionCatalog
) -> None:
    run(_insert(database_url, [_fit(v, "rejected", 100 - v) for v in range(1, 5)]))
    run(_insert(database_url, [_check(60 + d) for d in range(5)]))
    routing: RoutingConfig = parse_routing({"questions": {QUESTION: {"max_error_rate": 0.1}}})

    async def go() -> Any:
        engine = make_engine(database_url)
        try:
            gate = build_worker(
                engine,
                example_catalog.questions,
                routing,
                retention=Retention(30, keep_last=1),
                clock=lambda: NOW,
            )
            return await gate.run_once()
        finally:
            await engine.dispose()

    report = run(go())

    assert report.errors == []
    step = {(s.step, s.question): s for s in report.steps}["retention", f"{QUESTION}@v1"]
    # Four rejected fits: v4 is the newest (and the newest kept), v1-v3 go. Five quiet
    # checks before this pass's own: the pass's check is now the newest, keep_last=1 keeps
    # it, and all five planted ones are old.
    assert step.pruned == {"routing_rules": 0, "calibrators": 3, "drift_checks": 5}
    assert (step.status, step.count) == ("pruned", 8)
    assert step.detail.startswith(
        "deleted 0 retired routing rules, 3 rejected fits and 5 quiet drift checks older than "
        "30 days"
    )
    assert json.loads(json.dumps(report.as_dict()))["steps"][-3]["pruned"]["calibrators"] == 3
