"""The routing rule history: refreshes that change nothing store nothing, and retention."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from typer.testing import CliRunner

from decision_gate.cli import DEFAULT_KEEP_LAST
from decision_gate.cli import app as cli
from decision_gate.db import make_engine, make_sessionmaker, repository
from decision_gate.db.models import DriftCheckRecord, RoutingRuleRecord
from decision_gate.db.repository import HistoryPrune, RoutingRuleRepository
from decision_gate.questions import QuestionCatalog
from decision_gate.routing import RoutingConfig, same_rule
from decision_gate.worker import Retention
from tests.conftest import EXAMPLES
from tests.test_refit import _insert, run, seed_fake
from tests.test_routing import make_client, routing  # noqa: F401 - the fixture
from tests.test_selection import refit

runner = CliRunner()
QUESTION = "refund.eligible"
NOW = datetime(2026, 12, 1, 12, tzinfo=UTC)


def _rules(database_url: str, **kwargs: Any) -> list[RoutingRuleRecord]:
    async def go() -> list[RoutingRuleRecord]:
        engine = make_engine(database_url)
        try:
            return await RoutingRuleRepository(make_sessionmaker(engine)).find(limit=1000, **kwargs)
        finally:
            await engine.dispose()

    return run(go())


def _prune(database_url: str, **kwargs: Any) -> HistoryPrune:
    async def go() -> HistoryPrune:
        engine = make_engine(database_url)
        try:
            repo = RoutingRuleRepository(make_sessionmaker(engine))
            return await repo.prune(QUESTION, 1, **kwargs)
        finally:
            await engine.dispose()

    return run(go())


# --- Refreshes that change nothing -------------------------------------------------------


class TestUnchangedRefresh:
    def test_a_refresh_without_new_labels_keeps_the_active_rule(
        self,
        database_url: str,
        example_catalog: QuestionCatalog,
        routing: RoutingConfig,  # noqa: F811
    ) -> None:
        seed_fake(database_url, example_catalog, QUESTION, 1500)
        refit(database_url, QUESTION)
        with make_client(database_url, example_catalog, routing) as client:
            first = client.post("/v1/routing/refresh", json={"question": QUESTION}).json()
            assert first["unchanged"] == []
            [rule] = first["rules"]

            again = client.post("/v1/routing/refresh", json={"question": QUESTION}).json()
            assert again["unchanged"] == [f"{QUESTION}@v1"]
            assert again["rules"][0]["id"] == rule["id"]
            assert again["rules"][0]["status"] == "active"
            assert len(_rules(database_url, question_id=QUESTION)) == 1

            # New labels change what the selection saw, so the refresh is stored.
            seed_fake(database_url, example_catalog, QUESTION, 200, start=1500)
            later = client.post("/v1/routing/refresh", json={"question": QUESTION}).json()
            assert later["unchanged"] == []
            assert later["rules"][0]["id"] != rule["id"]
            assert later["rules"][0]["labeled"] == 1700
            history = _rules(database_url, question_id=QUESTION)
            assert [r.status for r in history] == ["active", "retired"]

    def test_same_rule_compares_content_not_identity(self) -> None:
        def rule(**changes: Any) -> RoutingRuleRecord:
            fields: dict[str, Any] = {
                "id": uuid.uuid4(),
                "question_id": QUESTION,
                "question_version": 1,
                "status": "active",
                "policy_fingerprint": "abc",
                "policy": {"max_error_rate": 0.1, "confidence": 0.95},
                "calibrator_id": uuid.UUID(int=1),
                "auto_threshold": 0.9,
                "verify_threshold": 0.7,
                "conformal": None,
                "labeled": 10,
                "eligible": 10,
                "reason": "selected",
                "evaluation": {"auto": {"threshold": 0.9, "points": [[0.9, 1]]}},
                "drift_check_id": None,
                "created_at": NOW,
            }
            fields.update(changes)
            return RoutingRuleRecord(**fields)

        base = rule()
        # Another id, status and time, and JSON as the database returns it (lists, any
        # key order), are the same rule.
        assert same_rule(
            base,
            rule(
                status="retired",
                created_at=NOW + timedelta(hours=1),
                policy={"confidence": 0.95, "max_error_rate": 0.1},
                evaluation={"auto": {"points": [[0.9, 1]], "threshold": 0.9}},
            ),
        )
        changes: list[dict[str, Any]] = [
            {"auto_threshold": 0.91},
            {"verify_threshold": None},
            {"labeled": 11},
            {"calibrator_id": uuid.UUID(int=2)},
            {"policy_fingerprint": "def"},
            {"drift_check_id": uuid.UUID(int=3)},
            {"reason": "selected again"},
            {"evaluation": {}},
            {"conformal": {"labels": ["false", "true"]}},
        ]
        for changed in changes:
            assert not same_rule(base, rule(**changed)), changed

    def test_cli_says_when_nothing_was_stored(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, QUESTION, 1500)
        refit(database_url, QUESTION)
        args = [
            "routing",
            "refresh",
            QUESTION,
            "-r",
            str(EXAMPLES / "routing.yaml"),
            "-q",
            str(EXAMPLES / "questions.yaml"),
            "--url",
            database_url,
        ]
        first = runner.invoke(cli, args)
        assert first.exit_code == 0, first.output
        assert "unchanged" not in first.output
        again = runner.invoke(cli, args)
        assert again.exit_code == 0, again.output
        [rule] = _rules(database_url, question_id=QUESTION)
        assert f"unchanged: the active rule {rule.id} already says this" in again.output


# --- Retention ---------------------------------------------------------------------------


def _rule(age_days: float, status: str = "retired") -> RoutingRuleRecord:
    return RoutingRuleRecord(
        id=uuid.uuid4(),
        question_id=QUESTION,
        question_version=1,
        status=status,
        policy_fingerprint="abc",
        policy={},
        labeled=0,
        eligible=0,
        reason=f"{age_days} days old",
        evaluation={},
        created_at=NOW - timedelta(days=age_days),
    )


def _check(*, rule_id: uuid.UUID | None, previous_rule_id: uuid.UUID | None) -> DriftCheckRecord:
    return DriftCheckRecord(
        id=uuid.uuid4(),
        question_id=QUESTION,
        question_version=1,
        status="drift",
        checked_at=NOW,
        window_start=NOW,
        window_end=NOW,
        reference_start=NOW,
        reference_end=NOW,
        policy={},
        signals=[],
        summary={},
        action="tightened",
        action_reason="",
        previous_rule_id=previous_rule_id,
        rule_id=rule_id,
    )


@pytest.fixture
def history(database_url: str) -> dict[str, RoutingRuleRecord]:
    """An active rule, six retired ones aged 1-200 days, and drift checks naming two."""
    rules = {
        "active": _rule(300, status="active"),  # old, but active: never pruned
        "recent": _rule(1),
        "young": _rule(10),
        "named_installed": _rule(100),
        "named_replaced": _rule(110),
        "old": _rule(150),
        "oldest": _rule(200),
    }
    other = _rule(500)
    other.question_id = "ticket.queue"  # another question: out of scope
    checks = [
        _check(rule_id=rules["named_installed"].id, previous_rule_id=None),
        _check(rule_id=None, previous_rule_id=rules["named_replaced"].id),
    ]
    run(_insert(database_url, [*rules.values(), other]))
    run(_insert(database_url, checks))
    return rules


class TestRetention:
    def test_prune_deletes_only_unreferenced_old_retired_rules(
        self, database_url: str, history: dict[str, RoutingRuleRecord]
    ) -> None:
        before = NOW - timedelta(days=30)

        dry = _prune(database_url, before=before, dry_run=True)
        assert (dry.deleted, dry.kept_referenced, dry.kept_recent, dry.dry_run) == (2, 2, 0, True)
        assert len(_rules(database_url, question_id=QUESTION)) == 7

        result = _prune(database_url, before=before)
        assert result == HistoryPrune("routing_rules", QUESTION, 1, 2, 2, 0, False)
        assert result.question_key == f"{QUESTION}@v1"
        left = {r.reason for r in _rules(database_url, question_id=QUESTION)}
        assert left == {
            history[name].reason
            for name in ("active", "recent", "young", "named_installed", "named_replaced")
        }
        assert len(_rules(database_url, question_id="ticket.queue")) == 1

        # Nothing left to delete: a second run is a no-op.
        assert _prune(database_url, before=before).deleted == 0

    def test_keep_last_protects_the_newest_retired_rules(
        self, database_url: str, history: dict[str, RoutingRuleRecord]
    ) -> None:
        # Everything is older than "now + 1 day"; the 3 newest retired rules stay anyway.
        result = _prune(database_url, before=NOW + timedelta(days=1), keep_last=3)
        assert (result.deleted, result.kept_referenced, result.kept_recent) == (2, 1, 3)
        left = {r.reason for r in _rules(database_url, question_id=QUESTION)}
        assert history["old"].reason not in left
        assert history["oldest"].reason not in left
        assert history["named_replaced"].reason in left

    def test_a_naive_cutoff_is_utc_and_keep_last_is_checked(
        self, database_url: str, history: dict[str, RoutingRuleRecord]
    ) -> None:
        naive = (NOW - timedelta(days=120)).replace(tzinfo=None)
        assert _prune(database_url, before=naive, dry_run=True).deleted == 2
        with pytest.raises(ValueError, match="keep_last"):
            _prune(database_url, before=NOW, keep_last=-1)

    def test_prune_deletes_in_chunks(
        self, database_url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(repository, "PRUNE_CHUNK", 2)
        run(_insert(database_url, [_rule(100 + i) for i in range(5)]))
        assert _prune(database_url, before=NOW).deleted == 5
        assert _rules(database_url) == []

    def test_cli(self, database_url: str, history: dict[str, RoutingRuleRecord]) -> None:
        # The CLI measures age from the real clock; NOW is in the past, so every rule here
        # is at least a few days old. A cutoff of 0 days makes all of them old enough.
        base = ["routing", "prune", "-q", str(EXAMPLES / "questions.yaml"), "--url", database_url]
        result = runner.invoke(cli, [*base, QUESTION, "--older-than-days", "0", "--dry-run"])
        assert result.exit_code == 0, result.output
        assert f"{QUESTION}@v1: would delete 0 retired rules created before" in result.output
        assert (
            f"(kept 0 still referenced or newest, 6 among the newest {DEFAULT_KEEP_LAST})"
            in result.output
        )

        result = runner.invoke(
            cli, [*base, QUESTION, "--older-than-days", "0", "--keep-last", "0", "--dry-run"]
        )
        assert result.exit_code == 0, result.output
        assert f"{QUESTION}@v1: would delete 4 retired rules" in result.output
        assert "(kept 2 still referenced or newest, 0 among the newest 0)" in result.output
        assert len(_rules(database_url, question_id=QUESTION)) == 7

        result = runner.invoke(cli, [*base, "--older-than-days", "0", "--keep-last", "0"])
        assert result.exit_code == 0, result.output
        assert result.output.count("@v1:") == 3
        assert f"{QUESTION}@v1: deleted 4 retired rules" in result.output
        assert "ticket.queue@v1: deleted 1 retired rules" in result.output
        assert len(_rules(database_url)) == 3

        result = runner.invoke(cli, [*base, "nope", "--older-than-days", "1"])
        assert result.exit_code == 1
        assert "unknown question nope" in result.output

    def test_retention_options_are_validated(self) -> None:
        assert Retention(30).keep_last == DEFAULT_KEEP_LAST
        with pytest.raises(ValueError, match="positive number of days"):
            Retention(0)
        with pytest.raises(ValueError, match="keep_last"):
            Retention(30, keep_last=-1)
