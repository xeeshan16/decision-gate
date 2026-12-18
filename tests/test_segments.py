"""Declared segments: the catalog, storage, backfill and reports."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import ValidationError
from typer.testing import CliRunner

from decision_gate.app import create_app
from decision_gate.backends import FakeBackend
from decision_gate.calibration import build_reports
from decision_gate.cli import app as cli
from decision_gate.config import Settings
from decision_gate.db.models import DecisionRecord, OutcomeRecord
from decision_gate.db.repository import LabeledRow
from decision_gate.drift_monitor import DriftMonitor
from decision_gate.questions import (
    OTHER_SEGMENT,
    PredicateQuestion,
    QuestionCatalog,
    SegmentBy,
)
from tests.test_drift import with_monitor
from tests.test_refit import BASE, _insert, run

Row = tuple[str | None, float, bool]

runner = CliRunner()
QID = "refund.eligible"
PLANS = SegmentBy(field="customer.plan", values=("free", "pro"))


@pytest.fixture
def question() -> PredicateQuestion:
    return PredicateQuestion(id=QID, prompt="Eligible?", segment_by=PLANS)


@pytest.fixture
def catalog(question: PredicateQuestion) -> QuestionCatalog:
    return QuestionCatalog(questions=(question,))


@pytest.fixture
def catalog_file(catalog: QuestionCatalog, tmp_path: Path) -> str:
    path = tmp_path / "questions.yaml"
    path.write_text(yaml.safe_dump(catalog.model_dump(mode="json", exclude_none=True)))
    return str(path)


def plan(name: str | None) -> dict[str, Any]:
    return {"customer": {"plan": name}}


def seed(
    database_url: str,
    rows: Sequence[Row],
    *,
    start: datetime = BASE,
    inputs: bool = True,
) -> None:
    """Labeled predicate decisions ``(segment, confidence, correct)``, one second apart."""
    decisions: list[Any] = []
    outcomes: list[Any] = []
    for i, (segment, confidence, correct) in enumerate(rows):
        decision_id = uuid.uuid4()
        moment = start + timedelta(seconds=i)
        decisions.append(
            DecisionRecord(
                id=decision_id,
                question_id=QID,
                question_version=1,
                input_sha256="0" * 64,
                input=plan(segment) if inputs else None,
                answer=True,
                confidence=confidence,
                probabilities={"true": confidence, "false": 1.0 - confidence},
                backend="fake",
                model_version="m",
                latency_ms=0.1,
                created_at=moment,
                segment=segment,
            )
        )
        outcomes.append(
            OutcomeRecord(
                decision_id=decision_id,
                outcome=correct,
                correct=correct,
                source="test",
                observed_at=moment,
            )
        )
    run(_insert(database_url, decisions))
    run(_insert(database_url, outcomes))


def traffic(
    n: int, accuracy: dict[str, float], *, seed: int = 0, confidence: float = 0.9
) -> list[Row]:
    """Segments in turn, all equally sure of themselves (up to a little spread) and right
    with the given probabilities."""
    rng = np.random.default_rng(seed)
    names = list(accuracy)
    return [
        (
            names[i % len(names)],
            float(confidence + 0.05 * (rng.random() - 0.5)),
            bool(rng.random() < accuracy[names[i % len(names)]]),
        )
        for i in range(n)
    ]


def rows_of(items: Sequence[Row]) -> list[LabeledRow]:
    return [
        LabeledRow(
            QID, 1, "fake", "m", c, ok, {"true": c, "false": 1 - c}, ok, True,
            BASE + timedelta(seconds=i), segment,
        )
        for i, (segment, c, ok) in enumerate(items)
    ]  # fmt: skip


# --- Declaring segments --------------------------------------------------------------------


class TestSegmentBy:
    @pytest.mark.parametrize(
        ("data", "segment"),
        [
            (plan("pro"), "pro"),
            (plan("enterprise"), OTHER_SEGMENT),
            (plan(None), OTHER_SEGMENT),
            ({"customer": {}}, OTHER_SEGMENT),
            ({"customer": "pro"}, OTHER_SEGMENT),
            ({}, OTHER_SEGMENT),
            ({"customer": {"plan": ["pro"]}}, OTHER_SEGMENT),
        ],
    )
    def test_only_declared_values_are_segments(self, data: dict[str, Any], segment: str) -> None:
        assert PLANS.segment_of(data) == segment

    def test_booleans_and_integers_match_by_their_text(self) -> None:
        opened = SegmentBy(field="opened", values=("true", "false"))
        assert [opened.segment_of({"opened": v}) for v in (True, False, 1)] == [
            "true",
            "false",
            OTHER_SEGMENT,
        ]
        level = SegmentBy(field="level", values=("1", "2"))
        assert [level.segment_of({"level": v}) for v in (1, "2", 1.0, True)] == [
            "1",
            "2",
            OTHER_SEGMENT,
            OTHER_SEGMENT,
        ]

    @pytest.mark.parametrize(
        ("raw", "message"),
        [
            ({"field": "a..b", "values": ["x"]}, "dotted path"),
            ({"field": "a", "values": []}, "at least 1"),
            ({"field": "a", "values": ["x", "x"]}, "unique"),
            ({"field": "a", "values": [" "]}, "1 to 64"),
            ({"field": "a", "values": ["x" * 65]}, "1 to 64"),
            ({"field": "a", "values": ["_other"]}, "reserved"),
        ],
    )
    def test_invalid(self, raw: dict[str, Any], message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            SegmentBy.model_validate(raw)

    def test_a_question_without_segments(self, predicate: PredicateQuestion) -> None:
        assert predicate.segment_of({"customer": {"plan": "pro"}}) is None

    def test_questions_check_lists_them(self, catalog_file: str) -> None:
        result = runner.invoke(cli, ["questions", "check", catalog_file])
        assert result.exit_code == 0, result.output
        assert "segments by customer.plan: free, pro" in result.output


# --- Storage, backfill and reports against a database ----------------------------------------


def client_for(database_url: str, catalog: QuestionCatalog) -> TestClient:
    settings = Settings(database_url=database_url, routing_cache_ttl_s=0)
    return TestClient(create_app(settings, catalog=catalog, backend=FakeBackend()))


class TestStorage:
    def test_decide_stores_and_returns_the_segment(
        self, database_url: str, catalog: QuestionCatalog
    ) -> None:
        with client_for(database_url, catalog) as client:
            for data, segment in ((plan("pro"), "pro"), ({"x": 1}, OTHER_SEGMENT)):
                body = client.post("/v1/decide", json={"question": QID, "input": data}).json()
                assert body["segment"] == segment
                stored = client.get(f"/v1/decisions/{body['id']}").json()
                assert stored["segment"] == segment

    def test_null_without_a_declaration(
        self, database_url: str, predicate: PredicateQuestion
    ) -> None:
        with client_for(database_url, QuestionCatalog(questions=(predicate,))) as client:
            body = client.post("/v1/decide", json={"question": QID, "input": plan("pro")}).json()
        assert body["segment"] is None

    def test_backfill(self, database_url: str, catalog_file: str) -> None:
        seed(database_url, [("pro", 0.9, True)] * 3 + [("gone", 0.9, True)] * 2)
        seed(database_url, [("free", 0.9, True)], inputs=False)
        seed(database_url, [(None, 0.9, True)] * 2, inputs=False)
        run(_clear_segments(database_url, keep="free"))
        command = ["segments", "backfill", "-q", catalog_file, "--url", database_url]
        first = runner.invoke(cli, command)
        assert first.exit_code == 0, first.output
        assert "refund.eligible@v1: 5 decision(s) given a segment, 2 left without" in first.output
        again = runner.invoke(cli, [*command[:2], QID, *command[2:]])
        assert "0 decision(s) given a segment, 2 left without" in again.output
        report = ["calibration", "report", "--by", "segment", "--show-bins", "--url", database_url]
        table = runner.invoke(cli, report).output
        counts = {
            line.split()[1]: int(line.split()[2])
            for line in table.splitlines()
            if line.startswith(f"{QID}@v1 ") and "reliability" not in line
        }
        assert counts == {"(none)": 2, "_other": 2, "free": 1, "pro": 3}
        assert f"{QID}@v1 (none): reliability" in table

    def test_backfill_reads_in_batches(self, sqlite_url: str, question: PredicateQuestion) -> None:
        seed(sqlite_url, [("pro", 0.9, True)] * 5 + [("free", 0.9, True)] * 4)
        run(_clear_segments(sqlite_url))

        async def work(monitor: DriftMonitor, *_: Any) -> Any:
            return await monitor._decisions.backfill_segments(QID, 1, question.segment_of, batch=2)

        result = with_monitor(sqlite_url, work)
        assert (result.filled, result.without_input) == (9, 0)

    def test_backfill_needs_a_declaration(self, sqlite_url: str) -> None:
        command = ["segments", "backfill", QID, "-q", "examples/questions.yaml"]
        result = runner.invoke(cli, [*command, "--url", sqlite_url])
        assert result.exit_code == 1
        assert "no segment_by is declared for refund.eligible" in result.output


async def _clear_segments(database_url: str, keep: str | None = None) -> None:
    """Make stored decisions look as if they predate the declaration."""
    from sqlalchemy import or_, update

    from decision_gate.db import make_engine, make_sessionmaker

    engine = make_engine(database_url)
    try:
        async with make_sessionmaker(engine)() as session:
            statement = update(DecisionRecord).values(segment=None)
            if keep is not None:
                statement = statement.where(
                    or_(DecisionRecord.segment != keep, DecisionRecord.segment.is_(None))
                )
            await session.execute(statement)
            await session.commit()
    finally:
        await engine.dispose()


def test_reports_split_by_segment(database_url: str, catalog: QuestionCatalog) -> None:
    seed(database_url, traffic(400, {"free": 0.5, "pro": 1.0}))
    with client_for(database_url, catalog) as client:
        body = client.get("/v1/calibration/metrics", params={"group_by": "segment"}).json()
    by = {r["segment"]: r for r in body["reports"]}
    assert set(by) == {"free", "pro"}
    assert by["pro"]["accuracy"] == 1.0
    assert by["free"]["overconfidence"] > 0.3
    assert [r.segment for r in build_reports(rows_of([("pro", 0.9, True)]))] == [None]
