"""Leaving labels given with the model's answer revealed out of fits and selection.

A reviewer who asked to see the model's answer before deciding a ``human`` item gives an
*assisted* label, which tends to agree with the model. These tests build labeled data
where the assisted labels say the model is right far more often than the blind ones do,
and check that ``exclude_revealed`` (a policy's ``revealed_labels: exclude``) takes them
out of threshold selection, refits, the worker, the drift monitor and the routing refresh,
that nothing changes while it is unset, and that reports can split labels by exposure.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import uuid
from collections.abc import Iterator
from datetime import timedelta
from typing import Any, ClassVar

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from typer.testing import CliRunner

from decision_gate.app import create_app
from decision_gate.assisted_labels import keep_labels, without_revealed
from decision_gate.backends import FakeBackend
from decision_gate.calibration import build_reports
from decision_gate.calibrators import PlattCalibrator, load_calibrator
from decision_gate.catalog import load_catalog
from decision_gate.cli import app as cli
from decision_gate.config import Settings
from decision_gate.db import make_engine, make_sessionmaker
from decision_gate.db.models import DecisionRecord, OutcomeRecord, ReviewItemRecord
from decision_gate.db.repository import CalibratorRepository, LabeledRow, OutcomeRepository
from decision_gate.questions import QuestionCatalog
from decision_gate.refit import RefitJob
from decision_gate.routing import RoutingConfig, RoutingConfigError, parse_routing
from decision_gate.selection import GateAnalyzer
from decision_gate.simulator.engine import SimulationConfig, default_routing, simulate
from decision_gate.simulator.report import analyze, render_markdown, render_text
from decision_gate.worker import MaintenanceWorker
from tests.conftest import EXAMPLES
from tests.test_drift import (
    CHECK_AT,
    CURRENT_START,
    broken_backend,
    prepare,
    signals,
)
from tests.test_drift import check as drift_check
from tests.test_drift import config as drift_config
from tests.test_drift import seed as drift_seed
from tests.test_refit import BASE, _insert, run
from tests.test_simulator import SMALL, small_routing

runner = CliRunner()
QUESTION = "refund.eligible"

# Blind labels: the model is right on 97% of its confident answers and 70% of the rest.
# Assisted labels: reviewers took the model's answer on every middling one.
HIGH, MID = 0.95, 0.75
N_HIGH, N_MID, N_REVEALED = 300, 200, 400


def layout() -> list[tuple[float, bool, str | None]]:
    """``(confidence, correct, exposure)`` per decision, interleaved in time."""
    rows: list[tuple[float, bool, str | None]] = []
    rows += [(HIGH, i % 100 < 97, None) for i in range(N_HIGH)]
    rows += [(MID, i % 10 < 7, "withheld" if i % 2 else "sent") for i in range(N_MID)]
    rows += [(MID, True, "revealed") for _ in range(N_REVEALED)]
    order = np.random.default_rng(0).permutation(len(rows))
    return [rows[i] for i in order]


def seed(
    database_url: str,
    rows: list[tuple[float, bool, str | None]],
    *,
    question: str = QUESTION,
    start: int = 0,
) -> None:
    """Predicate decisions with outcomes; an exposure adds the resolved human review."""
    decisions: list[Any] = []
    outcomes: list[Any] = []
    reviews: list[Any] = []
    for i, (confidence, correct, exposure) in enumerate(rows, start=start):
        decision_id = uuid.uuid4()
        at = BASE + timedelta(seconds=i)
        decisions.append(
            DecisionRecord(
                id=decision_id,
                question_id=question,
                question_version=1,
                input_sha256="0" * 64,
                input=None,
                answer=True,
                confidence=confidence,
                probabilities={"true": confidence, "false": 1 - confidence},
                backend="fake",
                model_version="m",
                latency_ms=0.1,
                created_at=at,
                tier="human" if exposure else "auto",
            )
        )
        outcomes.append(
            OutcomeRecord(
                decision_id=decision_id,
                outcome=correct,
                correct=correct,
                source="review" if exposure else "test",
                observed_at=at,
            )
        )
        if exposure is not None:
            reviews.append(review_item(decision_id, at, exposure))
    run(_insert(database_url, decisions))
    run(_insert(database_url, outcomes))
    if reviews:
        run(_insert(database_url, reviews))


def review_item(
    decision_id: uuid.UUID, at: Any, exposure: str, *, question: str = QUESTION
) -> ReviewItemRecord:
    return ReviewItemRecord(
        decision_id=decision_id,
        question_id=question,
        question_version=1,
        tier="human",
        status="resolved",
        created_at=at,
        due_at=at + timedelta(hours=1),
        resolved_by="ann",
        resolved_at=at,
        verdict="decided",
        answer_exposure=exposure,
        revealed_to=["ann"] if exposure == "revealed" else None,
    )


async def _with(database_url: str, work: Any) -> Any:
    engine = make_engine(database_url)
    try:
        sessions = make_sessionmaker(engine)
        outcomes, calibrators = OutcomeRepository(sessions), CalibratorRepository(sessions)
        return await work(outcomes, calibrators)
    finally:
        await engine.dispose()


def with_repos(database_url: str, work: Any) -> Any:
    return run(_with(database_url, work))


def row(exposure: str | None) -> LabeledRow:
    return LabeledRow("q", 1, "f", "m", 0.7, True, None, True, True, answer_exposure=exposure)


# --- Rows and the filter -----------------------------------------------------------------


def test_labeled_rows_carry_the_reviewer_exposure(database_url: str) -> None:
    seed(
        database_url,
        [(0.9, True, None), (0.8, True, "revealed"), (0.7, False, "withheld"), (0.6, True, "sent")],
    )
    rows = with_repos(database_url, lambda outcomes, _: outcomes.labeled_rows())
    assert [r.answer_exposure for r in rows] == [None, "revealed", "withheld", "sent"]
    # One row per decision: the review item is joined, not multiplied.
    assert [r.confidence for r in rows] == [0.9, 0.8, 0.7, 0.6]


def test_unresolved_reviews_have_no_exposure(database_url: str) -> None:
    seed(database_url, [(0.9, True, None)])

    async def work(outcomes: OutcomeRepository, _: Any) -> list[LabeledRow]:
        engine = make_engine(database_url)
        try:
            async with make_sessionmaker(engine)() as session:
                decision = (await session.execute(select(DecisionRecord))).scalar_one()
                item = review_item(decision.id, BASE, "revealed")
                item.status, item.answer_exposure = "superseded", None
                session.add(item)
                await session.commit()
        finally:
            await engine.dispose()
        return await outcomes.labeled_rows()

    [only] = with_repos(database_url, work)
    assert only.answer_exposure is None


def test_without_revealed_keeps_every_other_label_in_order() -> None:
    rows = [row(None), row("revealed"), row("withheld"), row("sent"), row("revealed")]
    kept, dropped = without_revealed(rows)
    assert [r.answer_exposure for r in kept] == [None, "withheld", "sent"]
    assert dropped == 2
    assert keep_labels(rows, revealed_labels=None) == (rows, 0, None)
    assert keep_labels(rows, revealed_labels="use") == (rows, 0, None)
    assert keep_labels(rows, revealed_labels="exclude") == (kept, 2, None)


# --- The policy --------------------------------------------------------------------------


class TestPolicy:
    BASE_POLICY: ClassVar[dict[str, Any]] = {"max_error_rate": 0.1}

    def policy(self, **extra: Any) -> Any:
        config = parse_routing({"questions": {QUESTION: {**self.BASE_POLICY, **extra}}})
        return config.policy_for(QUESTION)

    def test_unset_keeps_the_fingerprint(self) -> None:
        unset = self.policy()
        assert "revealed_labels" not in unset.stored()
        assert not unset.exclude_revealed
        assert self.policy(revealed_labels="exclude").fingerprint() != unset.fingerprint()
        assert self.policy(revealed_labels="exclude").exclude_revealed
        assert not self.policy(revealed_labels="use").exclude_revealed

    def test_unknown_values_are_refused(self) -> None:
        with pytest.raises(RoutingConfigError):
            parse_routing({"questions": {QUESTION: {**self.BASE_POLICY, "revealed_labels": "x"}}})

    def test_the_example_file_parses_with_it(self) -> None:
        config = parse_routing(
            {
                "defaults": {"revealed_labels": "exclude"},
                "questions": {QUESTION: self.BASE_POLICY},
            }
        )
        policy = config.policy_for(QUESTION)
        assert policy is not None
        assert policy.exclude_revealed


# --- Threshold selection -----------------------------------------------------------------


def thresholds(database_url: str, **options: Any) -> Any:
    async def work(outcomes: OutcomeRepository, calibrators: CalibratorRepository) -> Any:
        question = load_catalog(EXAMPLES / "questions.yaml").get(QUESTION)
        return await GateAnalyzer(outcomes, calibrators).thresholds(
            question, target_precision=0.9, holdout=0.0, use_calibrator=False, **options
        )

    return with_repos(database_url, work)


def test_assisted_labels_lower_the_threshold_until_excluded(database_url: str) -> None:
    seed(database_url, layout())
    used = thresholds(database_url)
    excluded = thresholds(database_url, revealed_labels="exclude")

    # Counting the assisted labels, middling answers look 92% right, so they automate.
    assert used.selection.threshold == pytest.approx(MID)
    assert used.basis.excluded_revealed == 0
    assert used.basis.selection_count == N_HIGH + N_MID + N_REVEALED
    # On blind labels they are 70% right: only the confident answers clear the budget.
    assert excluded.selection.threshold == pytest.approx(HIGH)
    assert excluded.basis.excluded_revealed == N_REVEALED
    assert excluded.basis.selection_count == N_HIGH + N_MID
    assert excluded.basis.labeled == used.basis.labeled == N_HIGH + N_MID + N_REVEALED


def test_conformal_sets_leave_them_out_too(database_url: str) -> None:
    seed(database_url, layout())

    async def work(outcomes: OutcomeRepository, calibrators: CalibratorRepository) -> Any:
        question = load_catalog(EXAMPLES / "questions.yaml").get(QUESTION)
        return await GateAnalyzer(outcomes, calibrators).conformal(
            question, alpha=0.1, holdout=0.0, use_calibrator=False, revealed_labels="exclude"
        )

    report = with_repos(database_url, work)
    assert report.basis.excluded_revealed == N_REVEALED
    assert report.basis.selection_count == N_HIGH + N_MID


# --- Refits ------------------------------------------------------------------------------


def refit(database_url: str, **options: Any) -> Any:
    async def work(outcomes: OutcomeRepository, calibrators: CalibratorRepository) -> Any:
        return await RefitJob(outcomes, calibrators).refit(
            QUESTION, 1, method="platt", min_count=50, **options
        )

    return with_repos(database_url, work)


def calibrated_at(record: Any, confidence: float) -> float:
    calibrator = load_calibrator(record.method, record.params)
    assert isinstance(calibrator, PlattCalibrator)
    return float(calibrator.transform(np.array([confidence]))[0])


def test_a_refit_without_assisted_labels_is_not_fooled_by_them(database_url: str) -> None:
    seed(database_url, layout())
    used = refit(database_url, activate=False)
    excluded = refit(database_url, activate=False, revealed_labels="exclude")

    assert (used.labeled, used.revealed_excluded) == (N_HIGH + N_MID + N_REVEALED, 0)
    assert (excluded.labeled, excluded.revealed_excluded) == (N_HIGH + N_MID, N_REVEALED)
    # Assisted labels say a middling answer is right 90% of the time; blind ones say 70%.
    assert calibrated_at(used.record, MID) > 0.85
    assert calibrated_at(excluded.record, MID) < 0.75
    assert "revealed_excluded" not in used.record.evaluation
    assert excluded.record.evaluation["revealed_excluded"] == N_REVEALED
    assert "exclude_revealed" not in used.record.evaluation["inputs"]
    assert excluded.record.evaluation["inputs"]["exclude_revealed"] is True
    assert excluded.record.train_count + excluded.record.holdout_count == N_HIGH + N_MID


def test_the_setting_is_part_of_what_makes_a_refit_unchanged(database_url: str) -> None:
    # Blind labels only: excluding changes no row, but the option still counts.
    seed(database_url, [(c, ok, e) for c, ok, e in layout() if e != "revealed"])
    assert refit(database_url).outcome in ("activated", "rejected")
    assert refit(database_url).outcome == "unchanged"
    assert refit(database_url, revealed_labels="exclude").outcome != "unchanged"
    assert refit(database_url, revealed_labels="exclude").outcome == "unchanged"


def test_too_few_labels_says_how_many_were_left_out(database_url: str) -> None:
    seed(database_url, [(0.8, True, "revealed")] * 60 + [(0.8, True, None)] * 10)
    result = refit(database_url, revealed_labels="exclude")
    assert result.outcome == "skipped"
    assert result.reason == (
        "10 labeled decisions (60 with the model's answer revealed left out), fewer than "
        "min_count=50"
    )
    assert result.revealed_excluded == 60


def test_the_worker_passes_the_policy_on() -> None:
    catalog = load_catalog(EXAMPLES / "questions.yaml")
    calls: dict[str, dict[str, Any]] = {}

    class _Refit:
        async def refit(self, question_id: str, version: int, **options: Any) -> Any:
            calls[question_id] = options

            class _Result:
                outcome = "skipped"
                reason = "no labels"

            return _Result()

    routing = parse_routing(
        {
            "questions": {
                QUESTION: {"max_error_rate": 0.1, "revealed_labels": "exclude"},
                "ticket.queue": {"max_error_rate": 0.1},
            }
        }
    )
    worker = MaintenanceWorker(
        catalog.questions,
        routing,
        refit=_Refit(),  # type: ignore[arg-type]
        refresher=None,  # type: ignore[arg-type]
        monitor=None,  # type: ignore[arg-type]
    )
    for question in catalog.questions:
        run(worker._do_refit(question))
    assert calls[QUESTION]["revealed_labels"] == "exclude"
    assert "revealed_labels" not in calls["ticket.queue"]
    assert "revealed_labels" not in calls["ticket.handling_minutes"]


# --- The routing refresh and the drift monitor -------------------------------------------


def routing_for(revealed_labels: str | None) -> RoutingConfig:
    policy: dict[str, Any] = {
        "max_error_rate": 0.1,
        "min_labeled": 100,
        "require_calibrator": False,
        "confidence": 0.95,
    }
    if revealed_labels is not None:
        policy["revealed_labels"] = revealed_labels
    return parse_routing({"questions": {QUESTION: policy}})


@pytest.fixture
def make_client(database_url: str, example_catalog: QuestionCatalog) -> Iterator[Any]:
    clients: list[TestClient] = []

    def build(routing: RoutingConfig) -> TestClient:
        settings = Settings(database_url=database_url, routing_cache_ttl_s=0.0)
        client = TestClient(
            create_app(settings, catalog=example_catalog, backend=FakeBackend(), routing=routing)
        )
        client.__enter__()
        clients.append(client)
        return client

    yield build
    for client in clients:
        client.__exit__(None, None, None)


def refresh(client: TestClient) -> dict[str, Any]:
    response = client.post("/v1/routing/refresh", json={"question": QUESTION})
    assert response.status_code == 200, response.text
    [rule] = response.json()["rules"]
    return dict(rule)


def test_the_routing_refresh_follows_the_policy(database_url: str, make_client: Any) -> None:
    seed(database_url, layout())
    used = refresh(make_client(routing_for(None)))
    excluded = refresh(make_client(routing_for("exclude")))

    assert used["auto_threshold"] == pytest.approx(MID)
    assert excluded["auto_threshold"] == pytest.approx(HIGH)
    assert excluded["eligible"] == N_HIGH + N_MID
    assert "labels given with the model's answer revealed left out" in excluded["reason"]
    assert "revealed" not in used["reason"]


def mark_revealed(database_url: str, since_seconds: int) -> int:
    """Turn every labeled decision from ``BASE + since_seconds`` on into an assisted label
    that agrees with the model."""

    async def work() -> int:
        engine = make_engine(database_url)
        try:
            async with make_sessionmaker(engine)() as session:
                query = select(DecisionRecord, OutcomeRecord).join(
                    OutcomeRecord, OutcomeRecord.decision_id == DecisionRecord.id
                )
                query = query.where(
                    DecisionRecord.created_at >= BASE + timedelta(seconds=since_seconds)
                )
                pairs = (await session.execute(query)).all()
                for decision, outcome in pairs:
                    outcome.outcome, outcome.correct = decision.answer, True
                    session.add(review_item(decision.id, decision.created_at, "revealed"))
                await session.commit()
                return len(pairs)
        finally:
            await engine.dispose()

    return asyncio.run(work())


def test_drift_checks_leave_out_assisted_labels(
    database_url: str, example_catalog: QuestionCatalog
) -> None:
    # Every label in the current window comes from a reviewer who took the model's answer.
    plain = drift_config()
    policy = plain.policy_for(QUESTION)
    assert policy is not None
    excluding = RoutingConfig(
        questions={QUESTION: policy.model_copy(update={"revealed_labels": "exclude"})},
        drift=plain.drift,
    )
    prepare(database_url, example_catalog, plain)
    drift_seed(database_url, example_catalog, 3000, start=CURRENT_START, backend=broken_backend())
    assert mark_revealed(database_url, CURRENT_START) == 3000

    counted = signals(drift_check(database_url, example_catalog, at=CHECK_AT, routing=plain))
    left_out = signals(drift_check(database_url, example_catalog, at=CHECK_AT, routing=excluding))
    label_checks = ("label_psi", "ece", "auto_error")
    # Counted, the window's labels are judged (and say nothing of the break); left out,
    # there are none to judge by, and only the scores are compared.
    assert all(counted[name] != "insufficient" for name in label_checks), counted
    assert all(left_out[name] == "insufficient" for name in label_checks), left_out
    assert left_out["score_psi"] == counted["score_psi"]


# --- Reports, API and CLI ----------------------------------------------------------------


def test_calibration_reports_split_by_exposure() -> None:
    rows = [row(None), row("revealed"), row("revealed"), row("withheld")]
    reports = build_reports(rows, group_by=["exposure"])
    assert [(r.exposure, r.metrics.count) for r in reports] == [
        ("", 1),
        ("revealed", 2),
        ("withheld", 1),
    ]
    assert build_reports(rows)[0].exposure is None


def test_api_and_cli(database_url: str, make_client: Any) -> None:
    seed(database_url, layout())
    client = make_client(routing_for(None))

    metrics = client.get("/v1/calibration/metrics", params={"group_by": "exposure"}).json()
    by_exposure = {r["exposure"]: r for r in metrics["reports"]}
    assert set(by_exposure) == {"", "revealed", "sent", "withheld"}
    assert by_exposure["revealed"]["accuracy"] == 1.0
    assert by_exposure["revealed"]["count"] == N_REVEALED
    plain = client.get("/v1/calibration/metrics").json()["reports"][0]
    assert plain["exposure"] is None

    selected = client.post(
        "/v1/thresholds/select",
        json={
            "question": QUESTION,
            "target_precision": 0.9,
            "holdout": 0,
            "use_calibrator": False,
            "exclude_revealed": True,
        },
    )
    assert selected.status_code == 200, selected.text
    assert selected.json()["basis"]["excluded_revealed"] == N_REVEALED
    assert selected.json()["threshold"] == pytest.approx(HIGH)

    refitted = client.post(
        "/v1/calibrators/refit",
        json={"question": QUESTION, "method": "platt", "exclude_revealed": True},
    )
    assert refitted.status_code == 200, refitted.text
    body = refitted.json()
    assert (body["labeled"], body["revealed_excluded"]) == (N_HIGH + N_MID, N_REVEALED)

    env = {
        "DGATE_DATABASE_URL": database_url,
        "DGATE_QUESTIONS_FILE": str(EXAMPLES / "questions.yaml"),
    }
    report = runner.invoke(cli, ["calibration", "report", "--by", "exposure"], env=env)
    assert report.exit_code == 0, report.output
    assert "(no review)" in report.output
    assert "revealed" in report.output

    select_cli = runner.invoke(
        cli,
        [
            "thresholds",
            "select",
            QUESTION,
            "--target-precision",
            "0.9",
            "--holdout",
            "0",
            "--raw",
            "--exclude-revealed",
        ],
        env=env,
    )
    assert select_cli.exit_code == 0, select_cli.output
    assert f"{N_REVEALED} left out (answer revealed to the reviewer)" in select_cli.output

    refit_cli = runner.invoke(
        cli,
        ["calibrators", "refit", QUESTION, "--method", "platt", "--exclude-revealed", "--force"],
        env=env,
    )
    assert refit_cli.exit_code == 0, refit_cli.output
    assert f"({N_REVEALED} labels left out: answer revealed)" in refit_cli.output

    as_json = runner.invoke(
        cli,
        ["calibrators", "refit", QUESTION, "--exclude-revealed", "--json"],
        env=env,
    )
    assert as_json.exit_code == 0, as_json.output
    [result] = json.loads(as_json.output)["results"]
    assert result["revealed_excluded"] == N_REVEALED


def test_routing_check_describes_the_setting(tmp_path: Any) -> None:
    path = tmp_path / "routing.yaml"
    path.write_text(
        "questions:\n  refund.eligible:\n    max_error_rate: 0.1\n    revealed_labels: exclude\n"
    )
    result = runner.invoke(
        cli,
        [
            "routing",
            "check",
            str(path),
            "--questions",
            str(EXAMPLES / "questions.yaml"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "labels given with the answer revealed left out" in result.output


# --- The simulator -----------------------------------------------------------------------


def test_simulated_reviewers_reveal_and_anchor() -> None:
    config = dataclasses.replace(
        SMALL,
        per_day=40,
        history_days=2,
        steady_days=1,
        drift_days=0,
        reveal_rate=0.5,
        anchoring=1.0,
    )
    result = asyncio.run(simulate(config, small_routing()))
    for run_ in result.runs.values():
        history = [t for t in run_.traces if t.day < config.history_days]
        revealed = [t for t in history if t.labeled_by == "revealed"]
        assert 0 < len(revealed) < len(history)
        # verify items show the answer to be confirmed; only human items reveal it.
        assert {t.tier for t in run_.traces if t.labeled_by == "revealed"} == {"human"}
    report = analyze(result)
    assert report["config"]["reveal_rate"] == 0.5
    assert report["config"]["anchoring"] == 1.0
    history_phase = report["questions"][0]["phases"]["history"]
    assert 0 < history_phase["revealed"] <= history_phase["reviewed"]
    text = render_text(report)
    assert "reveal the model's answer on 50% of human items and then take it 100%" in text
    assert "reveal the model's answer on 50%" in render_markdown(report)


def test_reviewers_who_never_reveal_leave_the_run_unchanged() -> None:
    plain = asyncio.run(simulate(dataclasses.replace(SMALL, drift_days=0), small_routing()))
    report = analyze(plain)
    assert "reveal_rate" not in report["config"]
    assert all("revealed" not in p for q in report["questions"] for p in q["phases"].values())
    assert "reveal the model's answer" not in render_text(report)


@pytest.mark.parametrize(
    ("field", "value"), [("reveal_rate", 1.5), ("reveal_rate", -0.1), ("anchoring", 2.0)]
)
def test_simulation_config_checks_the_rates(field: str, value: float) -> None:
    options: dict[str, Any] = {field: value}
    with pytest.raises(ValueError, match=f"{field} must be within"):
        SimulationConfig(**options)


def test_default_routing_can_exclude_revealed_labels() -> None:
    policy = default_routing(revealed_labels="exclude").policy_for(QUESTION)
    assert policy is not None
    assert policy.exclude_revealed
    both = default_routing(segments=True, revealed_labels="exclude").policy_for(QUESTION)
    assert both is not None
    assert both.exclude_revealed
    assert both.min_segment_labeled is not None
    plain = default_routing().policy_for(QUESTION)
    assert plain is not None
    assert not plain.exclude_revealed


def test_simulate_cli_flags(tmp_path: Any) -> None:
    out = tmp_path / "report.json"
    result = runner.invoke(
        cli,
        [
            "simulate",
            "run",
            "--quiet",
            "-d",
            "refund",
            "-n",
            "30",
            "--history-days",
            "2",
            "--steady-days",
            "1",
            "--drift-days",
            "0",
            "--reveal-rate",
            "0.4",
            "--anchoring",
            "0.5",
            "--exclude-revealed",
            "--json",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text())
    assert report["config"]["reveal_rate"] == 0.4
    assert "reveal the model's answer on 40%" in result.output
