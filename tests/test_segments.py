"""Declared segments: the catalog, storage and backfill, per-segment calibration, the routing
gate, drift checks and the simulator."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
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
from decision_gate.calibrators import (
    SEGMENT_MIN_TRAIN,
    CalibrationData,
    CalibrationError,
    IsotonicCalibrator,
    PlattCalibrator,
    SegmentCorrection,
    SegmentedCalibrator,
    TemperatureScaler,
    correctable_segments,
    fit_calibrator,
    fit_correction,
    load_calibrator,
)
from decision_gate.cli import app as cli
from decision_gate.config import Settings
from decision_gate.db.models import DecisionRecord, OutcomeRecord, RoutingRuleRecord
from decision_gate.db.repository import LabeledRow
from decision_gate.drift_monitor import DriftMonitor
from decision_gate.questions import (
    OTHER_SEGMENT,
    PredicateQuestion,
    QuestionCatalog,
    SegmentBy,
)
from decision_gate.refit import calibration_data, candidate_methods, keeps_order, labels_digest
from decision_gate.routing import RoutingConfig, RoutingPolicy, automated_segments, parse_routing
from decision_gate.selection import (
    NO_SEGMENT,
    SelectionError,
    reuses_training_data,
    segment_evidence,
)
from decision_gate.simulator.engine import SimulationConfig, default_routing, simulate
from decision_gate.simulator.report import analyze, render_markdown, render_text
from tests.test_drift import with_monitor
from tests.test_refit import BASE, _insert, run
from tests.test_selection import analyze as with_analyzer
from tests.test_selection import insert_calibrator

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


def data_of(items: Sequence[Row]) -> CalibrationData:
    return calibration_data(rows_of(items))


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


# --- The calibrator ------------------------------------------------------------------------


class TestCorrections:
    def test_recovers_a_known_correction_from_many_labels(self) -> None:
        rng = np.random.default_rng(3)
        pooled = rng.uniform(0.55, 0.99, 40_000)
        z = 0.8 * np.log(pooled / (1 - pooled)) - 0.7
        correct = (rng.random(pooled.size) < 1 / (1 + np.exp(-z))).astype(np.float64)
        fitted = fit_correction(pooled, correct)
        assert fitted.slope == pytest.approx(0.8, abs=0.04)
        assert fitted.shift == pytest.approx(-0.7, abs=0.08)
        assert fitted.count == 40_000

    def test_is_at_a_minimum_of_the_penalised_loss(self) -> None:
        pooled = np.array([0.6, 0.7, 0.8, 0.9, 0.95] * 8)
        correct = np.array([1.0, 0.0, 1.0, 0.0, 1.0] * 8)
        c = fit_correction(pooled, correct)
        x = np.log(pooled / (1 - pooled))
        residual = 1 / (1 + np.exp(-(c.slope * x + c.shift))) - correct
        # Gradient of the cross-entropy plus the prior (sd 0.25 on the slope, 0.5 on the shift).
        assert float(residual @ x) + (c.slope - 1.0) / 0.25**2 == pytest.approx(0.0, abs=1e-6)
        assert float(residual.sum()) + c.shift / 0.5**2 == pytest.approx(0.0, abs=1e-6)

    def test_shrinks_small_segments_towards_the_pooled_map(self) -> None:
        """The same error rate moves a segment further the more labels support it."""

        def shift(n: int) -> float:
            correct = np.array([0.0, 1.0] * (n // 2))
            return float(
                1 / (1 + np.exp(-sum(_affine(fit_correction(np.full(n, 0.9), correct), 0.9))))
            )

        few, some, many = shift(4), shift(40), shift(4000)
        assert 0.9 > few > some > many
        assert few > 0.8  # four labels barely move it
        assert many == pytest.approx(0.5, abs=0.01)  # thousands settle it

    def test_one_sided_labels_stay_finite(self) -> None:
        for label in (0.0, 1.0):
            c = fit_correction(np.full(500, 0.9), np.full(500, label))
            assert np.isfinite([c.slope, c.shift]).all()


def _affine(c: SegmentCorrection, p: float) -> tuple[float, float]:
    return c.slope * float(np.log(p / (1 - p))), c.shift


class TestSegmentedCalibrator:
    def fitted(self) -> tuple[SegmentedCalibrator, CalibrationData]:
        items = traffic(2000, {"free": 0.6, "pro": 0.95})
        items += [("rare", 0.9, False)] * (SEGMENT_MIN_TRAIN - 1) + [(None, 0.9, True)] * 50
        data = data_of(items)
        return SegmentedCalibrator.fit(data), data

    def test_separates_segments_a_pooled_calibrator_cannot(self) -> None:
        calibrator, data = self.fitted()
        pooled = PlattCalibrator.fit(data)
        assert pooled.calibrate(0.9, None, "true", "free") == pooled.calibrate(0.9, None, "true")
        assert calibrator.calibrate(0.9, None, "true", "free") == pytest.approx(0.6, abs=0.04)
        assert calibrator.calibrate(0.9, None, "true", "pro") == pytest.approx(0.95, abs=0.03)

    def test_segments_without_a_correction_get_the_pooled_probability(self) -> None:
        calibrator, data = self.fitted()
        assert correctable_segments(data) == ["free", "pro"]
        assert set(calibrator.corrections) == {"free", "pro"}
        pooled = calibrator.pooled.calibrate(0.9, None, "true")
        for segment in ("rare", "never seen", None):
            assert calibrator.calibrate(0.9, None, "true", segment) == pooled

    def test_batch_and_single_predictions_agree(self) -> None:
        calibrator, data = self.fitted()
        assert data.segments is not None
        singles = [
            calibrator.calibrate(float(c), None, "true", s)
            for c, s in zip(data.confidences, data.segments, strict=True)
        ]
        assert calibrator.predict(data) == pytest.approx(singles)
        bare = CalibrationData(data.confidences, data.correct)
        assert (calibrator.predict(bare) == calibrator.pooled.predict(bare)).all()

    @pytest.mark.parametrize(
        "pooled",
        [
            PlattCalibrator(0.7, -0.2),
            IsotonicCalibrator(x=(0.5, 1.0), y=(0.4, 0.9)),
            TemperatureScaler(2.0),
        ],
    )
    def test_round_trips_through_json_over_any_pooled_calibrator(self, pooled: Any) -> None:
        _, data = self.fitted()
        calibrator = SegmentedCalibrator.fit(data, pooled=pooled)
        loaded = load_calibrator("segmented", json.loads(json.dumps(calibrator.params())))
        assert loaded == calibrator
        assert (loaded.predict(data) == calibrator.predict(data)).all()

    def test_errors(self) -> None:
        with pytest.raises(CalibrationError, match="declares segments"):
            fit_calibrator("segmented", data_of([(None, 0.9, True)] * 100))
        with pytest.raises(CalibrationError, match="segments must be given"):
            CalibrationData(np.array([0.5, 0.6]), np.array([1.0, 0.0]), segments=("a",))
        calibrator, _ = self.fitted()
        nested = {"pooled": {"method": "segmented", "params": calibrator.params()}, "segments": {}}
        with pytest.raises(CalibrationError, match="cannot wrap"):
            load_calibrator("segmented", nested)
        broken: dict[str, Any]
        for broken in ({"segments": {}}, {**calibrator.params(), "segments": [1]}):
            with pytest.raises(CalibrationError, match="invalid segmented"):
                load_calibrator("segmented", broken)

    def test_never_reuses_its_training_decisions_for_thresholds(
        self, question: PredicateQuestion
    ) -> None:
        calibrator, data = self.fitted()
        assert not keeps_order(calibrator, data)
        assert not reuses_training_data(calibrator, question, "thresholds")
        assert reuses_training_data(calibrator, question, "conformal")


class TestRefitInputs:
    def test_digest_is_unchanged_without_segments(self) -> None:
        """Pinned from before segments existed: stored fits must still compare as unchanged."""
        row = LabeledRow(
            "q", 1, "fake", "m", 0.7, True, {"true": 0.7, "false": 0.3}, True, True,
            datetime(2026, 10, 1, tzinfo=UTC),
        )  # fmt: skip
        assert (
            labels_digest([row])
            == "7c4570bae1bd6993910f803b4007fc40b6268d5df3bbe3684c1cd92c216c3846"
        )

    def test_a_backfilled_segment_changes_the_digest(self) -> None:
        plain, segmented = rows_of([(None, 0.9, True)]), rows_of([("pro", 0.9, True)])
        assert labels_digest(plain) != labels_digest(segmented)

    def test_candidates(self) -> None:
        with_segments = data_of(traffic(300, {"free": 0.6, "pro": 0.9}))
        assert candidate_methods("auto", with_segments)[-1] == "segmented"
        assert "segmented" in candidate_methods("segmented", with_segments)
        assert "segmented" not in candidate_methods("auto", data_of([(None, 0.9, True)] * 300))
        assert candidate_methods("platt", with_segments) == ["platt"]


# --- Storage, backfill, reports and refits against a database ---------------------------------


def client_for(
    database_url: str, catalog: QuestionCatalog, routing: RoutingConfig | None = None
) -> TestClient:
    settings = Settings(database_url=database_url, routing_cache_ttl_s=0)
    return TestClient(create_app(settings, catalog=catalog, backend=FakeBackend(), routing=routing))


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


class TestRefit:
    def refit(self, client: TestClient, **options: Any) -> Any:
        return client.post("/v1/calibrators/refit", json={"question": QID, **options})

    def test_segments_that_differ_get_their_own_corrections(
        self, database_url: str, catalog: QuestionCatalog
    ) -> None:
        seed(database_url, traffic(2000, {"free": 0.6, "pro": 0.97}))
        with client_for(database_url, catalog) as client:
            body = self.refit(client).json()
            fit = body["calibrator"]
            assert (body["outcome"], fit["method"]) == ("activated", "segmented")
            assert set(fit["params"]["segments"]) == {"free", "pro"}
            gain = fit["evaluation"]["segments"]
            assert gain["pooled"] == fit["params"]["pooled"]["method"]
            assert gain["cleared"]
            assert gain["lower_bound"] > 0.0
            # Nothing new: the same labels and the same fit are active.
            assert self.refit(client).json()["outcome"] == "unchanged"

    def test_segments_that_do_not_differ_keep_the_pooled_calibrator(
        self, database_url: str, catalog: QuestionCatalog
    ) -> None:
        seed(database_url, traffic(2000, {"free": 0.75, "pro": 0.75}, seed=5))
        with client_for(database_url, catalog) as client:
            fit = self.refit(client).json()["calibrator"]
            assert fit["method"] != "segmented"
            assert "segmented" in fit["evaluation"]["candidates"]
            assert not fit["evaluation"]["segments"]["cleared"]
            # Asking for it fits it anyway; it still has to beat the active calibrator.
            forced = self.refit(client, method="segmented").json()["calibrator"]
            assert forced["method"] == "segmented"

    def test_asking_for_it_without_segments_is_an_error(
        self, database_url: str, catalog: QuestionCatalog, catalog_file: str
    ) -> None:
        seed(database_url, [(None, 0.9, i % 4 > 0) for i in range(300)])
        with client_for(database_url, catalog) as client:
            response = self.refit(client, method="segmented")
        assert response.status_code == 422
        assert "segment_by" in response.json()["detail"]
        command = ["calibrators", "refit", QID, "--method", "segmented", "-q", catalog_file]
        result = runner.invoke(cli, [*command, "--url", database_url])
        assert result.exit_code == 1
        assert "segment_by" in result.output


# --- The routing gate ------------------------------------------------------------------------


def routing(**policy: Any) -> RoutingConfig:
    return parse_routing(
        {
            "questions": {
                QID: {
                    "max_error_rate": 0.1,
                    "min_labeled": 200,
                    "min_accepted": 100,
                    "verify_sample_rate": 0.0,
                    "require_calibrator": False,
                    "min_segment_labeled": 50,
                    **policy,
                }
            }
        }
    )


class TestEvidence:
    def evidence(self, items: list[tuple[str | None, bool, bool]], **options: Any) -> Any:
        """``(segment, accepted, correct)`` items."""
        return segment_evidence(
            [s for s, _, _ in items],
            np.array([float(ok) for _, _, ok in items]),
            np.array([above for _, above, _ in items]),
            **{
                "min_labeled": 50, "target_precision": 0.9, "confidence": 0.95,
                "bound": "clopper-pearson", **options,
            },
        )  # fmt: skip

    def test_statuses(self) -> None:
        items: list[tuple[str | None, bool, bool]] = [("good", True, True)] * 95
        items += [("good", True, False)] * 5 + [("good", False, False)] * 20
        items += [("bad", True, i % 3 > 0) for i in range(60)]  # a third wrong
        items += [("new", True, True)] * 49
        items += [("quiet", False, False)] * 50  # labels, but nothing above the threshold
        items += [(None, True, True)] * 500
        got = self.evidence(items)
        assert {name: e.status for name, e in got.items()} == {
            "good": "auto",
            "bad": "over_budget",
            "new": "few_labels",
            "quiet": "auto",
            NO_SEGMENT: "few_labels",
        }
        assert got["good"].as_dict() == {
            "labeled": 120, "accepted": 100, "errors": 5, "status": "auto",
        }  # fmt: skip

    def test_a_rate_over_budget_by_chance_is_not_held_against_a_segment(self) -> None:
        # 12% wrong of 50: above the 10% budget, but not clearly.
        got = self.evidence([("s", True, i >= 6) for i in range(50)])
        assert got["s"].status == "auto"

    def test_needs_every_label(self, sqlite_url: str, question: PredicateQuestion) -> None:
        async def work(analyzer: Any, _job: Any) -> Any:
            return await analyzer.thresholds(question, min_segment_labeled=5, holdout=0.3)

        with pytest.raises(SelectionError, match="holdout=0"):
            with_analyzer(sqlite_url, work)


class TestGate:
    def refresh(self, client: TestClient) -> dict[str, Any]:
        response = client.post("/v1/routing/refresh", json={"question": QID})
        assert response.status_code == 200, response.text
        rule: dict[str, Any] = response.json()["rules"][0]
        return rule

    def decide(self, client: TestClient, segment: str) -> dict[str, Any]:
        """A decision in ``segment`` that clears the threshold (the fake always answers)."""
        for i in range(200):
            body: dict[str, Any] = client.post(
                "/v1/decide", json={"question": QID, "input": {**plan(segment), "i": i}}
            ).json()
            if body["confidence"] >= 0.93:
                return body
        raise AssertionError("no confident decision")

    def test_each_segment_needs_its_own_evidence(
        self, database_url: str, catalog: QuestionCatalog
    ) -> None:
        """Over every label 6.4% are wrong, within the budget, and it hides 'free'."""
        rows = traffic(1000, {"pro": 1.0}) + traffic(200, {"free": 0.65}, seed=1)
        rows += [(OTHER_SEGMENT, 0.9, True)] * 10
        seed(database_url, rows)
        with client_for(database_url, catalog, routing()) as client:
            rule = self.refresh(client)
            evidence = rule["evaluation"]["segments"]
            assert {k: v["status"] for k, v in evidence.items()} == {
                "pro": "auto",
                "free": "over_budget",
                OTHER_SEGMENT: "few_labels",
            }
            # The ten undeclared ones are labeled, but nothing was selected on them.
            assert (rule["labeled"], rule["eligible"]) == (1210, 1200)
            assert "not automated: _other (10 labeled, min_segment_labeled 50)" in rule["reason"]
            assert self.decide(client, "pro")["tier"] == "auto"
            free = self.decide(client, "free")
            assert free["tier"] == "verify"
            assert "segment 'free' is not automated (" in free["reason"]
            assert "over the 10.0% budget" in free["reason"]
            new = self.decide(client, "enterprise")
            assert new["tier"] == "verify"
            assert "'_other' is not automated (10 labeled, min_segment_labeled 50)" in new["reason"]
            again = client.post("/v1/routing/refresh", json={"question": QID}).json()
            assert again["rules"][0]["id"] == rule["id"]  # nothing new, nothing stored

    def test_off_by_default(self, database_url: str, catalog: QuestionCatalog) -> None:
        seed(database_url, traffic(1000, {"pro": 1.0}) + traffic(200, {"free": 0.65}, seed=1))
        with client_for(database_url, catalog, routing(min_segment_labeled=None)) as client:
            rule = self.refresh(client)
            assert "segments" not in rule["evaluation"]
            assert "min_segment_labeled" not in rule["policy"]
            assert self.decide(client, "free")["tier"] == "auto"

    def test_labels_without_a_segment_do_not_count(
        self, database_url: str, catalog: QuestionCatalog
    ) -> None:
        """Decisions from before the declaration: which kind of input were they?"""
        seed(database_url, [(None, 0.9, True)] * 500 + [("pro", 0.9, True)] * 60)
        with client_for(database_url, catalog, routing()) as client:
            rule = self.refresh(client)
            assert rule["auto_threshold"] is None
            assert "60 eligible labeled decisions, fewer than min_labeled=200" in rule["reason"]
            assert "500 more are in segments with fewer than" in rule["reason"]
            assert rule["evaluation"]["segments"][NO_SEGMENT]["labeled"] == 500

    def test_no_segment_with_enough_labels(
        self, database_url: str, catalog: QuestionCatalog
    ) -> None:
        seed(database_url, [("pro", 0.9, True)] * 20)
        with client_for(database_url, catalog, routing(min_labeled=1)) as client:
            rule = self.refresh(client)
        assert rule["eligible"] == 0
        assert rule["evaluation"]["segments"]["pro"]["status"] == "few_labels"

    def test_no_labels_at_all(self, sqlite_url: str, catalog: QuestionCatalog) -> None:
        with client_for(sqlite_url, catalog, routing()) as client:
            rule = self.refresh(client)
            assert (rule["auto_threshold"], rule["evaluation"]["segments"]) == (None, {})
            assert self.decide(client, "pro")["tier"] == "human"

    def test_a_rule_from_before_the_declaration_automates_nothing(
        self, database_url: str, catalog: QuestionCatalog, predicate: PredicateQuestion
    ) -> None:
        seed(database_url, [(None, 0.9, True)] * 500)
        undeclared = QuestionCatalog(questions=(predicate,))
        with client_for(database_url, undeclared, routing()) as client:
            assert "segments" not in self.refresh(client)["evaluation"]
            assert self.decide(client, "pro")["tier"] == "auto"
        with client_for(database_url, catalog, routing()) as client:
            body = self.decide(client, "pro")
        assert body["tier"] == "verify"
        assert "(0 labeled, min_segment_labeled 50)" in body["reason"]

    def test_decisions_are_scored_with_their_segments_correction(
        self, database_url: str, catalog: QuestionCatalog
    ) -> None:
        calibrator = SegmentedCalibrator(
            PlattCalibrator(), {"free": SegmentCorrection(1.0, -2.0, 100)}
        )
        insert_calibrator(database_url, QID, "segmented", calibrator.params())
        seed(database_url, traffic(600, {"pro": 1.0, "free": 0.6}))
        with client_for(database_url, catalog, routing()) as client:
            rule = self.refresh(client)
            pro, free = self.decide(client, "pro"), self.decide(client, "free")
        assert pro["calibrated_confidence"] == pytest.approx(pro["confidence"])
        assert free["calibrated_confidence"] == pytest.approx(
            calibrator.calibrate(free["confidence"], None, "true", "free")
        )
        assert pro["tier"] == "auto"
        assert free["calibrated_confidence"] < free["confidence"]
        assert rule["evaluation"]["segments"]["pro"]["status"] == "auto"

    def test_policy(self) -> None:
        assert "min_segment_labeled" not in RoutingPolicy().stored()
        gated = RoutingPolicy(min_segment_labeled=50)
        assert gated.stored()["min_segment_labeled"] == 50
        assert gated.fingerprint() != RoutingPolicy().fingerprint()
        assert automated_segments(RoutingRuleRecord(evaluation=None)) is None

    def test_routing_check_shows_it(self, catalog_file: str, tmp_path: Path) -> None:
        policies = tmp_path / "routing.yaml"
        policies.write_text(yaml.safe_dump({"questions": {QID: {"min_segment_labeled": 40}}}))
        result = runner.invoke(cli, ["routing", "check", str(policies), "-q", catalog_file])
        assert result.exit_code == 0, result.output
        assert "min 40 labeled per declared segment" in result.output


# --- Drift -------------------------------------------------------------------------------------


class TestDrift:
    DAY = timedelta(days=1)

    def check(
        self, database_url: str, question: PredicateQuestion, config: RoutingConfig, window: Any
    ) -> tuple[Any, Any]:
        """Select a rule on reference traffic, add a window of ``window`` rows, check."""
        reference = traffic(1000, {"pro": 0.99}) + traffic(200, {"free": 0.65}, seed=1)
        seed(database_url, reference, start=BASE)

        async def refresh(_m: Any, refresher: Any, *_: Any) -> Any:
            return (await refresher.refresh(question)).rule

        rule = with_monitor(database_url, refresh, config)
        now = rule.created_at.replace(tzinfo=UTC) + 2 * self.DAY
        seed(database_url, window, start=now - self.DAY)

        async def check(monitor: DriftMonitor, _f: Any, _r: Any, rules: Any, _c: Any) -> Any:
            record = await monitor.check(question, now=now)
            return record, await rules.active(QID, 1)

        result: tuple[Any, Any] = with_monitor(database_url, check, config)
        return result

    def test_segments_sent_to_people_are_not_read_as_auto_errors(
        self, database_url: str, question: PredicateQuestion
    ) -> None:
        """Held-back segments are fully labeled and the auto tier is only sampled, so
        the window's labels are mostly 'free' ones, with different errors and outcomes."""
        window = traffic(60, {"pro": 0.99}, seed=2) + traffic(400, {"free": 0.6}, seed=3)
        drift = {"window_hours": 24, "min_labeled": 50, "max_ece": 0.2}
        gated = routing().model_copy(update={"drift": parse_routing({"drift": drift}).drift})
        record, rule = self.check(database_url, question, gated, window)
        assert automated_segments(rule) == {"pro"}
        assert record.summary["segments"] == ["pro"]
        by_name = {s["name"]: s for s in record.signals}
        assert by_name["auto_error"]["status"] == "ok"
        assert by_name["auto_error"]["detail"]["labeled_above"] == 60
        assert by_name["label_psi"]["status"] == "ok"
        assert record.action == "none"

    def test_without_the_gate_they_are(
        self, database_url: str, question: PredicateQuestion
    ) -> None:
        window = traffic(60, {"pro": 0.99}, seed=2) + traffic(400, {"free": 0.6}, seed=3)
        drift = {"window_hours": 24, "min_labeled": 50, "max_ece": 0.2}
        config = routing(min_segment_labeled=None, max_error_rate=0.2).model_copy(
            update={"drift": parse_routing({"drift": drift}).drift}
        )
        record, _ = self.check(database_url, question, config, window)
        assert "segments" not in record.summary
        assert {s["name"]: s["status"] for s in record.signals}["auto_error"] == "drift"

    def test_drift_in_an_automated_segment_reselects_on_those_only(
        self, database_url: str, question: PredicateQuestion
    ) -> None:
        window = traffic(250, {"pro": 0.6}, seed=2) + traffic(400, {"free": 0.6}, seed=3)
        drift = {"window_hours": 24, "min_labeled": 50, "max_ece": 0.2}
        gated = routing(min_labeled=300).model_copy(
            update={"drift": parse_routing({"drift": drift}).drift}
        )
        record, rule = self.check(database_url, question, gated, window)
        assert (record.status, record.action) == ("drift", "suspended")
        # The window holds 650 labeled decisions; 250 of them are in the automated segment.
        assert "250 eligible labeled decisions in the window" in record.action_reason
        assert rule.auto_threshold is None
        assert automated_segments(rule) == {"pro"}  # kept for the next check


# --- The simulator ------------------------------------------------------------------------------


class TestSimulator:
    def test_declared_segments(self) -> None:
        config = SimulationConfig(
            datasets=("refund",), per_day=100, history_days=9, steady_days=3, drift_days=3,
            refit_every_days=3, segments=True,
        )  # fmt: skip
        result = run(simulate(config))
        assert result.routing == default_routing(segments=True)
        refund = result.runs[QID]
        assert {t.declared for t in refund.traces if t.day < 12} == {
            "apparel", "electronics", "home", "grocery", "digital",
        }  # fmt: skip
        # The marketplace line appears with the drift. Nobody declared it, so it is
        # '_other', which has no labels yet, and none of it is automated.
        novel = [t for t in refund.traces if t.declared == OTHER_SEGMENT]
        assert len(novel) > 30
        assert {t.segment for t in novel} == {"novel"}
        assert all(t.tier != "auto" for t in novel)
        assert any(t.tier == "auto" for t in refund.traces)

        report = analyze(result)
        question = report["questions"][0]
        assert (report["config"]["segments"], question["segment_by"]) == (True, "category")
        declared = question["phases"]["drift"]["declared"]
        assert declared[OTHER_SEGMENT]["auto"] == 0.0
        assert sum(s["decisions"] for s in declared.values()) == 300
        assert sum(s["share"] for s in declared.values()) == pytest.approx(1.0)
        text, markdown = render_text(report), render_markdown(report)
        assert "category       decisions" in text
        assert f"| drift | {OTHER_SEGMENT} |" in markdown
        assert f"| history | {OTHER_SEGMENT} |" not in markdown

    def test_off_by_default(self) -> None:
        assert "min_segment_labeled" not in json.dumps(
            [p.stored() for p in default_routing().questions.values()]
        )
        result = runner.invoke(
            cli,
            ["simulate", "run", "--quiet", "-d", "refund", "-n", "5", "--history-days", "1",
             "--steady-days", "1", "--drift-days", "0", "--segments"],
        )  # fmt: skip
        assert result.exit_code == 0, result.output
        assert "steady   apparel" in result.output
