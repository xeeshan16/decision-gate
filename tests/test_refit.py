"""The calibrator registry, the refit job, and their HTTP and CLI surfaces."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError
from typer.testing import CliRunner

from decision_gate.app import create_app
from decision_gate.backends import FakeBackend
from decision_gate.backends.fake import hash_oracle
from decision_gate.calibrators import CalibrationError, load_calibrator
from decision_gate.cli import app as cli
from decision_gate.config import Settings
from decision_gate.db import make_engine, make_sessionmaker
from decision_gate.db.models import CalibratorRecord, DecisionRecord, OutcomeRecord
from decision_gate.db.repository import CalibratorRepository, LabeledRow, OutcomeRepository
from decision_gate.questions import QuestionCatalog
from decision_gate.refit import (
    RefitJob,
    _not_cleared,
    calibration_data,
    candidate_methods,
    compare_with_incumbent,
    labels_digest,
)

runner = CliRunner()
BASE = datetime(2026, 10, 1, tzinfo=UTC)


def run[T](coro: Awaitable[T]) -> T:
    return asyncio.run(coro)  # type: ignore[arg-type]


async def with_repos[T](
    database_url: str,
    work: Callable[[RefitJob, CalibratorRepository], Awaitable[T]],
) -> T:
    engine = make_engine(database_url)
    try:
        sessions = make_sessionmaker(engine)
        calibrators = CalibratorRepository(sessions)
        return await work(RefitJob(OutcomeRepository(sessions), calibrators), calibrators)
    finally:
        await engine.dispose()


async def _insert(database_url: str, records: list[Any]) -> None:
    engine = make_engine(database_url)
    try:
        async with make_sessionmaker(engine)() as session:
            session.add_all(records)
            await session.commit()
    finally:
        await engine.dispose()


def seed_fake(
    database_url: str,
    catalog: QuestionCatalog,
    question_id: str,
    n: int,
    *,
    overconfidence: float = 2.0,
    start: int = 0,
) -> None:
    """``n`` labeled fake decisions, one second apart, with the fake's own ground truth."""
    question = catalog.get(question_id)
    backend = FakeBackend(overconfidence=overconfidence)
    decisions: list[Any] = []
    outcomes: list[Any] = []
    for i in range(start, start + n):
        data = {"item": i}
        raw = backend.decide_sync(question, data)
        truth = hash_oracle(question, data)
        decision_id = uuid.uuid4()
        decisions.append(
            DecisionRecord(
                id=decision_id,
                question_id=question.id,
                question_version=question.version,
                input_sha256="0" * 64,
                input=data,
                answer=raw.answer,
                confidence=raw.confidence,
                probabilities=raw.probabilities,
                backend=raw.backend,
                model_version=raw.model_version,
                latency_ms=0.1,
                created_at=BASE + timedelta(seconds=i),
            )
        )
        outcomes.append(
            OutcomeRecord(
                decision_id=decision_id,
                outcome=truth,
                correct=question.is_correct(raw.answer, truth),
                source="test",
                observed_at=BASE + timedelta(seconds=i, hours=1),
            )
        )
    run(_insert(database_url, decisions))
    run(_insert(database_url, outcomes))


def seed_rows(
    database_url: str, rows: list[tuple[float, bool]], *, question: str = "refund.eligible"
) -> None:
    """Hand-made predicate decisions with given confidence and correctness, in order."""
    decisions: list[Any] = []
    outcomes: list[Any] = []
    for i, (confidence, correct) in enumerate(rows):
        decision_id = uuid.uuid4()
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
                created_at=BASE + timedelta(seconds=i),
            )
        )
        outcomes.append(
            OutcomeRecord(
                decision_id=decision_id,
                outcome=correct,
                correct=correct,
                source="test",
                observed_at=BASE + timedelta(seconds=i),
            )
        )
    run(_insert(database_url, decisions))
    run(_insert(database_url, outcomes))


class TestCalibrationData:
    def test_distributions_only_when_every_row_has_one(self) -> None:
        def row(probabilities: dict[str, float] | None, outcome: Any, answer: Any) -> LabeledRow:
            return LabeledRow("q", 1, "fake", "m", 0.7, True, probabilities, outcome, answer)

        full = calibration_data([row({"true": 0.7, "false": 0.3}, True, True)])
        assert full.answers == ("true",)
        assert full.truths == ("true",)
        assert not calibration_data([row(None, True, True)]).has_distributions
        assert not calibration_data([row({"a": 1.0}, 12.0, 12.0)]).has_distributions

    def test_candidate_methods(self) -> None:
        small = calibration_data(
            [LabeledRow("q", 1, "f", "m", 0.7, True, {"a": 0.7, "b": 0.3}, "a", "a")] * 10
        )
        assert candidate_methods("auto", small) == ["platt", "temperature"]
        assert candidate_methods("isotonic", small) == ["isotonic"]
        big = calibration_data([LabeledRow("q", 1, "f", "m", 0.7, True, None, 1.0, 1.0)] * 200)
        assert candidate_methods("auto", big) == ["platt", "isotonic"]
        with pytest.raises(CalibrationError, match="temperature scaling needs"):
            candidate_methods("temperature", big)


def platt(a: float, b: float = 0.0, question: str = "refund.eligible") -> CalibratorRecord:
    """An active Platt calibrator with given parameters (``a=1, b=0`` is the identity)."""
    return CalibratorRecord(
        question_id=question,
        question_version=1,
        method="platt",
        params={"a": a, "b": b},
        status="active",
        reason="test",
        train_count=0,
        holdout_count=0,
        evaluation={},
    )


def add_active(database_url: str, record: CalibratorRecord) -> None:
    async def work(_: RefitJob, calibrators: CalibratorRepository) -> None:
        await calibrators.add(record)

    run(with_repos(database_url, work))


class TestCompareWithIncumbent:
    correct = np.array([1.0, 1.0, 0.0, 1.0])

    def test_identical_predictions_do_not_clear(self) -> None:
        p = np.array([0.9, 0.8, 0.3, 0.7])
        plain = compare_with_incumbent(p, p, self.correct)
        assert (plain.mean_improvement, plain.brier_improvement, plain.std_error) == (0, 0, 0)
        assert plain.lower_bound is None
        assert not plain.cleared
        tested = compare_with_incumbent(p, p, self.correct, confidence=0.95)
        assert (tested.lower_bound, tested.cleared) == (0.0, False)

    def test_a_uniform_gain_clears_any_confidence_but_not_a_larger_margin(self) -> None:
        # The candidate is better by the same amount on every decision: no spread at all.
        candidate = np.full(4, 0.9)
        incumbent = np.full(4, 0.8)
        correct = np.ones(4)
        gain = float(np.log(0.9) - np.log(0.8))
        c = compare_with_incumbent(candidate, incumbent, correct, confidence=0.999)
        assert c.mean_improvement == pytest.approx(gain)
        assert c.lower_bound == pytest.approx(gain)
        assert c.std_error == pytest.approx(0.0)
        assert c.cleared
        assert c.basis == c.lower_bound
        short = compare_with_incumbent(
            candidate, incumbent, correct, confidence=0.999, min_improvement=0.2
        )
        assert not short.cleared

    def test_a_noisy_gain_clears_the_mean_but_not_the_bound(self) -> None:
        # Large gains and losses that nearly cancel: positive on average, not significant.
        candidate = np.array([0.99, 0.01, 0.99, 0.6])
        incumbent = np.array([0.6, 0.4, 0.6, 0.99])
        correct = np.array([1.0, 0.0, 1.0, 1.0])
        plain = compare_with_incumbent(candidate, incumbent, correct)
        assert plain.mean_improvement > 0
        assert plain.cleared
        assert plain.basis == plain.mean_improvement
        tested = compare_with_incumbent(candidate, incumbent, correct, confidence=0.95)
        assert tested.lower_bound is not None
        assert tested.lower_bound < 0 < tested.mean_improvement
        assert not tested.cleared
        margin = compare_with_incumbent(candidate, incumbent, correct, min_improvement=1.0)
        assert not margin.cleared

    def test_brier_breaks_exact_log_loss_ties_only_under_the_plain_rule(self) -> None:
        # 0.8 * 0.8 == (0.64 / 0.9) * 0.9: the same log loss, but a lower Brier score.
        even = np.array([0.8, 0.8])
        uneven = np.array([0.64 / 0.9, 0.9])
        correct = np.ones(2)
        tie = compare_with_incumbent(even, uneven, correct)
        assert tie.mean_improvement == pytest.approx(0.0, abs=1e-12)
        assert tie.brier_improvement > 0
        assert tie.cleared
        assert not compare_with_incumbent(uneven, even, correct).cleared
        # With a bound, a tie is just no improvement.
        assert not compare_with_incumbent(even, uneven, correct, confidence=0.9).cleared

    def test_one_decision_cannot_be_bounded(self) -> None:
        one = compare_with_incumbent(np.array([0.9]), np.array([0.6]), np.array([1.0]))
        assert one.std_error is None
        assert one.cleared  # the plain rule needs no spread
        bounded = compare_with_incumbent(
            np.array([0.9]), np.array([0.6]), np.array([1.0]), confidence=0.9
        )
        assert bounded.lower_bound == -np.inf
        assert not bounded.cleared
        reason = _not_cleared("platt", 0.1, "active v1 (platt) 0.5000", bounded)
        assert "1 held-out decision is too few to bound the improvement" in reason

    def test_a_stale_incumbent_waives_the_rule(self) -> None:
        candidate = np.array([0.99, 0.01, 0.99, 0.6])
        incumbent = np.array([0.6, 0.4, 0.6, 0.99])
        correct = np.array([1.0, 0.0, 1.0, 1.0])
        waived = compare_with_incumbent(
            candidate,
            incumbent,
            correct,
            confidence=0.95,
            min_improvement=0.5,
            incumbent_beats_raw=False,
        )
        assert waived.waived
        assert waived.cleared
        worse = compare_with_incumbent(
            incumbent, candidate, correct, confidence=0.95, incumbent_beats_raw=False
        )
        assert worse.waived
        assert not worse.cleared
        # Without a margin or a confidence there is nothing to waive.
        plain = compare_with_incumbent(candidate, incumbent, correct, incumbent_beats_raw=False)
        assert not plain.waived
        assert plain.as_dict() == {
            "n": 4,
            "mean_improvement": plain.mean_improvement,
            "brier_improvement": plain.brier_improvement,
            "std_error": plain.std_error,
            "confidence": None,
            "lower_bound": None,
            "min_improvement": 0.0,
            "waived": False,
            "cleared": True,
        }


class TestRefitJob:
    def test_too_few_labels_is_skipped_without_a_record(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 20)

        async def work(job: RefitJob, calibrators: CalibratorRepository) -> Any:
            result = await job.refit("refund.eligible", 1, min_count=50)
            return result, await calibrators.find()

        result, stored = run(with_repos(database_url, work))
        assert (result.outcome, result.labeled, result.record) == ("skipped", 20, None)
        assert "fewer than min_count=50" in result.reason
        assert stored == []

    def test_overconfident_backend_gets_an_active_calibrator(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "ticket.queue", 400)

        async def work(job: RefitJob, calibrators: CalibratorRepository) -> Any:
            result = await job.refit("ticket.queue", 1)
            return result, await calibrators.active("ticket.queue", 1)

        result, active = run(with_repos(database_url, work))
        assert result.outcome == "activated"
        record = result.record
        assert record is not None
        assert active is not None
        assert active.id == record.id
        assert (record.version, record.status, record.train_count, record.holdout_count) == (
            1,
            "active",
            280,
            120,
        )
        assert record.activated_at is not None
        ev = record.evaluation
        assert set(ev["candidates"]) == {"platt", "isotonic", "temperature"}
        assert ev["split"] == "chronological"
        assert ev["incumbent"] is None
        assert ev["comparison"]["against"] == "raw"
        assert ev["comparison"]["mean_improvement"] == pytest.approx(
            ev["raw"]["log_loss"] - ev["calibrated"]["log_loss"]
        )
        assert ev["calibrated"] == ev["candidates"][record.method]
        # The overconfident fake loses log loss and ECE once calibrated.
        assert ev["calibrated"]["log_loss"] < ev["raw"]["log_loss"]
        assert ev["calibrated"]["ece"] < ev["raw"]["ece"]
        # Training data ends before the held-out data starts (one decision per second).
        trained_until = record.trained_until.replace(tzinfo=UTC)
        assert trained_until == BASE + timedelta(seconds=279)
        assert "beats raw" in record.reason
        if record.method == "temperature":
            # Overconfidence 2 in log-odds is temperature 2 for the fake's distributions.
            assert record.params["temperature"] == pytest.approx(2.0, rel=0.25)

    def test_score_questions_never_try_temperature(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "ticket.handling_minutes", 150)

        async def work(job: RefitJob, _: CalibratorRepository) -> Any:
            return await job.refit("ticket.handling_minutes", 1)

        result = run(with_repos(database_url, work))
        assert result.record is not None
        # 105 training decisions: too few for isotonic under "auto".
        assert list(result.record.evaluation["candidates"]) == ["platt"]

        async def explicit(job: RefitJob, _: CalibratorRepository) -> Any:
            return await job.refit("ticket.handling_minutes", 1, method="temperature")

        with pytest.raises(CalibrationError, match="temperature scaling needs"):
            run(with_repos(database_url, explicit))

    def test_a_fit_no_better_than_the_active_one_is_rejected(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 300)

        async def work(job: RefitJob, calibrators: CalibratorRepository) -> Any:
            first = await job.refit("refund.eligible", 1, method="platt")
            # Without force, nothing changed since the first fit: see TestUnchangedRefits.
            second = await job.refit("refund.eligible", 1, method="platt", force=True)
            return first, second, await calibrators.active("refund.eligible", 1)

        first, second, active = run(with_repos(database_url, work))
        assert first.outcome == "activated"
        # Same data, same method: an identical fit does not strictly beat the incumbent.
        assert second.outcome == "rejected"
        assert second.record is not None
        assert second.record.version == 2
        assert "does not beat active v1 (platt)" in second.reason
        assert second.record.evaluation["incumbent"]["version"] == 1
        assert active is not None
        assert first.record is not None
        assert active.id == first.record.id

    def test_a_fit_worse_than_raw_is_rejected(self, database_url: str) -> None:
        # Always right during training, always wrong on the newest 30%: calibrating
        # towards "always right" makes the held-out decisions worse than the raw 0.9.
        seed_rows(database_url, [(0.9, True)] * 70 + [(0.9, False)] * 30)

        async def work(job: RefitJob, calibrators: CalibratorRepository) -> Any:
            result = await job.refit("refund.eligible", 1)
            return result, await calibrators.active("refund.eligible", 1)

        result, active = run(with_repos(database_url, work))
        assert result.outcome == "rejected"
        assert "does not beat raw" in result.reason
        assert result.record is not None
        assert result.record.status == "rejected"
        assert active is None

    def test_no_activate_stores_a_candidate_then_better_fits_replace_it(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 300)

        async def work(job: RefitJob, calibrators: CalibratorRepository) -> Any:
            candidate = await job.refit("refund.eligible", 1, activate=False)
            nothing_active = await calibrators.active("refund.eligible", 1)
            assert candidate.record is not None
            activated = await calibrators.activate(candidate.record.id)
            again = await calibrators.activate(candidate.record.id)
            return candidate, nothing_active, activated, again

        candidate, nothing_active, activated, again = run(with_repos(database_url, work))
        assert candidate.outcome == "candidate"
        assert nothing_active is None
        assert activated.status == "active"
        assert activated.activated_at is not None
        assert again.id == activated.id
        assert again.status == "active"

    def test_an_incumbent_that_cannot_be_scored_does_not_block(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "ticket.handling_minutes", 300)
        # A temperature scaler cannot score decisions without distributions.
        bogus = CalibratorRecord(
            question_id="ticket.handling_minutes",
            question_version=1,
            method="temperature",
            params={"temperature": 2.0},
            status="active",
            reason="test",
            train_count=0,
            holdout_count=0,
            evaluation={},
        )

        async def work(job: RefitJob, calibrators: CalibratorRepository) -> Any:
            await calibrators.add(bogus)
            return await job.refit("ticket.handling_minutes", 1)

        result = run(with_repos(database_url, work))
        assert result.outcome == "activated", result.reason
        assert result.record is not None
        incumbent = result.record.evaluation["incumbent"]
        assert incumbent["method"] == "temperature"
        assert "distribution" in incumbent["error"]
        # It cannot be compared, so the raw scores stand in for it.
        assert result.record.evaluation["comparison"]["against"] == "raw"
        assert result.record.version == 2

    def test_a_fit_that_beats_the_active_one_replaces_it(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 300)
        # The identity calibrator scores exactly like the raw confidences.
        identity = CalibratorRecord(
            question_id="refund.eligible",
            question_version=1,
            method="platt",
            params={"a": 1.0, "b": 0.0},
            status="active",
            reason="test",
            train_count=0,
            holdout_count=0,
            evaluation={},
        )

        async def work(job: RefitJob, calibrators: CalibratorRepository) -> Any:
            await calibrators.add(identity)
            result = await job.refit("refund.eligible", 1)
            return result, await calibrators.find(question_id="refund.eligible")

        result, stored = run(with_repos(database_url, work))
        assert result.outcome == "activated"
        assert ", active v1 " in result.reason
        assert [(r.version, r.status) for r in stored] == [(2, "active"), (1, "retired")]

    def test_the_promotion_rule_against_the_active_calibrator(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        # 300 overconfident decisions (90 held out); the fitted Platt slope is far below 1.
        seed_fake(database_url, example_catalog, "refund.eligible", 300)
        question: Any = ("refund.eligible", 1)

        async def work(job: RefitJob, calibrators: CalibratorRepository) -> Any:
            out: dict[str, Any] = {}
            # Close to the fitted slope: a small gain that is not significant on 90.
            await calibrators.add(platt(0.6))
            out["plain"] = await job.refit(*question, method="platt", activate=False)
            out["tested"] = await job.refit(*question, method="platt", improvement_confidence=0.95)
            out["margin"] = await job.refit(*question, method="platt", min_improvement=0.02)
            out["kept"] = await calibrators.active(*question)
            # Barely calibrating: the fitted slope gains clearly.
            await calibrators.add(platt(0.95))
            out["clear"] = await job.refit(
                *question, method="platt", improvement_confidence=0.9, activate=False
            )
            # More overconfident than the raw scores: worse than no calibrator at all.
            await calibrators.add(platt(1.5))
            out["stale"] = await job.refit(
                *question, method="platt", improvement_confidence=0.95, min_improvement=0.5
            )
            return out

        out = run(with_repos(database_url, work))
        plain = out["plain"]
        assert plain.outcome == "candidate"
        incumbent_ll = plain.record.evaluation["incumbent"]["log_loss"]
        assert plain.reason.endswith(f"active v1 {incumbent_ll:.4f}")
        comparison = plain.record.evaluation["comparison"]
        assert comparison["against"] == "active"
        assert comparison["n"] == 90
        assert comparison["confidence"] is None
        assert comparison["lower_bound"] is None
        assert comparison["mean_improvement"] == pytest.approx(
            plain.record.evaluation["incumbent"]["log_loss"]
            - plain.record.evaluation["calibrated"]["log_loss"]
        )
        assert 0 < comparison["mean_improvement"] < 0.02
        assert comparison["std_error"] > 0
        assert comparison["cleared"]

        tested = out["tested"]
        assert tested.outcome == "rejected"
        assert "improves on active v1 (platt)" in tested.reason
        assert "but its 95% lower bound -0.0" in tested.reason
        assert "does not clear the minimum improvement 0" in tested.reason
        bound = tested.record.evaluation["comparison"]
        assert bound["lower_bound"] < 0 < bound["mean_improvement"]
        assert (bound["confidence"], bound["cleared"], bound["waived"]) == (0.95, False, False)

        margin = out["margin"]
        assert margin.outcome == "rejected"
        assert "not more than the minimum improvement 0.02" in margin.reason
        assert out["kept"].params == {"a": 0.6, "b": 0.0}

        clear = out["clear"]
        assert clear.outcome == "candidate", clear.reason
        assert "90% lower bound 0.0" in clear.reason
        assert clear.record.evaluation["comparison"]["lower_bound"] > 0

        stale = out["stale"]
        assert stale.outcome == "activated", stale.reason
        assert "no longer beats raw: no minimum improvement" in stale.reason
        assert stale.record.evaluation["comparison"]["waived"]

    def test_a_first_fit_must_clear_the_raw_scores_by_the_margin(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 300)

        async def work(job: RefitJob, calibrators: CalibratorRepository) -> Any:
            short = await job.refit("refund.eligible", 1, method="platt", min_improvement=0.5)
            tested = await job.refit("refund.eligible", 1, improvement_confidence=0.95)
            return short, tested, await calibrators.active("refund.eligible", 1)

        short, tested, active = run(with_repos(database_url, work))
        assert short.outcome == "rejected"
        assert "improves on raw 0." in short.reason
        assert short.reason.endswith("not more than the minimum improvement 0.5")
        assert short.record.evaluation["comparison"]["against"] == "raw"
        # The overconfident fake gains a lot from calibration: significant on 90 decisions.
        assert tested.outcome == "activated", tested.reason
        assert ", 95% lower bound 0." in tested.reason
        assert active is not None
        assert active.id == tested.record.id

    def test_refit_all_and_window(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 150)
        seed_fake(database_url, example_catalog, "ticket.queue", 30)
        unlabeled = DecisionRecord(
            question_id="ticket.handling_minutes",
            question_version=1,
            input_sha256="0" * 64,
            answer=10.0,
            confidence=0.5,
            backend="fake",
            model_version="m",
            latency_ms=0.1,
        )
        run(_insert(database_url, [unlabeled]))

        async def work(job: RefitJob, _: CalibratorRepository) -> Any:
            everything = await job.refit_all(min_count=100)
            windowed = await job.refit(
                "refund.eligible", 1, until=BASE + timedelta(seconds=50), min_count=100
            )
            return everything, windowed

        everything, windowed = run(with_repos(database_url, work))
        assert [(r.question_key, r.outcome != "skipped") for r in everything] == [
            ("refund.eligible@v1", True),
            ("ticket.queue@v1", False),
        ]
        assert (windowed.outcome, windowed.labeled) == ("skipped", 50)

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ({"method": "beta"}, "unknown method"),
            ({"holdout": 0.0}, "holdout"),
            ({"holdout": 1.0}, "holdout"),
            ({"min_count": 1}, "min_count"),
            ({"min_improvement": -0.1}, "min_improvement"),
            ({"min_improvement": float("nan")}, "min_improvement"),
            ({"improvement_confidence": 1.0}, "improvement_confidence"),
            ({"improvement_confidence": 0.0}, "improvement_confidence"),
        ],
    )
    def test_bad_options(self, sqlite_url: str, options: dict[str, Any], message: str) -> None:
        async def work(job: RefitJob, _: CalibratorRepository) -> Any:
            return await job.refit("refund.eligible", 1, **options)

        with pytest.raises(CalibrationError, match=message):
            run(with_repos(sqlite_url, work))


class TestUnchangedRefits:
    """A refit with nothing new to learn from stores nothing."""

    def test_labels_digest_is_stable_and_sensitive(self) -> None:
        aware = LabeledRow("q", 1, "fake", "m", 0.9, True, {"b": 0.1, "a": 0.9}, True, True, BASE)
        naive = LabeledRow(
            "q", 1, "fake", "m", 0.9, True, {"a": 0.9, "b": 0.1}, True, True,
            BASE.replace(tzinfo=None),
        )  # fmt: skip
        assert labels_digest([aware]) == labels_digest([naive])
        # Backend and model version do not enter a fit, so they do not enter the digest.
        other_model = LabeledRow(
            "q", 1, "other", "m2", 0.9, True, {"a": 0.9, "b": 0.1}, True, True, BASE
        )
        assert labels_digest([other_model]) == labels_digest([aware])
        relabeled = LabeledRow(
            "q", 1, "fake", "m", 0.9, False, {"a": 0.9, "b": 0.1}, False, True, BASE
        )
        assert labels_digest([relabeled]) != labels_digest([aware])
        assert labels_digest([aware, aware]) != labels_digest([aware])
        assert labels_digest([]) != labels_digest([aware])

    def test_no_new_labels_stores_nothing_until_labels_or_options_change(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 300)

        async def work(job: RefitJob, calibrators: CalibratorRepository) -> Any:
            first = await job.refit("refund.eligible", 1)
            idle = [await job.refit("refund.eligible", 1) for _ in range(3)]
            other_options = await job.refit("refund.eligible", 1, holdout=0.25)
            idle_again = await job.refit("refund.eligible", 1, holdout=0.25)
            stored = await calibrators.find(question_id="refund.eligible")
            return first, idle, other_options, idle_again, stored

        first, idle, other_options, idle_again, stored = run(with_repos(database_url, work))
        assert first.outcome == "activated"
        assert first.record is not None
        inputs = first.record.evaluation["inputs"]
        assert inputs["incumbent_id"] is None
        assert (inputs["method"], inputs["holdout"], inputs["activate"]) == ("auto", 0.3, True)
        assert len(inputs["labels_sha256"]) == 64
        assert {r.outcome for r in idle} == {"unchanged"}
        assert all(r.record is None and r.labeled == 300 for r in idle)
        assert idle[0].reason == (
            "v1 (active) was fitted on these 300 labeled decisions with the same options and "
            "active calibrator; nothing new to fit"
        )
        # Another holdout is another fit, compared with the active v1.
        assert other_options.record is not None
        assert other_options.record.evaluation["inputs"]["incumbent_id"] == str(first.record.id)
        assert idle_again.outcome == "unchanged"
        assert [r.version for r in stored] == [2, 1]

        seed_fake(database_url, example_catalog, "refund.eligible", 50, start=300)

        async def after_labels(job: RefitJob, _: CalibratorRepository) -> Any:
            return await job.refit("refund.eligible", 1, holdout=0.25)

        fresh = run(with_repos(database_url, after_labels))
        assert fresh.outcome != "unchanged"
        assert fresh.labeled == 350
        assert fresh.record is not None
        assert fresh.record.version == 3

    def test_a_rejected_fit_is_not_repeated_while_its_incumbent_stays_active(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 300)

        async def work(job: RefitJob, calibrators: CalibratorRepository) -> Any:
            first = await job.refit("refund.eligible", 1, method="platt")
            rejected = await job.refit("refund.eligible", 1, method="platt", force=True)
            again = await job.refit("refund.eligible", 1, method="platt")
            return first, rejected, again, await calibrators.find(question_id="refund.eligible")

        first, rejected, again, stored = run(with_repos(database_url, work))
        assert (first.outcome, rejected.outcome, again.outcome) == (
            "activated",
            "rejected",
            "unchanged",
        )
        assert again.reason.startswith("v2 (rejected) was fitted on these 300")
        assert [(r.version, r.status) for r in stored] == [(2, "rejected"), (1, "active")]

    def test_a_changed_active_calibrator_refits_and_a_rollback_is_kept(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 300)
        identity = CalibratorRecord(
            question_id="refund.eligible",
            question_version=1,
            method="platt",
            params={"a": 1.0, "b": 0.0},
            status="active",
            reason="test",
            train_count=0,
            holdout_count=0,
            evaluation={},
        )
        other = CalibratorRecord(
            question_id="refund.eligible",
            question_version=1,
            method="platt",
            params={"a": 0.5, "b": 0.0},
            status="candidate",
            reason="test",
            train_count=0,
            holdout_count=0,
            evaluation={},
        )

        async def work(job: RefitJob, calibrators: CalibratorRepository) -> Any:
            await calibrators.add(identity)  # v1, active
            beat = await job.refit("refund.eligible", 1)  # v2 replaces it
            # An operator rolls back to v1: the fit compared with v1 is not redone, so the
            # worker's next pass does not undo the rollback.
            await calibrators.activate(identity.id)
            kept = await job.refit("refund.eligible", 1)
            # Someone activates a calibrator the newest fit was never compared with.
            await calibrators.add(other)  # v3, candidate
            await calibrators.activate(other.id)
            refit = await job.refit("refund.eligible", 1)
            return beat, kept, refit, await calibrators.active("refund.eligible", 1)

        beat, kept, refit, active = run(with_repos(database_url, work))
        assert beat.outcome == "activated"
        assert kept.outcome == "unchanged"
        assert kept.reason.startswith("v2 (retired) was fitted")
        assert refit.outcome != "unchanged"
        assert refit.record is not None
        assert refit.record.version == 4
        assert refit.record.evaluation["inputs"]["incumbent_id"] == str(other.id)
        assert active is not None
        assert refit.outcome != "activated" or active.id == refit.record.id

    def test_fits_stored_before_inputs_were_recorded_are_refitted(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 300)
        legacy = CalibratorRecord(
            question_id="refund.eligible",
            question_version=1,
            method="platt",
            params={"a": 1.0, "b": 0.0},
            status="rejected",
            reason="test",
            train_count=0,
            holdout_count=0,
            evaluation={"split": "chronological"},
        )

        async def work(job: RefitJob, calibrators: CalibratorRepository) -> Any:
            await calibrators.add(legacy)
            return await job.refit("refund.eligible", 1)

        result = run(with_repos(database_url, work))
        assert result.outcome == "activated"
        assert result.record is not None
        assert result.record.version == 2


class TestRegistry:
    def record(self, status: str = "candidate", question: str = "q") -> CalibratorRecord:
        return CalibratorRecord(
            question_id=question,
            question_version=1,
            method="platt",
            params={"a": 1.0, "b": 0.0},
            status=status,
            reason="test",
            train_count=1,
            holdout_count=1,
            evaluation={},
        )

    def test_versions_activation_and_filters(self, database_url: str) -> None:
        async def work(_: RefitJob, repo: CalibratorRepository) -> Any:
            one = await repo.add(self.record("active"))
            two = await repo.add(self.record("active"))
            three = await repo.add(self.record("rejected"))
            other = await repo.add(self.record("active", question="r"))
            rolled_back = await repo.activate(one.id)
            return (
                [one, two, three, other, rolled_back],
                await repo.find(),
                await repo.find(question_id="q", status="retired"),
                await repo.find(question_version=2),
                await repo.find(limit=1),
                await repo.get(uuid.uuid4()),
                await repo.activate(uuid.uuid4()),
            )

        stored, everything, retired, none, limited, missing, missing_activate = run(
            with_repos(database_url, work)
        )
        one, two, three, other, rolled_back = stored
        assert [r.version for r in (one, two, three, other)] == [1, 2, 3, 1]
        assert rolled_back.id == one.id
        assert rolled_back.status == "active"
        assert [(r.question_id, r.version, r.status) for r in everything] == [
            ("q", 3, "rejected"),
            ("q", 2, "retired"),
            ("q", 1, "active"),
            ("r", 1, "active"),
        ]
        assert [r.version for r in retired] == [2]
        assert none == []
        assert len(limited) == 1
        assert missing is None
        assert missing_activate is None
        rebuilt = load_calibrator(one.method, one.params)
        assert rebuilt.calibrate(0.7, None, "x") == pytest.approx(0.7)

    def test_the_database_allows_one_active_per_question_version(self, database_url: str) -> None:
        with pytest.raises(IntegrityError):
            run(_insert(database_url, [self.record("active"), self.record("active")]))

    def test_concurrent_fits_get_distinct_versions(self, database_url: str) -> None:
        if database_url.startswith("sqlite"):
            pytest.skip("SQLite serialises writers; the version race needs PostgreSQL")

        async def work(_: RefitJob, repo: CalibratorRepository) -> Any:
            stored = await asyncio.gather(*(repo.add(self.record()) for _ in range(4)))
            return sorted(r.version for r in stored)

        assert run(with_repos(database_url, work)) == [1, 2, 3, 4]


@pytest.fixture
def client(database_url: str, example_catalog: QuestionCatalog) -> Iterator[TestClient]:
    app = create_app(
        Settings(database_url=database_url), catalog=example_catalog, backend=FakeBackend()
    )
    with TestClient(app) as test_client:
        yield test_client


class TestApi:
    def test_refit_list_get_and_activate(
        self, client: TestClient, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 300)
        response = client.post(
            "/v1/calibrators/refit", json={"question": "refund.eligible", "activate": False}
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert (body["question"], body["question_version"], body["outcome"]) == (
            "refund.eligible",
            1,
            "candidate",
        )
        calibrator = body["calibrator"]
        assert calibrator["status"] == "candidate"
        assert calibrator["trained_until"].startswith("2026-10-01T00:03:29")
        assert calibrator["activated_at"] is None

        listed = client.get("/v1/calibrators", params={"question": "refund.eligible"}).json()
        assert [c["id"] for c in listed["calibrators"]] == [calibrator["id"]]
        assert client.get("/v1/calibrators", params={"status": "active"}).json() == {
            "calibrators": []
        }

        fetched = client.get(f"/v1/calibrators/{calibrator['id']}")
        assert fetched.json()["evaluation"] == calibrator["evaluation"]
        activated = client.post(f"/v1/calibrators/{calibrator['id']}/activate")
        assert activated.status_code == 200
        assert activated.json()["status"] == "active"
        assert activated.json()["activated_at"] is not None

    def test_promotion_options(
        self, client: TestClient, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 300)
        add_active(database_url, platt(0.6))
        payload = {"question": "refund.eligible", "method": "platt"}
        tested = client.post(
            "/v1/calibrators/refit", json={**payload, "improvement_confidence": 0.95}
        ).json()
        assert tested["outcome"] == "rejected"
        assert tested["calibrator"]["evaluation"]["comparison"]["confidence"] == 0.95
        plain = client.post("/v1/calibrators/refit", json=payload).json()
        assert plain["outcome"] == "activated"
        assert plain["calibrator"]["evaluation"]["comparison"]["cleared"]
        unchanged = client.post("/v1/calibrators/refit", json=payload).json()
        assert (unchanged["outcome"], unchanged["calibrator"]) == ("unchanged", None)
        forced = client.post("/v1/calibrators/refit", json={**payload, "force": True}).json()
        assert forced["outcome"] == "rejected"
        assert forced["calibrator"]["version"] == plain["calibrator"]["version"] + 1

    def test_skipped_and_errors(
        self, client: TestClient, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "ticket.handling_minutes", 10)
        skipped = client.post(
            "/v1/calibrators/refit", json={"question": "ticket.handling_minutes", "version": 1}
        ).json()
        assert (skipped["outcome"], skipped["labeled"], skipped["calibrator"]) == (
            "skipped",
            10,
            None,
        )
        assert client.post("/v1/calibrators/refit", json={"question": "nope"}).status_code == 404
        bad = client.post(
            "/v1/calibrators/refit",
            json={"question": "ticket.handling_minutes", "method": "temperature", "min_count": 2},
        )
        assert bad.status_code == 422
        assert "temperature scaling needs" in bad.json()["detail"]
        for payload in (
            {"question": "q", "holdout": 1},
            {"question": "q", "method": "beta"},
            {"question": "q", "improvement_confidence": 1},
            {"question": "q", "min_improvement": -0.1},
        ):
            assert client.post("/v1/calibrators/refit", json=payload).status_code == 422
        unknown = uuid.uuid4()
        assert client.get(f"/v1/calibrators/{unknown}").status_code == 404
        assert client.post(f"/v1/calibrators/{unknown}/activate").status_code == 404
        assert client.get("/v1/calibrators", params={"status": "great"}).status_code == 422


class TestCli:
    def test_refit_list_show_activate(
        self, database_url: str, example_catalog: QuestionCatalog, monkeypatch: Any
    ) -> None:
        seed_fake(database_url, example_catalog, "ticket.queue", 300)
        monkeypatch.setenv("DGATE_QUESTIONS_FILE", "examples/questions.yaml")
        args = ["--url", database_url]
        refit = runner.invoke(cli, ["calibrators", "refit", "ticket.queue", "--no-activate", *args])
        assert refit.exit_code == 0, refit.output
        assert refit.output.startswith("ticket.queue@v1")
        assert "candidate" in refit.output
        calibrator_id = refit.output.strip().split()[-1].rstrip("]")

        listed = runner.invoke(cli, ["calibrators", "list", *args])
        assert listed.exit_code == 0, listed.output
        header, line = listed.output.splitlines()
        assert header.split()[:4] == ["question", "ver", "method", "status"]
        assert line.split()[:2] == ["ticket.queue@v1", "1"]
        assert line.split()[3] == "candidate"

        shown = runner.invoke(cli, ["calibrators", "show", calibrator_id, *args])
        assert shown.exit_code == 0, shown.output
        assert json.loads(shown.output)["id"] == calibrator_id

        activated = runner.invoke(cli, ["calibrators", "activate", calibrator_id, *args])
        assert activated.exit_code == 0, activated.output
        assert activated.output.startswith("activated ticket.queue@v1 v1")

        empty = runner.invoke(cli, ["calibrators", "list", "--status", "rejected", *args])
        assert empty.output.strip() == "no calibrators"

    def test_refit_all_json_and_options(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 200)
        args = ["calibrators", "refit", "--all", "--url", database_url]
        result = runner.invoke(cli, [*args, "--json", "--method", "platt", "--holdout", "0.25"])
        assert result.exit_code == 0, result.output
        [only] = json.loads(result.output)["results"]
        assert only["outcome"] == "activated"
        assert only["calibrator"]["method"] == "platt"
        assert only["calibrator"]["holdout_count"] == 50
        window = runner.invoke(
            cli, [*args, "--since", "2026-10-02T00:00:00", "--until", "2026-10-03T00:00:00"]
        )
        # --all picks question versions with labels; the window then leaves none to fit.
        assert "skipped    n=0" in window.output
        skipped = runner.invoke(
            cli,
            [
                "calibrators",
                "refit",
                "refund.eligible",
                "--version",
                "1",
                "--min-count",
                "500",
                "--url",
                database_url,
            ],
        )
        assert "skipped" in skipped.output

    def test_promotion_options(self, database_url: str, example_catalog: QuestionCatalog) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 300)
        add_active(database_url, platt(0.6))
        base = ["calibrators", "refit", "--all", "--method", "platt", "--url", database_url]
        tested = runner.invoke(cli, [*base, "--improvement-confidence", "0.95"])
        assert tested.exit_code == 0, tested.output
        assert "rejected" in tested.output
        assert "95% lower bound" in tested.output
        margin = runner.invoke(cli, [*base, "--min-improvement", "0.02", "--json"])
        [only] = json.loads(margin.output)["results"]
        assert only["outcome"] == "rejected"
        comparison = only["calibrator"]["evaluation"]["comparison"]
        assert (comparison["min_improvement"], comparison["confidence"]) == (0.02, None)
        plain = runner.invoke(cli, [*base, "--json"])
        assert json.loads(plain.output)["results"][0]["outcome"] == "activated"
        unchanged = runner.invoke(cli, base)
        assert unchanged.exit_code == 0, unchanged.output
        assert "unchanged  n=300" in unchanged.output
        assert "nothing new to fit" in unchanged.output
        assert "[v" not in unchanged.output
        forced = runner.invoke(cli, [*base, "--force"])
        assert "rejected" in forced.output
        assert "[v5 " in forced.output

    def test_errors(self, sqlite_url: str, example_catalog: QuestionCatalog) -> None:
        base = ["calibrators", "refit", "--url", sqlite_url]
        assert runner.invoke(cli, base).exit_code == 2
        assert runner.invoke(cli, [*base, "q", "--all"]).exit_code == 2
        assert runner.invoke(cli, [*base, "--all", "--method", "beta"]).exit_code == 2
        assert runner.invoke(cli, [*base, "--all"]).output.strip() == "no labeled decisions"
        unknown = runner.invoke(cli, [*base, "nope", "-q", "examples/questions.yaml"])
        assert unknown.exit_code == 1
        seed_fake(sqlite_url, example_catalog, "ticket.handling_minutes", 5)
        bad = runner.invoke(cli, [*base, "--all", "--method", "temperature", "--min-count", "2"])
        assert bad.exit_code == 1
        assert "temperature scaling needs" in bad.output
        for command in ("show", "activate"):
            assert runner.invoke(cli, ["calibrators", command, "x"]).exit_code == 2
            missing = runner.invoke(
                cli, ["calibrators", command, str(uuid.uuid4()), "--url", sqlite_url]
            )
            assert missing.exit_code == 1


def test_fake_calibrate_prints_every_method() -> None:
    result = runner.invoke(
        cli, ["fake-calibrate", "-q", "examples/questions.yaml", "-n", "600", "--holdout", "0.5"]
    )
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0].split()[:2] == ["question", "method"]
    methods = [line.split()[0] if line.startswith(" ") else line.split()[1] for line in lines[1:]]
    # Predicate and choice: raw, platt, isotonic, temperature. Score: raw, platt, isotonic.
    assert methods == ["raw", "platt", "isotonic", "temperature"] * 2 + [
        "raw",
        "platt",
        "isotonic",
    ]
    assert "temperature=" in result.output
    assert "knots" in result.output
    assert runner.invoke(cli, ["fake-calibrate", "-q", "missing.yaml"]).exit_code == 1
