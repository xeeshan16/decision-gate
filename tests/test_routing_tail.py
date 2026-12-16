"""Promoting calibrators on the routing tail: the comparison, the refit job and its surfaces."""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from decision_gate.app import create_app
from decision_gate.backends import FakeBackend
from decision_gate.calibrators import (
    CalibrationData,
    CalibrationError,
    PlattCalibrator,
    TemperatureScaler,
    fit_calibrator,
)
from decision_gate.cli import app as cli
from decision_gate.config import Settings
from decision_gate.db import make_engine, make_sessionmaker
from decision_gate.db.repository import CalibratorRepository, LabeledRow
from decision_gate.questions import QuestionCatalog
from decision_gate.refit import (
    RefitJob,
    RoutingTail,
    TailComparison,
    TailSide,
    TailVerdict,
    compare_on_routing_tail,
    first_after,
    keeps_order,
)
from decision_gate.routing import RoutingPolicy, parse_routing
from decision_gate.worker import build_worker
from tests.conftest import EXAMPLES
from tests.test_refit import BASE, add_active, platt, run, runner, seed_fake, with_repos

# A loose budget and small minimums, so a few hundred test decisions can select thresholds.
LOOSE = RoutingTail(max_error_rate=0.3, min_labeled=10, min_accepted=10)
# The same, for a policy that routes on raw scores while no calibrator is active.
RAW_OK = RoutingTail(max_error_rate=0.3, min_labeled=10, min_accepted=10, require_calibrator=False)


def separable(n: int, seed: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Scores where 70% are right and score above 0.5, and the wrong ones all score 0."""
    rng = np.random.default_rng(seed)
    correct = (rng.uniform(0.0, 1.0, n) < 0.7).astype(np.float64)
    scores = np.where(correct == 1.0, rng.uniform(0.5, 1.0, n), 0.0)
    return scores, correct


def ranked(n: int, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Scores and outcomes where a higher score really is more likely to be right."""
    rng = np.random.default_rng(seed)
    scores = rng.uniform(0.0, 1.0, n)
    correct = (rng.uniform(0.0, 1.0, n) < scores).astype(np.float64)
    return scores, correct


class TestTailSide:
    def test_errors_are_priced_at_the_budget(self) -> None:
        def side(errors: int) -> TailSide:
            return TailSide(
                threshold=0.5,
                selected_on=300,
                total=200,
                accepted=100,
                errors=errors,
                max_error_rate=0.05,
            )

        # Erring at exactly the budget is worth nothing; below it pays, above it costs.
        assert side(5).net_coverage == pytest.approx(0.0)
        assert side(0).net_coverage == pytest.approx(0.5)
        assert side(10).net_coverage == pytest.approx(-0.5)
        assert side(5).error_rate == pytest.approx(0.05)
        assert side(5).describe() == "auto >= 0.5000: 50.0% automated, 5.0% wrong (5/100)"

    def test_nothing_automated(self) -> None:
        none = TailSide(None, 40, total=0, accepted=0, errors=0, max_error_rate=0.1)
        assert (none.coverage, none.error_rate, none.net_coverage) == (0.0, None, 0.0)
        assert none.describe() == "automates nothing (selected on 40)"
        idle = TailSide(0.9, 40, total=10, accepted=0, errors=0, max_error_rate=0.1)
        assert idle.describe() == "auto >= 0.9000: 0.0% automated, - wrong (0/0)"
        assert idle.as_dict() == {
            "threshold": 0.9,
            "selected_on": 40,
            "total": 10,
            "accepted": 0,
            "errors": 0,
            "coverage": 0.0,
            "error_rate": None,
            "net_coverage": 0.0,
        }


class TestCompareOnRoutingTail:
    def test_strictly_increasing_maps_tie(self) -> None:
        scores, correct = ranked(600)
        # Squaring keeps the order: the same decisions are automated at different numbers.
        tail = compare_on_routing_tail(scores**2, scores, correct, LOOSE)
        assert tail.verdict == "tie"
        assert tail.incumbent.threshold is not None
        assert tail.candidate.threshold == pytest.approx(tail.incumbent.threshold**2)
        assert tail.candidate.accepted == tail.incumbent.accepted > 0
        assert (tail.mean_gain, tail.std_error) == (0.0, 0.0)
        assert tail.candidate.selected_on == tail.incumbent.selected_on == 300
        assert tail.candidate.total == 300

    def test_the_better_ranking_wins_and_the_worse_loses(self) -> None:
        scores, correct = ranked(600)
        noise = np.random.default_rng(11).uniform(0.0, 1.0, 600)
        better = compare_on_routing_tail(scores, noise, correct, LOOSE)
        assert better.verdict == "better"
        assert better.mean_gain == pytest.approx(
            better.candidate.net_coverage - better.incumbent.net_coverage
        )
        assert better.candidate.net_coverage > 0
        assert better.lower_bound > 0
        worse = compare_on_routing_tail(noise, scores, correct, LOOSE)
        assert worse.verdict == "worse"
        assert worse.upper_bound < 0
        assert worse.mean_gain == pytest.approx(-better.mean_gain)
        assert worse.describe("active v2").startswith("net coverage ")
        assert worse.summary("active v2").startswith("routing tail worse against active v2 (")

    def test_a_small_gain_is_inconclusive(self) -> None:
        scores, correct = ranked(400)
        plain = compare_on_routing_tail(scores, scores, correct, LOOSE)
        threshold = plain.incumbent.threshold
        assert threshold is not None
        # Lift one correct, unautomated decision on the newer half above the threshold:
        # the candidate automates exactly one more correct decision.
        check = np.arange(200, 400)
        j = int(check[(scores[check] < threshold) & (correct[check] == 1.0)][0])
        candidate = scores.copy()
        candidate[j] = 1.0
        one = compare_on_routing_tail(candidate, scores, correct, LOOSE)
        assert one.mean_gain == pytest.approx(1 / 200)
        assert one.lower_bound < 0 < one.mean_gain < one.upper_bound
        assert one.verdict == "inconclusive"
        assert not one.decisive
        assert "95% bounds -0.00" in one.summary("raw")
        # One decision more has a standard error as large as the gain itself, so it only
        # counts below 84% confidence (z < 1).
        loose = RoutingTail(max_error_rate=0.3, confidence=0.6, min_labeled=10, min_accepted=10)
        assert compare_on_routing_tail(candidate, scores, correct, loose).verdict == "better"

    def test_an_incumbent_that_automates_nothing(self) -> None:
        scores, correct = separable(600)
        tail = compare_on_routing_tail(scores, None, correct, LOOSE)
        assert tail.incumbent.threshold is None
        assert tail.incumbent.selected_on == 0
        assert tail.verdict == "better"
        assert tail.describe("no calibrator").endswith(
            "no calibrator automates nothing (selected on 0))"
        )

    def test_each_side_selects_only_on_the_decisions_routing_would_let_it_use(self) -> None:
        scores, correct = ranked(900)
        # The same scores, but the candidate may only select on the 100 decisions just
        # before the check (a fresh fit that reorders decisions), the incumbent on all 600.
        tail = compare_on_routing_tail(
            scores, scores, correct, LOOSE, check_start=600, candidate_from=500
        )
        assert (tail.candidate.selected_on, tail.incumbent.selected_on) == (100, 600)
        assert tail.candidate.total == 300
        strict = RoutingTail(max_error_rate=0.3, min_labeled=200, min_accepted=10)
        clean, right = separable(900)
        starved = compare_on_routing_tail(
            clean, clean, right, strict, check_start=600, candidate_from=500
        )
        # Below min_labeled routing automates nothing, so the incumbent's tier wins.
        assert starved.candidate.threshold is None
        assert starved.incumbent.threshold is not None
        assert starved.verdict == "worse"
        # A start past the check is clamped to it: nothing to select on.
        late = compare_on_routing_tail(scores, scores, correct, LOOSE, incumbent_from=2000)
        assert late.incumbent.selected_on == 0
        with pytest.raises(CalibrationError, match="within the data"):
            compare_on_routing_tail(scores, scores, correct, LOOSE, check_start=901)
        with pytest.raises(CalibrationError, match="within the data"):
            compare_on_routing_tail(scores, scores, correct, LOOSE, candidate_from=-1)

    def test_too_few_decisions_to_select_automate_nothing(self) -> None:
        scores, correct = ranked(100)
        strict = RoutingTail(max_error_rate=0.3, min_labeled=51, min_accepted=10)
        tail = compare_on_routing_tail(scores, 1 - scores, correct, strict)
        assert tail.candidate.threshold is tail.incumbent.threshold is None
        assert tail.verdict == "tie"
        assert tail.summary("raw") == "routing tail ties with raw (net coverage 0.0% each)"

    def test_one_decision_has_nothing_to_check(self) -> None:
        none = compare_on_routing_tail(np.array([0.9]), np.array([0.2]), np.array([1.0]), LOOSE)
        assert (none.candidate.selected_on, none.candidate.total) == (1, 0)
        assert none.verdict == "tie"
        # One measured decision: no spread, so no evidence either way.
        # Fifty right answers: one measured, the rest select a threshold.
        one = compare_on_routing_tail(np.full(50, 0.9), None, np.ones(50), LOOSE, check_start=49)
        assert one.std_error is None
        assert (one.lower_bound, one.upper_bound) == (-np.inf, np.inf)
        assert one.verdict == "inconclusive"
        assert "95% bounds -inf..+inf" in one.describe("raw")
        assert (one.as_dict()["lower_bound"], one.as_dict()["upper_bound"]) == (None, None)

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ({"max_error_rate": 0.0}, "max_error_rate"),
            ({"max_error_rate": 1.0}, "max_error_rate"),
            ({"max_error_rate": 0.1, "confidence": 1.0}, "confidence"),
            ({"max_error_rate": 0.1, "bound": "normal"}, "unknown bound"),
            ({"max_error_rate": 0.1, "min_labeled": 0}, "min_labeled"),
            ({"max_error_rate": 0.1, "min_accepted": 0}, "min_accepted"),
        ],
    )
    def test_invalid_rules(self, options: dict[str, Any], message: str) -> None:
        with pytest.raises(CalibrationError, match=message):
            RoutingTail(**options)


class TestEligibility:
    def test_keeps_order_matches_routing(self) -> None:
        two = CalibrationData(
            np.array([0.7]), np.array([1.0]), ({"true": 0.7, "false": 0.3},), ("true",), ("true",)
        )
        three = CalibrationData(
            np.array([0.5]), np.array([1.0]), ({"a": 0.5, "b": 0.3, "c": 0.2},), ("a",), ("a",)
        )
        plain = CalibrationData(np.array([0.7]), np.array([1.0]))
        assert keeps_order(PlattCalibrator(a=0.5, b=0.1), plain)
        assert not keeps_order(PlattCalibrator(a=-0.5, b=0.1), plain)
        assert keeps_order(TemperatureScaler(temperature=2.0), two)
        assert not keeps_order(TemperatureScaler(temperature=2.0), three)
        assert not keeps_order(TemperatureScaler(temperature=2.0), plain)
        isotonic = fit_calibrator("isotonic", CalibrationData(*ranked(300)))
        assert not keeps_order(isotonic, plain)

    def test_first_after(self) -> None:
        def row(seconds: int | None, naive: bool = False) -> LabeledRow:
            moment = None if seconds is None else BASE + timedelta(seconds=seconds)
            if moment is not None and naive:
                moment = moment.replace(tzinfo=None)
            return LabeledRow("q", 1, "f", "m", 0.5, True, None, True, True, created_at=moment)

        rows = [row(0), row(1, naive=True), row(2), row(3)]
        assert first_after(rows, None) == 0
        assert first_after(rows, BASE + timedelta(seconds=1)) == 2
        assert first_after(rows, (BASE + timedelta(seconds=1)).replace(tzinfo=None)) == 2
        assert first_after(rows, BASE + timedelta(days=1)) == 4
        assert first_after([row(None)], BASE) == 0


class TestPolicy:
    def test_the_policy_names_its_tail(self) -> None:
        policy = RoutingPolicy(max_error_rate=0.08, confidence=0.9, bound="wilson", min_labeled=150)
        assert policy.routing_tail() is None
        assert RoutingPolicy(calibrator_promotion="log_loss").routing_tail() is None
        routed = policy.model_copy(update={"calibrator_promotion": "routing"})
        assert routed.routing_tail() == RoutingTail(
            max_error_rate=0.08, confidence=0.9, bound="wilson", min_labeled=150, min_accepted=100
        )
        raw = RoutingPolicy(require_calibrator=False)
        assert not raw.auto_tail().require_calibrator

    def test_fingerprints_do_not_change_while_unset(self) -> None:
        # The value from before the field existed (see test_label_delay).
        assert RoutingPolicy().fingerprint() == "3dff4724f93d273c"
        assert "calibrator_promotion" not in RoutingPolicy().stored()
        routed = RoutingPolicy(calibrator_promotion="routing")
        assert routed.stored()["calibrator_promotion"] == "routing"
        assert routed.fingerprint() != RoutingPolicy().fingerprint()
        with pytest.raises(ValueError, match="calibrator_promotion"):
            RoutingPolicy(calibrator_promotion="brier")


def _fake_tail(verdict: TailVerdict) -> Any:
    """A stand-in for compare_on_routing_tail that always returns ``verdict``."""

    def fake(
        candidate: Any, incumbent: Any, correct: Any, rule: RoutingTail, **_: Any
    ) -> TailComparison:
        side = TailSide(0.8, 10, 10, 5, 0, rule.max_error_rate)
        return TailComparison(rule, side, side, 0.0, 0.0, 0.0, 0.0, verdict)

    return fake


class TestRefitJob:
    def test_a_monotone_candidate_ties_and_log_loss_decides(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 300)

        async def work(job: RefitJob, _: CalibratorRepository) -> Any:
            first = await job.refit("refund.eligible", 1, method="platt", routing_tail=RAW_OK)
            same = await job.refit("refund.eligible", 1, method="platt", routing_tail=RAW_OK)
            other = await job.refit(
                "refund.eligible",
                1,
                method="platt",
                routing_tail=RoutingTail(max_error_rate=0.2, min_labeled=10, min_accepted=10),
            )
            return first, same, other

        first, same, other = run(with_repos(database_url, work))
        # Platt with a positive slope ranks like the raw scores, so the tail cannot tell
        # them apart and the held-out log loss decides.
        assert first.outcome == "activated", first.reason
        assert first.reason.startswith("routing tail ties with raw (net coverage ")
        evaluation = first.record.evaluation
        assert evaluation["routing_tail"]["verdict"] == "tie"
        assert evaluation["routing_tail"]["check_count"] == 45
        assert evaluation["inputs"]["routing_tail"] == RAW_OK.as_dict()
        assert same.outcome == "unchanged"
        # Another budget is another input; the identical fit then ties and is rejected.
        assert other.outcome == "rejected"
        assert other.reason.startswith("routing tail ties with active v1 ")
        assert "does not beat active v1 (platt)" in other.reason

    def test_a_better_auto_tier_replaces_a_reversed_incumbent(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 600)
        # A negative slope ranks the decisions backwards: its auto tier is the worst one.
        add_active(database_url, platt(-1.0))

        async def work(job: RefitJob, _: CalibratorRepository) -> Any:
            return await job.refit("refund.eligible", 1, method="platt", routing_tail=LOOSE)

        result = run(with_repos(database_url, work))
        assert result.outcome == "activated", result.reason
        assert "and routes better than active v1: net coverage" in result.reason
        tail = result.record.evaluation["routing_tail"]
        assert tail["verdict"] == "better"
        assert tail["candidate"]["net_coverage"] > tail["incumbent"]["net_coverage"]

    def test_the_replay_gives_each_side_the_decisions_routing_would(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 600)

        async def first(job: RefitJob, calibrators: CalibratorRepository) -> Any:
            fit = await job.refit("refund.eligible", 1, method="isotonic", activate=False)
            assert fit.record is not None
            return await calibrators.activate(fit.record.id)

        assert run(with_repos(database_url, first)).status == "active"
        seed_fake(database_url, example_catalog, "refund.eligible", 600, start=600)

        async def again(job: RefitJob, _: CalibratorRepository) -> Any:
            options: dict[str, Any] = {"routing_tail": LOOSE, "activate": False}
            isotonic = await job.refit("refund.eligible", 1, method="isotonic", **options)
            fitted = await job.refit("refund.eligible", 1, method="platt", **options)
            return isotonic, fitted

        isotonic, fitted = run(with_repos(database_url, again))
        # 1,200 rows: 840 train, 360 held out, measured from row 1,020. The active
        # isotonic fit was trained on rows 0-419, so routing could select on 420-1,019.
        tail = isotonic.record.evaluation["routing_tail"]
        assert tail["check_count"] == 180
        assert tail["incumbent"]["selected_on"] == 600
        # A new isotonic fit only on the held-out rows before the check...
        assert tail["candidate"]["selected_on"] == 180
        # ...while Platt with a positive slope keeps the order and may use them all.
        assert fitted.record.evaluation["routing_tail"]["candidate"]["selected_on"] == 1020

    def test_the_tail_overrules_log_loss_both_ways(
        self, database_url: str, example_catalog: QuestionCatalog, monkeypatch: Any
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 300)
        # The identity calibrator scores like raw: a fitted Platt beats it on log loss.
        add_active(database_url, platt(1.0))
        monkeypatch.setattr("decision_gate.refit.compare_on_routing_tail", _fake_tail("worse"))

        async def refit(job: RefitJob, _: CalibratorRepository) -> Any:
            return await job.refit(
                "refund.eligible", 1, method="platt", routing_tail=LOOSE, force=True
            )

        kept = run(with_repos(database_url, refit))
        assert kept.outcome == "rejected"
        assert kept.reason.startswith("platt routes worse than active v1: net coverage")
        assert kept.record.evaluation["comparison"]["cleared"]  # log loss alone would promote

        # Fitted again on the same data, the copy only ties the new active fit on log loss.
        run(with_repos(database_url, lambda job, _: job.refit("refund.eligible", 1, force=True)))
        monkeypatch.setattr("decision_gate.refit.compare_on_routing_tail", _fake_tail("better"))
        promoted = run(with_repos(database_url, refit))
        assert promoted.outcome == "activated"
        assert not promoted.record.evaluation["comparison"]["cleared"]
        assert "routes better than active v3: net coverage" in promoted.reason

        # Inconclusive: log loss decides, and the reason says what the tail found.
        monkeypatch.setattr(
            "decision_gate.refit.compare_on_routing_tail", _fake_tail("inconclusive")
        )
        undecided = run(with_repos(database_url, refit))
        assert undecided.outcome == "rejected"
        assert undecided.reason.startswith("routing tail inconclusive against active v")
        assert "does not beat active" in undecided.reason

    def test_without_a_calibrator_a_required_one_competes_with_nothing(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 600)
        # A tier this strict cannot be selected on the held-out decisions: the fit
        # automates nothing, exactly like no calibrator, and log loss decides.
        strict = RoutingTail(max_error_rate=0.3, min_labeled=10_000)

        async def work(job: RefitJob, _: CalibratorRepository) -> Any:
            return await job.refit("refund.eligible", 1, method="platt", routing_tail=strict)

        first = run(with_repos(database_url, work))
        assert first.outcome == "activated"
        assert first.reason.startswith("routing tail ties with no calibrator (net coverage 0.0%")
        tail = first.record.evaluation["routing_tail"]
        assert tail["incumbent"]["selected_on"] == 0
        assert tail["rule"]["require_calibrator"] is True

    def test_refit_all_takes_a_tail_per_question(
        self, database_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(database_url, example_catalog, "refund.eligible", 200)
        seed_fake(database_url, example_catalog, "ticket.queue", 200)

        def tail_for(question_id: str) -> RoutingTail | None:
            return LOOSE if question_id == "ticket.queue" else None

        async def work(job: RefitJob, _: CalibratorRepository) -> Any:
            return await job.refit_all(tail_for=tail_for, method="platt")

        results = {r.question_id: r for r in run(with_repos(database_url, work))}
        assert "routing_tail" not in results["refund.eligible"].record.evaluation
        assert results["ticket.queue"].record.evaluation["routing_tail"]["rule"] == LOOSE.as_dict()


ROUTED = {"max_error_rate": 0.3, "min_labeled": 10, "min_accepted": 10}


class TestSurfaces:
    def test_the_worker_promotes_on_the_policy_tail(
        self, sqlite_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(sqlite_url, example_catalog, "refund.eligible", 300)
        routing = parse_routing(
            {"questions": {"refund.eligible": {**ROUTED, "calibrator_promotion": "routing"}}}
        )

        async def one_pass() -> Any:
            engine = make_engine(sqlite_url)
            try:
                gate = build_worker(
                    engine,
                    example_catalog.questions,
                    routing,
                    clock=lambda: BASE + timedelta(days=1),
                )
                await gate.run_once()
                repository = CalibratorRepository(make_sessionmaker(engine))
                return await repository.find(question_id="refund.eligible", limit=1)
            finally:
                await engine.dispose()

        [record] = run(one_pass())
        assert record.evaluation["routing_tail"]["rule"]["max_error_rate"] == 0.3
        assert record.evaluation["inputs"]["routing_tail"]["min_labeled"] == 10

    def test_the_api_reads_the_question_policy(
        self, sqlite_url: str, example_catalog: QuestionCatalog
    ) -> None:
        seed_fake(sqlite_url, example_catalog, "refund.eligible", 300)
        app = create_app(
            Settings(database_url=sqlite_url),
            catalog=example_catalog,
            backend=FakeBackend(),
            routing=parse_routing({"questions": {"refund.eligible": ROUTED}}),
        )
        with TestClient(app) as client:
            payload = {"question": "refund.eligible", "promote_on": "routing"}
            response = client.post("/v1/calibrators/refit", json=payload)
            assert response.status_code == 200, response.text
            tail = response.json()["calibrator"]["evaluation"]["routing_tail"]
            assert tail["rule"]["max_error_rate"] == 0.3
            no_policy = client.post(
                "/v1/calibrators/refit", json={"question": "ticket.queue", "promote_on": "routing"}
            )
            assert no_policy.status_code == 422
            assert "needs a routing policy" in no_policy.json()["detail"]
            bad = client.post(
                "/v1/calibrators/refit", json={"question": "refund.eligible", "promote_on": "ece"}
            )
            assert bad.status_code == 422

    def test_the_cli_reads_the_routing_file(
        self, sqlite_url: str, example_catalog: QuestionCatalog, tmp_path: Any
    ) -> None:
        seed_fake(sqlite_url, example_catalog, "refund.eligible", 300)
        seed_fake(sqlite_url, example_catalog, "ticket.queue", 300)
        path = tmp_path / "routing.yaml"
        path.write_text(
            "questions:\n  refund.eligible:\n"
            + "".join(f"    {k}: {v}\n" for k, v in ROUTED.items())
        )
        base = ["calibrators", "refit", "--url", sqlite_url, "-r", str(path), "--json"]
        one = runner.invoke(
            cli,
            [
                *base,
                "refund.eligible",
                "-q",
                str(EXAMPLES / "questions.yaml"),
                "--promote-on",
                "routing",
            ],
        )
        assert one.exit_code == 0, one.output
        [result] = json.loads(one.output)["results"]
        assert result["calibrator"]["evaluation"]["routing_tail"]["rule"]["min_accepted"] == 10

        every = runner.invoke(cli, [*base, "--all", "--force", "--promote-on", "routing"])
        assert every.exit_code == 0, every.output
        tails = {
            r["question"]: "routing_tail" in r["calibrator"]["evaluation"]
            for r in json.loads(every.output)["results"]
        }
        # ticket.queue has no policy in the file: it is refitted on log loss alone.
        assert tails == {"refund.eligible": True, "ticket.queue": False}

        unrouted = runner.invoke(
            cli,
            [
                *base,
                "ticket.queue",
                "-q",
                str(EXAMPLES / "questions.yaml"),
                "--promote-on",
                "routing",
            ],
        )
        assert unrouted.exit_code == 2
        assert "no routing policy for ticket.queue" in unrouted.output
        bad = runner.invoke(cli, [*base, "--all", "--promote-on", "ece"])
        assert bad.exit_code == 2

    def test_routing_check_shows_the_promotion(self, tmp_path: Any) -> None:
        path = tmp_path / "routing.yaml"
        path.write_text("questions:\n  refund.eligible:\n    calibrator_promotion: routing\n")
        result = runner.invoke(
            cli, ["routing", "check", str(path), "-q", str(EXAMPLES / "questions.yaml")]
        )
        assert result.exit_code == 0, result.output
        assert "calibrators promoted on the routing tail" in result.output
