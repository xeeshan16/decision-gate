"""The segment gate outside routing refreshes: in routing-tail replays and shadow comparisons."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from decision_gate.app import create_app
from decision_gate.backends import FakeBackend
from decision_gate.calibrators import CalibrationError
from decision_gate.cli import app as cli
from decision_gate.config import Settings
from decision_gate.db import make_engine, make_sessionmaker
from decision_gate.db.models import DecisionRecord, OutcomeRecord, ShadowDecisionRecord
from decision_gate.db.repository import CalibratorRepository
from decision_gate.db.shadow import PairedRow, ShadowRepository
from decision_gate.questions import PredicateQuestion, QuestionCatalog
from decision_gate.refit import RefitJob, RoutingTail, compare_on_routing_tail
from decision_gate.routing import RoutingPolicy
from decision_gate.segment_gate import (
    NO_SEGMENT,
    eligible_segments,
    gate_tier,
    in_segments,
)
from decision_gate.shadow import _verdict, compare
from tests.conftest import EXAMPLES
from tests.test_refit import BASE, _insert, run, with_repos
from tests.test_segments import seed

# A 15% budget, and enough accepted decisions per step that a fixed-sequence test can pass.
TAIL = RoutingTail(max_error_rate=0.15, min_labeled=10, min_accepted=100, require_calibrator=False)
GATED = RoutingTail(
    max_error_rate=0.15,
    min_labeled=10,
    min_accepted=100,
    require_calibrator=False,
    min_segment_labeled=50,
)


def hidden_corner(n: int = 1200, seed: int = 0) -> tuple[list[str | None], np.ndarray, np.ndarray]:
    """Every eighth decision is 'free' and right 55% of the time; 'pro' is always right.

    The scores say nothing about which is which, so a pooled threshold accepts both: about
    6% wrong overall, within a 15% budget, while 'free' alone is far over it.
    """
    rng = np.random.default_rng(seed)
    segments: list[str | None] = ["free" if i % 8 == 0 else "pro" for i in range(n)]
    correct = np.array([float(rng.random() < (0.55 if s == "free" else 1.0)) for s in segments])
    scores = 0.9 + 0.05 * (rng.random(n) - 0.5)
    return segments, correct, scores


class TestGateTier:
    def test_holds_back_a_segment_over_budget(self) -> None:
        segments, correct, scores = hidden_corner()
        tier = gate_tier(
            scores,
            correct,
            segments,
            min_segment_labeled=50,
            target_precision=0.85,
            confidence=0.95,
            bound="clopper-pearson",
            min_accepted=100,
        )
        assert tier.threshold is not None
        assert tier.selected_on == 1200
        assert tier.automated == frozenset({"pro"})
        assert tier.held_back() == ["free"]
        assert tier.evidence["free"].status == "over_budget"
        accepted = tier.accepts(scores, segments)
        assert not accepted[[s == "free" for s in segments]].any()
        assert accepted.sum() == int(
            ((scores >= tier.threshold) & (np.array(segments) == "pro")).sum()
        )

    def test_segments_with_few_labels_are_left_out_of_selection(self) -> None:
        segments: list[str | None] = ["big"] * 300 + ["small"] * 20 + [None] * 30
        correct = np.ones(350)
        scores = np.linspace(0.5, 1.0, 350)
        tier = gate_tier(
            scores, correct, segments, min_segment_labeled=50, target_precision=0.9,
            confidence=0.95, bound="clopper-pearson", min_accepted=50,
        )  # fmt: skip
        assert tier.selected_on == 300
        assert tier.automated == frozenset({"big"})
        assert {n: e.status for n, e in tier.evidence.items()} == {
            "big": "auto",
            "small": "few_labels",
            NO_SEGMENT: "few_labels",
        }
        # Decisions without a segment are never automated, whatever they score.
        assert not tier.accepts(np.ones(3), [None, "small", "nobody"]).any()
        assert tier.accepts(np.ones(1), ["big"]).all()

    def test_too_few_to_select_on_automates_nothing(self) -> None:
        tier = gate_tier(
            np.ones(40), np.ones(40), ["a"] * 40, min_segment_labeled=10, target_precision=0.9,
            confidence=0.95, bound="clopper-pearson", min_accepted=5, min_labeled=50,
        )  # fmt: skip
        assert tier.selection is None
        assert tier.threshold is None
        assert tier.selected_on == 40
        assert tier.evidence["a"].accepted == 0
        assert not tier.accepts(np.ones(2), ["a", "a"]).any()

    def test_helpers_and_errors(self) -> None:
        assert eligible_segments(["a", "a", "b", None, None], 2) == {"a"}
        assert in_segments(["a", None, "b"], {"a", "b"}).tolist() == [True, False, True]
        with pytest.raises(ValueError, match="same length"):
            gate_tier(
                np.ones(3), np.ones(2), ["a"] * 3, min_segment_labeled=1, target_precision=0.9,
                confidence=0.95, bound="wilson", min_accepted=1,
            )  # fmt: skip


class TestRoutingTail:
    def test_the_gated_replay_holds_back_what_routing_would(self) -> None:
        segments, correct, scores = hidden_corner()
        pooled = compare_on_routing_tail(scores, None, correct, TAIL, segments=segments)
        gated = compare_on_routing_tail(scores, None, correct, GATED, segments=segments)
        # Pooled, the 'free' errors are inside the auto tier and cost net coverage.
        assert pooled.candidate.errors > 20
        assert pooled.candidate.held_back is None
        assert "held_back" not in pooled.candidate.as_dict()
        # Gated, routing would verify 'free' instead, so the replay does too.
        assert gated.candidate.threshold == pooled.candidate.threshold
        assert gated.candidate.held_back == ("free",)
        assert gated.candidate.errors == 0
        check = segments[600:]
        assert gated.candidate.accepted == sum(
            1 for s, x in zip(check, scores[600:], strict=True)
            if s == "pro" and x >= gated.candidate.threshold
        )  # fmt: skip
        assert gated.candidate.as_dict()["held_back"] == ["free"]
        assert gated.candidate.describe().endswith(", held back: free")
        assert gated.candidate.net_coverage > pooled.candidate.net_coverage

    def test_each_side_is_gated_on_its_own_evidence(self) -> None:
        """A calibrator that ranks a segment's errors low keeps that segment automated."""
        rng = np.random.default_rng(1)
        segments: list[str | None] = [
            "junk" if i % 5 == 0 else "free" if i % 5 == 1 else "pro" for i in range(1600)
        ]
        of = np.array(segments)
        # 'junk' is always wrong and both score it lowest, so selection has to stop above
        # it; 'free' is wrong a quarter of the time.
        correct = np.where(of == "junk", 0.0, rng.random(1600) < np.where(of == "free", 0.75, 1.0))
        blind = np.where(of == "junk", 0.1, 0.9 + 0.05 * (rng.random(1600) - 0.5))
        sees = np.where((of == "free") & (correct == 0.0), 0.2, blind)
        gated = compare_on_routing_tail(blind, sees, correct, GATED, segments=segments)
        assert gated.candidate.held_back == ("free",)
        assert gated.candidate.errors == 0
        # "junk" has labels and nothing above the threshold: no evidence against it.
        assert gated.incumbent.held_back == ()
        assert gated.incumbent.errors == 0
        assert gated.incumbent.accepted > gated.candidate.accepted
        assert gated.verdict == "worse"
        # Pooled, the blind calibrator automates the 'free' errors instead.
        pooled = compare_on_routing_tail(blind, sees, correct, TAIL, segments=segments)
        assert pooled.candidate.errors > 0
        assert pooled.candidate.accepted > gated.candidate.accepted

    def test_without_segments_the_gate_does_not_apply(self) -> None:
        segments, correct, scores = hidden_corner()
        plain = compare_on_routing_tail(scores, None, correct, TAIL)
        no_segments = compare_on_routing_tail(scores, None, correct, GATED)
        assert no_segments.candidate == plain.candidate
        # Without a calibrator the gated tier selects nothing and holds nothing back.
        nothing = compare_on_routing_tail(scores, None, correct, GATED.__class__(
            max_error_rate=0.15, min_accepted=100, min_segment_labeled=50,
        ), segments=segments)  # fmt: skip
        assert nothing.incumbent.held_back == ()
        assert (nothing.incumbent.selected_on, nothing.incumbent.accepted) == (0, 0)
        # No segment with enough labels: nothing to select on, so nothing is automated.
        strict = RoutingTail(max_error_rate=0.15, min_accepted=100, min_segment_labeled=5000)
        unlabeled = compare_on_routing_tail(scores, None, correct, strict, segments=segments)
        assert unlabeled.candidate.threshold is None
        assert (unlabeled.candidate.selected_on, unlabeled.candidate.held_back) == (0, ())
        assert unlabeled.candidate.describe() == "automates nothing (selected on 0)"

    def test_errors_and_the_stored_rule(self) -> None:
        segments, correct, scores = hidden_corner(100)
        with pytest.raises(CalibrationError, match="segments"):
            compare_on_routing_tail(scores, None, correct, GATED, segments=segments[:-1])
        with pytest.raises(CalibrationError, match="min_segment_labeled"):
            RoutingTail(max_error_rate=0.1, min_segment_labeled=0)
        # Unset, the rule's stored form (a refit input) is what it was before the gate.
        assert "min_segment_labeled" not in TAIL.as_dict()
        assert GATED.as_dict()["min_segment_labeled"] == 50

    def test_the_policy_passes_its_gate_on(self) -> None:
        policy = RoutingPolicy(calibrator_promotion="routing", min_segment_labeled=40)
        tail = policy.routing_tail()
        assert tail is not None
        assert tail.min_segment_labeled == 40
        assert RoutingPolicy().auto_tail().min_segment_labeled is None


def interleaved(n: int) -> list[tuple[str | None, float, bool]]:
    """:func:`hidden_corner` as ``(segment, confidence, correct)`` rows for the database."""
    segments, correct, scores = hidden_corner(n)
    return [(s, float(c), bool(ok)) for s, c, ok in zip(segments, scores, correct, strict=True)]


class TestRefit:
    def refit(self, database_url: str, *tails: RoutingTail) -> Sequence[Any]:
        async def work(job: RefitJob, _: CalibratorRepository) -> list[Any]:
            return [
                await job.refit("refund.eligible", 1, method="platt", routing_tail=t, force=True)
                for t in tails
            ]

        return run(with_repos(database_url, work))

    def test_the_refit_replays_the_gate(self, database_url: str) -> None:
        seed(database_url, interleaved(1200))
        pooled, gated = self.refit(database_url, TAIL, GATED)
        plain = pooled.record.evaluation["routing_tail"]
        replay = gated.record.evaluation["routing_tail"]
        assert "held_back" not in plain["candidate"]
        assert plain["candidate"]["errors"] > 0
        # Both sides hold 'free' back, as the routing refresh after the fit would.
        assert replay["candidate"]["held_back"] == replay["incumbent"]["held_back"] == ["free"]
        assert replay["candidate"]["errors"] == replay["incumbent"]["errors"] == 0
        assert replay["rule"]["min_segment_labeled"] == 50
        assert gated.record.evaluation["inputs"]["routing_tail"] == GATED.as_dict()
        # Platt keeps the raw order, so both make the same decisions and log loss decides.
        assert replay["verdict"] == "tie"
        assert gated.reason.startswith("routing tail ties with")


# --- Shadow comparisons --------------------------------------------------------------------

cli_runner = CliRunner()

SKILLS = {"apparel": (0.75, 0.95), "digital": (0.85, 0.55)}
"""Per segment, how often the primary and the candidate are right: the candidate is better
on average and much worse on digital goods."""


def segment_pairs(n: int, *, seed: int = 3) -> list[PairedRow]:
    """Paired rows where every fourth decision is 'digital' (see :data:`SKILLS`)."""
    rng = np.random.default_rng(seed)
    rows: list[PairedRow] = []
    for i in range(n):
        segment = "digital" if i % 4 == 0 else "apparel"
        p_skill, c_skill = SKILLS[segment]
        truth = bool(rng.random() < 0.5)
        p_ok, c_ok = bool(rng.random() < p_skill), bool(rng.random() < c_skill)

        def conf(ok: bool) -> float:
            return float(np.clip(rng.beta(8, 2) if ok else rng.beta(4, 3), 0.51, 0.999))

        p_conf, c_conf = conf(p_ok), conf(c_ok)
        p_answer, c_answer = (truth if p_ok else not truth), (truth if c_ok else not truth)
        rows.append(
            PairedRow(
                decision_id=uuid.uuid4(),
                created_at=BASE + timedelta(seconds=i),
                outcome=truth,
                primary_answer=p_answer,
                primary_confidence=p_conf,
                primary_probabilities=None,
                primary_correct=p_ok,
                primary_latency_ms=1.0,
                candidate_answer=c_answer,
                candidate_confidence=c_conf,
                candidate_probabilities=None,
                candidate_latency_ms=1.0,
                candidate_model_version="c-2",
                segment=segment,
            )
        )
    return rows


SHADOW_POLICY = RoutingPolicy(max_error_rate=0.15, min_accepted=30)
GATED_POLICY = SHADOW_POLICY.model_copy(update={"min_segment_labeled": 50})
QUESTION = PredicateQuestion(id="refund.eligible", prompt="Eligible?")


def pooled(rows: Sequence[PairedRow]) -> list[PairedRow]:
    """The same rows as if the question declared no segments."""
    return [replace(row, segment=None) for row in rows]


class TestShadow:
    def test_a_segment_the_candidate_is_worse_at_blocks_promotion(self) -> None:
        rows = segment_pairs(1600)
        blind = compare(QUESTION, "c", pooled(rows), policy=SHADOW_POLICY, method="platt")
        assert blind.verdict == "promote", blind.reasons
        assert blind.segments is None
        result = compare(QUESTION, "c", rows, policy=SHADOW_POLICY, method="platt")
        assert result.verdict == "keep"
        assert result.reasons[0].startswith(
            "significantly less accurate in segment 'digital': -34.5% accuracy over 200 "
            "held-out decisions (McNemar p=4.22e-13 < 0.025, alpha over 2 segments)"
        )
        # Better overall all the same, and that is still reported.
        assert any(r.startswith("significantly more accurate") for r in result.reasons)
        assert result.segments is not None
        by_name = {s.segment: s for s in result.segments}
        assert set(by_name) == {"apparel", "digital"}
        assert sum(s.total for s in result.segments) == result.holdout
        digital = by_name["digital"]
        assert digital.delta == pytest.approx(
            (digital.candidate_only - digital.primary_only) / digital.total
        )
        assert digital.delta == pytest.approx(digital.candidate_accuracy - digital.primary_accuracy)
        assert by_name["apparel"].delta > 0.15
        # Without the gate the auto tiers stay pooled.
        assert result.challenger is not None
        assert result.challenger.auto.held_back is None

    def test_each_segment_is_tested_at_alpha_over_their_number(self) -> None:
        result = compare(QUESTION, "c", segment_pairs(1600), policy=SHADOW_POLICY, method="platt")
        assert result.accuracy is not None
        assert result.segments is not None
        assert result.primary is not None
        assert result.challenger is not None

        def verdict(p_value: float) -> tuple[str, tuple[str, ...]]:
            worse = replace(result.segments[1], p_value=p_value)  # type: ignore[index]
            return _verdict(
                result.accuracy,  # type: ignore[arg-type]
                result.primary,  # type: ignore[arg-type]
                result.challenger,  # type: ignore[arg-type]
                None,
                0.05,
                0.02,
                0.01,
                segments=[result.segments[0], worse],  # type: ignore[index]
            )

        # Two segments: each is tested at 0.025.
        assert verdict(0.03)[0] == "promote"
        blocked = verdict(0.02)
        assert blocked[0] == "keep"
        assert "alpha over 2 segments" in blocked[1][0]
        # A segment where the candidate is better never blocks.
        better = replace(result.segments[0], p_value=1e-9)
        assert _verdict(
            result.accuracy, result.primary, result.challenger, None, 0.05, 0.02, 0.01,
            segments=[better],
        )[0] == "promote"  # fmt: skip

    def test_the_gate_takes_the_segment_out_of_the_candidates_coverage(self) -> None:
        rows = segment_pairs(1600)
        plain = compare(QUESTION, "c", rows, policy=SHADOW_POLICY, method="platt")
        result = compare(QUESTION, "c", rows, policy=GATED_POLICY, method="platt")
        assert plain.primary is not None
        assert plain.challenger is not None
        assert result.primary is not None
        assert result.challenger is not None
        # Pooled, the candidate seems to automate more than the primary.
        assert plain.challenger.auto.coverage > plain.primary.auto.coverage
        mine = result.challenger.auto
        assert mine.held_back == ("digital",)
        assert mine.segments is not None
        assert mine.segments["digital"].status == "over_budget"
        assert mine.threshold == plain.challenger.auto.threshold
        assert mine.coverage == pytest.approx(mine.accepted / result.holdout)
        assert mine.accepted == mine.segments["apparel"].accepted
        assert mine.error_rate == pytest.approx(mine.segments["apparel"].errors / mine.accepted)
        assert mine.error_upper_bound is not None
        assert mine.error_upper_bound > mine.error_rate  # type: ignore[operator]
        assert mine.reason.endswith("; held back: digital")
        # The primary is fine on digital goods, so the gate costs it nothing.
        assert result.primary.auto.held_back == ()
        assert result.primary.auto.coverage == plain.primary.auto.coverage
        assert result.challenger.auto.coverage < result.primary.auto.coverage
        assert any(
            r.startswith("automates less: ")
            and r.endswith("(segments gated; held back: candidate digital, primary none)")
            for r in result.reasons
        )

    def test_the_gate_without_segment_labels(self) -> None:
        rows = segment_pairs(400)
        strict = SHADOW_POLICY.model_copy(update={"min_segment_labeled": 1000})
        result = compare(QUESTION, "c", rows, policy=strict, method="platt")
        assert result.challenger is not None
        auto = result.challenger.auto
        assert (auto.threshold, auto.coverage, auto.accepted) == (None, 0.0, 0)
        assert auto.reason == "no segment has 1000 held-out labels (min_segment_labeled)"
        assert auto.held_back == ("apparel", "digital")
        # Rows without segments are not gated at all.
        ungated = compare(QUESTION, "c", pooled(rows), policy=strict, method="platt")
        assert ungated.challenger is not None
        assert ungated.challenger.auto.held_back is None


def store_pairs(database_url: str, rows: Sequence[PairedRow]) -> None:
    """Store paired rows as decisions with segments, outcomes and replayed shadow answers."""
    decisions: list[Any] = []
    later: list[Any] = []
    for row in rows:
        decisions.append(
            DecisionRecord(
                id=row.decision_id, question_id="refund.eligible", question_version=1,
                input_sha256="0" * 64, input=None, answer=row.primary_answer,
                confidence=row.primary_confidence, probabilities=None, backend="fake",
                model_version="m", latency_ms=row.primary_latency_ms,
                created_at=row.created_at, segment=row.segment,
            )
        )  # fmt: skip
        later.append(
            OutcomeRecord(
                decision_id=row.decision_id, outcome=row.outcome, correct=row.primary_correct,
                source="test", observed_at=row.created_at,
            )
        )  # fmt: skip
        later.append(
            ShadowDecisionRecord(
                decision_id=row.decision_id, candidate="c", mode="replay",
                question_id="refund.eligible", question_version=1, status="ok",
                answer=row.candidate_answer, confidence=row.candidate_confidence,
                latency_ms=row.candidate_latency_ms, model_version="c-2",
            )
        )  # fmt: skip
    run(_insert(database_url, decisions))
    run(_insert(database_url, later))


class TestShadowSurfaces:
    def test_stored_segments_reach_the_comparison(
        self, database_url: str, example_catalog: QuestionCatalog, tmp_path: Path
    ) -> None:
        rows = segment_pairs(1600)
        store_pairs(database_url, rows)

        async def paired() -> list[PairedRow]:
            engine = make_engine(database_url)
            try:
                repository = ShadowRepository(make_sessionmaker(engine))
                return await repository.paired_rows("refund.eligible", 1, "c")
            finally:
                await engine.dispose()

        stored = run(paired())
        assert [r.segment for r in stored] == [r.segment for r in rows]

        routing = tmp_path / "routing.yaml"
        routing.write_text(
            yaml.safe_dump(
                {"questions": {"refund.eligible": GATED_POLICY.model_dump(exclude_none=True)}}
            )
        )
        base = [
            "shadow", "compare", "refund.eligible", "--candidate", "c", "--method", "platt",
            "-q", str(EXAMPLES / "questions.yaml"), "-r", str(routing), "--url", database_url,
        ]  # fmt: skip
        result = cli_runner.invoke(cli, base)
        assert result.exit_code == 3, result.output  # keep
        assert "  - significantly less accurate in segment 'digital'" in result.output
        assert "held back: digital" in result.output
        assert "held back: none" in result.output
        assert "  segment digital      n=200" in result.output
        report = json.loads(cli_runner.invoke(cli, [*base, "--json"]).output)
        assert [s["segment"] for s in report["segments"]] == ["apparel", "digital"]
        assert report["candidate_report"]["auto"]["held_back"] == ["digital"]
        assert report["candidate_report"]["auto"]["segments"]["digital"]["status"] == (
            "over_budget"
        )

        app = create_app(
            Settings(database_url=database_url, routing_file=routing),
            catalog=example_catalog,
            backend=FakeBackend(),
        )
        with TestClient(app) as client:
            body = client.get(
                "/v1/shadow/compare",
                params={"question": "refund.eligible", "candidate": "c", "method": "platt"},
            ).json()
        assert body["verdict"] == "keep"
        assert body["segments"] == report["segments"]
        assert body["candidate_report"]["auto"]["held_back"] == ["digital"]
