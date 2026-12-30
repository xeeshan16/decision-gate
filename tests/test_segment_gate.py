"""The segment gate outside routing refreshes: in routing-tail replays and shadow comparisons."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from decision_gate.calibrators import CalibrationError
from decision_gate.db.repository import CalibratorRepository
from decision_gate.refit import RefitJob, RoutingTail, compare_on_routing_tail
from decision_gate.routing import RoutingPolicy
from decision_gate.segment_gate import (
    NO_SEGMENT,
    eligible_segments,
    gate_tier,
    in_segments,
)
from tests.test_refit import run, with_repos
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
