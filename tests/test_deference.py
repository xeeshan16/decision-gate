"""Correcting labels given with the model's answer revealed for deference.

``revealed_labels: correct`` estimates how often reviewers who revealed the model's answer
took it (from how many disagreements they gave against what blind labels predict), keeps
every disagreement and keeps each agreement with the probability that it is a blind one.
These tests check the estimate and the kept labels on data with a known deference rate,
that the correction is stable and conservative, and that threshold selection, refits, the
worker, the routing refresh, the drift monitor, the API and the CLI all follow it.
"""

from __future__ import annotations

import dataclasses
import json
import uuid
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from decision_gate.assisted_labels import (
    DEFERENCE_CONFIDENCE,
    MIN_REFERENCE_LABELS,
    correct_revealed,
    estimate_deference,
    keep_labels,
    resolve_mode,
    without_revealed,
)
from decision_gate.catalog import load_catalog
from decision_gate.cli import app as cli
from decision_gate.db.repository import CalibratorRepository, LabeledRow, OutcomeRepository
from decision_gate.questions import QuestionCatalog
from decision_gate.routing import RoutingConfig, parse_routing
from decision_gate.selection import GateAnalyzer
from decision_gate.simulator.engine import default_routing
from decision_gate.worker import MaintenanceWorker
from tests.conftest import EXAMPLES
from tests.test_assisted_labels import (
    QUESTION,
    calibrated_at,
    make_client,
    mark_revealed,
    refit,
    refresh,
    routing_for,
    seed,
    with_repos,
)
from tests.test_drift import CHECK_AT, CURRENT_START, broken_backend, prepare, signals
from tests.test_drift import check as drift_check
from tests.test_drift import config as drift_config
from tests.test_drift import seed as drift_seed
from tests.test_refit import run

__all__ = ["make_client"]  # a fixture, imported so tests here can use it

runner = CliRunner()

# Blind labels: confident answers are right 97% of the time, middling ones 70%.
# Assisted labels on middling answers: the reviewer takes the model's answer 80% of the
# time (independently of whether it is right) and otherwise answers as a blind one would.
HIGH, MID = 0.95, 0.75
N_HIGH, N_BLIND_MID, N_REVEALED = 300, 400, 1000
DEFERENCE = 0.8


def assisted(n: int, deference: float, *, right: float = 0.7) -> list[bool]:
    """Observed correctness of ``n`` assisted labels: exact shares, truth and deference
    independent (truth cycles every 10, deference every 50)."""
    truth_period, defer_period = 10, 5
    out: list[bool] = []
    for i in range(n):
        truly_right = i % truth_period < round(right * truth_period)
        defers = (i // truth_period) % defer_period < round(deference * defer_period)
        out.append(True if defers else truly_right)
    return out


def layout(
    deference: float = DEFERENCE, n_revealed: int = N_REVEALED
) -> list[tuple[float, bool, str | None]]:
    rows: list[tuple[float, bool, str | None]] = []
    rows += [(HIGH, i % 100 < 97, None) for i in range(N_HIGH)]
    rows += [(MID, i % 10 < 7, "withheld" if i % 2 else "sent") for i in range(N_BLIND_MID)]
    rows += [(MID, ok, "revealed") for ok in assisted(n_revealed, deference)]
    order = np.random.default_rng(0).permutation(len(rows))
    return [rows[i] for i in order]


def labeled(rows: list[tuple[float, bool, str | None]]) -> list[LabeledRow]:
    return [
        LabeledRow(
            "q",
            1,
            "f",
            "m",
            confidence,
            correct,
            None,
            correct,
            True,
            answer_exposure=exposure,
            decision_id=uuid.UUID(int=i + 1),
        )
        for i, (confidence, correct, exposure) in enumerate(rows)
    ]


def revealed_of(rows: list[LabeledRow]) -> list[LabeledRow]:
    return [r for r in rows if r.answer_exposure == "revealed"]


# --- The estimate and the kept labels ----------------------------------------------------


def test_the_estimate_recovers_a_known_deference_rate() -> None:
    rows = labeled(layout())
    kept, estimate = correct_revealed(rows)
    assert estimate is not None
    assert estimate.revealed == N_REVEALED
    assert estimate.reference == N_HIGH + N_BLIND_MID
    # 20% answer for themselves and 30% of those disagree: 60 disagreements, where blind
    # reviewers would give 300.
    assert estimate.disagreements == 60
    assert estimate.expected == pytest.approx(300.0, rel=1e-6)
    assert estimate.deference == pytest.approx(DEFERENCE)
    assert DEFERENCE < estimate.upper < 0.9
    # Every disagreement stays; only agreements are sampled.
    kept_revealed = revealed_of(kept)
    assert sum(not r.correct for r in kept_revealed) == 60
    assert len(kept_revealed) == estimate.kept
    assert estimate.left_out == N_REVEALED - estimate.kept
    # Blind labels are untouched, in order.
    assert without_revealed(kept)[0] == without_revealed(rows)[0]
    assert [r.decision_id for r in kept] == [r.decision_id for r in rows if r in kept]


def test_the_kept_labels_err_like_blind_ones_or_more() -> None:
    rows = labeled(layout())
    kept, estimate = correct_revealed(rows)
    assert estimate is not None
    kept_revealed = revealed_of(kept)
    error = sum(not r.correct for r in kept_revealed) / len(kept_revealed)
    # Blind reviewers find 30% errors at this confidence. Counted as given, the assisted
    # labels find 6%; corrected with the upper bound on deference, at least the blind 30%,
    # never less (less would hide errors), and not wildly more.
    assert sum(not r.correct for r in revealed_of(rows)) / N_REVEALED == pytest.approx(0.06)
    assert 0.3 <= error < 0.45
    # Corrected with the point estimate instead, they would sit close to 30%.
    blind_right = (1 - DEFERENCE) * 0.7
    pi = blind_right / (DEFERENCE + blind_right)
    assert 60 / (60 + pi * 940) == pytest.approx(0.3, abs=0.01)


def test_reviewers_who_never_defer_keep_most_of_their_labels() -> None:
    rows = labeled(layout(deference=0.0))
    kept, estimate = correct_revealed(rows)
    assert estimate is not None
    assert estimate.disagreements == 300
    assert estimate.deference == pytest.approx(0.0)
    # The bound still allows some deference, so a little under everything is kept.
    assert 0.0 < estimate.upper < 0.1
    assert 0.9 * N_REVEALED < estimate.kept < N_REVEALED
    assert len(kept) == len(rows) - estimate.left_out


def test_reviewers_who_always_defer_keep_nothing() -> None:
    rows = labeled(layout(deference=1.0))
    kept, estimate = correct_revealed(rows)
    assert estimate is not None
    assert estimate.disagreements == 0
    assert (estimate.deference, estimate.upper, estimate.kept) == (1.0, 1.0, 0)
    # The same rows exclude would read.
    assert kept == without_revealed(rows)[0]


def test_few_assisted_labels_behave_nearly_like_exclude() -> None:
    few = labeled(layout(n_revealed=50))
    many = labeled(layout(n_revealed=2000))
    few_estimate, many_estimate = estimate_deference(few), estimate_deference(many)
    assert few_estimate is not None
    assert many_estimate is not None
    # The bound is wider on fewer labels, so less of them is trusted.
    assert few_estimate.upper > many_estimate.upper
    assert few_estimate.kept / 50 < many_estimate.kept / 2000


def test_too_few_other_labels_leaves_every_assisted_label_out() -> None:
    blind = [(MID, True, None)] * (MIN_REFERENCE_LABELS - 1)
    rows = labeled(blind + [(MID, ok, "revealed") for ok in assisted(200, 0.5)])
    kept, estimate = correct_revealed(rows)
    assert estimate is not None
    assert estimate.deference is None
    assert estimate.kept == 0
    assert f"fewer than {MIN_REFERENCE_LABELS} other labels" in estimate.reason
    assert kept == without_revealed(rows)[0]
    assert "all left out" in estimate.describe()


def test_no_assisted_labels_changes_nothing() -> None:
    rows = labeled([(HIGH, True, None), (MID, False, "withheld")])
    assert correct_revealed(rows) == (rows, None)
    assert keep_labels(rows, revealed_labels="correct") == (rows, 0, None)


def test_which_agreements_are_kept_is_stable() -> None:
    rows = labeled(layout())
    kept, _ = correct_revealed(rows)
    again, _ = correct_revealed(list(rows))
    assert again == kept
    # Keyed by decision id, not position: reordered rows keep the same decisions.
    shuffled = [rows[i] for i in np.random.default_rng(5).permutation(len(rows))]
    reordered, _ = correct_revealed(shuffled)
    assert {r.decision_id for r in reordered} == {r.decision_id for r in kept}
    # Rows read from elsewhere, without ids, are still sampled deterministically.
    anonymous = [dataclasses.replace(r, decision_id=None) for r in rows]
    first, _ = correct_revealed(anonymous)
    second, _ = correct_revealed(anonymous)
    assert first == second
    assert len(revealed_of(first)) > 60


def test_a_larger_bound_keeps_a_subset() -> None:
    # Fewer disagreements (more deference) lower pi for every agreement, and the hash
    # decides against the same number, so the kept agreements only shrink.
    base = labeled(layout(deference=0.6))
    fewer = [
        dataclasses.replace(r, correct=True)
        if r.answer_exposure == "revealed" and not r.correct and i % 2
        else r
        for i, r in enumerate(base)
    ]
    kept_base, base_estimate = correct_revealed(base)
    kept_fewer, fewer_estimate = correct_revealed(fewer)
    assert base_estimate is not None
    assert fewer_estimate is not None
    assert fewer_estimate.upper > base_estimate.upper
    agreed_base = {r.decision_id for r in revealed_of(kept_base) if r.correct}
    agreed_fewer = {r.decision_id for r in revealed_of(kept_fewer) if r.correct} - {
        r.decision_id for r in base if r.answer_exposure == "revealed" and not r.correct
    }
    assert agreed_fewer <= agreed_base


def test_the_estimate_describes_itself() -> None:
    estimate = estimate_deference(labeled(layout()))
    assert estimate is not None
    line = estimate.describe()
    assert line.startswith(f"{N_REVEALED} assisted, deference 80% (<= ")
    assert f"at {DEFERENCE_CONFIDENCE:.0%}), {estimate.kept} kept" in line
    stored = estimate.as_dict()
    assert stored["disagreements"] == 60
    assert stored["confidence"] == DEFERENCE_CONFIDENCE
    assert json.loads(json.dumps(stored)) == stored


def test_the_settings_resolve() -> None:
    assert resolve_mode(None, False) is None
    assert resolve_mode("correct", False) == "correct"
    assert resolve_mode(None, True) == "exclude"
    assert resolve_mode("exclude", True) == "exclude"
    with pytest.raises(ValueError, match="contradicts"):
        resolve_mode("correct", True)


# --- Stored labels -----------------------------------------------------------------------


def test_labeled_rows_carry_the_decision_id(database_url: str) -> None:
    seed(database_url, [(0.9, True, None), (0.8, True, "revealed")])

    async def work(outcomes: OutcomeRepository, _: Any) -> list[LabeledRow]:
        return await outcomes.labeled_rows()

    rows = with_repos(database_url, work)
    ids = [r.decision_id for r in rows]
    assert all(isinstance(i, uuid.UUID) for i in ids)
    assert len(set(ids)) == 2


# --- Selection, refits, worker, refresh, drift -------------------------------------------


def thresholds(database_url: str, **options: Any) -> Any:
    async def work(outcomes: OutcomeRepository, calibrators: CalibratorRepository) -> Any:
        question = load_catalog(EXAMPLES / "questions.yaml").get(QUESTION)
        return await GateAnalyzer(outcomes, calibrators).thresholds(
            question, target_precision=0.85, holdout=0.0, use_calibrator=False, **options
        )

    return with_repos(database_url, work)


def test_selection_corrects_instead_of_dropping(database_url: str) -> None:
    seed(database_url, layout())
    used = thresholds(database_url)
    excluded = thresholds(database_url, revealed_labels="exclude")
    corrected = thresholds(database_url, revealed_labels="correct")

    # Counted as given, middling answers look 89% right, so they automate; their blind
    # error is 30%, and both repairs keep them out.
    assert used.selection.threshold == pytest.approx(MID)
    assert excluded.selection.threshold == pytest.approx(HIGH)
    assert corrected.selection.threshold == pytest.approx(HIGH)
    # The correction keeps every disagreement and some agreements.
    deference = corrected.basis.deference
    assert deference is not None
    assert deference.disagreements == 60
    assert corrected.basis.excluded_revealed == N_REVEALED - deference.kept
    assert corrected.basis.selection_count == N_HIGH + N_BLIND_MID + deference.kept
    assert corrected.basis.selection_count > excluded.basis.selection_count
    assert excluded.basis.deference is None
    assert used.basis.deference is None


def test_a_corrected_refit_is_not_fooled_either(database_url: str) -> None:
    seed(database_url, layout())
    used = refit(database_url, activate=False)
    corrected = refit(database_url, activate=False, revealed_labels="correct")

    assert calibrated_at(used.record, MID) > 0.85
    assert calibrated_at(corrected.record, MID) < 0.75
    assert corrected.deference is not None
    assert corrected.revealed_excluded == N_REVEALED - corrected.deference.kept
    assert corrected.labeled == N_HIGH + N_BLIND_MID + corrected.deference.kept
    evaluation = corrected.record.evaluation
    assert evaluation["inputs"]["revealed_labels"] == "correct"
    assert "exclude_revealed" not in evaluation["inputs"]
    assert evaluation["deference"]["disagreements"] == 60
    assert evaluation["revealed_excluded"] == corrected.revealed_excluded
    # The option is part of what makes a refit unchanged.
    assert refit(database_url, revealed_labels="correct").outcome != "unchanged"
    assert refit(database_url, revealed_labels="correct").outcome == "unchanged"
    assert refit(database_url, revealed_labels="exclude").outcome != "unchanged"


def test_too_few_labels_after_the_correction_says_so(database_url: str) -> None:
    seed(database_url, [(0.8, True, "revealed")] * 60 + [(0.8, True, None)] * 10)
    result = refit(database_url, revealed_labels="correct")
    assert result.outcome == "skipped"
    assert result.reason == (
        "10 labeled decisions (60 of 60 with the model's answer revealed left out), fewer "
        "than min_count=50"
    )


def test_the_worker_passes_correct_on() -> None:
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
        {"questions": {QUESTION: {"max_error_rate": 0.1, "revealed_labels": "correct"}}}
    )
    worker = MaintenanceWorker(
        catalog.questions,
        routing,
        refit=_Refit(),  # type: ignore[arg-type]
        refresher=None,  # type: ignore[arg-type]
        monitor=None,  # type: ignore[arg-type]
    )
    run(worker._do_refit(catalog.get(QUESTION)))
    assert calls[QUESTION]["revealed_labels"] == "correct"


def test_the_policy_takes_correct() -> None:
    plain = routing_for(None).policy_for(QUESTION)
    corrected = routing_for("correct").policy_for(QUESTION)
    excluded = routing_for("exclude").policy_for(QUESTION)
    assert plain is not None
    assert corrected is not None
    assert excluded is not None
    assert corrected.revealed_labels == "correct"
    assert not corrected.exclude_revealed
    assert len({plain.fingerprint(), corrected.fingerprint(), excluded.fingerprint()}) == 3
    assert default_routing(revealed_labels="correct").policy_for(QUESTION) is not None


def test_the_routing_refresh_corrects(database_url: str, make_client: Any) -> None:
    seed(database_url, layout())

    def policy(revealed_labels: str | None) -> RoutingConfig:
        config = routing_for(revealed_labels)
        base = config.policy_for(QUESTION)
        assert base is not None
        return RoutingConfig(questions={QUESTION: base.model_copy(update={"max_error_rate": 0.15})})

    used = refresh(make_client(policy(None)))
    excluded = refresh(make_client(policy("exclude")))
    corrected = refresh(make_client(policy("correct")))
    assert used["auto_threshold"] == pytest.approx(MID)
    assert corrected["auto_threshold"] == pytest.approx(HIGH)
    assert corrected["eligible"] > excluded["eligible"] == N_HIGH + N_BLIND_MID
    assert "corrected for deference" in corrected["reason"]


def test_drift_checks_correct_with_one_estimate(
    database_url: str, example_catalog: QuestionCatalog
) -> None:
    # Every label in the current window comes from a reviewer who took the model's answer:
    # there are no disagreements, so none of them is kept, as with exclude.
    plain = drift_config()
    policy = plain.policy_for(QUESTION)
    assert policy is not None
    correcting = RoutingConfig(
        questions={QUESTION: policy.model_copy(update={"revealed_labels": "correct"})},
        drift=plain.drift,
    )
    prepare(database_url, example_catalog, plain)
    drift_seed(database_url, example_catalog, 3000, start=CURRENT_START, backend=broken_backend())
    assert mark_revealed(database_url, CURRENT_START) == 3000

    counted = signals(drift_check(database_url, example_catalog, at=CHECK_AT, routing=plain))
    corrected = signals(drift_check(database_url, example_catalog, at=CHECK_AT, routing=correcting))
    label_checks = ("label_psi", "ece", "auto_error")
    assert all(counted[name] != "insufficient" for name in label_checks), counted
    assert all(corrected[name] == "insufficient" for name in label_checks), corrected
    assert corrected["score_psi"] == counted["score_psi"]


# --- API and CLI -------------------------------------------------------------------------


def test_api_takes_revealed_labels(database_url: str, make_client: Any) -> None:
    seed(database_url, layout())
    client = make_client(routing_for(None))
    body = {"question": QUESTION, "target_precision": 0.85, "holdout": 0, "use_calibrator": False}

    selected = client.post("/v1/thresholds/select", json={**body, "revealed_labels": "correct"})
    assert selected.status_code == 200, selected.text
    basis = selected.json()["basis"]
    assert basis["deference"]["disagreements"] == 60
    assert basis["excluded_revealed"] == N_REVEALED - basis["deference"]["kept"]
    assert selected.json()["threshold"] == pytest.approx(HIGH)

    plain = client.post("/v1/thresholds/select", json=body).json()["basis"]
    assert plain["deference"] is None

    both = client.post(
        "/v1/thresholds/select",
        json={**body, "revealed_labels": "correct", "exclude_revealed": True},
    )
    assert both.status_code == 422
    assert "contradicts" in both.text
    same = client.post(
        "/v1/thresholds/select",
        json={**body, "revealed_labels": "exclude", "exclude_revealed": True},
    )
    assert same.status_code == 200
    assert same.json()["basis"]["excluded_revealed"] == N_REVEALED

    sets = client.post(
        "/v1/conformal/fit",
        json={"question": QUESTION, "holdout": 0, "revealed_labels": "correct"},
    )
    assert sets.status_code == 200, sets.text
    assert sets.json()["basis"]["deference"]["kept"] == basis["deference"]["kept"]

    refitted = client.post(
        "/v1/calibrators/refit",
        json={"question": QUESTION, "method": "platt", "revealed_labels": "correct"},
    )
    assert refitted.status_code == 200, refitted.text
    result = refitted.json()
    assert result["deference"]["kept"] == basis["deference"]["kept"]
    assert result["revealed_excluded"] == basis["excluded_revealed"]
    conflict = client.post(
        "/v1/calibrators/refit",
        json={"question": QUESTION, "revealed_labels": "use", "exclude_revealed": True},
    )
    assert conflict.status_code == 422


def test_cli_takes_correct_revealed(database_url: str, tmp_path: Any) -> None:
    seed(database_url, layout())
    env = {
        "DGATE_DATABASE_URL": database_url,
        "DGATE_QUESTIONS_FILE": str(EXAMPLES / "questions.yaml"),
    }
    select = ["thresholds", "select", QUESTION, "--target-precision", "0.85", "--holdout", "0"]
    corrected = runner.invoke(cli, [*select, "--raw", "--correct-revealed"], env=env)
    assert corrected.exit_code == 0, corrected.output
    assert f"left out ({N_REVEALED} assisted, deference 80% (<= " in corrected.output

    both = runner.invoke(
        cli, [*select, "--raw", "--correct-revealed", "--exclude-revealed"], env=env
    )
    assert both.exit_code == 2
    assert "contradicts" in both.output

    sets = runner.invoke(
        cli, ["conformal", "fit", QUESTION, "--holdout", "0", "--correct-revealed"], env=env
    )
    assert sets.exit_code == 0, sets.output
    assert "assisted, deference 80%" in sets.output

    refitted = runner.invoke(
        cli,
        ["calibrators", "refit", QUESTION, "--method", "platt", "--correct-revealed"],
        env=env,
    )
    assert refitted.exit_code == 0, refitted.output
    assert f"({N_REVEALED} assisted, deference 80%" in refitted.output
    as_json = runner.invoke(
        cli, ["calibrators", "refit", QUESTION, "--correct-revealed", "--json"], env=env
    )
    assert as_json.exit_code == 0, as_json.output
    [result] = json.loads(as_json.output)["results"]
    assert result["deference"]["disagreements"] == 60
    refit_both = runner.invoke(
        cli,
        ["calibrators", "refit", QUESTION, "--correct-revealed", "--exclude-revealed"],
        env=env,
    )
    assert refit_both.exit_code == 2
    assert "not both" in refit_both.output

    path = tmp_path / "routing.yaml"
    path.write_text(
        "questions:\n  refund.eligible:\n    max_error_rate: 0.1\n    revealed_labels: correct\n"
    )
    check = runner.invoke(
        cli, ["routing", "check", str(path), "--questions", str(EXAMPLES / "questions.yaml")]
    )
    assert check.exit_code == 0, check.output
    assert "labels given with the answer revealed corrected for deference" in check.output


def test_simulate_takes_correct_revealed(tmp_path: Any) -> None:
    out = tmp_path / "report.json"
    args = [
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
    ]
    result = runner.invoke(cli, [*args, "--correct-revealed", "--json", str(out)])
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())["config"]["reveal_rate"] == 0.4
    both = runner.invoke(cli, [*args, "--correct-revealed", "--exclude-revealed"])
    assert both.exit_code == 2
