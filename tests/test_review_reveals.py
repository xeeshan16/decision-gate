"""Recording whether a reviewer saw the model's answer, and withholding it until they ask.

A ``human`` item is decided from scratch, and calibration learns from that answer. These
tests pin down three things: with ``DGATE_REVIEW_WITHHOLD_ANSWERS`` no queue response
carries the model's answer until the item's holder reveals it; a reveal is recorded and
belongs to a live claim; and every resolution says what its reviewer could have seen
(``withheld``, ``revealed`` or ``sent``), so assisted labels can be told from blind ones.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from decision_gate.app import create_app
from decision_gate.backends import FakeBackend
from decision_gate.cli import app as cli
from decision_gate.config import Settings
from decision_gate.db.models import DecisionRecord, ReviewItemRecord
from decision_gate.db.repository import exposure_for
from decision_gate.questions import QuestionCatalog
from decision_gate.reviews import ReviewSla, answer_hidden_from, summarize
from decision_gate.reviews_api import ReviewDecisionOut
from tests.test_reviews import (
    QUESTIONS,
    FakeClock,
    claim_next,
    decide,
    enqueue,
    items,
    make_decision,
    resolve,
)

runner = CliRunner()

MODEL_FIELDS = ("answer", "confidence", "calibrated_confidence", "probabilities", "routing_reason")


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def make_client(
    database_url: str, catalog: QuestionCatalog, clock: FakeClock, **settings: Any
) -> Iterator[TestClient]:
    app = create_app(
        Settings(database_url=database_url, **settings),
        catalog=catalog,
        backend=FakeBackend(),
        clock=clock,
    )
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def client(
    database_url: str, example_catalog: QuestionCatalog, clock: FakeClock
) -> Iterator[TestClient]:
    """The default: answers are sent, and the page hides them."""
    yield from make_client(database_url, example_catalog, clock)


@pytest.fixture
def blind(
    database_url: str, example_catalog: QuestionCatalog, clock: FakeClock
) -> Iterator[TestClient]:
    """DGATE_REVIEW_WITHHOLD_ANSWERS=true."""
    yield from make_client(database_url, example_catalog, clock, review_withhold_answers=True)


def reveal(client: TestClient, item_id: str, reviewer: str | None = "ann", **headers: str) -> Any:
    body = {} if reviewer is None else {"reviewer": reviewer}
    return client.post(f"/v1/reviews/{item_id}/reveal", json=body, headers=headers)


def assert_withheld(item: dict[str, Any]) -> None:
    decision = item["decision"]
    assert decision["withheld"] is True
    assert all(decision[name] is None for name in MODEL_FIELDS), decision
    # What the reviewer needs to decide is still there.
    assert set(decision["input"]) == {"item"}


def assert_shown(item: dict[str, Any]) -> None:
    decision = item["decision"]
    assert decision["withheld"] is False
    assert decision["answer"] is not None
    assert decision["confidence"] is not None


def get(client: TestClient, item_id: str) -> dict[str, Any]:
    response = client.get(f"/v1/reviews/{item_id}")
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


# --- Withholding ------------------------------------------------------------------------


def test_no_queue_response_carries_a_withheld_answer(blind: TestClient) -> None:
    decide(blind)
    [listed] = items(blind)
    assert listed["answer_withheld"] is True
    assert (listed["revealed_by"], listed["revealed_at"], listed["answer_exposure"]) == (
        [],
        None,
        None,
    )
    assert_withheld(listed)
    assert_withheld(get(blind, listed["id"]))
    claimed = claim_next(blind, "ann")
    assert_withheld(claimed)
    renewed = blind.post(f"/v1/reviews/{claimed['id']}/claim", json={"reviewer": "ann"})
    assert_withheld(renewed.json())
    released = blind.post(f"/v1/reviews/{claimed['id']}/release", json={"reviewer": "ann"})
    assert_withheld(released.json())
    # Nothing in the responses names the model's pick.
    decision = blind.get(f"/v1/decisions/{listed['decision_id']}").json()
    for body in (listed, claimed, renewed.json(), released.json()):
        assert json.dumps(decision["confidence"]) not in json.dumps(body["decision"])


def test_revealing_shows_the_answer_to_its_holder_only(blind: TestClient) -> None:
    decide(blind)
    claimed = claim_next(blind, "ann")
    response = reveal(blind, claimed["id"])
    assert response.status_code == 200, response.text
    shown = response.json()
    assert_shown(shown)
    assert shown["revealed_by"] == ["ann"]
    assert shown["revealed_at"] is not None
    # Everyone else, and plain reads, still get it withheld while it is in the queue.
    assert_withheld(get(blind, claimed["id"]))
    assert_withheld(items(blind)[0])
    # The holder gets it again from their own claim, before and after a skip.
    renewed = blind.post(f"/v1/reviews/{claimed['id']}/claim", json={"reviewer": "ann"})
    assert_shown(renewed.json())
    blind.post(f"/v1/reviews/{claimed['id']}/release", json={"reviewer": "ann"})
    assert_shown(claim_next(blind, "ann"))


def test_a_resolved_item_shows_what_the_model_said(blind: TestClient) -> None:
    decision = decide(blind)
    claimed = claim_next(blind, "ann")
    response = resolve(blind, claimed["id"], reviewer="ann", outcome=True)
    assert response.status_code == 201, response.text
    item = response.json()["item"]
    assert_shown(item)
    assert item["decision"]["answer"] == decision["answer"]
    assert item["answer_exposure"] == "withheld"
    assert_shown(get(blind, claimed["id"]))


def test_a_superseded_item_is_no_longer_withheld(blind: TestClient) -> None:
    decision = decide(blind)
    response = blind.post("/v1/outcomes", json={"decision_id": decision["id"], "outcome": True})
    assert response.status_code == 201, response.text
    [item] = items(blind)
    assert item["state"] == "superseded"
    assert_shown(item)
    assert item["answer_exposure"] is None


def test_only_human_items_queued_with_the_setting_withhold(database_url: str) -> None:
    sla = ReviewSla(withhold_human_answers=True)
    verify = sla.new_item(make_decision("verify"))
    human = sla.new_item(make_decision("human"))
    assert verify is not None
    assert human is not None
    assert (verify.answer_withheld, human.answer_withheld) == (False, True)
    off = ReviewSla().new_item(make_decision("human"))
    assert off is not None
    assert off.answer_withheld is False
    assert Settings(review_withhold_answers=True).review_sla.withhold_human_answers is True
    assert Settings().review_sla.withhold_human_answers is False


def test_the_setting_applies_to_items_queued_after_it(
    database_url: str, example_catalog: QuestionCatalog, clock: FakeClock
) -> None:
    # Queued while it was off: the answer has been in responses, so it can't be withheld.
    for open_client in make_client(database_url, example_catalog, clock):
        decide(open_client, item=1)
    for blind_client in make_client(
        database_url, example_catalog, clock, review_withhold_answers=True
    ):
        decide(blind_client, item=2)
        old, new = sorted(items(blind_client), key=lambda i: i["decision"]["input"]["item"])
        assert (old["answer_withheld"], new["answer_withheld"]) == (False, True)
        assert_shown(old)
        assert_withheld(new)
    # And turning it off later doesn't send what was withheld.
    for open_client in make_client(database_url, example_catalog, clock):
        new_again = next(i for i in items(open_client) if i["answer_withheld"])
        assert_withheld(new_again)


def test_the_answer_set_keeps_what_does_not_name_the_pick() -> None:
    decision = make_decision("human", question="ticket.queue", answer="c")
    decision.answer_set = ["c", "a", "b"]  # sorted by probability: "c" is the pick
    assert ReviewDecisionOut.build(decision, withheld=True).answer_set == ["a", "b", "c"]
    assert ReviewDecisionOut.build(decision, withheld=False).answer_set == ["c", "a", "b"]
    decision.answer_set = ["c"]  # a set of one *is* the pick
    assert ReviewDecisionOut.build(decision, withheld=True).answer_set is None
    decision.answer_set = None
    assert ReviewDecisionOut.build(decision, withheld=True).answer_set is None
    numeric = make_decision("human", answer=True)
    numeric.answer_set = [True, False]
    assert ReviewDecisionOut.build(numeric, withheld=True).answer_set == [False, True]


def test_who_an_answer_is_hidden_from() -> None:
    item = ReviewItemRecord(status="claimed", answer_withheld=True, revealed_to=["ann"])
    assert answer_hidden_from(item) is True
    assert answer_hidden_from(item, "bob") is True
    assert answer_hidden_from(item, "ann") is False
    for status in ("resolved", "superseded"):
        assert answer_hidden_from(ReviewItemRecord(status=status, answer_withheld=True)) is False
    assert answer_hidden_from(ReviewItemRecord(status="open", answer_withheld=False)) is False


# --- Reveals ----------------------------------------------------------------------------


def test_a_reveal_needs_a_live_claim(blind: TestClient, clock: FakeClock) -> None:
    decide(blind)
    [item] = items(blind)
    response = reveal(blind, item["id"])
    assert response.status_code == 409
    assert "claim it first" in response.json()["detail"]

    claim_next(blind, "ann")
    other = reveal(blind, item["id"], "bob")
    assert other.status_code == 409
    assert "claimed by ann" in other.json()["detail"]

    clock.advance(16)  # the 15-minute lease ran out
    lapsed = reveal(blind, item["id"])
    assert lapsed.status_code == 409
    assert "claim it first" in lapsed.json()["detail"]

    blind.post(f"/v1/reviews/{item['id']}/claim", json={"reviewer": "ann"})
    resolve(blind, item["id"], reviewer="ann", outcome=True)
    done = reveal(blind, item["id"])
    assert done.status_code == 409
    assert "already resolved by ann" in done.json()["detail"]

    assert reveal(blind, str(uuid.uuid4())).status_code == 404
    assert reveal(blind, item["id"], None).status_code == 422  # who is asking?


def test_a_verify_item_has_nothing_to_reveal(database_url: str, client: TestClient) -> None:
    enqueue(database_url, make_decision("verify"))
    claimed = claim_next(client, "ann")
    response = reveal(client, claimed["id"])
    assert response.status_code == 422
    assert "verify item shows it" in response.json()["detail"]


def test_revealing_again_is_recorded_once(blind: TestClient, clock: FakeClock) -> None:
    decide(blind)
    claimed = claim_next(blind, "ann")
    first = reveal(blind, claimed["id"]).json()
    clock.advance(1)
    again = reveal(blind, claimed["id"]).json()
    assert again["revealed_by"] == ["ann"]
    assert again["revealed_at"] == first["revealed_at"]

    metrics = blind.get("/metrics").text
    line = 'dgate_review_reveals_total{question="refund.eligible",withheld="true"} 1.0'
    assert line in metrics


def test_several_reviewers_reveal_in_order(blind: TestClient, clock: FakeClock) -> None:
    decide(blind)
    claimed = claim_next(blind, "ann")
    first = reveal(blind, claimed["id"]).json()
    blind.post(f"/v1/reviews/{claimed['id']}/release", json={"reviewer": "ann"})
    clock.advance(1)
    claim_next(blind, "bob")
    second = reveal(blind, claimed["id"], "bob").json()
    assert second["revealed_by"] == ["ann", "bob"]
    assert second["revealed_at"] == first["revealed_at"]


# --- Exposure on resolution -------------------------------------------------------------


def test_each_resolution_records_what_its_reviewer_could_see(
    database_url: str, blind: TestClient
) -> None:
    for item in range(3):
        decide(blind, item=item)
    enqueue(database_url, make_decision("verify"))

    blind_item = claim_next(blind, "ann", tier="human")
    resolve(blind, blind_item["id"], reviewer="ann", outcome=True)

    seen = claim_next(blind, "ann", tier="human")
    reveal(blind, seen["id"])
    resolve(blind, seen["id"], reviewer="ann", outcome=True)

    # Ann reveals and lets go; Bob, who never saw it, resolves it blind.
    passed_on = claim_next(blind, "ann", tier="human")
    reveal(blind, passed_on["id"])
    blind.post(f"/v1/reviews/{passed_on['id']}/release", json={"reviewer": "ann"})
    resolve(blind, passed_on["id"], reviewer="bob", outcome=False)

    verify = claim_next(blind, "bob", tier="verify")
    resolve(blind, verify["id"], reviewer="bob", confirm=True)

    exposure = {i["id"]: i["answer_exposure"] for i in items(blind, state="resolved")}
    assert exposure == {
        blind_item["id"]: "withheld",
        seen["id"]: "revealed",
        passed_on["id"]: "withheld",
        verify["id"]: "sent",
    }
    revealed = items(blind, answer_exposure="revealed")
    assert [i["id"] for i in revealed] == [seen["id"]]
    assert blind.get("/v1/reviews", params={"answer_exposure": "seen"}).status_code == 422


def test_without_withholding_a_label_is_revealed_or_sent(client: TestClient) -> None:
    decide(client, item=1)
    decide(client, item=2)
    shown = claim_next(client, "ann")
    assert shown["answer_withheld"] is False
    assert_shown(shown)  # the API sends it; the page hides it until "Show it"
    reveal(client, shown["id"])
    resolve(client, shown["id"], reviewer="ann", outcome=True)
    other = claim_next(client, "ann")
    resolve(client, other["id"], reviewer="ann", outcome=True)
    exposure = sorted(i["answer_exposure"] for i in items(client, state="resolved"))
    assert exposure == ["revealed", "sent"]
    metrics = client.get("/metrics").text
    assert 'dgate_review_reveals_total{question="refund.eligible",withheld="false"} 1.0' in metrics


def test_exposure_rules() -> None:
    item = ReviewItemRecord(answer_withheld=True, revealed_to=["ann"])
    assert exposure_for(item, "ann") == "revealed"
    assert exposure_for(item, "bob") == "withheld"
    assert exposure_for(ReviewItemRecord(answer_withheld=False), "bob") == "sent"


def test_reveals_work_behind_the_proxy(
    database_url: str, example_catalog: QuestionCatalog, clock: FakeClock
) -> None:
    for proxied in make_client(
        database_url,
        example_catalog,
        clock,
        review_withhold_answers=True,
        reviewer_header="X-User",
    ):
        decide(proxied)
        claimed = proxied.post("/v1/reviews/claim", json={}, headers={"X-User": "ann"}).json()
        assert_withheld(claimed)
        assert reveal(proxied, claimed["id"], None).status_code == 401
        assert reveal(proxied, claimed["id"], "bob", **{"X-User": "ann"}).status_code == 403
        shown = reveal(proxied, claimed["id"], None, **{"X-User": "ann"})
        assert shown.status_code == 200, shown.text
        assert_shown(shown.json())
        done = proxied.post(
            f"/v1/reviews/{claimed['id']}/resolve",
            json={"outcome": True},
            headers={"X-User": "ann"},
        ).json()["item"]
        assert (done["resolved_via"], done["answer_exposure"]) == ("proxy", "revealed")


# --- Stats ------------------------------------------------------------------------------


def test_stats_split_agreement_by_exposure(blind: TestClient) -> None:
    answers = []
    for item in range(4):
        answers.append(decide(blind, item=item)["answer"])
    # Two blind labels (one agrees), two revealed labels (both agree).
    for agree, show in ((True, False), (False, False), (True, True), (True, True)):
        claimed = claim_next(blind, "ann")
        if show:
            reveal(blind, claimed["id"])
        model = blind.get(f"/v1/decisions/{claimed['decision_id']}").json()["answer"]
        resolve(blind, claimed["id"], reviewer="ann", outcome=model if agree else not model)

    [queue] = blind.get("/v1/reviews/stats").json()["queues"]
    by_exposure = queue["by_exposure"]
    assert set(by_exposure) == {"withheld", "revealed"}
    assert by_exposure["withheld"]["resolved"] == 2
    assert by_exposure["withheld"]["agreement_rate"] == pytest.approx(0.5)
    assert by_exposure["revealed"]["resolved"] == 2
    assert by_exposure["revealed"]["agreement_rate"] == pytest.approx(1.0)
    low, high = by_exposure["revealed"]["agreement_interval"]
    assert 0 < low < 1 <= high + 1e-9


def test_items_resolved_before_exposure_was_recorded_are_left_out() -> None:
    from decision_gate.db.repository import ReviewStatRow

    now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
    row = ReviewStatRow(
        question_id="q",
        question_version=1,
        tier="human",
        status="resolved",
        created_at=now - timedelta(minutes=5),
        due_at=now + timedelta(hours=1),
        claim_expires_at=None,
        resolved_at=now,
        verdict="decided",
        agreed=True,
    )
    [stats] = summarize([row], now)
    assert (stats.resolved, stats.by_exposure) == (1, {})


# --- CLI --------------------------------------------------------------------------------


def withheld_decision(answer: Any = True) -> DecisionRecord:
    decision = make_decision("human", answer=answer)
    decision.answer_set = [True, False]
    decision.routing_reason = "calibrated 0.612 is below the auto threshold 0.900"
    return decision


def test_cli_withholds_reveals_and_reports(database_url: str) -> None:
    enqueue(database_url, withheld_decision(), ReviewSla(withhold_human_answers=True))

    def dgate(*args: str) -> str:
        result = runner.invoke(cli, ["reviews", *args, "--url", database_url])
        assert result.exit_code == 0, result.output
        return result.output

    listed = dgate("list")
    assert "answer withheld (dgate reviews reveal)" in listed
    assert "0.6" not in listed
    claimed = dgate("claim", "--reviewer", "ann")
    assert "answer withheld" in claimed
    assert "answer set: [false, true]" in claimed  # fixed order, not the model's
    item_id = claimed.split()[0]

    revealed = dgate("reveal", item_id, "--reviewer", "ann")
    assert "answer true (calibrated 0.600)" in revealed
    assert "answer set: [true, false]" in revealed
    assert "routing reason: calibrated 0.612" in revealed
    assert "answer withheld" in dgate("list")  # still, to everyone else

    resolve_args = ["resolve", item_id, "--reviewer", "ann", "--confirm", "--questions", QUESTIONS]
    resolved = runner.invoke(cli, ["reviews", *resolve_args, "--url", database_url])
    assert resolved.exit_code == 0, resolved.output
    line = dgate("list", "--exposure", "revealed")
    assert "-> true [decided] (revealed)" in line
    assert dgate("list", "--exposure", "withheld").strip() == "no review items match"
    stats = dgate("stats")
    assert "agreement by exposure to the model's answer" in stats
    assert "refund.eligible@v1 human: revealed 1 (100.0%, 95% " in stats


def test_cli_reveal_errors(database_url: str) -> None:
    enqueue(database_url, make_decision("verify"))
    claimed = runner.invoke(cli, ["reviews", "claim", "--reviewer", "ann", "--url", database_url])
    item_id = claimed.output.split()[0]
    result = runner.invoke(
        cli, ["reviews", "reveal", item_id, "--reviewer", "ann", "--url", database_url]
    )
    assert result.exit_code == 1
    assert "only human items hide the model's answer" in result.output
    bad = runner.invoke(cli, ["reviews", "list", "--exposure", "seen", "--url", database_url])
    assert bad.exit_code == 2
    assert "--exposure must be one of" in bad.output
