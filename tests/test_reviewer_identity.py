"""Reviewer identity: a name the client sends, or a person an authenticating proxy vouches for."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from typer.testing import CliRunner

from decision_gate.app import create_app
from decision_gate.backends import FakeBackend
from decision_gate.cli import app as cli
from decision_gate.config import Settings
from decision_gate.questions import QuestionCatalog
from decision_gate.reviewer_identity import PROXY_SECRET_HEADER, IdentityRejected, ReviewerIdentity
from tests.test_reviews import QUESTIONS, decide, enqueue, items, make_decision

HEADER = "X-Auth-Request-Email"
SECRET = "proxy-only-7f3a"
ANN = {HEADER: "ann@example.com"}
BOB = {HEADER: "bob@example.com"}

MakeClient = Callable[..., TestClient]


@pytest.fixture
def make_client(
    database_url: str, example_catalog: QuestionCatalog
) -> Iterator[Callable[..., TestClient]]:
    """A started app over one database. Without a routing file every decision goes to a
    human, so every decision is enqueued."""
    clients: list[TestClient] = []

    def make(**settings: Any) -> TestClient:
        app = create_app(
            Settings(database_url=database_url, **settings),
            catalog=example_catalog,
            backend=FakeBackend(),
        )
        client = TestClient(app)
        client.__enter__()
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)


def queued(client: TestClient, item: int = 1) -> str:
    decision = decide(client, item=item)
    [found] = items(client, state="available", limit=1000)[-1:]
    assert found["decision_id"] == decision["id"]
    return str(found["id"])


def resolve(client: TestClient, item_id: str, headers: Any = None, **payload: Any) -> Any:
    return client.post(f"/v1/reviews/{item_id}/resolve", json=payload, headers=headers)


def rejected(client: TestClient, reason: str) -> float:
    for line in client.get("/metrics").text.splitlines():
        if line.startswith(f'dgate_review_identity_rejected_total{{reason="{reason}"}}'):
            return float(line.split()[-1])
    return 0.0


# --- Settings -----------------------------------------------------------------------------


def test_a_proxy_secret_needs_a_header() -> None:
    with pytest.raises(ValidationError, match="DGATE_REVIEWER_PROXY_SECRET needs"):
        Settings(reviewer_proxy_secret=SECRET)
    with pytest.raises(ValueError, match="needs a reviewer header"):
        ReviewerIdentity(secret=SECRET)


def test_refusals_need_no_counter() -> None:
    from starlette.requests import Request

    identity = ReviewerIdentity(header=HEADER)
    with pytest.raises(IdentityRejected) as caught:
        identity.reviewer(Request({"type": "http", "headers": []}), "ann")
    assert (caught.value.status_code, caught.value.reason) == (401, "missing")


@pytest.mark.parametrize("header", ["X Email", "X-Email:", "", "Ä-Email"])
def test_the_header_must_be_a_header_name(header: str) -> None:
    if header == "":
        assert Settings(reviewer_header="").reviewer_header is None  # blank means unset
        return
    with pytest.raises(ValidationError):
        Settings(reviewer_header=header)


def test_blank_settings_mean_client_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DGATE_REVIEWER_HEADER", "")
    monkeypatch.setenv("DGATE_REVIEWER_PROXY_SECRET", "")
    settings = Settings()
    assert settings.reviewer_identity().mode == "client"


# --- Client mode (the default) ------------------------------------------------------------


def test_client_mode_records_the_name_it_was_given(make_client: MakeClient) -> None:
    client = make_client()
    assert client.get("/v1/reviews/identity").json() == {
        "mode": "client",
        "reviewer": None,
        "header": None,
    }
    item_id = queued(client)
    # A header means nothing here: only the body names the reviewer.
    response = resolve(client, item_id, reviewer="ann", confirm=True, headers=None)
    assert response.status_code == 201, response.text
    body = response.json()["item"]
    assert (body["resolved_by"], body["resolved_via"]) == ("ann", "client")


def test_client_mode_needs_a_name(make_client: MakeClient) -> None:
    client = make_client()
    item_id = queued(client)
    for path, payload in [
        ("/v1/reviews/claim", {}),
        (f"/v1/reviews/{item_id}/claim", {}),
        (f"/v1/reviews/{item_id}/release", {}),
        (f"/v1/reviews/{item_id}/resolve", {"confirm": True}),
    ]:
        response = client.post(path, json=payload, headers=ANN)
        assert response.status_code == 422, path
        assert response.json()["detail"] == "give 'reviewer': who is acting"
    assert rejected(client, "unnamed") == 4
    # Explicit nulls and blanks are still refused by validation.
    for blank in (None, "", "  "):
        assert client.post("/v1/reviews/claim", json={"reviewer": blank}).status_code == 422


# --- Proxy mode ---------------------------------------------------------------------------


def test_the_proxy_names_the_reviewer(make_client: MakeClient) -> None:
    client = make_client(reviewer_header=HEADER)
    item_id = queued(client)

    assert client.get("/v1/reviews/identity", headers=ANN).json() == {
        "mode": "proxy",
        "reviewer": "ann@example.com",
        "header": HEADER,
    }
    # No name in the body: it comes from the header.
    claimed = client.post("/v1/reviews/claim", json={}, headers=ANN)
    assert claimed.status_code == 200, claimed.text
    assert claimed.json()["claimed_by"] == "ann@example.com"

    # Someone else signed in can't take or settle it.
    assert client.post(f"/v1/reviews/{item_id}/claim", json={}, headers=BOB).status_code == 409
    assert resolve(client, item_id, confirm=True, headers=BOB).status_code == 409

    # The body may repeat the signed-in name.
    done = client.post(
        f"/v1/reviews/{item_id}/resolve",
        json={"reviewer": "ann@example.com", "confirm": True},
        headers={HEADER: "  ann@example.com  "},
    )
    assert done.status_code == 201, done.text
    body = done.json()["item"]
    assert (body["resolved_by"], body["resolved_via"]) == ("ann@example.com", "proxy")

    # A retry is recognized as the same resolution.
    again = client.post(f"/v1/reviews/{item_id}/resolve", json={"confirm": True}, headers=ANN)
    assert again.status_code == 200


def test_a_different_name_in_the_body_is_refused(make_client: MakeClient) -> None:
    client = make_client(reviewer_header=HEADER)
    item_id = queued(client)
    for path, payload in [
        ("/v1/reviews/claim", {"reviewer": "bob"}),
        (f"/v1/reviews/{item_id}/claim", {"reviewer": "bob"}),
        (f"/v1/reviews/{item_id}/release", {"reviewer": "bob"}),
        (f"/v1/reviews/{item_id}/resolve", {"reviewer": "bob", "confirm": True}),
    ]:
        response = client.post(path, json=payload, headers=ANN)
        assert response.status_code == 403, path
        assert response.json()["detail"] == (
            "you are signed in as ann@example.com, so you can't act as bob"
        )
    assert rejected(client, "mismatch") == 4
    assert items(client)[0]["state"] == "available"


@pytest.mark.parametrize(
    ("headers", "reason", "detail"),
    [
        ({}, "missing", f"sign in first: the authenticating proxy sent no {HEADER} header"),
        ({HEADER: "   "}, "invalid", f"{HEADER} must be 1 to 200 printable characters"),
        ({HEADER: "a" * 201}, "invalid", f"{HEADER} must be 1 to 200 printable characters"),
        ({HEADER: "ann\x7f"}, "invalid", f"{HEADER} must be 1 to 200 printable characters"),
    ],
)
def test_without_a_usable_header_nothing_is_done(
    make_client: MakeClient, headers: dict[str, str], reason: str, detail: str
) -> None:
    client = make_client(reviewer_header=HEADER)
    item_id = queued(client)
    for path, payload in [
        ("/v1/reviews/claim", {"reviewer": "ann"}),
        (f"/v1/reviews/{item_id}/claim", {"reviewer": "ann"}),
        (f"/v1/reviews/{item_id}/release", {"reviewer": "ann"}),
        (f"/v1/reviews/{item_id}/resolve", {"reviewer": "ann", "confirm": True}),
    ]:
        response = client.post(path, json=payload, headers=headers)
        assert response.status_code == 401, path
        assert response.json()["detail"] == detail
    assert client.get("/v1/reviews/identity", headers=headers).status_code == 401
    assert rejected(client, reason) == 5
    assert items(client)[0]["state"] == "available"


def test_a_repeated_header_is_refused(make_client: MakeClient) -> None:
    # A proxy that appends its header to the client's sends two; the first may be forged.
    client = make_client(reviewer_header=HEADER)
    queued(client)
    response = client.post(
        "/v1/reviews/claim",
        json={},
        headers=[(HEADER, "mallory@example.com"), (HEADER, "ann@example.com")],
    )
    assert response.status_code == 401
    assert "arrived more than once" in response.json()["detail"]
    assert rejected(client, "repeated") == 1


def test_reading_the_queue_needs_no_sign_in(make_client: MakeClient) -> None:
    # Only actions are attributed; reads stay as open as the rest of the API.
    client = make_client(reviewer_header=HEADER)
    item_id = queued(client)
    assert client.get("/v1/reviews").status_code == 200
    assert client.get(f"/v1/reviews/{item_id}").status_code == 200
    assert client.get("/v1/reviews/backlog").status_code == 200
    assert client.get("/v1/reviews/stats").status_code == 200


# --- Proxy mode with a shared secret ------------------------------------------------------


@pytest.mark.parametrize(
    "secret",
    [None, "", "wrong", SECRET + "x", SECRET.upper()],
)
def test_without_the_proxy_secret_the_header_is_not_read(
    make_client: MakeClient, secret: str | None
) -> None:
    client = make_client(reviewer_header=HEADER, reviewer_proxy_secret=SECRET)
    queued(client)
    headers = dict(ANN)
    if secret is not None:
        headers[PROXY_SECRET_HEADER] = secret
    response = client.post("/v1/reviews/claim", json={}, headers=headers)
    assert response.status_code == 401
    assert response.json()["detail"] == "this request did not come through the authenticating proxy"
    # The secret is checked first, so a request without it learns nothing about the header.
    no_header = client.post("/v1/reviews/claim", json={}, headers={})
    assert no_header.json()["detail"] == response.json()["detail"]
    assert rejected(client, "no_proxy_secret") == 2


def test_the_secret_twice_is_refused(make_client: MakeClient) -> None:
    client = make_client(reviewer_header=HEADER, reviewer_proxy_secret=SECRET)
    queued(client)
    response = client.post(
        "/v1/reviews/claim",
        json={},
        headers=[(PROXY_SECRET_HEADER, SECRET), (PROXY_SECRET_HEADER, SECRET), *ANN.items()],
    )
    assert response.status_code == 401


def test_with_the_proxy_secret_the_header_is_used(make_client: MakeClient) -> None:
    client = make_client(reviewer_header=HEADER, reviewer_proxy_secret=SECRET)
    item_id = queued(client)
    headers = {**ANN, PROXY_SECRET_HEADER: SECRET}
    response = resolve(client, item_id, confirm=True, headers=headers)
    assert response.status_code == 201, response.text
    assert response.json()["item"]["resolved_via"] == "proxy"
    # The secret never shows up in what the API says about itself.
    assert SECRET not in client.get("/v1/reviews/identity", headers=headers).text
    assert SECRET not in client.get("/openapi.json").text


# --- Telling verified resolutions apart ---------------------------------------------------


def test_resolutions_can_be_listed_by_how_the_reviewer_was_known(
    database_url: str, make_client: MakeClient
) -> None:
    open_client = make_client()
    proxied = make_client(reviewer_header=HEADER)
    by_client = queued(open_client, item=1)
    by_proxy = queued(open_client, item=2)
    by_cli = queued(open_client, item=3)
    assert resolve(open_client, by_client, reviewer="ann", confirm=True).status_code == 201
    assert resolve(proxied, by_proxy, confirm=True, headers=ANN).status_code == 201
    cli_run = CliRunner().invoke(
        cli,
        [
            "reviews",
            "resolve",
            by_cli,
            "--reviewer",
            "ops",
            "--confirm",
            "-q",
            QUESTIONS,
            "--url",
            database_url,
        ],
    )
    assert cli_run.exit_code == 0, cli_run.output

    def ids(via: str) -> list[str]:
        return [i["id"] for i in items(open_client, resolved_via=via)]

    assert (ids("client"), ids("proxy"), ids("cli")) == ([by_client], [by_proxy], [by_cli])
    assert open_client.get("/v1/reviews", params={"resolved_via": "other"}).status_code == 422

    listed = CliRunner().invoke(cli, ["reviews", "list", "--via", "proxy", "--url", database_url])
    assert listed.exit_code == 0, listed.output
    assert by_proxy in listed.output
    assert "by ann@example.com (via proxy)" in listed.output
    assert by_client not in listed.output
    bad = CliRunner().invoke(cli, ["reviews", "list", "--via", "sso", "--url", database_url])
    assert bad.exit_code == 2


def test_older_resolutions_say_nothing_about_how(database_url: str) -> None:
    # Items resolved before the column existed are null, not "client".
    decision = make_decision("verify")
    enqueue(database_url, decision)
    from tests.test_refit import run

    async def resolve_old() -> None:
        from datetime import UTC, datetime

        from sqlalchemy import update

        from decision_gate.db import make_engine
        from decision_gate.db.models import ReviewItemRecord

        engine = make_engine(database_url)
        try:
            async with engine.begin() as connection:
                await connection.execute(
                    update(ReviewItemRecord)
                    .where(ReviewItemRecord.decision_id == decision.id)
                    .values(status="resolved", resolved_by="ann", resolved_at=datetime.now(UTC))
                )
        finally:
            await engine.dispose()

    run(resolve_old())
    listed = CliRunner().invoke(cli, ["reviews", "list", "--url", database_url])
    assert "resolved by ann " in listed.output
    assert "(via" not in listed.output
