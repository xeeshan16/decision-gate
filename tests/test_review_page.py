"""The reviewer page: how it is served, and how it behaves in a real browser.

The browser tests need Chromium. ``DGATE_TEST_BROWSER`` names it: a Playwright channel
(``chrome``, which GitHub's runners have installed) or the path of an executable. Without it
they are skipped. The page talks to the API over HTTP and never to the database, so SQLite
is enough here; the queue itself is tested on PostgreSQL in ``test_reviews.py``.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from playwright.sync_api import Browser, Page, Route, expect, sync_playwright

from decision_gate.app import create_app
from decision_gate.backends import FakeBackend
from decision_gate.config import Settings
from decision_gate.db import migrate
from decision_gate.db.models import DecisionRecord
from decision_gate.questions import QuestionCatalog
from decision_gate.review_ui import SECURITY_HEADERS
from decision_gate.reviews import ReviewSla
from tests.test_reviews import enqueue, make_decision

BROWSER = os.environ.get("DGATE_TEST_BROWSER")
needs_browser = pytest.mark.skipif(
    not BROWSER, reason="set DGATE_TEST_BROWSER to run the reviewer page in a browser"
)

# --- Serving ------------------------------------------------------------------------------


def make_client(catalog: QuestionCatalog, url: str, **settings: Any) -> TestClient:
    return TestClient(
        create_app(Settings(database_url=url, **settings), catalog=catalog, backend=FakeBackend())
    )


@pytest.mark.parametrize(
    ("path", "media_type"),
    [
        ("/review", "text/html; charset=utf-8"),
        ("/review/app.js", "text/javascript; charset=utf-8"),
        ("/review/app.css", "text/css; charset=utf-8"),
    ],
)
def test_assets_are_served_with_their_headers(
    example_catalog: QuestionCatalog, sqlite_url: str, path: str, media_type: str
) -> None:
    client = make_client(example_catalog, sqlite_url)
    response = client.get(path)
    assert response.status_code == 200
    assert response.headers["content-type"] == media_type
    for name, value in SECURITY_HEADERS.items():
        assert response.headers[name] == value

    etag = response.headers["etag"]
    for sent in (etag, f"W/{etag}", f'"other", {etag}'):
        unchanged = client.get(path, headers={"If-None-Match": sent})
        assert unchanged.status_code == 304
        assert unchanged.content == b""
        assert unchanged.headers["etag"] == etag
    assert client.get(path, headers={"If-None-Match": '"old"'}).status_code == 200


def test_the_page_has_no_inline_code_and_only_relative_urls(
    example_catalog: QuestionCatalog, sqlite_url: str
) -> None:
    page = make_client(example_catalog, sqlite_url).get("/review").text
    assert not re.search(r"<style|\sstyle=|\son\w+=|<script(?![^>]*\ssrc=)", page)
    urls = re.findall(r'(?:href|src)="([^"]+)"', page)
    assert sorted(urls) == ["data:,", "review/app.css", "review/app.js"]


def test_the_page_can_be_turned_off(example_catalog: QuestionCatalog, sqlite_url: str) -> None:
    client = make_client(example_catalog, sqlite_url, review_ui_enabled=False)
    assert client.get("/review").status_code == 404
    assert client.get("/review/app.js").status_code == 404
    with client:
        assert client.get("/v1/reviews").status_code == 200


# --- In a browser -------------------------------------------------------------------------


def elsewhere(work: Callable[..., None], *args: Any) -> None:
    """Run database work on another thread: Playwright keeps an event loop running on this
    one, and the helpers start their own."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(work, *args).result()


@dataclass
class Site:
    url: str
    database_url: str
    sla: ReviewSla = field(default_factory=ReviewSla)
    made: int = field(default=0)

    def add(self, tier: str, **fields: Any) -> DecisionRecord:
        """Queue a decision. Each is due a little after the one before it."""
        decision = make_decision(
            tier,
            question=fields.pop("question", "refund.eligible"),
            answer=fields.pop("answer", True),
            created_at=fields.pop("created_at", None)
            or datetime.now(UTC) - timedelta(minutes=30 - self.made),
        )
        for name, value in fields.items():
            setattr(decision, name, value)
        self.made += 1
        elsewhere(enqueue, self.database_url, decision, self.sla)
        return decision

    def items(self, **params: str) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = httpx.get(f"{self.url}/v1/reviews", params=params).json()[
            "items"
        ]
        return found

    def item(self, decision: DecisionRecord) -> dict[str, Any]:
        [found] = [i for i in self.items() if i["decision_id"] == str(decision.id)]
        return found


@pytest.fixture
def site(
    request: pytest.FixtureRequest, example_catalog: QuestionCatalog, tmp_path: Path
) -> Iterator[Site]:
    """A live server. Parametrize indirectly with a dict of extra settings."""
    database_url = f"sqlite+aiosqlite:///{tmp_path / 'dgate.db'}"
    elsewhere(migrate.upgrade, database_url)
    extra: dict[str, Any] = getattr(request, "param", {})
    settings = Settings(database_url=database_url, **extra)
    app = create_app(
        settings,
        catalog=example_catalog,
        backend=FakeBackend(),
    )
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "the server did not start"
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield Site(f"http://127.0.0.1:{port}", database_url, settings.review_sla)
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    assert BROWSER is not None
    where: dict[str, Any] = (
        {"executable_path": BROWSER} if os.path.sep in BROWSER else {"channel": BROWSER}
    )
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch(**where)
        yield chromium
        chromium.close()


@pytest.fixture
def page(request: pytest.FixtureRequest, browser: Browser, site: Site) -> Iterator[Page]:
    """A tab. A ``proxy_headers`` mark adds headers to every request, the way a proxy in
    front of the API would."""
    mark = request.node.get_closest_marker("proxy_headers")
    context = browser.new_context(extra_http_headers=mark.args[0] if mark else None)
    context.set_default_timeout(10_000)
    tab = context.new_page()
    errors: list[str] = []
    tab.on("pageerror", lambda error: errors.append(str(error)))
    yield tab
    context.close()
    assert errors == []


def open_as(page: Page, site: Site, reviewer: str = "ann") -> None:
    page.goto(f"{site.url}/review")
    page.get_by_label("Reviewer").fill(reviewer)
    page.get_by_label("Reviewer").press("Tab")
    expect(page.locator("#next")).to_be_enabled()


def claim(page: Page) -> None:
    page.get_by_role("button", name="Claim next").click()
    expect(page.locator("#item .prompt")).to_be_visible()


@needs_browser
def test_a_human_item_is_decided_before_the_model_is_seen(page: Page, site: Site) -> None:
    decision = site.add(
        "human",
        question="ticket.queue",
        answer="shipping",
        input={"subject": "Parcel lost", "customer": {"tier": "pro"}, "gift": True},
        answer_set=["shipping", "account"],
    )
    open_as(page, site)
    expect(page.locator("#backlog")).to_contain_text("ticket.queue@v1")
    claim(page)

    work = page.locator("#item")
    expect(work).to_contain_text("Which support queue should handle this ticket?")
    expect(work).to_contain_text("Parcel lost")
    expect(work).to_contain_text('"tier": "pro"')
    expect(page.locator("#model")).not_to_contain_text("shipping")
    expect(page.locator("#model")).not_to_contain_text("%")
    # The set is offered first, in the catalog's order: its own order puts the model's
    # answer on top.
    expect(page.locator(".option.likely span")).to_have_text(["account", "shipping"])
    expect(page.locator(".option span")).to_have_text(
        ["account", "shipping", "billing", "technical", "other"]
    )
    # The claim is under this name, so it can't be changed halfway.
    expect(page.get_by_label("Reviewer")).to_be_disabled()

    page.get_by_label("account").check()
    page.get_by_label("Note").fill("address was wrong")
    page.get_by_role("button", name="Record answer").click()
    message = page.locator("#message")
    expect(message).to_contain_text("Recorded account for ticket.queue.")
    expect(message).to_contain_text("The model said shipping, which was wrong.")
    expect(message).to_contain_text("Nothing else is waiting here.")

    item = site.item(decision)
    assert (item["state"], item["resolved_by"], item["verdict"]) == ("resolved", "ann", "decided")
    assert (item["resolution"], item["agreed"]) == ("account", False)
    assert item["note"] == "address was wrong"
    # The answer was in the API's responses, but the reviewer never asked to see it.
    assert (item["revealed_by"], item["answer_exposure"]) == ([], "sent")


@needs_browser
def test_showing_the_model_keeps_what_was_picked(page: Page, site: Site) -> None:
    # A set of one is the model's answer, so it stays hidden with it.
    site.add("human", question="ticket.queue", answer="other", answer_set=["other"])
    open_as(page, site)
    claim(page)
    expect(page.locator(".option.likely")).to_have_count(0)
    page.get_by_label("technical").check()
    page.get_by_role("button", name="Show it").click()
    expect(page.locator("#model")).to_contain_text("other · 60.0% likely to be right")
    # "other" moves to the front, and the pick moves with its answer, not its position.
    expect(page.locator(".option.likely span")).to_have_text(["other"])
    expect(page.get_by_label("technical")).to_be_checked()
    # Showing it went through the API, so the label will say it was given in view of it.
    assert site.items()[0]["revealed_by"] == ["ann"]
    page.get_by_role("button", name="Record answer").click()
    expect(page.locator("#message")).to_contain_text("Recorded technical")
    assert site.items()[0]["answer_exposure"] == "revealed"


@needs_browser
def test_a_verify_item_shows_the_answer_to_confirm(page: Page, site: Site) -> None:
    right = site.add("verify", answer=False)
    wrong = site.add("verify", answer=True, calibrated_confidence=None)
    open_as(page, site)
    claim(page)
    expect(page.locator("#model")).to_contain_text("No · 60.0% likely to be right")
    page.get_by_role("radio", name="No").check()
    page.get_by_role("button", name="Record answer").click()

    # The next one is claimed without asking.
    expect(page.locator("#model")).to_contain_text("Yes · 70.0% confident (not calibrated)")
    expect(page.locator("#message")).to_contain_text("The model said No, which counts as right.")
    page.get_by_role("radio", name="No").check()
    page.get_by_role("button", name="Record answer").click()
    expect(page.locator("#message")).to_contain_text("which was wrong")
    assert site.item(right)["verdict"] == "confirmed"
    assert site.item(wrong)["verdict"] == "corrected"
    assert site.item(wrong)["resolution"] is False


@needs_browser
def test_a_score_is_checked_against_its_range(page: Page, site: Site) -> None:
    close = site.add("verify", question="ticket.handling_minutes", answer=42.5)
    blind = site.add("human", question="ticket.handling_minutes", answer=30.0)
    open_as(page, site)
    claim(page)
    number = page.get_by_label("Your answer", exact=True)
    number.fill("999")
    page.get_by_role("button", name="Record answer").click()
    expect(page.locator("#item input:invalid")).to_have_count(1)
    assert site.item(close)["state"] == "claimed"
    page.get_by_role("button", name="Use the model's 42.5").click()
    expect(number).to_have_value("42.5")
    number.fill("50")
    number.press("Enter")

    # On a human item the shortcut to the model's number would give it away.
    expect(page.locator("#item .tier")).to_have_text("human")
    expect(page.locator("#use-model")).to_have_count(0)
    number.fill("90")
    page.get_by_role("button", name="Show it").click()
    expect(number).to_have_value("90")
    expect(page.locator("#use-model")).to_be_visible()
    item = site.item(close)
    assert (item["resolution"], item["verdict"]) == (50.0, "confirmed")  # within 15 minutes
    assert site.item(blind)["state"] == "claimed"


@needs_browser
def test_the_queue_can_be_worked_from_the_keyboard(page: Page, site: Site) -> None:
    first = site.add("verify", question="ticket.queue", answer="billing", input={"n": "first"})
    second = site.add("verify", question="ticket.queue", answer="billing", input={"n": "second"})
    open_as(page, site)
    page.locator("h1").click()
    page.keyboard.press("n")
    expect(page.locator("dl")).to_contain_text("first")
    page.keyboard.press("s")
    expect(page.locator("dl")).to_contain_text("second")
    # Typing a note is typing, not shortcuts.
    page.get_by_label("Note").press_sequentially("sn 1")
    expect(page.locator("input[name=answer]:checked")).to_have_count(0)
    page.locator(".prompt").click()
    page.keyboard.press("2")
    expect(page.get_by_label("technical")).to_be_checked()
    page.keyboard.press("Enter")

    # The skipped one is still in the queue, and only offered again on request.
    expect(page.locator("#message")).to_contain_text("You skipped 1.")
    assert (site.item(second)["resolution"], site.item(second)["note"]) == ("technical", "sn 1")
    assert site.item(first)["state"] == "available"
    page.get_by_role("button", name="Offer skipped items again").click()
    expect(page.locator("dl")).to_contain_text("first")


@needs_browser
def test_filters_decide_what_is_claimed(page: Page, site: Site) -> None:
    site.add("verify")
    site.add("human", question="ticket.queue", answer="billing", input={"which": "wanted"})
    open_as(page, site)
    page.get_by_label("Question").select_option("ticket.queue")
    page.get_by_label("Tier").select_option("verify")
    page.locator("#next").click()
    expect(page.locator("#message")).to_have_text("Nothing else is waiting here.")
    page.get_by_label("Tier").select_option("human")
    claim(page)
    expect(page.locator("dl")).to_contain_text("wanted")


@needs_browser
def test_a_reload_goes_on_with_the_item_in_hand(page: Page, site: Site) -> None:
    site.add("human", input={"which": "mine"})
    open_as(page, site)
    page.get_by_label("Claim the next item").uncheck()
    claim(page)
    page.reload()
    expect(page.locator("dl")).to_contain_text("mine")
    expect(page.get_by_label("Reviewer")).to_have_value("ann")
    expect(page.get_by_label("Claim the next item")).not_to_be_checked()
    assert site.items()[0]["claims"] == 1
    site.add("human")
    page.get_by_label("Yes").check()
    page.get_by_role("button", name="Record answer").click()
    expect(page.locator("#message")).to_contain_text("Recorded Yes")
    expect(page.locator("#item .prompt")).to_have_count(0)
    expect(page.locator("#next")).to_be_enabled()


@needs_browser
def test_losing_the_item_is_said_and_nothing_is_recorded(page: Page, site: Site) -> None:
    decision = site.add("human")
    open_as(page, site)
    claim(page)
    # The ground truth arrives from elsewhere while the reviewer is reading.
    outcome = {"decision_id": str(decision.id), "outcome": False, "source": "crm"}
    assert httpx.post(f"{site.url}/v1/outcomes", json=outcome).status_code == 201
    page.get_by_label("Yes").check()
    page.get_by_role("button", name="Record answer").click()
    expect(page.locator("#message")).to_contain_text("your answer was not recorded")
    expect(page.locator("#message")).to_contain_text("superseded")
    expect(page.locator("#next")).to_be_enabled()
    stored = httpx.get(f"{site.url}/v1/decisions/{decision.id}").json()["outcome"]
    assert (stored["outcome"], stored["source"]) == (False, "crm")


@needs_browser
def test_a_claim_can_be_kept_longer_without_losing_the_draft(page: Page, site: Site) -> None:
    decision = site.add("human")
    open_as(page, site)
    claim(page)
    expect(page.locator("#lease")).to_contain_text(re.compile(r"yours for 1[45]:\d\d"))
    before = site.item(decision)["claim_expires_at"]
    page.get_by_label("Yes").check()
    page.get_by_role("button", name="Keep it longer").click()
    expect(page.locator("#renew")).to_be_enabled()
    expect(page.get_by_label("Yes")).to_be_checked()
    after = site.item(decision)
    assert after["claim_expires_at"] > before
    assert after["claims"] == 1


@needs_browser
def test_a_slow_backlog_does_not_hold_up_the_item(page: Page, site: Site) -> None:
    # The queue counts are a side read. Once an item is on screen it can be worked, even
    # while the counts are still loading: a skip pressed then used to be dropped.
    site.add("verify", question="ticket.queue", answer="billing", input={"n": "first"})
    site.add("verify", question="ticket.queue", answer="billing", input={"n": "second"})
    open_as(page, site)
    expect(page.locator("#backlog")).to_contain_text("ticket.queue@v1")
    held: list[Route] = []
    page.route("**/v1/reviews/backlog", held.append)
    claim(page)
    expect(page.locator("dl")).to_contain_text("first")
    expect(page.locator("#skip")).to_be_enabled()
    page.keyboard.press("s")
    expect(page.locator("dl")).to_contain_text("second")
    expect(page.locator("#record")).to_be_enabled()

    # The counts catch up once the API answers; an older answer arriving after a newer one
    # doesn't overwrite it.
    assert len(held) >= 2  # one after each claim (and maybe a poll)
    held[-1].continue_()
    free_and_held = page.locator("#backlog td.n").nth(0), page.locator("#backlog td.n").nth(1)
    expect(free_and_held[0]).to_have_text("1")  # the skipped item
    expect(free_and_held[1]).to_have_text("1")  # this reviewer's
    for stale in held[:-1]:
        stale.fulfill(json={"queues": []})
    page.unroute("**/v1/reviews/backlog")
    page.wait_for_timeout(300)
    expect(page.locator("#backlog")).to_contain_text("ticket.queue@v1")


@needs_browser
def test_an_unreachable_api_keeps_the_answer_on_screen(page: Page, site: Site) -> None:
    decision = site.add("human")
    open_as(page, site)
    claim(page)
    page.get_by_label("Yes").check()

    def cut(route: Route) -> None:
        route.abort()

    page.route("**/resolve", cut)
    page.get_by_role("button", name="Record answer").click()
    expect(page.locator("#message")).to_contain_text("Can't reach the API")
    expect(page.get_by_label("Yes")).to_be_checked()
    page.unroute("**/resolve", cut)
    page.get_by_role("button", name="Record answer").click()
    expect(page.locator("#message")).to_contain_text("Recorded Yes")
    assert site.item(decision)["state"] == "resolved"


@needs_browser
def test_hostile_input_is_text(page: Page, site: Site) -> None:
    payload = (
        "<img src=x onerror=\"document.title='owned'\"><script>document.title='owned'</script>"
    )
    site.add(
        "verify",
        question="ticket.queue",
        answer="billing",
        input={payload: payload, "nested": {payload: [payload]}},
        routing_reason=payload,
        model_version=payload,
    )
    open_as(page, site)
    claim(page)
    expect(page.locator("dt").first).to_be_visible()
    expect(page.locator("#item img, #item script")).to_have_count(0)
    expect(page.locator("dl")).to_contain_text(payload)
    expect(page.locator("#model")).to_contain_text(payload)
    expect(page).to_have_title("Review queue · decision-gate")


@needs_browser
def test_items_that_cannot_be_shown_in_full(page: Page, site: Site) -> None:
    gone = site.add("human", question="old.question", answer=True)
    unseen = site.add("human", input=None)
    open_as(page, site)
    claim(page)
    expect(page.locator("#item")).to_contain_text("no longer in the catalog")
    expect(page.locator("#record")).to_have_count(0)
    page.get_by_role("button", name="Skip").click()
    expect(page.locator("#item")).to_contain_text("doesn't store inputs")
    expect(page.locator("#item")).to_contain_text(str(unseen.id))
    assert site.item(gone)["state"] == "available"


@needs_browser
def test_it_fits_a_phone(page: Page, site: Site) -> None:
    site.add("human", input={"word": "x" * 300, "nested": {"word": "y" * 300}})
    page.set_viewport_size({"width": 360, "height": 740})
    open_as(page, site)
    claim(page)
    root = page.locator("html")
    assert root.evaluate("node => node.scrollWidth") <= 360
    # The item comes before the queue, so nobody scrolls past the table to answer.
    item_box = page.locator("#item").bounding_box()
    queue_box = page.locator("#queues").bounding_box()
    assert item_box is not None
    assert queue_box is not None
    assert item_box["y"] < queue_box["y"]


# --- Behind an authenticating proxy -------------------------------------------------------

PROXIED = {"reviewer_header": "X-Auth-Request-Email"}


@needs_browser
@pytest.mark.parametrize("site", [PROXIED], indirect=True)
@pytest.mark.proxy_headers({"X-Auth-Request-Email": "ann@example.com"})
def test_behind_a_proxy_the_signed_in_person_reviews(page: Page, site: Site) -> None:
    decision = site.add("verify", answer=True)
    # A name typed here before the proxy was put in front must not be used.
    page.add_init_script("localStorage.setItem('dgate.reviewer', 'someone-else')")
    page.goto(f"{site.url}/review")
    name = page.get_by_label("Reviewer")
    expect(name).to_have_value("ann@example.com")
    expect(name).to_be_disabled()
    expect(page.locator("#signed-in")).to_be_visible()
    expect(page.locator("#message")).to_be_hidden()

    claim(page)
    page.get_by_role("radio", name="Yes").check()
    page.get_by_role("button", name="Record answer").click()
    expect(page.locator("#message")).to_contain_text("Recorded Yes for refund.eligible.")
    expect(name).to_be_disabled()

    item = site.item(decision)
    assert (item["resolved_by"], item["resolved_via"]) == ("ann@example.com", "proxy")


@needs_browser
@pytest.mark.parametrize("site", [PROXIED], indirect=True)
def test_behind_a_proxy_without_a_sign_in_nothing_can_be_claimed(page: Page, site: Site) -> None:
    decision = site.add("verify")
    page.add_init_script("localStorage.setItem('dgate.reviewer', 'ann')")
    page.goto(f"{site.url}/review")
    message = page.locator("#message")
    expect(message).to_contain_text("You aren't signed in, so nothing can be claimed")
    expect(message).to_contain_text("sent no X-Auth-Request-Email header")
    # The queue is still shown; only acting needs a sign-in.
    expect(page.locator("#backlog")).to_contain_text("refund.eligible@v1")
    expect(page.get_by_label("Reviewer")).to_be_disabled()
    expect(page.get_by_label("Reviewer")).to_have_value("")
    expect(page.locator("#next")).to_be_disabled()
    page.keyboard.press("n")
    page.wait_for_timeout(300)
    assert site.item(decision)["state"] == "available"


# --- Withheld answers ---------------------------------------------------------------------

WITHHELD = {"review_withhold_answers": True}


def watch_reviews(page: Page) -> list[dict[str, Any]]:
    """Every review item the page receives from the API, in order."""
    seen: list[dict[str, Any]] = []

    def collect(response: Any) -> None:
        if "/v1/reviews" not in response.url or response.request.method != "POST":
            return
        if response.status != 200 and response.status != 201:
            return
        body = response.json()
        seen.append(body.get("item", body))

    page.on("response", collect)
    return seen


def received_count(page: Page, seen: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """``seen`` once it holds ``count`` items.

    Response events reach the test asynchronously, so the page can already show what a
    response changed before the listener above has run for it. Waiting on the page lets
    Playwright deliver them.
    """
    for _ in range(100):
        if len(seen) >= count:
            break
        page.wait_for_timeout(50)
    assert len(seen) == count, seen
    return seen


@needs_browser
@pytest.mark.parametrize("site", [WITHHELD], indirect=True)
def test_a_withheld_answer_reaches_the_page_only_when_asked_for(page: Page, site: Site) -> None:
    decision = site.add(
        "human",
        question="ticket.queue",
        answer="shipping",
        answer_set=["shipping", "account"],
        routing_reason="calibrated 0.612 is below the auto threshold",
    )
    received = watch_reviews(page)
    open_as(page, site)
    claim(page)
    expect(page.locator("#model")).to_contain_text("recorded with your answer")
    # The set is still offered first, and the page never had the pick to give away.
    expect(page.locator(".option.likely span")).to_have_text(["account", "shipping"])
    page.get_by_label("billing").check()
    [claimed] = received_count(page, received, 1)
    assert claimed["decision"]["withheld"] is True
    assert claimed["decision"]["answer"] is None
    assert claimed["decision"]["routing_reason"] is None
    assert "0.612" not in json.dumps(claimed)

    page.get_by_role("button", name="Show it").click()
    expect(page.locator("#model")).to_contain_text("shipping · 60.0% likely to be right")
    expect(page.locator("#model")).to_contain_text("Why a person: calibrated 0.612")
    expect(page.get_by_label("billing")).to_be_checked()
    assert received_count(page, received, 2)[-1]["decision"]["answer"] == "shipping"

    page.get_by_role("button", name="Record answer").click()
    expect(page.locator("#message")).to_contain_text("The model said shipping, which was wrong.")
    item = site.item(decision)
    assert (item["revealed_by"], item["answer_exposure"]) == (["ann"], "revealed")


@needs_browser
@pytest.mark.parametrize("site", [WITHHELD], indirect=True)
def test_a_blind_label_is_recorded_as_withheld(page: Page, site: Site) -> None:
    decision = site.add("human", answer=True)
    received = watch_reviews(page)
    open_as(page, site)
    claim(page)
    page.get_by_role("radio", name="No").check()
    page.get_by_role("button", name="Record answer").click()
    # The resolved item carries the answer the claim withheld.
    expect(page.locator("#message")).to_contain_text("The model said Yes, which was wrong.")
    assert [r["decision"]["withheld"] for r in received_count(page, received, 2)] == [True, False]
    item = site.item(decision)
    assert (item["revealed_by"], item["answer_exposure"]) == ([], "withheld")


@needs_browser
@pytest.mark.parametrize("site", [WITHHELD], indirect=True)
def test_a_reload_keeps_a_revealed_answer_on_screen(page: Page, site: Site) -> None:
    site.add("human", answer=True)
    open_as(page, site)
    page.get_by_label("Claim the next item").uncheck()
    claim(page)
    expect(page.locator("#model")).not_to_contain_text("likely to be right")
    page.reload()
    expect(page.locator("#model")).to_contain_text("Show it")
    page.get_by_role("button", name="Show it").click()
    expect(page.locator("#model")).to_contain_text("Yes · 60.0% likely to be right")
    page.reload()
    # The list shows it withheld; the page asks again as the item's holder.
    expect(page.locator("#model")).to_contain_text("Yes · 60.0% likely to be right")
    assert site.items()[0]["claims"] == 1


@needs_browser
@pytest.mark.parametrize("site", [WITHHELD], indirect=True)
def test_revealing_an_item_that_was_lost_says_so(page: Page, site: Site) -> None:
    decision = site.add("human", answer=True)
    open_as(page, site)
    claim(page)
    item = site.item(decision)
    # Its outcome arrives from elsewhere while the reviewer is deciding.
    response = httpx.post(
        f"{site.url}/v1/outcomes", json={"decision_id": item["decision_id"], "outcome": True}
    )
    assert response.status_code == 201, response.text
    page.get_by_role("button", name="Show it").click()
    expect(page.locator("#message")).to_contain_text("This item is gone")
    expect(page.locator("#message")).to_contain_text("superseded")
    expect(page.locator("#item .prompt")).to_have_count(0)
