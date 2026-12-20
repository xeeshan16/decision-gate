"""The reviewer page: a small front end over the review queue API, served at ``/review``.

Three static files and no build step. The page holds no logic the API lacks: it claims,
releases and resolves through ``/v1/reviews`` like any other client, so it can be turned off
(``DGATE_REVIEW_UI_ENABLED=false``) or replaced without losing anything.

Decision inputs come from outside and are shown to a person, so the page never builds HTML
from them, and the content security policy backs that up: scripts and styles only from this
origin, no inline code, no HTML strings (trusted types), no framing.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib.resources import files
from typing import Annotated

from fastapi import APIRouter, Header, Response, status

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; "
        "require-trusted-types-for 'script'; trusted-types 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    # Revalidate every time: a page and a script from two versions must not meet.
    "Cache-Control": "no-cache",
}


@dataclass(frozen=True, slots=True)
class Asset:
    body: bytes
    media_type: str
    etag: str

    @classmethod
    def load(cls, name: str, media_type: str) -> Asset:
        body = files(__package__).joinpath(name).read_bytes()
        return cls(body, media_type, f'"{hashlib.sha256(body).hexdigest()[:32]}"')

    def response(self, if_none_match: str | None) -> Response:
        headers = {**SECURITY_HEADERS, "ETag": self.etag}
        seen = [tag.strip().removeprefix("W/") for tag in (if_none_match or "").split(",")]
        if self.etag in seen:
            return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers=headers)
        return Response(self.body, media_type=self.media_type, headers=headers)


IfNoneMatch = Annotated[str | None, Header()]


def review_ui_router() -> APIRouter:
    """``/review`` and its two assets. The page uses relative URLs, so it also works
    behind a proxy that adds a path prefix."""
    page = Asset.load("index.html", "text/html")
    script = Asset.load("app.js", "text/javascript")
    style = Asset.load("app.css", "text/css")
    api = APIRouter(include_in_schema=False)

    @api.get("/review")
    async def review_page(if_none_match: IfNoneMatch = None) -> Response:
        return page.response(if_none_match)

    @api.get("/review/app.js")
    async def review_script(if_none_match: IfNoneMatch = None) -> Response:
        return script.response(if_none_match)

    @api.get("/review/app.css")
    async def review_style(if_none_match: IfNoneMatch = None) -> Response:
        return style.response(if_none_match)

    return api


__all__ = ["SECURITY_HEADERS", "review_ui_router"]
