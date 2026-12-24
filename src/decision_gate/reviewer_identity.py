"""Who is acting on the review queue.

By default the reviewer is whatever name the API client sends, which is fine for a team
that trusts its network but makes ``resolved_by`` a claim. With ``DGATE_REVIEWER_HEADER``
set, the API takes the reviewer from a header that an authenticating proxy in front of it
sets for the signed-in person (oauth2-proxy's ``X-Auth-Request-Email``, a load balancer's
``X-Forwarded-Email``, and so on), and every claim, release and resolution is refused
without it. The name a client sends is then only a cross-check: one that differs from
the proxy's is refused, so a script written for the old mode fails loudly instead of
acting under a name it did not expect.

A header is only evidence if nobody but the proxy can set it. Two things make it so:
the API must be reachable only through the proxy, and the proxy must overwrite the
header rather than pass a client's copy along. ``DGATE_REVIEWER_PROXY_SECRET`` covers the
first when the network can't: the proxy also sends ``X-Dgate-Proxy-Secret``, and a request
without the right value is refused before its header is read. A request that carries the
identity header twice is refused too, because that is what a proxy that appends instead
of overwriting produces.
"""

from __future__ import annotations

import hmac
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from fastapi import HTTPException, Request, status

from decision_gate.reviews import ResolvedVia

PROXY_SECRET_HEADER = "X-Dgate-Proxy-Secret"
MAX_REVIEWER_LENGTH = 200

IdentityMode = Literal["proxy", "client"]
RejectReason = Literal["no_proxy_secret", "missing", "repeated", "invalid", "mismatch", "unnamed"]
REJECT_REASONS: tuple[RejectReason, ...] = (
    "no_proxy_secret",
    "missing",
    "repeated",
    "invalid",
    "mismatch",
    "unnamed",
)


class IdentityRejected(HTTPException):
    """A review action refused because who is acting could not be established."""

    def __init__(self, status_code: int, reason: RejectReason, detail: str) -> None:
        super().__init__(status_code=status_code, detail=detail)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class ReviewerIdentity:
    """How the review API establishes who is acting.

    ``header`` unset: the client names the reviewer. Set: the proxy does, and ``secret``
    (if set) must arrive in ``X-Dgate-Proxy-Secret`` first.
    """

    header: str | None = None
    secret: str | None = None
    on_reject: Callable[[RejectReason], None] | None = None

    def __post_init__(self) -> None:
        if self.secret is not None and self.header is None:
            raise ValueError("a proxy secret needs a reviewer header to go with it")

    @property
    def mode(self) -> IdentityMode:
        return "client" if self.header is None else "proxy"

    def _reject(self, status_code: int, reason: RejectReason, detail: str) -> IdentityRejected:
        if self.on_reject is not None:
            self.on_reject(reason)
        return IdentityRejected(status_code, reason, detail)

    def signed_in(self, request: Request) -> str | None:
        """The person the proxy vouches for, or ``None`` when clients name themselves.

        Raises :class:`IdentityRejected` (401) when a proxy is required and the request
        did not come through it, or came without a usable name.
        """
        if self.header is None:
            return None
        if self.secret is not None:
            sent = request.headers.getlist(PROXY_SECRET_HEADER)
            if len(sent) != 1 or not hmac.compare_digest(sent[0].encode(), self.secret.encode()):
                raise self._reject(
                    status.HTTP_401_UNAUTHORIZED,
                    "no_proxy_secret",
                    "this request did not come through the authenticating proxy",
                )
        values = request.headers.getlist(self.header)
        if not values:
            raise self._reject(
                status.HTTP_401_UNAUTHORIZED,
                "missing",
                f"sign in first: the authenticating proxy sent no {self.header} header",
            )
        if len(values) > 1:
            raise self._reject(
                status.HTTP_401_UNAUTHORIZED,
                "repeated",
                f"{self.header} arrived more than once; the proxy must replace it, not add to it",
            )
        name = values[0].strip()
        if not name or len(name) > MAX_REVIEWER_LENGTH or not name.isprintable():
            raise self._reject(
                status.HTTP_401_UNAUTHORIZED,
                "invalid",
                f"{self.header} must be 1 to {MAX_REVIEWER_LENGTH} printable characters",
            )
        return name

    def reviewer(self, request: Request, named: str | None) -> tuple[str, ResolvedVia]:
        """Who is acting, and how that was established, for a request that ``named``
        someone (or nobody) in its body."""
        signed_in = self.signed_in(request)
        if signed_in is None:
            if named is None:
                raise self._reject(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "unnamed",
                    "give 'reviewer': who is acting",
                )
            return named, "client"
        if named is not None and named != signed_in:
            raise self._reject(
                status.HTTP_403_FORBIDDEN,
                "mismatch",
                f"you are signed in as {signed_in}, so you can't act as {named}",
            )
        return signed_in, "proxy"


__all__ = [
    "PROXY_SECRET_HEADER",
    "REJECT_REASONS",
    "IdentityMode",
    "IdentityRejected",
    "RejectReason",
    "ReviewerIdentity",
]
