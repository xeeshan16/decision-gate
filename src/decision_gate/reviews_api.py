"""HTTP endpoints for the human review queue: list, claim, release and resolve."""

from __future__ import annotations

import json
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Annotated, Any, TypeVar

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field, model_validator

from decision_gate.db.models import DecisionRecord, ReviewItemRecord
from decision_gate.db.repository import ReviewConflictError, ReviewNotFoundError
from decision_gate.questions import Answer
from decision_gate.reviewer_identity import IdentityMode, ReviewerIdentity
from decision_gate.reviews import (
    MAX_NOTE_LENGTH,
    AnswerExposure,
    InvalidResolutionError,
    QueueStats,
    ResolvedVia,
    ReviewService,
    ReviewState,
    ReviewTier,
    Verdict,
    answer_hidden_from,
    as_utc,
    is_overdue,
    item_state,
)

Reviewer = Annotated[
    str | None,
    Field(
        min_length=1,
        max_length=200,
        pattern=r"\S",
        description="Who is acting. Required unless an authenticating proxy names the "
        "reviewer (DGATE_REVIEWER_HEADER); then optional, and it must match.",
    ),
]
LeaseMinutes = Annotated[
    float | None,
    Field(default=None, gt=0, le=480, description="Claim length. Defaults to the server's."),
]

T = TypeVar("T")

MAX_EXCLUDE = 200
"""Most items one claim may leave out."""


def _opt(moment: datetime | None) -> datetime | None:
    return None if moment is None else as_utc(moment)


class ReviewDecisionOut(BaseModel):
    """What a reviewer needs to see to handle the decision."""

    id: uuid.UUID
    withheld: bool = Field(
        default=False,
        description="The model's answer is left out of this response: answer, confidence, "
        "calibrated_confidence, probabilities and routing_reason are null, and answer_set "
        "is null or in a fixed order that doesn't name the pick. POST .../reveal shows it.",
    )
    answer: Answer | None = Field(description="The backend's proposed answer.")
    confidence: float | None
    calibrated_confidence: float | None
    answer_set: list[Answer] | None = Field(
        description="Conformal answer set, when the policy asks for one."
    )
    routing_reason: str | None
    input: dict[str, Any] | None = Field(description="Null when inputs are not stored.")
    probabilities: dict[str, float] | None
    backend: str
    model_version: str
    created_at: datetime

    @classmethod
    def build(cls, decision: DecisionRecord, *, withheld: bool) -> ReviewDecisionOut:
        shown = cls(
            id=decision.id,
            answer=decision.answer,
            confidence=decision.confidence,
            calibrated_confidence=decision.calibrated_confidence,
            answer_set=decision.answer_set,
            routing_reason=decision.routing_reason,
            input=decision.input,
            probabilities=decision.probabilities,
            backend=decision.backend,
            model_version=decision.model_version,
            created_at=as_utc(decision.created_at),
        )
        if not withheld:
            return shown
        return shown.model_copy(
            update={
                "withheld": True,
                "answer": None,
                "confidence": None,
                "calibrated_confidence": None,
                "probabilities": None,
                # The reason quotes the confidence it compared with a threshold.
                "routing_reason": None,
                "answer_set": _set_without_the_pick(decision.answer_set),
            }
        )


def _set_without_the_pick(answer_set: list[Answer] | None) -> list[Answer] | None:
    """The conformal set, as far as it doesn't give the model's answer away.

    The stored set is sorted by probability, so its first member is the pick; a fixed
    order hides that. A set of one answer *is* the pick, so it is left out.
    """
    if answer_set is None or len(answer_set) < 2:
        return None
    return sorted(answer_set, key=lambda value: json.dumps(value, sort_keys=True))


class ReviewItemOut(BaseModel):
    id: uuid.UUID
    decision_id: uuid.UUID
    question: str
    question_version: int
    tier: ReviewTier
    state: ReviewState = Field(
        description="available (open, or the claim lapsed), claimed, resolved or superseded."
    )
    created_at: datetime
    due_at: datetime = Field(description="SLA deadline.")
    overdue: bool = Field(
        description="Unresolved past the deadline, or resolved after it. Superseded: false."
    )
    claims: int = Field(description="Times claimed; above one means a lease lapsed or was let go.")
    claimed_by: str | None
    claimed_at: datetime | None
    claim_expires_at: datetime | None
    resolved_by: str | None
    resolved_at: datetime | None
    resolution: Answer | None = Field(description="The reviewer's answer (the outcome).")
    verdict: Verdict | None = Field(
        description="verify items: confirmed or corrected. human items: decided."
    )
    agreed: bool | None = Field(description="Whether the backend's answer was correct.")
    resolved_via: ResolvedVia | None = Field(
        description="How resolved_by was established: proxy (an authenticating proxy vouched "
        "for the person), client (the name the API client sent) or cli. Null when unresolved "
        "or resolved before this was recorded."
    )
    note: str | None
    answer_withheld: bool = Field(
        description="Queued while DGATE_REVIEW_WITHHOLD_ANSWERS was on: until it is resolved, "
        "responses leave out the model's answer, except to a reviewer who revealed it."
    )
    revealed_by: list[str] = Field(
        description="Reviewers who asked to see the model's answer while holding the item."
    )
    revealed_at: datetime | None = Field(description="When it was first revealed.")
    answer_exposure: AnswerExposure | None = Field(
        description="Set on resolution: withheld (the API never sent the model's answer to "
        "the reviewer), revealed (they asked to see it) or sent (it was in the responses and "
        "nobody asked). Null when unresolved or resolved before this was recorded."
    )
    decision: ReviewDecisionOut

    @classmethod
    def build(
        cls,
        item: ReviewItemRecord,
        decision: DecisionRecord,
        now: datetime,
        *,
        viewer: str | None = None,
    ) -> ReviewItemOut:
        """``viewer`` is the reviewer this response goes to, when an action established it."""
        return cls(
            id=item.id,
            decision_id=item.decision_id,
            question=item.question_id,
            question_version=item.question_version,
            tier=item.tier,
            state=item_state(item, now),
            created_at=as_utc(item.created_at),
            due_at=as_utc(item.due_at),
            overdue=is_overdue(item, now),
            claims=item.claims,
            claimed_by=item.claimed_by,
            claimed_at=_opt(item.claimed_at),
            claim_expires_at=_opt(item.claim_expires_at),
            resolved_by=item.resolved_by,
            resolved_at=_opt(item.resolved_at),
            resolution=item.resolution,
            verdict=item.verdict,
            agreed=item.agreed,
            resolved_via=item.resolved_via,
            note=item.note,
            answer_withheld=item.answer_withheld,
            revealed_by=list(item.revealed_to or []),
            revealed_at=_opt(item.revealed_at),
            answer_exposure=item.answer_exposure,
            decision=ReviewDecisionOut.build(decision, withheld=answer_hidden_from(item, viewer)),
        )


class ClaimNextIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer: Reviewer = None
    question: str | None = Field(default=None, description="Only items for this question.")
    tier: ReviewTier | None = Field(default=None, description="Only verify or human items.")
    lease_minutes: LeaseMinutes = None
    exclude: list[uuid.UUID] = Field(
        default_factory=list,
        max_length=MAX_EXCLUDE,
        description="Items not to hand out, e.g. ones this reviewer released to skip.",
    )


class ClaimIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer: Reviewer = None
    lease_minutes: LeaseMinutes = None


class ReleaseIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer: Reviewer = None


class RevealIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer: Reviewer = None


class ResolveIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer: Reviewer = None
    outcome: Answer | None = Field(
        default=None, description="The correct answer, in the question's answer type."
    )
    confirm: bool = Field(
        default=False, description="The backend's answer is correct (instead of 'outcome')."
    )
    note: str | None = Field(default=None, max_length=MAX_NOTE_LENGTH)

    @model_validator(mode="after")
    def _one_answer(self) -> ResolveIn:
        if self.confirm == (self.outcome is not None):
            raise ValueError("give exactly one of 'outcome' or 'confirm: true'")
        return self


class IdentityOut(BaseModel):
    mode: IdentityMode = Field(
        description="proxy: an authenticating proxy names the reviewer. client: the client does."
    )
    reviewer: str | None = Field(description="Who the proxy signed in; null in client mode.")
    header: str | None = Field(description="The header the proxy names the reviewer in.")


class ResolveOut(BaseModel):
    item: ReviewItemOut
    correct: bool = Field(description="Whether the backend's answer matched the resolution.")


class BacklogOut(BaseModel):
    question: str
    question_version: int
    tier: ReviewTier
    available: int
    claimed: int
    overdue: int = Field(description="Unresolved items past their deadline now.")
    oldest_waiting_minutes: float


class ExposureStatsOut(BaseModel):
    resolved: int
    agreement_rate: float = Field(description="Share where the backend's answer was correct.")
    agreement_interval: tuple[float, float] = Field(description="95% Wilson interval.")


class QueueStatsOut(BaseModel):
    question: str
    question_version: int
    tier: ReviewTier
    available: int
    claimed: int
    resolved: int
    superseded: int = Field(description="Left the queue because an outcome arrived elsewhere.")
    overdue: int = Field(description="Unresolved items past their deadline now.")
    oldest_waiting_minutes: float | None
    sla_hit_rate: float | None = Field(description="Share of resolved items resolved on time.")
    median_minutes: float | None = Field(description="Median minutes from decision to resolution.")
    p90_minutes: float | None
    confirmed: int
    corrected: int
    agreement_rate: float | None = Field(
        description="Share of resolved items where the backend's answer was correct."
    )
    agreement_interval: tuple[float, float] | None = Field(description="95% Wilson interval.")
    by_exposure: dict[AnswerExposure, ExposureStatsOut] = Field(
        description="Resolved items per answer exposure, with their agreement. Higher "
        "agreement when the answer was revealed than when it was withheld is anchoring."
    )

    @classmethod
    def from_stats(cls, stats: QueueStats) -> QueueStatsOut:
        return cls(
            question=stats.question_id,
            question_version=stats.question_version,
            tier=stats.tier,
            available=stats.available,
            claimed=stats.claimed,
            resolved=stats.resolved,
            superseded=stats.superseded,
            overdue=stats.overdue,
            oldest_waiting_minutes=stats.oldest_waiting_minutes,
            sla_hit_rate=stats.sla_hit_rate,
            median_minutes=stats.median_minutes,
            p90_minutes=stats.p90_minutes,
            confirmed=stats.confirmed,
            corrected=stats.corrected,
            agreement_rate=stats.agreement_rate,
            agreement_interval=stats.agreement_interval,
            by_exposure={
                exposure: ExposureStatsOut(
                    resolved=tally.resolved,
                    agreement_rate=tally.agreement_rate,
                    agreement_interval=tally.agreement_interval,
                )
                for exposure, tally in sorted(stats.by_exposure.items())
            },
        )


ERRORS: dict[int | str, dict[str, Any]] = {
    404: {"description": "Unknown review item."},
    409: {"description": "Claimed by someone else, already resolved, or superseded."},
}


IDENTITY_ERRORS: dict[int | str, dict[str, Any]] = {
    401: {"description": "Proxy mode: the request did not come through the proxy signed in."},
    403: {"description": "Proxy mode: 'reviewer' names someone other than the signed-in person."},
}


def reviews_router(
    reviews: ReviewService,
    identity: ReviewerIdentity | None = None,
    *,
    on_reveal: Callable[[str, bool], None] | None = None,
) -> APIRouter:
    """``on_reveal(question, withheld)`` is called the first time a reviewer reveals an
    item's answer."""
    api = APIRouter(prefix="/v1/reviews", tags=["reviews"])
    identity = identity or ReviewerIdentity()

    async def guarded(action: Awaitable[T]) -> T:
        try:
            return await action
        except ReviewNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ReviewConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except InvalidResolutionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    def out(
        found: tuple[ReviewItemRecord, DecisionRecord], viewer: str | None = None
    ) -> ReviewItemOut:
        return ReviewItemOut.build(found[0], found[1], reviews.now(), viewer=viewer)

    @api.get("")
    async def list_reviews(
        state: ReviewState | None = None,
        question: str | None = None,
        tier: ReviewTier | None = None,
        claimed_by: str | None = None,
        overdue: bool | None = None,
        resolved_via: Annotated[
            ResolvedVia | None,
            Query(
                description="Only items resolved this way, e.g. client to audit unverified ones."
            ),
        ] = None,
        answer_exposure: Annotated[
            AnswerExposure | None,
            Query(description="Only items resolved with this exposure, e.g. revealed."),
        ] = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    ) -> dict[str, list[ReviewItemOut]]:
        """Review items, earliest deadline first."""
        found = await reviews.find(
            state=state,
            question_id=question,
            tier=tier,
            claimed_by=claimed_by,
            overdue=overdue,
            resolved_via=resolved_via,
            answer_exposure=answer_exposure,
            limit=limit,
        )
        now = reviews.now()
        return {"items": [ReviewItemOut.build(item, d, now) for item, d in found]}

    @api.get("/stats")
    async def review_stats(
        question: str | None = None,
        since: Annotated[
            datetime | None, Query(description="Only items created at or after this time.")
        ] = None,
    ) -> dict[str, Any]:
        """Queue health per question version and tier: backlog, SLA and agreement."""
        stats = await reviews.stats(question_id=question, since=since)
        return {
            "sla_minutes": {
                "verify": reviews.sla.verify_minutes,
                "human": reviews.sla.human_minutes,
                "claim": reviews.sla.claim_minutes,
            },
            "queues": [QueueStatsOut.from_stats(s) for s in stats],
        }

    @api.get("/backlog")
    async def review_backlog() -> dict[str, list[BacklogOut]]:
        """What is waiting now, per question version and tier.

        Counts unresolved items only, so it is cheap to poll; ``/stats`` also reads the
        resolved history.
        """
        rows = await reviews.backlog()
        now = reviews.now()
        return {
            "queues": [
                BacklogOut(
                    question=row.question_id,
                    question_version=row.question_version,
                    tier=row.tier,
                    available=row.available,
                    claimed=row.claimed,
                    overdue=row.overdue,
                    oldest_waiting_minutes=max(
                        0.0, (now - row.oldest_created_at).total_seconds() / 60
                    ),
                )
                for row in rows
            ]
        }

    @api.get("/identity", responses={401: IDENTITY_ERRORS[401]})
    async def review_identity(http: Request) -> IdentityOut:
        """Who this request acts as. In proxy mode, a request that didn't come through the
        proxy signed in gets the 401 a claim would."""
        return IdentityOut(
            mode=identity.mode, reviewer=identity.signed_in(http), header=identity.header
        )

    @api.post(
        "/claim",
        response_model=ReviewItemOut,
        responses={204: {"description": "Nothing is waiting."}, **IDENTITY_ERRORS},
    )
    async def claim_next(request: ClaimNextIn, http: Request) -> Any:
        """Claim the available item with the earliest deadline."""
        reviewer, _ = identity.reviewer(http, request.reviewer)
        found = await reviews.claim_next(
            reviewer,
            question_id=request.question,
            tier=request.tier,
            lease_minutes=request.lease_minutes,
            exclude=request.exclude,
        )
        if found is None:
            return Response(status_code=status.HTTP_204_NO_CONTENT)
        return out(found, reviewer)

    @api.post("/backfill")
    async def backfill() -> dict[str, int]:
        """Enqueue verify and human decisions recorded before the queue existed."""
        return {"enqueued": await reviews.backfill()}

    @api.get("/{item_id}", responses={404: ERRORS[404]})
    async def get_review(item_id: uuid.UUID) -> ReviewItemOut:
        return out(await guarded(reviews.get(item_id)))

    @api.post("/{item_id}/claim", responses={**ERRORS, **IDENTITY_ERRORS})
    async def claim(item_id: uuid.UUID, request: ClaimIn, http: Request) -> ReviewItemOut:
        """Claim this item, or renew your own claim on it."""
        reviewer, _ = identity.reviewer(http, request.reviewer)
        return out(
            await guarded(reviews.claim(item_id, reviewer, lease_minutes=request.lease_minutes)),
            reviewer,
        )

    @api.post("/{item_id}/release", responses={**ERRORS, **IDENTITY_ERRORS})
    async def release(item_id: uuid.UUID, request: ReleaseIn, http: Request) -> ReviewItemOut:
        """Give the item back to the queue without resolving it."""
        reviewer, _ = identity.reviewer(http, request.reviewer)
        return out(await guarded(reviews.release(item_id, reviewer)), reviewer)

    @api.post(
        "/{item_id}/reveal",
        responses={
            **ERRORS,
            **IDENTITY_ERRORS,
            409: {"description": "Not held by this reviewer under a live claim."},
            422: {"description": "A verify item: its answer is shown to be confirmed."},
        },
    )
    async def reveal(item_id: uuid.UUID, request: RevealIn, http: Request) -> ReviewItemOut:
        """Show the model's answer to the reviewer holding the item, and record that they
        saw it. Their resolution is then recorded as ``revealed``, so labels given with the
        answer in view can be told from blind ones."""
        reviewer, _ = identity.reviewer(http, request.reviewer)
        item, decision, first = await guarded(reviews.reveal(item_id, reviewer))
        if first and on_reveal is not None:
            on_reveal(item.question_id, item.answer_withheld)
        return out((item, decision), reviewer)

    @api.post(
        "/{item_id}/resolve",
        status_code=status.HTTP_201_CREATED,
        responses={
            **ERRORS,
            **IDENTITY_ERRORS,
            200: {"description": "The same resolution was already recorded."},
            422: {"description": "Not a valid answer to the decision's question."},
        },
    )
    async def resolve(
        item_id: uuid.UUID, request: ResolveIn, response: Response, http: Request
    ) -> ResolveOut:
        """Resolve the item and record the answer as the decision's outcome."""
        reviewer, via = identity.reviewer(http, request.reviewer)
        item, decision, outcome, created = await guarded(
            reviews.resolve(
                item_id,
                reviewer,
                outcome=request.outcome,
                confirm=request.confirm,
                note=request.note,
                via=via,
            )
        )
        if not created:
            response.status_code = status.HTTP_200_OK
        return ResolveOut(
            item=ReviewItemOut.build(item, decision, reviews.now()), correct=outcome.correct
        )

    return api


__all__ = [
    "ClaimIn",
    "ClaimNextIn",
    "IdentityOut",
    "ResolveIn",
    "RevealIn",
    "ReviewItemOut",
    "reviews_router",
]
