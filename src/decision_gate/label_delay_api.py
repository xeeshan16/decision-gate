"""HTTP endpoint for the label delay report."""

from __future__ import annotations

from datetime import timedelta
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from decision_gate.db.repository import OutcomeRepository
from decision_gate.label_delay import (
    DEFAULT_ALPHA,
    DEFAULT_BUCKET_HOURS,
    DEFAULT_COVERAGE,
    DEFAULT_LOOKBACK_DAYS,
    DEFAULT_SETTLE_HOURS,
    DEFAULT_STRATA,
    LabelDelayError,
    LabelDelayReport,
    analyze_label_delay,
    report_dict,
)
from decision_gate.questions import QuestionCatalog
from decision_gate.reviews import Clock, as_utc


class DelayQuantilesOut(BaseModel):
    count: int
    p50: float
    p90: float
    p95: float
    p99: float
    max: float


class SourceDelayOut(BaseModel):
    source: str
    labeled: int
    errors: int
    error_rate: float
    median_delay_hours: float
    coverage_delay_hours: float = Field(description="The coverage quantile of its delays.")


class AgeCohortOut(BaseModel):
    start_hours: float = Field(description="The cohort's decisions are at least this old.")
    end_hours: float
    decisions: int
    labeled: int
    label_rate: float | None
    errors: int
    error_rate: float | None = Field(description="Among the cohort's labeled decisions.")
    settled: bool = Field(description="At least settle_hours old: labels read as complete.")


class LabelGroupOut(BaseModel):
    labeled: int
    errors: int
    error_rate: float | None
    interval: list[float] | None = Field(description="95% Wilson interval on the error rate.")


class LateLabelTestOut(BaseModel):
    split_hours: float = Field(description="Labels after this many hours count as late.")
    early: LabelGroupOut
    late: LabelGroupOut
    strata: int = Field(description="Confidence strata holding both early and late labels.")
    odds_ratio: float | None = Field(
        description="Mantel-Haenszel common odds ratio of an error, late against early, at "
        "the same score. Above 1: late labels are more often errors."
    )
    odds_ratio_infinite: bool
    statistic: float | None = Field(description="Cochran-Mantel-Haenszel chi-square (1 df).")
    p_value: float | None
    alpha: float
    informative: bool
    reason: str


class LabelDelayOut(BaseModel):
    question: str
    question_version: int
    generated_at: str
    lookback_hours: float
    settle_hours: float
    bucket_hours: float
    coverage: float
    decisions: int
    labeled: int
    settled_decisions: int
    settled_labeled: int
    beyond_settle: int = Field(
        description="Labels that arrived more than settle_hours after their decision."
    )
    delay_hours: DelayQuantilesOut | None = Field(
        description="Delay quantiles over settled decisions' labels."
    )
    sources: list[SourceDelayOut]
    cohorts: list[AgeCohortOut] = Field(description="By decision age, youngest first.")
    late_label_test: LateLabelTestOut | None
    suggested_maturity_hours: float | None = Field(
        description="The slowest source's coverage quantile of settled delays, rounded up "
        "to an hour: a value for the routing policy's label_maturity_hours."
    )
    reason: str
    notes: list[str]

    @classmethod
    def from_report(cls, report: LabelDelayReport) -> LabelDelayOut:
        payload: dict[str, Any] = report_dict(report)
        return cls.model_validate(payload)


def label_delay_router(
    catalog: QuestionCatalog, outcomes: OutcomeRepository, clock: Clock
) -> APIRouter:
    api = APIRouter(prefix="/v1/outcomes", tags=["outcomes"])

    @api.get(
        "/delay",
        responses={
            404: {"description": "Unknown question or version."},
            422: {"description": "Invalid options."},
        },
    )
    async def label_delay(
        question: str,
        version: Annotated[int | None, Query(ge=1)] = None,
        lookback_days: Annotated[float, Query(gt=0, le=366)] = DEFAULT_LOOKBACK_DAYS,
        settle_hours: Annotated[float, Query(gt=0)] = DEFAULT_SETTLE_HOURS,
        bucket_hours: Annotated[float, Query(gt=0)] = DEFAULT_BUCKET_HOURS,
        coverage: Annotated[float, Query(gt=0, lt=1)] = DEFAULT_COVERAGE,
        split_hours: Annotated[float | None, Query(ge=0)] = None,
        strata: Annotated[int, Query(ge=1, le=100)] = DEFAULT_STRATA,
        alpha: Annotated[float, Query(gt=0, lt=1)] = DEFAULT_ALPHA,
    ) -> LabelDelayOut:
        """How long outcomes take to arrive, and whether late ones differ at the same score.

        Reads every decision of the question version made in the last ``lookback_days``.
        Decisions older than ``settle_hours`` count as settled. Their labels give the
        delay quantiles, the suggested ``label_maturity_hours`` and a Cochran-Mantel-Haenszel
        test of late against early labels within confidence strata.
        """
        try:
            target = catalog.get(question, version)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
        now = as_utc(clock())
        rows = await outcomes.timing_rows(
            question_id=target.id,
            question_version=target.version,
            since=now - timedelta(days=lookback_days),
            until=now,
        )
        try:
            report = analyze_label_delay(
                rows,
                question_id=target.id,
                question_version=target.version,
                now=now,
                lookback_days=lookback_days,
                settle_hours=settle_hours,
                bucket_hours=bucket_hours,
                coverage=coverage,
                split_hours=split_hours,
                strata=strata,
                alpha=alpha,
            )
        except LabelDelayError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return LabelDelayOut.from_report(report)

    return api


__all__ = ["LabelDelayOut", "label_delay_router"]
