"""Label delay: the report, the late-label test, and label maturity in refits and routing."""

from __future__ import annotations

import json
import math
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from decision_gate.app import create_app
from decision_gate.backends import FakeBackend
from decision_gate.calibrators import CalibrationError
from decision_gate.cli import app as cli
from decision_gate.config import Settings
from decision_gate.db import make_engine, make_sessionmaker
from decision_gate.db.models import DecisionRecord, OutcomeRecord
from decision_gate.db.repository import (
    CalibratorRepository,
    OutcomeRepository,
    RoutingRuleRepository,
)
from decision_gate.label_delay import (
    MIN_SETTLED_LABELS,
    LabelDelayError,
    TimingRow,
    _fmt_odds,
    analyze_label_delay,
    chi2_1df_survival,
    earlier,
    late_label_test,
    mantel_haenszel,
    maturity_cutoff,
    report_dict,
    score_strata,
)
from decision_gate.questions import QuestionCatalog
from decision_gate.refit import RefitJob
from decision_gate.reviews import as_utc
from decision_gate.routing import RoutingPolicy, RoutingRefresher, parse_routing
from decision_gate.selection import GateAnalyzer
from decision_gate.worker import build_worker
from tests.conftest import EXAMPLES
from tests.test_refit import BASE, _insert, run, seed_fake

runner = CliRunner()
NOW = datetime(2026, 11, 30, tzinfo=UTC)


# --- Synthetic traffic -------------------------------------------------------------------


def traffic(
    *,
    n: int = 4000,
    seed: int = 1,
    late_error_boost: float = 0.0,
    days: float = 27.0,
    review_hours: float = 2.0,
    outcome_hours: float = 72.0,
) -> list[TimingRow]:
    """Decisions spread over ``days`` before ``NOW``; low scores are reviewed within hours,
    high scores get a delayed outcome. The error rate depends on the score only, unless
    ``late_error_boost`` adds errors to the delayed outcomes."""
    rng = np.random.default_rng(seed)
    rows: list[TimingRow] = []
    for _ in range(n):
        decided = NOW - timedelta(hours=float(rng.uniform(0.0, days * 24.0)))
        score = float(rng.uniform(0.5, 1.0))
        p_error = 1.0 - score
        reviewed = score < 0.8 or rng.random() < 0.1
        if reviewed:
            delay = float(rng.uniform(0.1, review_hours))
            source = "review"
        else:
            delay = float(rng.uniform(0.8, 1.2) * outcome_hours)
            source = "outcome"
            p_error = min(1.0, p_error + late_error_boost)
        observed = decided + timedelta(hours=delay)
        if observed > NOW:
            rows.append(TimingRow(decided_at=decided, confidence=score))
            continue
        correct = bool(rng.random() >= p_error)
        rows.append(
            TimingRow(
                decided_at=decided,
                confidence=score,
                observed_at=observed,
                correct=correct,
                source=source,
            )
        )
    return rows


def analyze(rows: list[TimingRow], **options: Any) -> Any:
    return analyze_label_delay(
        rows, question_id="refund.eligible", question_version=1, now=NOW, **options
    )


# --- Statistics --------------------------------------------------------------------------


def test_chi2_survival_matches_known_quantiles() -> None:
    assert chi2_1df_survival(0.0) == 1.0
    assert chi2_1df_survival(-1.0) == 1.0
    assert chi2_1df_survival(3.841458820694124) == pytest.approx(0.05, abs=1e-9)
    assert chi2_1df_survival(6.634896601021214) == pytest.approx(0.01, abs=1e-9)


def test_mantel_haenszel_matches_a_hand_computation() -> None:
    # Stratum 0: late 3 err / 7 ok, early 1 err / 9 ok. Stratum 1: late 4/6, early 2/8.
    def stratum(k: int, late_err: int, late_ok: int, early_err: int, early_ok: int) -> list[Any]:
        return (
            [(1, 1, k)] * late_err
            + [(1, 0, k)] * late_ok
            + [(0, 1, k)] * early_err
            + [(0, 0, k)] * early_ok
        )

    rows = np.array(stratum(0, 3, 7, 1, 9) + stratum(1, 4, 6, 2, 8), dtype=np.int64)
    used, odds, statistic, p = mantel_haenszel(
        rows[:, 0].astype(float), rows[:, 1].astype(float), rows[:, 2]
    )
    # OR_MH = sum(a d / n) / sum(b c / n) = (27/20 + 32/20) / (7/20 + 12/20).
    assert used == 2
    assert odds == pytest.approx(59 / 19)
    # Expected a: 10*4/20 + 10*6/20 = 5; variance: 10*10*4*16/(400*19) + 10*10*6*14/(400*19).
    variance = 6400 / 7600 + 8400 / 7600
    assert statistic == pytest.approx((abs(7 - 5) - 0.5) ** 2 / variance)
    assert p == pytest.approx(chi2_1df_survival((1.5**2) / variance))


def test_mantel_haenszel_without_information() -> None:
    late = np.array([1.0, 1.0, 0.0, 0.0])
    # Only late labels in stratum 0, only early ones in stratum 1: no comparison anywhere.
    assert mantel_haenszel(late, np.array([1.0, 0.0, 1.0, 0.0]), np.array([0, 0, 1, 1])) == (
        0,
        None,
        None,
        None,
    )
    # Both groups, but no errors at all: an odds ratio of nothing and no variance.
    used, odds, statistic, p = mantel_haenszel(late, np.zeros(4), np.zeros(4, dtype=np.int64))
    assert (used, odds, statistic, p) == (1, None, None, None)
    # Every late label wrong, every early one right, in a stratum too small for a variance
    # estimate on its own... but it has one: the odds ratio is infinite.
    used, odds, _, _ = mantel_haenszel(late, np.array([1.0, 1.0, 0.0, 0.0]), np.zeros(4, int))
    assert used == 1
    assert odds is not None
    assert math.isinf(odds)


def test_score_strata_use_scores_only_and_keep_ties_together() -> None:
    scores = np.array([0.1, 0.2, 0.2, 0.2, 0.9, 0.95])
    strata = score_strata(scores, 3)
    assert strata[1] == strata[2] == strata[3]
    assert list(strata) == sorted(strata)
    assert score_strata(np.array([]), 3).size == 0
    assert len(set(score_strata(np.full(10, 0.5), 5))) == 1


def test_odds_ratio_wording() -> None:
    assert _fmt_odds(None) == "undefined"
    assert _fmt_odds(math.inf) == "infinite"
    assert _fmt_odds(0.0) == "0.00"


def test_late_labels_that_are_never_wrong() -> None:
    # Within each stratum early labels are half wrong, late ones never: an odds ratio of 0.
    n = 200
    scores = np.tile(np.repeat(np.linspace(0.5, 1.0, 10), 2), n // 20)
    delays = np.array([1.0, 50.0] * (n // 2))
    errors = np.array([1, 0, 0, 0] * (n // 4))
    test = late_label_test(delays, scores, errors, split_hours=10)
    assert test.odds_ratio == 0.0
    assert test.informative
    assert "less often wrong than earlier ones" in test.reason


def test_late_label_test_reasons() -> None:
    delays = np.array([1.0] * 30)
    scores = np.linspace(0.5, 1.0, 30)
    errors = np.array([1, 0] * 15)
    same = late_label_test(delays, scores, errors)
    assert same.late.labeled == 0
    assert not same.informative
    assert "nothing to compare" in same.reason
    assert "within" in same.reason
    all_late = late_label_test(delays, scores, errors, split_hours=0.5)
    assert all_late.early.labeled == 0
    assert "after" in all_late.reason
    # Early and late labels in disjoint score ranges: no stratum holds both.
    split = late_label_test(np.linspace(0, 10, 30), np.linspace(0.5, 1, 30), errors, strata=2)
    assert split.p_value is None
    assert "no information" in split.reason


# --- The report --------------------------------------------------------------------------


def test_score_confounding_alone_is_not_informative() -> None:
    report = analyze(traffic())
    test = report.test
    assert test is not None
    # Early labels come from reviewed low scores, so they look far worse...
    assert test.early.error_rate is not None
    assert test.late.error_rate is not None
    assert test.early.error_rate > test.late.error_rate + 0.05
    # ...but at the same score the late labels are no different.
    assert not test.informative
    assert test.p_value is not None
    assert test.p_value > 0.05
    assert "no evidence" in test.reason
    assert "a maturity is optional" in report.reason


def test_late_labels_that_differ_at_the_same_score_are_flagged() -> None:
    report = analyze(traffic(late_error_boost=0.15), split_hours=24)
    test = report.test
    assert test is not None
    assert test.informative
    assert test.split_hours == 24
    assert "after 24.0h" in test.reason
    assert test.odds_ratio is not None
    assert test.odds_ratio > 1
    assert test.p_value is not None
    assert test.p_value < 0.05
    assert "more often wrong" in test.reason
    assert f"label_maturity_hours: {report.suggested_maturity_hours:g}" in report.reason


def test_early_labels_that_are_worse_are_flagged_too() -> None:
    rows = traffic()
    # Flip a share of the review labels to wrong (a noisy reviewer), never the late ones.
    rng = np.random.default_rng(3)
    noisy = [
        TimingRow(r.decided_at, r.confidence, r.observed_at, False, r.source)
        if r.source == "review" and r.correct and rng.random() < 0.15
        else r
        for r in rows
    ]
    test = analyze(noisy, split_hours=24).test
    assert test is not None
    assert test.informative
    assert test.odds_ratio is not None
    assert test.odds_ratio < 1
    assert "less often wrong" in test.reason


def test_the_slowest_source_sets_the_suggested_maturity() -> None:
    report = analyze(traffic())
    by_source = {s.source: s for s in report.sources}
    assert set(by_source) == {"outcome", "review"}
    assert by_source["review"].labeled > by_source["outcome"].labeled
    assert by_source["review"].coverage_delay_hours < 2.0
    # The pooled 95th percentile would follow the reviews; the outcome feed sets it.
    assert report.suggested_maturity_hours == math.ceil(by_source["outcome"].coverage_delay_hours)
    assert 72 <= report.suggested_maturity_hours <= 87
    assert report.delays is not None
    assert report.delays.count == report.settled_labeled
    assert report.delays.p50 <= report.delays.p90 <= report.delays.p99 <= report.delays.max


def test_many_small_sources_fall_back_to_the_pooled_delay() -> None:
    rows = [
        TimingRow(
            NOW - timedelta(days=10, hours=i),
            0.9,
            NOW - timedelta(days=10, hours=i) + timedelta(hours=1 + i % 7),
            i % 5 != 0,
            f"feed-{i % 3}",
        )
        for i in range(24)
    ]
    report = analyze(rows)
    assert all(s.labeled < 10 for s in report.sources)
    assert report.suggested_maturity_hours == 7.0
    assert report.notes == ()


def test_sparse_sources_are_noted_and_do_not_count() -> None:
    rows = traffic()
    stray = [
        TimingRow(
            decided_at=NOW - timedelta(days=20),
            confidence=0.9,
            observed_at=NOW - timedelta(days=15),
            correct=True,
            source="backfill",
        )
    ]
    report = analyze(rows + stray)
    assert report.suggested_maturity_hours == analyze(rows).suggested_maturity_hours
    assert any("backfill" in note for note in report.notes)


def test_cohorts_count_by_decision_age() -> None:
    rows = [
        TimingRow(NOW - timedelta(hours=1), 0.9),
        TimingRow(NOW - timedelta(hours=2), 0.9, NOW - timedelta(hours=1), True, "api"),
        TimingRow(NOW - timedelta(hours=30), 0.6, NOW - timedelta(hours=29), False, "api"),
        TimingRow(NOW - timedelta(days=30), 0.6, NOW - timedelta(days=29), False, "api"),
        TimingRow(NOW + timedelta(hours=1), 0.6),  # after the report: ignored
    ]
    report = analyze(rows, lookback_days=4, settle_hours=48, bucket_hours=24)
    assert report.decisions == 3
    assert report.labeled == 2
    assert [(c.decisions, c.labeled, c.errors) for c in report.cohorts] == [
        (2, 1, 0),
        (1, 1, 1),
        (0, 0, 0),
        (0, 0, 0),
    ]
    assert [c.settled for c in report.cohorts] == [False, False, True, True]
    assert report.cohorts[0].label_rate == 0.5
    assert report.cohorts[0].error_rate == 0.0
    assert report.cohorts[2].label_rate is None
    assert report.cohorts[2].error_rate is None
    assert report.cohorts[-1].end_hours == 96.0
    # Nothing settled: no quantiles, no suggestion, no test.
    assert report.settled_labeled == 0
    assert report.delays is None
    assert report.suggested_maturity_hours is None
    assert report.test is None
    assert f"fewer than {MIN_SETTLED_LABELS}" in report.reason


def test_labels_later_than_the_settle_period_are_noted() -> None:
    report = analyze(traffic(outcome_hours=200.0), settle_hours=168.0)
    assert report.beyond_settle > 0
    assert any("raise settle_hours" in note for note in report.notes)


def test_naive_times_are_read_as_utc_and_negative_delays_clamped() -> None:
    naive_now = NOW.replace(tzinfo=None)
    row = TimingRow(naive_now - timedelta(days=9), 0.9, naive_now - timedelta(days=10), True)
    assert row.delay_hours() == 0.0
    report = analyze([row] * MIN_SETTLED_LABELS)
    assert report.suggested_maturity_hours == 0.0
    assert "could not run: every settled label arrived within" in report.reason
    assert report.sources[0].source == "unknown"


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"lookback_days": 0}, "lookback_days"),
        ({"settle_hours": -1}, "settle_hours must be positive"),
        ({"settle_hours": 24 * 28}, "shorter than the lookback"),
        ({"bucket_hours": 0}, "bucket_hours"),
        ({"bucket_hours": 0.5}, "at most 1000"),
        ({"coverage": 1.0}, "coverage"),
        ({"split_hours": -1.0}, "split_hours"),
        ({"strata": 0}, "strata"),
        ({"alpha": 0.0}, "alpha"),
    ],
)
def test_invalid_options(options: dict[str, Any], match: str) -> None:
    with pytest.raises(LabelDelayError, match=match):
        analyze([], **options)


def test_report_dict_is_json_ready() -> None:
    payload = report_dict(analyze(traffic(late_error_boost=0.15), split_hours=24))
    text = json.dumps(payload)
    assert json.loads(text)["late_label_test"]["informative"] is True
    assert payload["suggested_maturity_hours"] is not None
    assert payload["cohorts"][0]["start_hours"] == 0.0
    assert {"source", "coverage_delay_hours"} <= set(payload["sources"][0])


def test_report_dict_without_a_test_and_with_an_infinite_odds_ratio() -> None:
    assert report_dict(analyze([]))["late_label_test"] is None
    rows: list[TimingRow] = []
    for i in range(40):
        late = i % 2 == 1
        decided = NOW - timedelta(days=10, minutes=i)
        rows.append(
            TimingRow(
                decided,
                0.9,
                decided + timedelta(hours=50 if late else 1),
                not late,  # every late label wrong, every early one right
                "api",
            )
        )
    payload = report_dict(analyze(rows, split_hours=10))
    test = payload["late_label_test"]
    assert test["odds_ratio"] is None
    assert test["odds_ratio_infinite"] is True
    assert "infinite" in test["reason"]


def test_maturity_helpers() -> None:
    assert maturity_cutoff(NOW, None) is None
    assert maturity_cutoff(NOW, 24) == NOW - timedelta(days=1)
    naive = NOW.replace(tzinfo=None)
    assert maturity_cutoff(naive, 1) == NOW - timedelta(hours=1)
    assert earlier(None, None) is None
    assert earlier(NOW, None) == NOW
    assert earlier(None, NOW) == NOW
    assert earlier(naive, NOW - timedelta(hours=1)) == NOW - timedelta(hours=1)


# --- Storage, API and CLI ----------------------------------------------------------------


def seed_timing(database_url: str, rows: list[TimingRow]) -> None:
    decisions: list[Any] = []
    outcomes: list[Any] = []
    for row in rows:
        decision_id = uuid.uuid4()
        decisions.append(
            DecisionRecord(
                id=decision_id,
                question_id="refund.eligible",
                question_version=1,
                input_sha256="0" * 64,
                input=None,
                answer=True,
                confidence=row.confidence,
                probabilities=None,
                backend="fake",
                model_version="m",
                latency_ms=0.1,
                created_at=row.decided_at,
            )
        )
        if row.labeled:
            assert row.observed_at is not None
            assert row.correct is not None
            outcomes.append(
                OutcomeRecord(
                    decision_id=decision_id,
                    outcome=row.correct,
                    correct=row.correct,
                    source=row.source or "test",
                    observed_at=row.observed_at,
                )
            )
    run(_insert(database_url, decisions))
    run(_insert(database_url, outcomes))


def test_timing_rows_include_unlabeled_decisions_in_the_window(database_url: str) -> None:
    seed_timing(
        database_url,
        [
            TimingRow(NOW - timedelta(hours=5), 0.9, NOW - timedelta(hours=4), False, "review"),
            TimingRow(NOW - timedelta(hours=3), 0.8),
            TimingRow(NOW - timedelta(days=3), 0.7),  # before the window
            TimingRow(NOW, 0.7),  # at the end: excluded
        ],
    )

    async def load() -> list[TimingRow]:
        engine = make_engine(database_url)
        try:
            repository = OutcomeRepository(make_sessionmaker(engine))
            return await repository.timing_rows(
                question_id="refund.eligible",
                question_version=1,
                since=NOW - timedelta(days=1),
                until=NOW,
            )
        finally:
            await engine.dispose()

    rows = run(load())
    assert [(r.confidence, r.correct, r.source) for r in rows] == [
        (0.9, False, "review"),
        (0.8, None, None),
    ]
    assert rows[0].delay_hours() == pytest.approx(1.0)
    assert rows[1].observed_at is None
    assert not rows[1].labeled


@pytest.fixture
def delayed_db(sqlite_url: str) -> str:
    seed_timing(sqlite_url, traffic(n=1500, late_error_boost=0.25))
    return sqlite_url


def test_api_reports_label_delay(delayed_db: str, example_catalog: QuestionCatalog) -> None:
    app = create_app(
        Settings(database_url=delayed_db),
        catalog=example_catalog,
        backend=FakeBackend(),
        clock=lambda: NOW,
    )
    with TestClient(app) as client:
        response = client.get(
            "/v1/outcomes/delay", params={"question": "refund.eligible", "split_hours": 24}
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["question"] == "refund.eligible"
        assert body["question_version"] == 1
        assert body["decisions"] == 1500
        assert body["late_label_test"]["informative"] is True
        assert body["suggested_maturity_hours"] >= 72
        assert len(body["cohorts"]) == 28

        narrow = client.get(
            "/v1/outcomes/delay",
            params={"question": "refund.eligible", "lookback_days": 3, "settle_hours": 24},
        ).json()
        assert narrow["decisions"] < 1500

        assert client.get("/v1/outcomes/delay", params={"question": "nope"}).status_code == 404
        bad = client.get(
            "/v1/outcomes/delay",
            params={"question": "refund.eligible", "lookback_days": 1, "settle_hours": 48},
        )
        assert bad.status_code == 422
        assert "shorter than the lookback" in bad.json()["detail"]


def _delay_cli(url: str, *extra: str) -> Any:
    return runner.invoke(
        cli,
        [
            "outcomes",
            "delay",
            "refund.eligible",
            "-q",
            str(EXAMPLES / "questions.yaml"),
            "--url",
            url,
            "--at",
            NOW.replace(tzinfo=None).isoformat(),
            "--split-hours",
            "24",
            *extra,
        ],
    )


def test_cli_prints_the_report_and_exits_3_when_late_labels_differ(delayed_db: str) -> None:
    result = _delay_cli(delayed_db)
    assert result.exit_code == 3, result.output
    assert "refund.eligible@v1: 1500 decisions in the last 28.0d" in result.output
    assert "source outcome" in result.output
    assert "source review" in result.output
    assert "(settling)" in result.output
    assert "late-label test: labels arriving after" in result.output
    assert "suggested label_maturity_hours:" in result.output

    quiet = _delay_cli(delayed_db, "--no-cohorts", "--json")
    assert quiet.exit_code == 3
    payload = json.loads(quiet.output)
    assert payload["late_label_test"]["informative"] is True

    brief = _delay_cli(delayed_db, "--no-cohorts")
    assert "(settling)" not in brief.output


def test_cli_exits_0_without_a_finding_and_2_on_bad_options(sqlite_url: str) -> None:
    seed_timing(sqlite_url, traffic(n=1500))
    result = _delay_cli(sqlite_url, "--no-cohorts")
    assert result.exit_code == 0, result.output
    assert "no evidence" in result.output
    empty = _delay_cli(sqlite_url, "--lookback-days", "0.5", "--settle-hours", "1")
    assert empty.exit_code == 0
    assert "suggested label_maturity_hours: -" in empty.output
    nothing = runner.invoke(
        cli,
        [
            "outcomes",
            "delay",
            "ticket.queue",
            "-q",
            str(EXAMPLES / "questions.yaml"),
            "--url",
            sqlite_url,
        ],
    )
    assert nothing.exit_code == 0, nothing.output
    assert "ticket.queue@v1: 0 decisions" in nothing.output
    assert "delay (settled labels)" not in nothing.output
    bad = _delay_cli(sqlite_url, "--lookback-days", "1", "--settle-hours", "48")
    assert bad.exit_code == 2
    assert "shorter than the lookback" in bad.output


def test_cli_notes_and_short_delays(sqlite_url: str) -> None:
    # Reviews within minutes and an outcome feed slower than the settle period.
    seed_timing(sqlite_url, traffic(n=1500, review_hours=0.5, outcome_hours=200.0))
    result = _delay_cli(sqlite_url, "--no-cohorts")
    assert "note: " in result.output
    assert "raise settle_hours" in result.output
    assert "m, p95" in result.output  # a sub-hour delay is printed in minutes


# --- Label maturity in refits and routing ------------------------------------------------


def test_policy_fingerprints_do_not_change_while_maturity_is_unset() -> None:
    # Values from before the field existed: rules stored then must stay valid.
    assert RoutingPolicy().fingerprint() == "3dff4724f93d273c"
    assert (
        RoutingPolicy(max_error_rate=0.1, verify_max_error_rate=0.25).fingerprint()
        == "48102532e9ca4a31"
    )
    assert "label_maturity_hours" not in RoutingPolicy().stored()
    mature = RoutingPolicy(label_maturity_hours=72)
    assert mature.stored()["label_maturity_hours"] == 72
    assert mature.fingerprint() != RoutingPolicy().fingerprint()
    with pytest.raises(ValueError, match="label_maturity_hours"):
        RoutingPolicy(label_maturity_hours=0)


async def _refit_at(
    database_url: str, now: datetime, **options: Any
) -> tuple[Any, CalibratorRepository]:
    engine = make_engine(database_url)
    try:
        sessions = make_sessionmaker(engine)
        calibrators = CalibratorRepository(sessions)
        job = RefitJob(OutcomeRepository(sessions), calibrators, clock=lambda: now)
        return await job.refit("refund.eligible", 1, **options), calibrators
    finally:
        await engine.dispose()


def test_refit_reads_only_mature_decisions(
    sqlite_url: str, example_catalog: QuestionCatalog
) -> None:
    # 600 decisions one second apart from BASE; with a one-hour maturity at BASE + 1h +
    # 300s, only the first 300 are old enough.
    seed_fake(sqlite_url, example_catalog, "refund.eligible", 600)
    now = BASE + timedelta(hours=1, seconds=299.4)
    result, _ = run(_refit_at(sqlite_url, now, label_maturity_hours=1.0, min_count=100))
    assert result.labeled == 300
    assert result.record is not None
    assert result.record.evaluation["inputs"]["label_maturity_hours"] == 1.0
    assert as_utc(result.record.trained_until) < BASE + timedelta(seconds=300)

    # Time passes but no decision crosses the cutoff: nothing new to fit.
    same, _ = run(
        _refit_at(sqlite_url, now + timedelta(milliseconds=500), label_maturity_hours=1.0)
    )
    assert same.outcome == "unchanged"
    # An explicit earlier `until` still wins.
    capped, _ = run(
        _refit_at(
            sqlite_url,
            now,
            label_maturity_hours=1.0,
            until=BASE + timedelta(seconds=200),
            min_count=100,
        )
    )
    assert capped.labeled == 200
    # Without a maturity every label counts, and the inputs do not name one.
    full, _ = run(_refit_at(sqlite_url, now, force=True))
    assert full.labeled == 600
    assert "label_maturity_hours" not in full.record.evaluation["inputs"]


@pytest.mark.parametrize("hours", [0.0, -1.0, math.inf, math.nan])
def test_refit_rejects_a_bad_maturity(sqlite_url: str, hours: float) -> None:
    with pytest.raises(CalibrationError, match="label_maturity_hours"):
        run(_refit_at(sqlite_url, NOW, label_maturity_hours=hours))


def test_refit_api_and_cli_take_a_maturity(
    sqlite_url: str, example_catalog: QuestionCatalog
) -> None:
    seed_fake(sqlite_url, example_catalog, "refund.eligible", 600)
    now = BASE + timedelta(hours=1, seconds=300)
    app = create_app(
        Settings(database_url=sqlite_url),
        catalog=example_catalog,
        backend=FakeBackend(),
        clock=lambda: now,
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/calibrators/refit",
            json={"question": "refund.eligible", "label_maturity_hours": 1.0},
        )
        assert response.status_code == 200, response.text
        assert response.json()["labeled"] == 300
        bad = client.post(
            "/v1/calibrators/refit",
            json={"question": "refund.eligible", "label_maturity_hours": 0},
        )
        assert bad.status_code == 422

    # The CLI reads the wall clock: every seeded decision is years old, so all count.
    result = runner.invoke(
        cli,
        [
            "calibrators",
            "refit",
            "refund.eligible",
            "-q",
            str(EXAMPLES / "questions.yaml"),
            "--url",
            sqlite_url,
            "--label-maturity-hours",
            "24",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["results"][0]["labeled"] == 600


async def _refresh_at(database_url: str, catalog: QuestionCatalog, now: datetime) -> Any:
    engine = make_engine(database_url)
    try:
        sessions = make_sessionmaker(engine)
        outcomes, calibrators = OutcomeRepository(sessions), CalibratorRepository(sessions)
        config = parse_routing(
            {
                "questions": {
                    "refund.eligible": {
                        "max_error_rate": 0.1,
                        "min_labeled": 100,
                        "label_maturity_hours": 1,
                    }
                }
            }
        )
        refresher = RoutingRefresher(
            config,
            GateAnalyzer(outcomes, calibrators),
            calibrators,
            RoutingRuleRepository(sessions),
            clock=lambda: now,
        )
        return await refresher.refresh(catalog.get("refund.eligible"))
    finally:
        await engine.dispose()


def test_routing_refresh_selects_on_mature_decisions_only(
    sqlite_url: str, example_catalog: QuestionCatalog
) -> None:
    seed_fake(sqlite_url, example_catalog, "refund.eligible", 1200)
    # `labeled` counts every labeled decision the selection read: those before the cutoff.
    first, _ = run(_refit_at(sqlite_url, BASE + timedelta(days=1), method="platt"))
    assert first.outcome == "activated"

    now = BASE + timedelta(hours=1, seconds=599.4)
    result = run(_refresh_at(sqlite_url, example_catalog, now))
    rule = result.rule
    assert not result.unchanged
    assert rule.labeled == 600
    assert "decisions at least 1h old" in rule.reason
    assert rule.policy["label_maturity_hours"] == 1

    again = run(_refresh_at(sqlite_url, example_catalog, now + timedelta(milliseconds=300)))
    assert again.unchanged
    later = run(_refresh_at(sqlite_url, example_catalog, now + timedelta(seconds=100)))
    assert not later.unchanged
    assert later.rule.labeled == 700


def test_worker_refits_with_the_policy_maturity(
    sqlite_url: str, example_catalog: QuestionCatalog
) -> None:
    seed_fake(sqlite_url, example_catalog, "refund.eligible", 600)
    routing = parse_routing(
        {"questions": {"refund.eligible": {"min_labeled": 100, "label_maturity_hours": 1}}}
    )
    now = BASE + timedelta(hours=1, seconds=300)

    async def one_pass(**kwargs: Any) -> Any:
        engine = make_engine(sqlite_url)
        try:
            gate = build_worker(
                engine, example_catalog.questions, routing, clock=lambda: now, **kwargs
            )
            return await gate.run_once()
        finally:
            await engine.dispose()

    report = run(one_pass())
    assert report.errors == []
    refit = next(s for s in report.steps if s.step == "refit" and "refund" in s.question)
    assert refit.status == "activated"

    async def newest() -> Any:
        engine = make_engine(sqlite_url)
        try:
            repository = CalibratorRepository(make_sessionmaker(engine))
            return (await repository.find(question_id="refund.eligible", limit=1))[0]
        finally:
            await engine.dispose()

    record = run(newest())
    assert record.evaluation["inputs"]["label_maturity_hours"] == 1
    assert record.train_count + record.holdout_count == 300

    # Refit options set on the worker win over the policy.
    run(one_pass(refit_options={"label_maturity_hours": 0.5, "force": True}))
    record = run(newest())
    assert record.evaluation["inputs"]["label_maturity_hours"] == 0.5


def test_routing_check_shows_the_maturity(tmp_path: Any) -> None:
    path = tmp_path / "routing.yaml"
    path.write_text("questions:\n  refund.eligible:\n    label_maturity_hours: 72\n")
    result = runner.invoke(
        cli, ["routing", "check", str(path), "-q", str(EXAMPLES / "questions.yaml")]
    )
    assert result.exit_code == 0, result.output
    assert "decisions at least 72h old" in result.output
