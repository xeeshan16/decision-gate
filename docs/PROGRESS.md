# Progress log

## Day 1 (2026-10-29): scaffold, question schema, fake backend

**Done**

- Project layout (`src/decision_gate`), `pyproject.toml` with uv, hatchling build, ruff,
  strict mypy and pytest with coverage. MIT license and `.gitignore`.
- Question schema (`questions.py`) for the three kinds: `predicate` (bool), `choice` (one of
  a fixed option set) and `score` (a number in a range, correct within a tolerance). Each
  question is keyed by `id@vN`, because calibration is per question version. Each type
  validates answers and decides whether an answer matches an outcome, so every later stage
  can treat all three as "proposed answer + probability it is correct".
- Catalog loader for YAML or JSON with clear errors; `examples/questions.yaml` has a
  refund-eligibility, a ticket-queue and a handling-time question.
- `DecisionBackend` protocol and the `RawDecision` model (answer, reported confidence,
  full distribution for predicate and choice questions).
- Deterministic `FakeBackend`: hashed per-item skill, answers correct with exactly that
  probability, and an `overconfidence` knob that distorts the reported confidence in
  log-odds space around the chance level. A pluggable oracle supplies ground truth, so the
  day 11 simulator can drive it with its own datasets.
- FastAPI app factory with `/healthz`, `/readyz`, `GET /v1/questions` and
  `GET /v1/questions/{id}`; `DGATE_*` settings.
- `dgate` CLI: `version`, `serve`, `questions check`, `ask` (one raw decision from the fake)
  and `fake-gap` (measured accuracy against mean reported confidence).
- GitHub Actions CI on Python 3.12 and 3.13: ruff lint and format check, mypy strict,
  pytest with a 95% coverage floor, `uv build` and a CLI smoke test.

**Tests:** 90 passing locally on Python 3.13 and 3.12, 100% line and branch coverage.
The fake backend's statistical behaviour is tested: with `overconfidence=1.0` its mean
confidence matches its accuracy within 0.03 over 4,000 items; at 3.0 it overstates by
more than 0.08; below 1.0 it understates.

**Next (day 2):** `POST /v1/decide`, backend adapters (fake, optional OpenAI Decisions,
generic LLM-JSON), PostgreSQL schema with Alembic, and integration tests against a
Postgres service container in CI.

## Day 2 (2026-10-30): decide API, backend adapters, PostgreSQL

**Done**

- `POST /v1/decide`: resolves the question (latest version unless pinned), calls the
  backend under a time limit, validates the answer against the question, stores the
  decision and returns it. `GET /v1/decisions/{id}` reads one back. Errors map to clear
  statuses: `404` unknown question, `409` idempotency key reused for a different
  question or input, `502` backend failure or invalid answer, `504` timeout.
- Idempotency: a key in the body or the `Idempotency-Key` header makes retries return the
  original decision (`200`) instead of a new one (`201`). Concurrent retries are settled
  by a unique constraint, not by a check-then-insert race; the losers read the winner's row.
- Persistence: SQLAlchemy 2 async with asyncpg, `decisions` table with JSONB answer,
  distribution and input, the input's SHA-256, backend, model version and latency, and an
  index on (question, version, time) for the calibration and drift jobs. Alembic
  migrations ship inside the package and run with `dgate db upgrade|downgrade|current`.
  `DGATE_STORE_INPUTS=false` keeps only the hash.
- Backend adapters: `http` (any JSON decision service) and `llm_json` (any
  OpenAI-compatible chat completions endpoint, asked for `{"answer", "confidence"}`,
  tolerant of a Markdown code fence). Both share one validation path, so no backend can
  store an answer that is invalid for its question. `/readyz` now checks the database.
- CI: a PostgreSQL 17 service container; the database tests run against both SQLite and
  PostgreSQL, and a new smoke step migrates the database, starts the API and checks an
  idempotent replay over HTTP.

**Plan change:** day 2 listed an "OpenAI Decisions" adapter. I did not have a verified
wire format for that API to test against, so instead of guessing at one I shipped the
generic `http` adapter, which any decision service can satisfy, and the `llm_json` adapter.
A vendor-specific adapter can be added behind the same interface once its contract is
pinned down from the official docs; it is not needed to build, test or demo the project.

**Tests:** 171 passing locally on Python 3.13 and 3.12 with `DGATE_TEST_DATABASE_URL` set
to a local PostgreSQL 16 server (149 pass and 22 PostgreSQL variants skip without it).
100% line and branch coverage. New tests cover both adapters through a mock transport
(happy paths and 20 failure or malformed-reply cases), every API error path, that migrations produce
exactly the ORM schema (Alembic `compare_metadata` reports no diff), migrate down and up
through the CLI, and concurrent retries with one idempotency key storing exactly one row.

**Next (day 3):** idempotent `POST /v1/outcomes` for labels that arrive later, joined to
their decisions, and an optional Kafka outcome consumer behind an interface.

## Day 3 (2026-10-31): outcomes over HTTP, files and Kafka

**First: CI was red.** Day 2's run passed every check, then failed in the setup-uv
post-job step: the API server from the smoke test was still running under `uv run`,
holding uv's cache lock, so the cache prune waited five minutes and failed the job. The
smoke step now starts the installed entry point directly and kills it on exit
([3740887](https://github.com/xeeshan16/decision-gate/commit/3740887)).

**Done**

- `outcomes` table (Alembic `0002`): one row per decision, keyed by the decision id with a
  foreign key, holding the outcome, `correct` (computed once by the question's own rule),
  `source`, `observed_at` and `recorded_at`. SQLite now enforces foreign keys too, so the
  tests behave like PostgreSQL.
- `POST /v1/outcomes`: `201` new, `200` the same outcome again (an idempotent replay keeps
  the original row, source included), `404` unknown decision, `409` a different outcome
  than the one recorded, `422` not a valid answer for the question (or the question
  version has left the catalog). Concurrent duplicates are settled by the primary key.
- `POST /v1/outcomes/batch` (up to 1,000, per-item status) for backfills;
  `GET /v1/decisions/{id}` now includes the outcome; `GET /v1/outcomes/stats` reports per
  question version the label rate, raw accuracy, mean raw confidence on the same labeled
  decisions, and the gap between them.
- `OutcomeRepository.labeled(...)`: decisions joined to outcomes for one question version
  over a time window. This is the data the day 4 metrics and day 5 calibrators read.
- `OutcomeIngestor` over a pluggable `OutcomeSource`: commit after handling (at-least-once),
  dead-letter permanent rejects with a reason, and let transient errors propagate
  uncommitted. Sources: `JsonLinesSource` (`dgate outcomes ingest FILE|-`, with
  `--dead-letter` and `--strict`) and `KafkaOutcomeSource` (`dgate outcomes consume`,
  optional `kafka` extra on aiokafka) with manual next-offset commits and a dead-letter
  topic carrying reason headers.
- CI installs all extras, and the API smoke test now records an outcome over HTTP, replays
  it through the CLI as a duplicate and checks the stats count one label.

**Not done / honest gaps:** the Kafka source is tested with in-memory consumer and
producer fakes, not a real broker (no broker was available here, and I did not want to add
an unverified Kafka service to CI). A real-broker test is planned with the Docker Compose
stack on day 13.

**Tests:** 216 passing locally on Python 3.13 and 3.12 against SQLite and a local
PostgreSQL 16 server, 100% line and branch coverage (coverage now traces greenlets, which
SQLAlchemy's async layer runs callbacks in). New tests cover every outcome status code,
score tolerance scoring, UTC normalisation, batch statuses and limits, the stats
arithmetic, the labeled join and windows, five concurrent duplicate outcomes storing one
row, orphan outcomes rejected by the database, JSON Lines ingestion with every reject
reason and the dead-letter file, Kafka offsets (`offset + 1` per partition), tombstones and
dead-letter headers, a dead database propagating without a commit, and the CLI.

**Next (day 4):** calibration metrics: ECE, Brier score, log loss and reliability bins per
question, backend and version, tested against hand-computed fixtures.


## Day 4 (2026-11-01): calibration metrics

CI on main was green (day 3's run passed), so the day went to the milestone.

**Done**

- `decision_gate.metrics`, numpy only: reliability bins (`uniform`: equal width,
  right-closed, empty bins kept so diagrams line up; `quantile`: equal count), ECE, MCE,
  top-label Brier score and log loss, multi-class Brier score and log loss over a full
  distribution, and a seeded percentile-bootstrap interval for the ECE. Inputs are
  validated (lengths, ranges, rows summing to 1) with clear errors.
- `decision_gate.calibration.build_reports`: one report per question version, optionally
  split by `backend` and/or `model_version`, with a `min_count` floor. Multi-class scores
  are filled in only when every decision in the group has a distribution; a true label the
  backend gave no probability counts as 0.
- `OutcomeRepository.labeled_rows(...)`: labeled decisions as plain column tuples (no ORM
  objects), filtered by question, version and decision-time window.
- `GET /v1/calibration/metrics` (`question`, `version`, repeatable `group_by`, `bins`,
  `strategy`, `since`, `until`, `bootstrap`, `min_count`) and `dgate calibration report`
  with the same options, a table view, `--show-bins` reliability tables and `--json`.
- `dgate fake-gap` now prints ECE and Brier next to the raw gap.
- The CI smoke test checks the new endpoint and CLI against PostgreSQL after recording an
  outcome.

**Observation worth keeping:** on 1,000 labeled decisions per question, the calibrated
fake (`m2`) has ECE 0.010 for `refund.eligible`, but its bootstrap interval is
0.009-0.040, above the point estimate. That is the known upward bias of binned ECE on
finite samples, applied twice by resampling. The README says to read the interval as a
noise indicator, not a confidence interval for the true error. Day 6's threshold
selection will rely on Wilson/Clopper-Pearson bounds on accuracy, not on ECE.

**Tests:** 274 passing locally on Python 3.13 and 3.12 against SQLite and a local
PostgreSQL 16 server, 100% line and branch coverage. Each metric has a fixture worked out
by hand in the test file (Brier 0.222, log loss 0.6997, ECE 0.34 and MCE 0.4 on a
five-decision set, quantile ECE 0.22, multi-class Brier 0.5), plus a zero-ECE calibrated
case, a large-sample overconfidence check, and every validation error. Report tests check
that the endpoint agrees with the metrics module on data recorded through the API, the
grouping by model version and backend, time windows, `min_count`, bootstrap intervals,
422s for bad parameters, and the CLI table, bins and JSON output.

**Next (day 5):** calibrators: Platt scaling, isotonic regression (pool-adjacent-violators)
and temperature scaling for multi-class questions, a versioned calibrator registry and a
refit job.


## Day 5 (2026-11-02): calibrators, registry and refit job

CI on main was green (day 4's run passed), so the day went to the milestone.

**Done**

- `decision_gate.calibrators`, numpy only:
  - Platt scaling by Newton's method with a backtracking line search, starting from the
    identity, on Platt's smoothed targets (finite parameters for separable or one-class
    data).
  - Isotonic regression: a linear-time, stack-based pool-adjacent-violators, ties pooled
    into weighted points, redundant knots dropped, linear interpolation between blocks,
    outputs kept within [0.001, 0.999].
  - Temperature scaling for full distributions, fitted by golden-section search on
    `1/T` (the NLL is convex in it), bounded to T in [0.05, 20].
  - Every calibrator returns the calibrated probability of the decided answer and
    round-trips its parameters through JSON.
- Calibrator registry: a `calibrators` table (migration 0003) with per-question-version
  fit numbers, status (`active`, `candidate`, `rejected`, `retired`), parameters, the
  training window and the held-out evaluation. A partial unique index allows one active
  calibrator per question version; activation retires the old one in the same
  transaction, and concurrent fits retry on the version unique constraint.
- Refit job: chronological split (newest 30% held out by default), every candidate method
  fitted on the older part, the best by held-out log loss (Brier breaks ties) stored, and
  activated only if it strictly beats the raw confidences and the active calibrator on
  the same held-out decisions. Too few labels store nothing.
- `POST /v1/calibrators/refit`, `GET /v1/calibrators`, `GET /v1/calibrators/{id}`,
  `POST /v1/calibrators/{id}/activate`; `dgate calibrators refit [QUESTION | --all]`,
  `list`, `show`, `activate`; `dgate fake-calibrate` for a database-free comparison.
- `LabeledRow` now carries the decided answer and the decision time (temperature scaling
  needs the answer key, the split needs the time).
- CI's API smoke test runs the refit job over HTTP and the CLI against PostgreSQL.

**Real run (in the README):** 1,000 labeled decisions per question from the fake with
overconfidence 2, recorded through the API into PostgreSQL 16. The refit job activated
temperature scaling for `ticket.queue` with T = 2.15 (held-out log loss 0.823 to 0.567,
ECE 0.225 to 0.043) and for `refund.eligible` (0.550 to 0.495). A later isotonic fit was
rejected because it did not beat the active calibrator.

**Honest gaps:**

- For `ticket.handling_minutes` Platt won by 0.001 log loss on 300 held-out decisions and
  was promoted, because the rule is "strictly better". That is within noise. A minimum
  improvement margin (or a paired bootstrap test) belongs with the routing policy on
  day 7, where promotion actually changes behaviour.
- The stored calibrator is the one fitted on 70% of the data, so the recorded held-out
  numbers describe exactly the deployed model. Refitting on all data after selection
  would use more labels but leave the deployed model unevaluated; I chose the former.
- Calibrated probabilities are not applied to `/v1/decide` responses yet (day 7).
- The concurrent-version test runs on PostgreSQL only; SQLite serialises writers. The
  exact-race branches (repeated lost version races, a concurrent activation) are marked
  `no cover`.

**Tests:** 343 passing locally on Python 3.13 and 3.12 against SQLite and a local
PostgreSQL 16 server, 100% line and branch coverage. Hand-worked fixtures: PAV on small
sequences (including a cascade merge), isotonic knots and interpolation, Platt on a
constant input (41/60 from the smoothed targets), temperature scaling at T = 2 (0.8/0.2
becomes 2/3 and 1/3, NLL log 1.5). Optimality checks: Platt's gradient is zero at the fit,
the temperature fit is a minimum. Recovery checks: Platt recovers a = 0.5 and temperature
scaling recovers T = 2 from synthetic data with a known distortion. Registry and job tests
cover versions, rollback, the one-active index, rejection against raw and against the
incumbent, candidates, an incumbent that cannot be scored, windows, `--all`, the HTTP
endpoints and the CLI.

**Next (day 6):** threshold selection: thresholds that meet a target precision or error
rate using Wilson and Clopper-Pearson bounds, and split-conformal prediction sets for
choice questions.



## Day 6 (2026-11-03): threshold selection and conformal prediction sets

CI on main was green (day 5's run passed), so the day went to the milestone.

**Done**

- `decision_gate.bounds`, stdlib only: the regularized incomplete beta function (continued
  fraction, modified Lentz), beta quantiles by bisection, and one-sided and two-sided
  Clopper-Pearson and Wilson bounds on a binomial proportion. Checked against scipy on
  3,000 random cases during development (largest difference 5e-13); scipy is not a
  dependency.
- `decision_gate.thresholds`: candidate thresholds are the distinct scores accepting at
  least `min_accepted` decisions (thinned to at most 100), tested as a fixed sequence from
  the highest down. Each must have a lower confidence bound on precision at or above the
  target; the search stops at the first failure. Because the order depends only on the
  scores, the family-wise error stays at `1 - confidence` with no correction.
- `decision_gate.conformal`: split-conformal predictors with the finite-sample
  `ceil((n + 1)(1 - alpha))` quantile, LAC and non-randomised APS scores (APS always keeps
  the top label, so its sets are never empty), set prediction, evaluation (coverage, mean
  size, singleton rate and accuracy, empty rate, size counts) and JSON parameters.
- `decision_gate.selection.GateAnalyzer`: runs both over stored decisions, scoring with
  the active calibrator (temperature scaling also rescales the distributions conformal
  sets use) and skipping the calibrator's own training decisions. The rest is split by
  time into a selection part and a held-out check.
- `POST /v1/thresholds/select` and `POST /v1/conformal/fit` (in a separate router module
  to keep `app.py` from growing further), `dgate thresholds select`, `dgate conformal fit`,
  and `dgate fake-gate` for a database-free run of the whole pipeline. CI smoke tests the
  endpoints and commands against PostgreSQL.

**Real run (in the README):** 3,000 labeled decisions per question from the fake with
overconfidence 2, recorded through the API into PostgreSQL 16, then `refit --all`. For
`refund.eligible` the calibrated threshold for 90% precision is 0.867 (24.4% automated,
lower bound 0.908); on the 270 held-out decisions it automated 23.3% at precision 0.905.
For `ticket.queue` no calibrated threshold qualified on the 630 eligible decisions, while
raw scores with all 2,100 older decisions met the target at 19% automation.

**Honest gaps:**

- Skipping the calibrator's training decisions is the cautious rule for every calibrator,
  but for a strictly increasing calibrator (Platt, and temperature scaling on two-label or
  evenly spread distributions) the accepted sets are the same as on raw scores, so the
  rule only costs statistical power, as `ticket.queue` shows. Day 7 will use all decisions
  when the active calibrator is strictly increasing and keep the exclusion for isotonic
  (whose pooled steps depend on the labels).
- The `ticket.queue` LAC held-out coverage in the real run was 0.859 against a 0.9 target,
  about two standard deviations low for 630 calibration and 270 held-out decisions. The
  guarantee is an average over calibration sets; the tests check that average over 150
  synthetic runs of a deliberately miscalibrated model, allowing 0.006 for noise.
- APS is close to useless for two-label questions (it returned both labels for every
  `refund.eligible` decision in `fake-gate`); LAC is the default.
- The guarantee assumes the labeled decisions are representative of future traffic. Label
  delay or selective labeling (only reviewed decisions get outcomes) would violate that;
  drift monitoring (day 9) and sampling in the verify tier (day 7) are the mitigations.
- Results are computed on request and not stored; the routing policy on day 7 will persist
  the threshold and quantile it acts on.
- `min_accepted` now defaults to 100. With 30, a single error in the first candidate
  (29/30 has a 95% lower bound of 0.851) ended the search, and a simulation selected a
  threshold in only 69 of 100 runs.

**Tests:** 445 passing locally on Python 3.13 and 3.12 against SQLite and a local
PostgreSQL 16 server, 100% line and branch coverage. Hand-worked fixtures: the binomial
tail identity for the incomplete beta, Clopper-Pearson 5/10 (0.1871, 0.8129) and the
closed forms for 0/n and n/n, Wilson 5/10 (0.2366, 0.7634), candidate thresholds with ties,
a fixed sequence that stops on its first candidate even though a later one would pass, the
conformal rank `ceil((n + 1)(1 - alpha))`, and LAC and APS sets on a five-decision example.
Property checks: exact Clopper-Pearson coverage is never below 95% across 25 proportions,
Wilson's dips below it somewhere, the selected threshold misses its target in at most 10%
of 100 simulated runs (nominal 5%), and conformal coverage averages within bounds on a
miscalibrated model. Integration tests cover the analyzer, both endpoints and the CLI on
SQLite and PostgreSQL, including calibrator exclusion, unloadable calibrators and invalid
data.

**Next (day 7):** routing tiers: a YAML policy per question (error budget, confidence,
minimum sample count, verify sampling rate), uncalibrated questions routed to a human, and
`/v1/decide` responses that carry the calibrated probability, the tier and the reason.

## Day 7 (2026-11-04): routing tiers

**Done:**

- `decision_gate.routing`: a YAML routing policy per question (`max_error_rate`,
  `confidence`, `bound`, `min_labeled`, `min_accepted`, `require_calibrator`,
  `verify_max_error_rate`, `verify_sample_rate`, `conformal_alpha`, `conformal_method`),
  with shared `defaults`, an optional `default` policy for unlisted questions, and a stable
  fingerprint. `examples/routing.yaml` covers the three example questions.
- `RoutingRefresher` selects the auto threshold (and optionally a verify threshold under
  a looser budget, and conformal answer-set parameters) from labeled decisions and stores
  them in a new `routing_rules` table (migration 0004), one active rule per question
  version and the rest retired for audit. Each rule records the policy fingerprint and the
  calibrator it was selected under.
- `Router` assigns `auto`, `verify` or `human` to every new decision before it is stored:
  calibrated probability against the thresholds, a reproducible verify sample (a hash of
  the decision id) from the automatable decisions, and `human` with a reason whenever
  there is no policy, no calibrator, too few labels, a stale rule (policy or calibrator
  changed), or a calibrator that cannot be loaded or cannot score the decision. Rules and
  calibrators are cached per question for `DGATE_ROUTING_CACHE_TTL_S`; refreshes, refits
  and activations through the API clear the cache.
- `/v1/decide` responses (and stored decisions) now carry `calibrated_confidence`, `tier`,
  `reason`, `answer_set` and `routing_rule_id`. Replays return the stored tier.
- `POST /v1/routing/refresh`, `GET /v1/routing/status`, `GET /v1/routing/rules[/{id}]`,
  `dgate routing check` and `dgate routing refresh`. CI smoke tests the routing flow
  against PostgreSQL.
- Day 6 follow-up: threshold selection and conformal fits now reuse the calibrator's
  training decisions when the calibrator cannot reorder them (Platt with a positive slope,
  temperature scaling on two labels; conformal sets also with Platt and isotonic, which do
  not touch the distributions). Isotonic, and temperature over three or more labels, keep
  the exclusion. Responses report `reused_training` next to `excluded_training`.

**Real run (in the README):** 3,000 labeled decisions per question through the API into
PostgreSQL 16, `refit --all`, `dgate routing refresh`, then 2,000 fresh decisions per
question scored against the fake's ground truth. `refund.eligible` (10% budget): 21.4%
automated at accuracy 0.953. `ticket.handling_minutes` (20% budget): 73.4% automated at
0.793, 0.7 standard errors below the 0.80 target on this sample (the guarantee is on the
long-run rate, and the selection's lower bound was 0.8026). `ticket.queue` (5% budget):
nothing automated, because 900 eligible decisions cannot prove a 5% error rate.

**Honest gaps:**

- The verify threshold bounds the precision of everything at or above it, not of the
  verify band on its own: for `refund.eligible` the band ran at 0.712 while auto plus
  verify ran at 0.768 against a 0.75 target. The README says so; a band-specific bound
  would need a different test.
- Rules are refreshed on request (HTTP or CLI), not on a schedule. Drift monitoring (day
  9) is where automatic tightening belongs; until then an operator or a cron job calls
  the refresh endpoint.
- A CLI refresh against a running server takes effect after the cache TTL (5 s by
  default); the HTTP refresh applies at once.
- Sampled decisions go to `verify`, but nothing yet turns verify or human tiers into work
  items. That is the review queue (day 8), whose resolutions will flow back as outcomes.

**Tests:** 492 passing locally on Python 3.13 against SQLite and a local PostgreSQL 16
server, 100% line and branch coverage. New: policy parsing, merging, validation and
fingerprints; sampling is deterministic and uniform; end-to-end routing on the fake with
a refit calibrator (every decision's tier is checked against the stored thresholds and the
recomputed sample, and auto accuracy on fresh decisions); stale rules after a new
calibrator or a policy change; replays keep their tier; too few labels; raw-confidence
routing; calibrators that cannot load or score; trivial, failed and mismatched answer
sets; the router cache and its invalidation; the HTTP and CLI error paths; and which
calibrators may reuse their training decisions.

**Next (day 8):** the human review queue: list, claim and resolve verify and human
decisions with SLA timestamps, and feed resolutions back as outcomes.

## Day 8 (2026-11-05): human review queue

**Shipped:**

- `review_items` table (migration 0005): one item per `verify` or `human` decision, with
  `created_at`, an SLA `due_at`, claim fields (`claimed_by`, `claimed_at`,
  `claim_expires_at`, `claims`) and resolution fields (`resolved_by`, `resolved_at`,
  `resolution`, `verdict`, `agreed`, `note`). The item is inserted in the same transaction
  as its decision; an idempotent replay never enqueues twice.
- SLAs per tier (`DGATE_REVIEW_VERIFY_SLA_MINUTES` 60, `DGATE_REVIEW_HUMAN_SLA_MINUTES`
  240) and claim leases (`DGATE_REVIEW_CLAIM_MINUTES` 15, or `lease_minutes` per claim).
  An expired lease puts the item back in the queue without any background job: "available"
  is computed from the lease time.
- `POST /v1/reviews/claim` gives out the earliest-deadline available item, using
  `FOR UPDATE SKIP LOCKED` on PostgreSQL plus a conditional `UPDATE` as the real guard (the
  only one on SQLite). Claim one item, renew your own claim, release it; a lost race is a
  `409`.
- `POST /v1/reviews/{id}/resolve` with an `outcome` or `confirm: true` validates the answer,
  then stores the resolution and the outcome (`source: "review"`) in one transaction under
  a row lock. Verdicts: `confirmed` / `corrected` (verify), `decided` (human). Same
  resolution again is a `200`; a different one is a `409`.
- Outcomes recorded any other way (HTTP, batch, JSON Lines, Kafka) supersede the waiting
  item in the same transaction as the outcome insert.
- `GET /v1/reviews` (filters: state, question, tier, claimed_by, overdue) shows each item
  with what a reviewer needs (answer, raw and calibrated confidence, answer set, routing
  reason, input). `GET /v1/reviews/stats` gives backlog, overdue, oldest waiting, SLA hit
  rate, median and p90 resolution minutes, and agreement with a 95% Wilson interval, per
  question version and tier.
- `POST /v1/reviews/backfill` for verify and human decisions stored on day 7, before the
  queue existed.
- CLI: `dgate reviews list | claim | release | resolve | stats | backfill`. CI smoke tests
  the queue against PostgreSQL: a superseded item, then claim, resolve and the resulting
  outcome.

**Real run (in the README):** empty PostgreSQL 16 database; 3,000 decisions per question
through the API (all human); four concurrent scripted reviewers answering with the fake's
ground truth resolved all 9,000; refit and routing refresh on those review labels gave the
same thresholds as day 7; then 2,000 more decisions per question, of which 4,024 went to
review and were resolved. 13,024 resolutions in total, no `409`, no item claimed twice.
Verify-tier agreement on `refund.eligible` was 70.8% (95% interval 68.3% to 73.1%),
consistent with the 71.2% the day 7 run measured for that band directly.

**Honest gaps:**

- Reviewers are identified by a free-text `reviewer` field. There is no authentication or
  authorization yet, so anyone who can reach the API can resolve items; this needs to sit
  behind an authenticating proxy until the service has its own auth.
- SLAs are global per tier, not per question; per-question SLAs would belong in the
  routing policy file, but adding fields there changes every policy fingerprint and makes
  all rules stale, so it needs a separate section rather than new policy fields.
- Nothing escalates or alerts on an overdue item yet; the stats show it. Alerts arrive
  with the drift webhook (day 9).
- Review labels are treated as ground truth. A second-reviewer audit (double-labeling a
  sample to measure reviewer error) is not implemented.
- The real run's SLA figures are trivial because the reviewers are a script.

**Tests:** 559 passing locally on Python 3.13 against SQLite and a local PostgreSQL 16
server (67 new), 100% line and branch coverage. New:
enqueueing on decide and on replay; per-tier deadlines; earliest-deadline-first order and
filters; leases that lapse and renew; release rules; ten concurrent claims over six items
on both databases; confirm, correct and decide verdicts; idempotent and conflicting
resolutions; resolving after someone's lease lapsed and without a claim; invalid answers;
superseding by an outcome from elsewhere; overdue filtering and stats with a controlled
clock; backfill; and the CLI workflow and its error exits.

**Next (day 9):** drift monitoring: rolling-window ECE, PSI on the score distribution and
the outcome-label rate, automatic threshold tightening and a webhook alert.

## Day 9 (2026-11-06): drift monitoring

CI on main was green from day 8, so the day went to the milestone.

**Shipped:**

- `decision_gate.drift`: population stability index over quantile bins of the reference
  (open-ended outer bins, merged ties, an epsilon floor so an empty bin cannot make it
  infinite; rank-based, so the same on raw and monotonically calibrated scores),
  categorical PSI for the outcome mix, and the drift policy.
- `decision_gate.drift_monitor`: one check per question version compares the current
  window with a reference window that ends where the active routing rule was selected.
  Four signals: `score_psi` (every decision, no labels needed), `label_psi` (outcome
  mix), `ece` (window's labeled decisions under the active calibrator, judged on the
  lower end of a 95% bootstrap interval) and `auto_error` (labeled decisions above the
  auto threshold; drift only when the lower confidence bound on their error rate is over
  the policy's budget).
- Automatic tightening: on drift, the auto threshold is re-selected on the window's labels
  alone and installed only if stricter; with too few labels or no threshold meeting the
  budget, the auto tier is suspended. The tightened rule keeps the old rule's policy
  fingerprint and calibrator, links to its check (`routing_rules.drift_check_id`), and
  replaces the old rule only if it is still active, in the same transaction as the check.
- A routing refresh no longer undoes a tightening while the latest check still reports
  drift (it keeps the stricter auto threshold); after an `ok` check it may loosen again.
  The router says when the auto tier is suspended and by which check.
- Signed webhook alerts (`decision_gate.alerts`): HMAC-SHA256 signature header, a
  delivery id stable across retries, retries with backoff on timeouts, 5xx and 429.
  Alerts go out on entering drift, on a routing change and on recovery; the outcome
  (`sent`, `failed`, `unconfigured`) is stored on the check.
- Drift settings in a `drift:` section of the routing file with per-question overrides,
  kept out of policy fingerprints so tuning them never invalidates a rule.
- Migration `0006` (`drift_checks`, `routing_rules.drift_check_id`); `POST /v1/drift/check`,
  `GET /v1/drift/status`, `GET /v1/drift/checks[/{id}]`; `dgate drift check` (exit 3 on
  drift, `--at` for backfills) and `dgate drift list`; CI smoke-tests the drift endpoints
  and CLI against PostgreSQL.

**Real run (in the README):** PostgreSQL 16 through the HTTP API. 3,000 decisions per
question from the fake at overconfidence 2.0, all labeled, then refit and refresh. Then
the fake was switched to overconfidence 5.0 and 3,000 more decisions per question were
routed on the old thresholds, labeled only through the review queue (2,174 items). The
check flagged both questions on `score_psi`, `ece` and `auto_error` (for
`refund.eligible`, 17 of 108 labeled auto-tier decisions wrong, at least 10.3% at 95%
confidence against a 10% budget), left `label_psi` quiet (the ground truth did not
change), suspended both auto tiers and delivered two signed alerts. The next 500
decisions per question had no auto decisions, and a refresh that would have re-automated
`refund.eligible` kept the suspension.

**Plan note:** the plan's "outcome-label rate" is implemented as the outcome mix (PSI of
the true answers). The share of decisions that are labeled is reported in every check's
summary (with the tier split) but not alerted on, because it mostly reflects routing and
review throughput rather than drift.

**Honest gaps:**

- Detection power is limited by labels. A test with a model that is wrong about 4% more
  often did not trip `auto_error` or `ece` on 3,000 window decisions; it is tightened only
  when another signal fires. The verify sample rate is the lever.
- ECE and the outcome-mix PSI are computed on labeled decisions, which are mostly the
  review queue's hard cases. Calibration given a score is unaffected by which scores get
  labeled, but the mix is, so `label_psi` can move when routing changes even if the world
  did not. Comparing like with like (both windows labeled the same way) helps; it is not
  enforced.
- Nothing runs the checks on a schedule yet; use cron with `dgate drift check` until the
  Compose worker (day 13).
- Overdue review items still do not alert (noted on day 8); the webhook exists now, so this
  is a small follow-up.
- Recovery is not automatic: an `ok` check sends `drift.recovered` but leaves routing
  tightened until someone runs a refresh, by design.

**Tests:** 640 passing locally on Python 3.13 against SQLite and a local PostgreSQL 16
server (81 new), 100% line and branch coverage. New: hand-computed PSI fixtures,
monotone invariance, open bins and ties; drift config parsing and fingerprint isolation;
each signal's branches; monitor runs for steady traffic, a broken model (tighten, route,
alert), persistent drift without a second alert then recovery, refresh keeping a
suspension and a raised threshold until drift clears, a score shift without labels, labels
that vindicate the threshold, a slightly worse model getting a higher threshold, alert-only
policy, failed and unconfigured alerts, no rule, raw scores, a calibrator that cannot
score, and a rule replaced mid-check; webhook signing, retries and error handling; API and
CLI.

**Next (day 10):** shadow mode: run a candidate backend or prompt version in shadow and
compare calibrated performance before promoting it.

## Day 10 (2026-11-07): shadow mode

CI on main was green from day 9, so the day went to the milestone.

**Shipped:**

- `decision_gate.shadow_runner`: after a new decision is stored, a configured candidate
  backend (`DGATE_SHADOW_BACKEND`, any of fake, http or llm_json, named by
  `DGATE_SHADOW_NAME`) answers the same input in a background task. It never touches the
  response: timeouts, exceptions and invalid answers are stored as `timeout` or `error`.
  Bounded in-flight work (`DGATE_SHADOW_MAX_PENDING`, excess counted as `dropped`), a
  sample rate hashed from the decision id with its own salt (independent of verify
  sampling, so not biased towards any tier), a question filter, in-process counters,
  and a drain with a timeout on shutdown. Idempotent replays are not shadowed again.
- Replay: run the candidate over stored, labeled decisions it has not answered, oldest
  first, with bounded concurrency. Decisions stored without their input (which hold JSON
  `null`, not SQL `NULL`; the query handles both) are counted and skipped.
- Migration `0007` (`shadow_decisions`, one row per decision and candidate, enforced by a
  unique constraint) and `ShadowRepository` (paired rows, per-candidate summaries, replay
  targets).
- `decision_gate.shadow`: the comparison. Pairs are split by time; each side gets its own
  calibrator fitted on the older half (`auto` chooses the method on an inner split of that
  half) and is scored on the newer half: McNemar's exact test and a paired interval for
  accuracy, the router's fixed-sequence threshold selection under the question's routing
  policy for auto-tier coverage, plus raw and calibrated ECE, Brier, log loss and latency
  percentiles. Verdict `promote` / `keep` / `insufficient` with the reasons, including a
  failure-rate gate. The binomial CDF reuses the incomplete beta from `bounds`.
- `GET /v1/shadow/status`, `GET /v1/shadow/decisions/{id}`, `POST /v1/shadow/replay`,
  `GET /v1/shadow/compare`; `dgate shadow status | replay | compare` (compare exits 0, 3 or
  4 by verdict). CI smoke-tests the endpoints and CLI against PostgreSQL with a fake
  candidate on the server.

**Real run (in the README):** PostgreSQL 16 through the HTTP API, 3,000 decisions per
question shadowed live (6,000 submitted and completed, none dropped) and labeled. A
candidate with a higher skill floor but *worse* raw calibration was promoted on both
questions: `refund.eligible` +12.3% accuracy (McNemar p=8.2e-56) and auto coverage 65.1%
against 31.2% at the 10% budget; `ticket.queue` +25.9% and 23.3% against 9.5% at 5%. A
second candidate replayed over the same 3,000 stored decisions (same model, overconfidence
4.0) was kept: raw ECE 0.159 against 0.098, but identical accuracy and coverage after
calibration.

**Plan note:** "before promoting it" is implemented as a verdict, not an automatic switch.
Backends are configured by environment, and the active calibrator and routing rule belong
to the question version rather than to a model, so switching the backend at runtime
without a refit would route the new model's scores through the old model's calibrator.
The README says to refit and refresh routing right after promoting.

**Honest gaps:**

- No calibrator is fitted for the candidate in the registry on promotion; the comparison
  reports its calibrator parameters, but the first refit after the switch should use
  only the new model's decisions. Calibrators keyed by model version would fix this
  properly.
- In the fake, both models share a seed, so the candidate is right wherever the primary
  is (`primary-only 0`). The test handles disagreement in both directions (covered by the
  synthetic-pair tests); the demo just does not show it.
- Auto-tier coverage is selected and evaluated on the same held-out half for both sides.
  It is a fair comparison, not an estimate of production coverage.
- Live shadow calls run in the API process. Under heavy load a separate worker consuming
  decisions from a queue would isolate the candidate further; `max_pending` bounds the
  damage meanwhile.
- Shadow answers are not visible in `GET /v1/decisions/{id}`; they have their own endpoint.

**Tests:** 684 passing locally on Python 3.13 against SQLite and a local PostgreSQL 16
server (44 new), 100% line and branch coverage. New: binomial CDF against exact sums,
McNemar and the paired interval against hand-computed values; comparisons that promote a
better candidate, keep an identical, a worse, an unreliable and a less-automating one,
and report too few pairs; method choice with and without distributions; sampling
independence from verify sampling; backpressure, drain timeouts, timeouts, exceptions,
invalid answers and storage failures in the runner; idempotent storage and replay
(including a lost race and decisions without inputs); settings and the backend factory;
API and CLI, including that `/v1/decide` still answers when the candidate fails.

**Next (day 11):** simulator: synthetic ticket-triage and refund-eligibility datasets with
known ground truth and injected miscalibration and drift; `dgate simulate` produces real
reports.

## Day 11 (2026-11-08): simulator

**Shipped:** `dgate simulate run`, which runs the whole gate on synthetic traffic whose
ground truth is known for every decision, and reports the auto tier's *true* error rate
before and after drift. Nothing is re-implemented: decisions go through the real
`DecisionService` and router, reviews through the queue, labels through outcome recording,
and the refit job, routing refresh and drift monitor run nightly against a real database
on a simulated clock.

- `decision_gate.simulator.datasets`: refund requests judged by a written returns policy
  and support tickets routed by their subject, each item tagged `easy`, `hard` (policy
  boundary, ambiguous wording) or `novel`. Each has a drifted population: holiday order
  ages plus a new marketplace line for refunds; a release that floods the technical queue
  with tickets about a new feature.
- `SimulatedModel`: a `DecisionBackend` that answers each segment with its own skill floor
  and overconfidence (one `FakeBackend` per segment, truth from the dataset). Hard and novel
  items are less accurate but just as confident, so what a score means depends on the mix.
- `decision_gate.simulator.engine`: history (no calibrator, so every decision goes to a
  person whose answer is the label), then refit and first routing rule, steady days, drift
  days. Reviewers resolve within SLA (configurable accuracy); a share of auto decisions get
  their true outcome a few days later; refit and refresh every N days, then the drift check.
- `decision_gate.simulator.report`: per phase tiers, segment mix, raw and calibrated ECE
  and the true auto error with a Clopper-Pearson interval; detection day, action and error
  before and after; events and a daily table. Text, Markdown and JSON.
- `dgate simulate export` prints items as JSON lines.
- To run on a simulated clock, `DecisionService` and `OutcomeService` take a `clock`, the
  routing refresher stamps rules with its clock, and a tightened rule is stamped with the
  check time. `create_app(clock=...)` now passes its clock to all of them, so decisions and
  outcomes are stamped consistently with reviews and drift checks. `DecisionService` also
  takes a `new_id` factory: decision ids drive verify sampling, and the simulator derives
  them from the seed so the same seed gives the same run. `make_engine(...,
  single_connection=True)` keeps one SQLite connection with WAL for long sequential jobs.
- CI runs a short simulation against its own PostgreSQL database and checks the JSON.

**Real run (default settings, seed 7, in the README and
[docs/reports/simulation-seed-7.md](reports/simulation-seed-7.md)):** 200 decisions per
question per day, 21 + 14 + 14 days.

- Refunds: 94.4% automated in the steady phase with a true error of 4.9% (10% budget).
  Drift began on day 36; only the outcome-mix PSI fired, at the end of day 42, and the
  auto tier was suspended. Until then the true auto error was 11.5% (95% CI 9.8%-13.3%).
- Tickets: 67.4% automated at 5.3% (4.3%-6.4%) against a 5% budget. Drift was caught at
  the end of day 39 by the auto-error check and the ECE signal, and the tier suspended; true
  auto error until then 10.9%.
- Raw ECE 0.045 / 0.102 fell to 0.007 / 0.016 after calibration (steady phase).

**What the simulator taught me (worth more than the numbers):**

- The auto-error check has little power against a small overshoot. With 5% verify sampling
  and 10% delayed outcomes, a 1.5-point overshoot on refunds was never proven; the label-mix
  PSI caught the drift instead, a week in. The trade-off (verify rate against detection
  speed) is now measurable instead of guessed.
- The ticket steady-state error sits on the budget rather than comfortably under it. The
  threshold is chosen so the bound holds on the labels it was selected on (fixed-sequence
  testing over all labeled decisions); on fresh traffic the realised rate came out at the
  budget. The report says "not distinguishable" instead of calling a pass or fail on
  noise. Selecting on a held-out split by default would give more margin at the cost of
  coverage; worth measuring with the simulator.
- Order of nightly jobs matters. A refresh that installs a *new* calibrator during drift
  can reopen a suspended auto tier, because a threshold under a new calibrator is not
  comparable with the old floor (`_respect_drift` deliberately skips that case). Running
  the drift check after the refit and refresh, as the simulator does, re-selects the
  threshold on the drift window's labels at once (day 49 of the refund run: refresh reopened at 0.7652, the check re-tightened to 0.7668 on
  the window's labels). A scheduler that runs them in the other order leaves a gap of one
  cycle. Documented here; the Compose stack's worker (day 13) will run them in the safe order.
- The plan's "deliberately injected miscalibration" is per segment rather than a single
  knob: a global overconfidence is removed by any calibrator, so it would not show drift.

**Honest gaps:**

- Throughput is about 9 ms per decision on average on SQLite through the ORM (19,600
  decisions in about three minutes here), so the default run takes a few minutes. Fine for a report; not a load test.
- Reviewers answer instantly and never abandon a claim; lease expiry and backlog under
  load are tested in the review-queue tests, not simulated.
- Only predicate and choice datasets; the score question has no simulated dataset yet.
- Shadow mode is not part of the simulation.

**Tests:** 734 passing locally on Python 3.13 against SQLite and a local PostgreSQL 16
server (50 new), 100% line and branch coverage. New tests cover the policy rules and drifted
populations of both datasets, segment-dependent skill and confidence of the model,
configuration validation, an end-to-end run (history all human, refits, refreshes, nightly
checks, determinism by seed), simulation into a kept SQLite and PostgreSQL database (and
refusal to mix with existing decisions), unreliable reviewers and delayed outcomes, report
findings (false alarms, detection, action, suspension), verdict wording, the CLI and a
clock test for decisions and outcomes over the API.

**Next (day 12):** observability and resilience: Prometheus metrics, OpenTelemetry, backend
timeouts and a circuit breaker that falls back to the human tier, plus rate limits.

## Day 12 (2026-11-09): observability and resilience

**Done**

- `GET /metrics` (Prometheus, per-app registry): HTTP requests and latency by route
  template, decisions by question, tier and replay, backend calls by result (`ok`, `error`,
  `timeout`, `cancelled`, `rejected`) and latency, circuit state and transitions, rate
  limited requests, outcomes by source, build info. Labels are bounded: question ids come
  from the catalog, routes are templates, unknown paths are `unmatched`.
- OpenTelemetry tracing on the API alone (`opentelemetry-api`, a no-op until a provider
  exists): a server span per request that continues the caller's `traceparent` (no extra
  instrumentation package needed), and `dgate.decide` > `dgate.backend.decide`,
  `dgate.route`, `dgate.store` inside it. The `otel` extra plus `DGATE_OTEL_ENABLED`
  installs the SDK with an OTLP/HTTP exporter in `dgate serve`, configured by the
  standard `OTEL_EXPORTER_OTLP_*` variables, and flushes it on shutdown.
- `resilience.py`: a consecutive-failure circuit breaker with a single half-open probe
  (errors, invalid answers and timeouts count; cancellations and caller bugs free the
  probe slot without judging the backend), and a per-key token-bucket rate limiter with
  LRU-bounded keys. Both take an injected monotonic clock, so the tests step time.
- `POST /v1/decide`: the backend call goes through the breaker with the existing time
  limit. An open circuit answers `503` at once with `Retry-After`. `502`, `503` and `504`
  bodies carry `"fallback_tier": "human"`. Rate limits (`DGATE_RATE_LIMIT_PER_S`, burst,
  optional key header) answer `429` with `Retry-After`. `/readyz` reports the circuit.
- CI's API smoke test checks `/metrics` counts a decision and its replay.

**Design decision: the fallback is a signal, not a stored decision.** The plan said the
breaker "falls back to the human tier". I considered storing a human-tier decision with no
answer so it would land in the review queue. I didn't, because a decision row without an answer and
confidence would need a schema change and a filter in every calibration, refit,
threshold, drift and shadow query, and the review flow records the reviewer's answer as an
outcome scored against the model's answer, which would not exist. Instead the failure
response tells the caller to send the case to a person (`fallback_tier: human`). The
contract stays simple: anything but a decision means human. Idempotent replays keep working while the
circuit is open because they never reach the backend.

**Why `/readyz` stays ready with the circuit open:** readiness failing would take every
replica out of the load balancer during a backend outage, which would also stop replays,
outcomes and the review queue, the parts that still work.

**Real output** (in the README): with the `http` backend pointed at a closed port and a
threshold of 3, three `502`s, then `503` with `retry-after: 30`; `/metrics` showed
`result="error"` 3 and `result="rejected"` 1, and `dgate_circuit_state` 2.

**Honest gaps**

- Breaker and limits are per replica and in memory. With N replicas the effective rate
  limit is N times the setting; a shared limit belongs in the gateway.
- No retries on the backend call: a retry inside a 10 s time limit mostly doubles load on
  a struggling backend. The caller can retry with an idempotency key.
- The shadow candidate has its own time limit and in-flight cap, but no breaker of its own yet.
- Not load-tested; no latency numbers are claimed.

**Tests:** 30 new (breaker states, single probe, cancellation, reset on success, token
bucket refill and LRU eviction, metrics and spans through the API, `traceparent`
continuation, `429`/`503`/`504` bodies and headers, breaker disabled, cancelled backend
calls). Ruff, mypy (strict) and the full suite pass locally on Python 3.13 against SQLite
and a local PostgreSQL 16 server: 764 passing, 100% line and branch coverage.

**Next (day 13):** Docker Compose (API, worker running refit, routing refresh and drift
checks in the safe order, PostgreSQL, optional Kafka and an OTel collector),
an end-to-end test against the stack, reliability-diagram reports and a statistics
write-up.

## Day 13 (2026-11-10): worker, Compose stack, end-to-end test, reliability diagrams

**Done**

- `worker.py` and `dgate worker`: one pass refits every question version, refreshes routing
  for every routed question, then runs drift checks for every monitored one. The order is
  deliberate: thresholds are selected on the calibrator the refit just activated, and a
  drift tightening lands on the rule just stored instead of being replaced by a refresh
  later in the same pass (the refresher also keeps tightening in force). A failure in one
  question's step is recorded as an `error` step and the pass carries on. One JSON line per
  pass; `--once` exits `1` on a failed step and `3` on drift. SIGINT/SIGTERM finish the pass
  in progress before stopping.
- On PostgreSQL each pass holds a session advisory lock (`pg_try_advisory_lock`, released
  after the pass, with the implicit transaction committed so the connection does not sit
  idle in a transaction), so extra worker replicas skip instead of doubling the work.
  SQLite needs no lock.
- `reliability.py`: reliability diagrams as standalone, deterministic SVG (no plotting
  dependency): one line per series, the ECE and count in the legend, and a strip with the
  number of decisions per bin. `dgate calibration diagram DIR` draws raw vs. the active
  calibrator per question version from the database; `dgate simulate run --diagrams DIR`
  draws each question and phase from a simulation, scored with the calibrator active at
  each decision. The seed-7 diagrams are committed under `docs/reports/diagrams`; their ECE
  values match the committed simulation report, and re-running the simulation reproduced
  that report exactly.
- `Dockerfile` (two stages: uv resolves the locked dependencies with all extras, the
  runtime stage holds only the virtual environment and the example configuration, runs as
  uid 10001, with a health check) and `.dockerignore`.
- `compose.yaml`: `postgres`, a one-shot `migrate`, `api` and `worker` by default; profile
  `kafka` adds a single-node KRaft broker and `dgate outcomes consume`; profile `otel` adds
  an OpenTelemetry collector (`deploy/otel-collector.yaml`) that logs the API's traces.
- `tests/e2e/test_stack.py`, skipped unless `DGATE_E2E_URL` is set: 600 decisions all go to
  a person, outcomes arrive through the batch endpoint, the worker activates a calibrator
  and stores a current routing rule on its own, and new decisions start to be automated,
  each at or above the rule's auto threshold; it also checks drift checks ran and
  `/metrics` counted automated decisions.
- CI: a new `stack` job validates the Compose file with every profile, builds the image,
  starts the stack with a 5-second worker interval, runs the end-to-end test, checks the
  worker logged passes without errors and that the API runs as uid 10001, then starts the
  Kafka profile, sends an outcome event through the broker (checked on the decision) and a
  malformed one (checked on the dead-letter topic).
- `docs/STATISTICS.md`: every statistical method in the project, what it guarantees, its
  assumptions, what the seed-7 simulation shows, and what is not guaranteed.

**Verification and its limits.** Docker Hub is not reachable from the environment this
was built in, so the image and the Compose stack were verified in CI, not locally. Locally:
the Dockerfile's `uv sync` steps were run as written into a clean directory, and the
resulting production virtual environment migrated a fresh PostgreSQL 16 database and ran a
worker pass; the end-to-end test passed against a local API and worker (`--interval 5`) on
PostgreSQL 16, in about 10 seconds. `docker compose config` passes for every profile.

**Design decision: the worker is a separate process, not a background task in the API.**
With several API replicas, an in-process scheduler would run every pass N times, and a
slow refit would compete with request handling. A separate process scales to one replica
on its own, and the advisory lock makes an accidental second replica harmless.

**Honest gaps**

- Every routing refresh stores a new rule row, so a short worker interval grows the rule
  history quickly; the default interval is 300 s in Compose and 900 s on the CLI.
- The worker has no metrics endpoint of its own yet; its JSON lines are the record.
- The OpenTelemetry profile is validated as configuration only; no test reads the
  collector's output.

**Tests:** 20 new (step order and content on SQLite and PostgreSQL, error isolation, a held
lock skipping the pass, the real advisory lock between two engines on PostgreSQL, the loop
and its stop event, CLI exit codes, SVG structure, escaping and determinism, both diagram
commands). Ruff, mypy (strict) and the full suite pass locally on Python 3.13 against
SQLite and PostgreSQL 16.

**Next (day 14):** finish: README polish, setup verified from a clean clone, real output
throughout, and "What I'd do next".

## Day 14 (2026-11-11): finish

**Done**

- `README.md` rewritten for a first-time reader (about 400 lines instead of 1,350): the
  problem, the seed-7 simulation results with their confidence intervals and the
  `ticket.queue` reliability diagrams, a "How it works" section with two Mermaid diagrams
  (the component flowchart and the sequence of one `/v1/decide` call) and the background
  loop, a feature list, a quick start whose every command and output was produced from a
  fresh clone today, the Compose stack, backends, a documentation index, the project
  layout, CI, and "What I'd do next".
- `docs/GUIDE.md`: the per-component walkthroughs that used to make up most of the README
  (outcomes through reliability diagrams), with a table of contents and links rewritten
  for the new location. Sentences written while the project was being built ("that comes
  with the routing tiers on day 7", "detecting it is day 9") now link to the section that
  does it.
- `docs/REFERENCE.md`: the endpoint table, every `DGATE_*` setting and the question
  catalog format.
- A script checked every relative link and `#anchor` in `README.md` and `docs/*.md`.

**Verified from a clean clone** (Python 3.13, PostgreSQL 16, no Docker in this
environment)

- `uv sync`, then the quick start's CLI commands: output identical to the README.
- `uv run mypy` after a plain `uv sync` reports a missing import for the optional OTLP
  exporter; CI installs `--all-extras`. The README's development section now says
  `uv sync --all-extras` and why.
- Ruff, mypy (strict) and the suite: 628 passed, 158 skipped on SQLite alone; 784 passed,
  2 skipped with `DGATE_TEST_DATABASE_URL` on PostgreSQL 16.
- The API quick start against PostgreSQL: migrations, `/readyz`, and a first decision
  routed to `human` with the reason "not calibrated yet" (the output now in the README).
- A 14 + 7 + 7-day simulation on SQLite in about 1.5 minutes; its first lines are in the
  README.
- The end-to-end test against a local API and worker (`--interval 5`).

**Fix: a race in the end-to-end test.** Its first local run today failed: the worker ran a
pass while the outcome batches were still arriving, selected thresholds on part of the
labels, found no auto threshold that met the target with 95% confidence, and stored a
current rule without one. The test took the first current rule and asserted it had an auto
threshold. In CI the timing had always fallen the other way. Every worker pass refreshes
the rule, so the test now waits for a current rule with an auto threshold; it passed on
two further runs against fresh databases.

**Found while writing "What I'd do next".** The floor a drift check puts on the auto
threshold applies only while the calibrator is the one it was set under. In the short
simulation, a refit on day 28 activated a new calibrator during open drift, the refresh
then selected an auto threshold of 0.4192, and the drift check in the same pass raised it
to 0.9851. No decision is routed between those steps in the simulator, but in a deployment
the API could pick up the looser rule between them. Recorded as the second next step rather
than changed on the last day.

**Not verified here:** the Docker image and Compose stack (Docker Hub is not reachable
from this environment); CI builds and runs them on every push.

**Next steps:** see "What I'd do next" in the README.

## Maintenance (2026-12-06): keep the drift hold across a new calibrator

The second "What I'd do next" item, fixed. When a refit activated a new calibrator while
drift was still open, the routing refresh dropped the drift floor (it is a score under the
old calibrator) and installed the threshold it selected on every label, most of them from
before the drift. The drift check later in the same pass usually tightened it again, but
the API could route on the looser rule in between.

**What changed**

- `RoutingRefresher` now **holds** the auto tier in that case: the new rule automates
  nothing, keeps the drift link (`drift_check_id`) and records `evaluation.drift_hold`
  (the previous calibrator and threshold, and the threshold the refresh selected). A
  second refresh under the same new calibrator keeps the hold.
- `DriftMonitor`: the next check that still finds drift re-selects the auto threshold on
  the window's labels, scored with the new calibrator, never below what the refresh
  selected. That is a new action, `reselected`, which sends a `drift.detected` alert. If
  the window can't support a threshold yet, the tier stays held and each check tries
  again. A tier that was already suspended before the refit stays suspended until a check
  finds no drift, as it would under the old calibrator. A check that finds no drift lets
  the next refresh restore the tier, as before.
- The router explains a held tier ("the auto tier is held: the calibrator changed during
  drift ..."), and the simulator report shows `reselected` with its reason.
- Side fix: when the refresh found no auto threshold on its own after a calibrator change,
  the drift link was dropped too, so the next check reported `none` instead of
  `already_tightened`. The link is now kept.

**Seen in the simulations**

- Short run (`-n 200 --history-days 14 --steady-days 7 --drift-days 7 --refit-every 7`),
  `refund.eligible`, day 28: before, the refresh installed an auto threshold of 0.4192
  (accepting 100% of decisions) and the check raised it to 0.9851. Now the refresh holds
  the tier, and since it was already suspended on day 26, it stays suspended.
  `ticket.queue` day 28 now reports `already_tightened` instead of `none`.
- The committed seed-7 report changed in exactly one place: `refund.eligible` day 49, where
  calibrator v5 was activated during drift. The refresh no longer installs 0.7652 (then
  raised to 0.7668 by the check); the tier stays suspended. The results table and the
  diagrams are unchanged (the day-49 rule would only apply to day 50).

**Tests:** new unit tests for each hold branch in `_respect_drift`, the `_reselect` paths
(window threshold stricter, raised to the refresh's selection, no threshold yet) and the
router's reason, plus an end-to-end scenario on SQLite and PostgreSQL 16: a drift-tightened
rule, a new calibrator, a held refresh, a check with too few window labels (still held), a
check that re-selects (`reselected`, alert sent, hold cleared), a `not_tightened` check on
the re-selected rule, then a tier suspended before a refit that stays suspended. Full suite
on PostgreSQL 16: 790 passed, 2 skipped (the stack e2e test and one SQLite-only skip),
100% line and branch coverage; ruff and strict mypy clean.

## Maintenance (2026-12-07): a minimum improvement margin and paired test for refits

The first "What I'd do next" item. A new calibrator was promoted whenever its held-out log
loss was lower than the active one's, however small the gain. That is now configurable,
and the item is replaced by the more precise gap this work uncovered.

**What changed**

- Every refit stores a paired comparison with the incumbent in `evaluation.comparison`:
  the active calibrator, or the raw scores when none is active (or the active one cannot
  be scored). It holds the mean per-decision log-loss improvement, its standard error, the
  Brier improvement, and whether the candidate cleared the rule.
- Two opt-in options, on `RefitJob.refit`, `POST /v1/calibrators/refit`,
  `dgate calibrators refit`, `dgate worker` and `dgate simulate run`:
  `min_improvement` (nats per decision) and `improvement_confidence` (a one-sided
  normal-theory lower bound on the paired mean must clear the margin). Both are waived
  when the active calibrator no longer beats the raw scores, since keeping it would be
  worse than no calibrator. Rejections say why: "improves on active v1 (platt) 0.5399 by
  0.0127, but its 95% lower bound -0.0091 does not clear the minimum improvement 0".
- `metrics.log_losses` returns per-decision log loss (`log_loss` is its mean).
- The simulator records the rule in its config and states it in the report header when
  it is not the default.

**Why the defaults keep the old rule.** I first made the paired test (95%) the default and
reran the seed-7 simulation. `refund.eligible` lost one activation during drift (day 49,
gain 0.0036, bound -0.0003). `ticket.queue` kept its Platt calibrator on day 28 instead of
an isotonic fit that was 0.0020 nats better (bound -0.0027), and its auto tier then
automated more and erred more in days 29-35: 71/1133 = 6.3% (95% CI 4.9%-7.8%) against
41/766 = 5.4% (3.9%-7.2%) before, with a 5% budget. Overall steady phase: 80.5% automated
at 5.8% (4.8%-6.8%) instead of 67.4% at 5.3% (4.3%-6.4%). The intervals overlap, so this
is not proof of harm, but there is no evidence of a benefit either, and the mechanism is
plausible: log loss averages over every score, while routing depends on the scores near
the threshold. So the default stays "strictly better" (Brier still breaks exact ties), the
stricter rule is opt-in, and `dgate simulate run --improvement-confidence 0.95` reproduces
the comparison. The new "What I'd do next" item is to compare candidates on the precision
and coverage they would give at a selected threshold.

**Checks**

- With the defaults, the seed-7 report and all six committed diagrams regenerate byte for
  byte, and the README's short simulation prints the same lines.
- The GUIDE's new console example is real output from a 300-decision SQLite database.

**Tests:** unit tests for the paired comparison (identical predictions, a uniform gain
with zero spread, a noisy gain that clears the mean but not the bound, the Brier tie-break,
a single held-out decision, the waiver); refit job tests on SQLite and PostgreSQL 16 for
each rule against an active calibrator and against the raw scores, the stored comparison
and the reasons; the HTTP and CLI options and validation; the worker flag; and the
simulator passing the rule to every refit and printing it. Full suite on PostgreSQL 16: 812
passed, 2 skipped, 100% line and branch coverage; ruff and strict mypy clean.

## Maintenance (2026-12-10): worker metrics and routing-rule retention

The "worker metrics and rule-history retention" item from "What I'd do next". The worker
reported only through JSON log lines, and every routing refresh stored a new rule row,
even when nothing had changed.

**What changed**

- **No copies in the rule history.** A refresh whose selection equals the active rule in
  every field but its id and time (same policy, calibrator, thresholds, answer-set
  parameters, label counts, evaluation, reason and drift link) keeps the active rule and
  stores nothing. The selection is deterministic, so a copy said nothing new. The worker
  reports such a step as `unchanged`, `POST /v1/routing/refresh` lists the question under
  `unchanged`, and `dgate routing refresh` says so. JSON columns are compared after the
  same JSON round trip, so key order from PostgreSQL `jsonb` does not matter; the tests
  run on SQLite and PostgreSQL 16.
- **Retention, opt-in.** `RoutingRuleRepository.prune`, `dgate routing prune
  --older-than-days N [--keep-last K] [--dry-run]` and `dgate worker
  --rule-retention-days N --rule-keep-last K` delete retired rules older than `N` days.
  Never deleted: the active rule, the `K` newest retired rules per question version
  (default 10) and every rule a drift check names (installed or replaced). Deletes run in
  chunks in one transaction. Decisions keep their tier, calibrated score and reason; only
  their `routing_rule_id` may then name a deleted rule (documented).
- **Worker metrics.** `dgate worker --metrics-port PORT [--metrics-host]` serves
  Prometheus metrics from a background thread with its own registry: passes completed or
  skipped (lock held elsewhere), pass duration, last pass time per result, failed steps in
  the last pass, step outcomes per step/question/status, a per-question drift gauge (set
  only by a check with a verdict) and rules pruned. `--once` with `--metrics-port` is
  refused (exit 2). Pass reports carry a `count` on retention steps.
- **Compose and CI.** The Compose worker serves metrics on `localhost:9102` and takes
  `DGATE_RULE_RETENTION_DAYS` (default 0: keep everything). The stack job now scrapes the
  worker and checks for completed passes, zero failed steps, an activated calibrator and
  `unchanged` refreshes.

**Checks**

- I ran the CI stack flow against local processes (API, worker on a 5-second interval,
  PostgreSQL 16): the end-to-end test passed, and the same greps CI runs matched the
  worker's metrics. After seven passes the database held five routing rules (three for
  `refund.eligible` while its labels and calibrator changed, one per ticket question)
  instead of 21. Docker Hub is blocked here, so the Compose stack itself runs first in CI;
  `docker compose config` validates locally.
- The seed-7 simulation report and all six diagrams regenerate byte for byte (its
  refreshes always follow new labels, so none is deduplicated there).
- One existing drift test relied on a refresh with no new data storing a new rule to
  simulate a concurrent writer; it now stores the competing rule directly.

**Tests:** rule comparison (identity, time, status and JSON order ignored; each content
field matters); refresh without and with new labels through the API and CLI; pruning with
drift references, `keep_last`, naive cutoffs, chunked deletes, dry runs and the CLI; the
worker's retention step and its validation; unchanged refreshes from the worker CLI; the
metrics for completed and skipped passes, and the HTTP endpoint. Full suite on PostgreSQL
16: 835 passed, 2 skipped, 100% line and branch coverage; ruff, ruff format and strict mypy
clean.

**Next:** the same for calibrators and drift checks: every pass still stores its refit
(rejected ones included) and its drift check.

## Maintenance (2026-12-12): unchanged refits and history retention

The "same for calibrators and drift checks" item from "What I'd do next". After the
routing-rule work two days ago, every worker pass still stored a refit (rejected copies
included) and a drift check, and only routing rules could be pruned.

**What changed**

- **Unchanged refits store nothing.** Each fit records its inputs in `evaluation.inputs`:
  a SHA-256 over the labeled decisions it read (decision time, confidence, correctness,
  distribution, answer and outcome, with times in UTC and JSON keys sorted, so SQLite and
  PostgreSQL agree), the options that change the result and the calibrator it was compared
  with. When the newest fit has the same inputs and that incumbent, or the fit itself, is
  still active, the job returns `unchanged` with no record. New labels, other options or a
  different active calibrator refit as before; `force` (API) and `--force` (CLI) refit
  anyway. Fits stored earlier have no inputs and are refitted once.
- **Rollbacks stick.** Before this, a rollback to an older calibrator was undone by the
  next pass: it refit on the same labels and re-activated the fit the operator had just
  rolled back. A rollback to the fit's own incumbent now counts as "nothing changed".
- **Retention for fits and drift checks.** `CalibratorRepository.prune` deletes old
  rejected fits (never active, retired or candidate ones, a fit a routing rule names, or
  the newest fit, which version numbers and the unchanged check depend on).
  `DriftCheckRepository.prune` deletes old quiet checks (no drift, action `none`, no
  alert), never one a rule names or the newest one, which the next check reads to decide
  whether to alert. Both keep the newest `K` prunable records per question version. The
  three histories share one chunked delete that re-applies its filter to the delete.
- **CLI and worker.** `dgate calibrators prune` and `dgate drift prune` mirror
  `dgate routing prune`. The worker's retention step prunes all three histories with
  `--retention-days N --keep-last K` (the `--rule-*` names still work); its step carries a
  per-history `pruned` count, and `dgate_worker_history_pruned_total{question,history}`
  replaces the rules-only counter. Compose reads `DGATE_RETENTION_DAYS`.
- **CI.** The stack job runs the worker with retention on, waits (up to a minute) for a
  refit reported as `unchanged`, and checks the retention step ran.

**Checks**

- I ran the CI stack flow against local processes (API, worker on a 5-second interval with
  `--retention-days 1`, PostgreSQL 16): the end-to-end test passed and every grep the CI
  job runs matched, the new ones included. After five passes the database held one
  calibrator; before this change each later pass would have added a rejected fit. A
  manual `dgate calibrators refit refund.eligible` then reported `unchanged`, and
  `dgate drift prune --dry-run` counted the quiet checks it would delete. Docker Hub is
  blocked here, so the Compose stack itself runs first in CI.
- The seed-7 simulation report and all six diagrams regenerate byte for byte (its refits
  always follow new labels, so none is skipped there).
- Two existing tests relied on a second refit on the same labels storing a rejected fit;
  one now passes `force=True`, and the worker test now expects `unchanged` and adds labels
  to see a real refit.

**Tests:** the digest (UTC normalisation, key order, which fields count); unchanged after
an activation and after a rejection; new labels and other options refit; a changed active
calibrator refits while a rollback is kept; fits without recorded inputs; `force` through
the API and CLI. Retention for fits (status, references, the newest fit, `keep_last`, age,
version numbers after a prune) and for drift checks (drift, actions, alerts, references,
the newest check, `keep_last`); the two new CLI commands; a worker pass pruning every
history; the new metric. Full suite on PostgreSQL 16: 862 passed, 2 skipped, 100% line and
branch coverage; ruff, ruff format and strict mypy clean.

**Next:** the remaining "What I'd do next" items are larger features (promotion on the
routing tail, a reviewer UI, per-segment calibration, label delay).

## Maintenance (2026-12-14): label delay and label maturity

The "label delay in the guarantees" item from "What I'd do next". Thresholds, conformal
sets and refits read every labeled decision, but at any moment a recent decision carries
only its fast labels (reviews within hours, delayed outcomes after days). Nothing measured
that delay, and nothing could keep the newest, partly labeled decisions out.

**What changed**

- **Label delay report** (`label_delay.py`; `dgate outcomes delay`,
  `GET /v1/outcomes/delay`). For one question version over a lookback window: label rate
  and error rate by decision age, delay quantiles over settled decisions (older than a
  settle period, so young decisions do not pull the delays towards zero), the same per
  outcome source, and a suggested `label_maturity_hours`: the 95th percentile of each
  source's delays, the slowest source deciding. Labels slower than the settle period are
  reported as a note.
- **Late-label test.** A Cochran-Mantel-Haenszel test (with continuity correction) of
  late against early labels within equal-count confidence strata, with the
  Mantel-Haenszel odds ratio for the direction. A plain comparison would mostly measure
  the score difference between reviewed and automated decisions. Written on numpy, like
  the rest; the CLI exits `3` when late labels differ.
- **`label_maturity_hours`** on a routing policy (opt-in): the routing refresh selects
  auto and verify thresholds and conformal sets only on decisions at least that old, and
  the worker (and the simulator) refits on the same cutoff. `dgate calibrators refit
  --label-maturity-hours` and the refit API take it too. The rule's reason names the
  maturity but not the moving cutoff, and a fit's recorded inputs name the hours, so a
  pass in which no decision crossed the cutoff is still `unchanged`.
- **Compatibility.** An unset maturity is left out of the stored policy and its
  fingerprint, so existing rules stay valid on upgrade (a test pins two fingerprints from
  before the change), and fits stored earlier still compare as unchanged.

**Checks**

- A 35-day seed-7 simulation (`--drift-days 0`) kept in SQLite: for `ticket.queue`,
  reviews (4,478 settled labels, p95 3.4 hours) and the simulator's delayed outcomes (110,
  3 days). The report suggests 72 hours. Early labels were 11.2% wrong and late ones 6.4%,
  but within strata the test found no difference (odds ratio 1.41, p = 0.53), as expected
  from how the simulator generates labels. The output is in the guide.
- The default seed-7 run with `label_maturity_hours: 72` for both questions ran end to
  end; the day-21 calibrators were fitted on 3,600 labels instead of 4,200, and the steady
  auto tiers erred about as often as without it (one seed, overlapping intervals, written
  up in STATISTICS.md section 9). Without a maturity the committed seed-7 report
  regenerates byte for byte.

**Tests:** the chi-square tail against known quantiles; the CMH statistic and odds ratio
against a hand computation, and strata without information; score strata; score
confounding alone not flagged, late labels that are worse (and early ones that are worse)
flagged; the slowest source setting the suggestion, sparse sources, a pooled fallback;
cohorts, settled flags, the settle-period note, naive times, option validation; storage
including unlabeled decisions (SQLite and PostgreSQL); the API (404, 422) and the CLI
(output, JSON, exit codes 0/2/3). Maturity: unchanged fingerprints, refits that read only
mature decisions and stay `unchanged` until one crosses the cutoff, an earlier `until`
winning, invalid values, the refit API and CLI, the routing refresh, `dgate routing check`,
and the worker taking the policy's maturity (with explicit refit options winning). Full
suite on SQLite and PostgreSQL 16: 905 passed, 2 skipped, 99.98% line and branch
coverage; the one line left (the maturity in `dgate routing check`) then got its test.
Ruff, ruff format and strict mypy clean.

**Next:** the remaining "What I'd do next" items are promotion on the routing tail, a
reviewer UI and per-segment calibration.

## Maintenance (2026-12-16): promotion on the routing tail

The "promote calibrators on the routing tail" item from "What I'd do next". A refit
promoted a calibrator on held-out log loss, which averages over every score, while the
auto tier only depends on the scores near its threshold.

**What changed**

- **Routing-tail replay** (`refit.py`). With a routing tail (a policy's budget,
  confidence, bound, `min_labeled`, `min_accepted`), the refit replays threshold
  selection for the new fit and the incumbent with the policy's own fixed-sequence test,
  each on the labeled decisions routing would let it use: a calibrator that can reorder
  decisions loses its training decisions, so a fresh isotonic fit selects on only the
  older half of the held-out split while one fitted weeks ago keeps everything since.
  Both thresholds are measured on the newer half of the held-out split by net coverage,
  `coverage * (1 - error_rate / budget)`.
- **Decision rule.** The paired net-coverage gain overrules log loss only when it is
  clear at the policy's confidence: a lower bound above zero promotes (the fit must still
  beat raw on log loss), an upper bound below zero rejects, and otherwise log loss
  decides and the reason says what the tail found. Without an active calibrator the
  incumbent is the raw scores, or, under `require_calibrator`, a tier that automates
  nothing. The replay is stored in `evaluation.routing_tail`, and the rule is part of the
  fit's recorded inputs, so a changed budget refits.
- **Surfaces.** `calibrator_promotion: routing` on a routing policy (the worker and the
  simulator read it; left out of the stored policy and fingerprint while unset, so
  existing rules stay valid), `dgate calibrators refit --promote-on routing` (with
  `--routing`; `--all` gives each question its own policy), `"promote_on": "routing"` on
  `POST /v1/calibrators/refit` (`422` without a policy), and `dgate routing check` shows it.

**What the simulator said, and the design change it forced**

The first version promoted on any positive difference. On seed 1 it rejected the first
`ticket.queue` calibrator against the raw scores (so nothing was automated for a week,
since the policy requires a calibrator), then promoted an isotonic fit on a gain well
inside the noise; steady-phase coverage fell from 64.2% to 12.2%. That led to the clear-
evidence rule, the "automates nothing" incumbent and the per-side eligible windows. With
the shipped rule, seeds 7, 1, 2 and 3 ran 40 refits: 10 clear verdicts (all "better"), 9
inconclusive, 21 ties, one override of log loss (seed 7, day 42, during drift), and auto
coverage and true error identical to the default runs. The guide has a fake-backend case
where the two disagree clearly (20% budget: an isotonic fit worse on log loss whose auto
tier erred 10.8% against 15.9%), and STATISTICS.md section 3 has the numbers.

**Tests:** net coverage pricing; ties for order-preserving maps; better and worse
rankings; a one-decision gain that is inconclusive at 95% and clear at 60%; an incumbent
that automates nothing; per-side eligible windows (and `min_labeled` starving a fresh
fit); clamped and invalid windows; `keeps_order` against routing's rule and `first_after`
with naive times; policy tails and unchanged fingerprints; the refit job (a monotone
candidate tying and log loss deciding, a reversed incumbent losing, the eligible windows
from stored `trained_until`, the tail overruling log loss both ways and an inconclusive
result deferring, the no-calibrator incumbent, `refit_all` per question); the worker,
API and CLI. Full suite on SQLite and PostgreSQL 16; ruff, ruff format and strict mypy
clean.

**Next:** the remaining "What I'd do next" items are a reviewer UI and per-segment
calibration.

## Maintenance (2026-12-18): per-segment calibration and a segment gate

The "per-segment calibration" item from "What I'd do next". One calibrator and one
threshold per question meet the error budget over all traffic together, which can hide a
kind of input the model is much worse at, and says nothing about a kind it was never
checked on.

**What changed**

- **Declared segments.** `segment_by: {field, values}` on a question. The list is closed
  (anything else is `_other`), so free-form input cannot create segments. Every decision
  stores its segment (migration 0008, a nullable column) because the input itself may not
  be stored. `dgate segments backfill` fills in earlier decisions from stored inputs, in
  batches, without changing recorded ones. Calibration metrics split by segment.
- **`segmented` calibrator.** The best pooled calibrator plus a slope and shift in log-odds
  per segment with at least 30 training labels, fitted with a Gaussian prior centred on "no
  correction". It is one more method in the registry, so activation, rollback, rules and
  drift checks work on it unchanged. It can reorder decisions, so its training decisions
  are never reused for thresholds.
- **The gate**, `min_segment_labeled` on a routing policy (opt-in, left out of the stored
  policy and fingerprint while unset). Segments with too few eligible labels are left out of
  threshold selection; those, and segments whose decisions above the threshold are clearly
  over the budget, go to `verify` with the reason. The evidence is in the rule
  (`evaluation.segments`). A rule with no such evidence automates no declared segment.
- **Simulator.** `dgate simulate run --segments` declares the refund category (informative)
  and the ticket channel (not), and reports the true error per segment. Without the flag the
  committed seed-7 report regenerates byte for byte.

**What the simulator said, and the two design changes it forced**

- The first version took `segmented` whenever its held-out log loss was lower. On the ticket
  channel, which says nothing about correctness, that happened on 25-32% of 60 simulated
  datasets. It now needs a clear paired gain (95%): 0-5% there, and still 97% on refunds
  once the mix has drifted.
- The first gated seed-7 run suspended the refund auto tier on day 29, with no drift. The
  held-back digital items were all labeled while the auto tier was only sampled, so the
  labeled outcome mix moved although the traffic had not. Drift signals that read labels now
  look only at the segments the rule automates. No false alarms on seeds 7, 1, 2 and 3.
- With both, over those four seeds: true auto error on `refund.eligible` 4.9% to 3.7% steady
  and 9.4% to 3.6% under drift, for 94.8% to 85.2% and 47.0% to 43.3% coverage.
  `ticket.queue` is identical to the runs without segments.

**Checks:** `tests/test_segments.py` on SQLite and PostgreSQL 16: segment lookup and
validation; corrections recovering a known map, sitting at the minimum of the penalised
loss, shrinking with few labels and staying finite on one-sided ones; JSON round trips over
each pooled method; a labels digest pinned from before the change; storage, backfill and
reports; refits that take and refuse the corrections; the gate's statuses, reasons and
fail-closed cases; drift with and without the gate; a simulated run in which nothing
undeclared is automated. CI runs a gated simulation and checks the same.

**Known limits**

- `auto` for a segment is the absence of evidence against it, not a guarantee.
- A new segment reaches the calibrator's training split only once it is older than the
  newest 30% of labels; until then it gets the pooled probability and relies on the gate.
- A large bad segment still counts in threshold selection, so without a calibrator that
  separates it, it can raise the threshold for everyone.
- Shadow comparisons and routing-tail promotion compare over all traffic.

**Next:** the remaining "What I'd do next" items are a reviewer UI and segments in shadow
comparisons.

## Maintenance (2026-12-20): a page for the reviewers

The "reviewer UI" item from "What I'd do next". The queue had a complete API and a CLI, but
the people who are supposed to work it are a support team, and their answers are the labels
everything else is fitted on.

**What changed**

- **The page**, `/review`: claim, read the input, pick an answer, record it, skip, renew.
  Static HTML, CSS and JavaScript in the package, no build step and no new runtime
  dependency. `DGATE_REVIEW_UI_ENABLED=false` turns it off.
- **It protects the labels.** On `human` items the model's answer, probability and routing
  reason are hidden until asked for. The answer set is offered first but in the catalog's
  order, because the stored set is sorted by probability and its order alone names the
  model's pick; a set of one is hidden with the answer. Nothing is preselected.
- **`exclude` on `POST /v1/reviews/claim`.** A released item keeps its deadline, so
  "release, then claim next" handed the same item straight back. Skipping needed this, for
  any client.
- **`GET /v1/reviews/backlog`.** Every open page polls the backlog, and `/stats` loads the
  whole history to compute it. The new endpoint aggregates unresolved items in SQL. On
  PostgreSQL 16 with 200,000 resolved items and 40 waiting it answered in 3 to 6 ms, `/stats`
  in 1.6 to 1.7 s (three requests each, one machine).
- **A strict content security policy** on the page, with trusted types, since it shows
  untrusted input to a person.

**Checks:** `tests/test_review_page.py` drives the page in Chromium against a live server:
blind and verify items, scores and their range, the keyboard, filters, skipping, a reload
mid-item, an outcome arriving from elsewhere, renewing with a half-made answer, the API going
away, hostile input, a question gone from the catalog, inputs that aren't stored, and a phone
width. `tests/test_reviews.py` covers the two API additions on SQLite and PostgreSQL. CI runs
both, in the runner's Chrome, and checks that the built image serves the page.

**Known limits**

- No authentication, as in the rest of the API: the reviewer is whatever name was typed.
- Hiding the model's answer is the page's default, not a control, and whether it was
  revealed is not recorded, so assisted labels can't be told from blind ones.
- Skipped items are remembered until the page is reloaded.
- `/stats` still reads the whole history; use `?since=` on a large one.

**Next:** the remaining "What I'd do next" items are reviewer identity from an authenticating
proxy, and segments in shadow comparisons.

## Maintenance (2026-12-22): a faster suite, and a dropped keystroke on the reviewer page

The 3.13 check job took 14 of its 25 minutes, 12 of them in pytest under coverage, so the
next feature or two would have run into the limit.

**What changed**

- **Databases migrated once per process** (`tests/testdb.py`). Every database test used to
  run all eight migrations, and on PostgreSQL a full downgrade to base first. Now SQLite is
  migrated once into a template file that each test copies with the backup API, and
  PostgreSQL once into the process's database, which is truncated between tests. A test
  that leaves PostgreSQL off head is followed by a rebuild, and a lock timeout turns a leaked
  connection into a failed test rather than a hang. The migrations keep their own tests.
- **Parallel tests.** `pytest -n auto` in CI (new dev dependency: pytest-xdist). Each worker
  creates its own PostgreSQL database next to the configured one, so rows and advisory
  locks never cross workers. Coverage is still combined and gated at 95% on 3.13.
- **A real bug the parallel run found.** After a claim, skip or answer, the reviewer page
  refreshed the queue counts inside its one-action-at-a-time section, so until they loaded
  Skip and Record were disabled and a shortcut was silently dropped. CI's first parallel run
  failed on it: the keyboard test pressed `s` while the counts were still loading, and the
  same first item stayed on screen. Actions now start the refresh and release the page at
  once (a failed refresh waits for the next poll), and since refreshes can overlap, only the
  newest answer is drawn. A new browser test holds the backlog requests to cover both
  halves; it fails with either half reverted.

**Measured**

- Locally (2 cores, Python 3.13, SQLite + PostgreSQL 16), serial without coverage: fixture
  setup went from 133 s to 64 s, the run from 8m53s to 8m04s. Most of the remaining time is
  in the tests themselves (the simulator, drift and routing tests drive the real gate), so
  the template databases alone were not enough.
- Locally with `-n 2`, coverage, PostgreSQL and Chromium: 1,039 passed, 2 skipped, 99.97%
  coverage in 6m54s (an earlier run without the browser took 8m40s on the same machine).
- CI, on 4 workers: the 3.13 test step went from 12:19 to 4:05 and the job from 14:08 to
  5:40. On 3.12 the test step went from 4:04 to 2:25.

**Checks:** ruff, format, strict mypy and `uv build` are clean. CI on `36529d5` is green on
3.12, 3.13 and the Compose end-to-end job.

**Next:** the remaining "What I'd do next" items are reviewer identity from an authenticating
proxy, and segments in shadow comparisons.

## Maintenance (2026-12-24): reviewer identity from an authenticating proxy

"Reviewer identity" from "What I'd do next". Every resolution is a label that calibration
learns from, and `resolved_by` was whatever name the client sent, on the page and in the API.

**What changed**

- **Proxy mode** (`DGATE_REVIEWER_HEADER`, new module `reviewer_identity.py`). Claims,
  releases and resolutions take the reviewer from the header an authenticating proxy sets,
  and are refused with `401` without it. `reviewer` in the body becomes optional; if sent it
  must match the signed-in name (`403`). A header sent twice is refused, since that's what a
  proxy that appends instead of replacing produces. Values must be 1 to 200 printable
  characters after trimming. Reads stay open, like the rest of the API.
- **Optional shared secret** (`DGATE_REVIEWER_PROXY_SECRET`): the proxy also sends
  `X-Dgate-Proxy-Secret`, compared in constant time and checked before the identity header
  is read, for deployments where the network doesn't keep clients away from the API.
- **How each label's reviewer was known.** Migration 0009 adds `review_items.resolved_via`:
  `proxy`, `client` or `cli` (`dgate reviews resolve`). Older items stay null. It is in every
  review item, and `GET /v1/reviews?resolved_via=` and `dgate reviews list --via` filter on it.
- **`GET /v1/reviews/identity`** says which mode the API is in and who is signed in. The
  reviewer page uses it: behind a proxy it shows the signed-in name in place of the name
  field (ignoring a name remembered from before), and when nobody is signed in it says so
  and offers nothing to claim.
- **`dgate_review_identity_rejected_total{reason}`** counts refusals (`no_proxy_secret`,
  `missing`, `repeated`, `invalid`, `mismatch`, `unnamed`).
- Compose passes both settings through (empty means off). GUIDE has a section with real
  output and an nginx + oauth2-proxy example (not exercised in CI); REFERENCE and README are
  updated, and the item is replaced in "What I'd do next" by recording reveals.

**Real run** (local server, SQLite, both settings, curl standing in for the proxy): a request
without the secret got `401`, one with the secret but no header `401`, `/identity` named ann,
her claim and resolution were recorded as `ann@example.com` via `proxy`, naming bob in the
body got `403`, and the metric counted one refusal of each kind. The output is in the guide.

**Checks:** `tests/test_reviewer_identity.py` (16 tests, 45 cases; those that touch the database run on
SQLite and PostgreSQL)
covers both modes, every refusal and its metric, the secret (missing, empty, wrong, case,
repeated), reads staying open, filtering by `resolved_via` over the API and CLI, and old
rows. Two new browser tests run the page behind a simulated proxy (signed in, and signed
out); both fail against the previous `app.js`.

**Next:** the remaining "What I'd do next" items are recording reveals, and segments in
shadow comparisons.

## Maintenance (2026-12-26): blind and assisted labels

"Record reveals" from "What I'd do next". `human` items are decided from scratch and become
calibration labels. The page hid the model's answer, but only on the client: the answer was
in every API response, and nothing recorded whether a reviewer pressed "Show it". So labels
given with the answer in view, which tend to agree with it, couldn't be told from blind ones.

**What changed**

- **`POST /v1/reviews/{id}/reveal`.** The reviewer holding a `human` item under a live claim
  asks to see the model's answer. Migration 0010 records who (`revealed_to`, shown as
  `revealed_by`) and when (`revealed_at`), once per reviewer. Anyone else, a lapsed claim and
  an item that left the queue get `409`; a `verify` item gets `422`. New metric:
  `dgate_review_reveals_total{question,withheld}`.
- **`answer_exposure` on every resolution:** `revealed` (the resolver revealed it, even if
  they released the item and came back), `withheld` (the API never sent it to them) or
  `sent` (it was in the responses and nobody asked; `verify` items always). Older rows stay
  null. `GET /v1/reviews?answer_exposure=`, `dgate reviews list --exposure`, and a
  `by_exposure` split of agreement (with Wilson intervals) in `/v1/reviews/stats` and
  `dgate reviews stats`.
- **`DGATE_REVIEW_WITHHOLD_ANSWERS`** (off by default, so the API contract doesn't change
  for existing clients). `human` items queued while it is on (`answer_withheld`, recorded
  per item) leave the answer, confidences, probabilities and routing reason out of every
  queue response until resolved or superseded, except to a reviewer who revealed them, on
  their own claim, renewal, release or reveal. The answer set stays, in a fixed order, and
  a set of one is dropped, because the stored order and a single member both name the pick.
- **Reviewer page:** "Show it" goes through the API, and says it is recorded. After a reload
  the page renews its claim, so the item comes back as its holder sees it (the list shows it
  withheld). The message after recording takes the model's answer from the resolved item.
- **CLI:** `dgate reviews reveal`, and `list`/`claim` print "answer withheld" for those items.
- Docs: a GUIDE section with real output, REFERENCE rows, Compose pass-through, README.

**Real run** (local server, SQLite, withholding on, six `refund.eligible` decisions, no
routing file): the claim carried no answer, confidence or routing reason; bob's reveal of
ann's item got `409`; ann's reveal returned the answer while a plain `GET` still said
`withheld: true`; her resolution was recorded as `revealed`. I resolved the other five by
hand (two revealed, three blind, answers chosen to show the report, so the 100% vs 33.3%
split in the guide is a demonstration, not a measurement). The metric counted 3 reveals.

**Checks:** `tests/test_review_reveals.py` (20 tests, 36 cases; those that touch the database run on SQLite and PostgreSQL 16)
covers withholding on every queue endpoint, who sees a revealed answer, the reveal's
conflicts, exposure for every path (blind, revealed, revealed then passed on, verify, no
withholding), the setting applying per item when switched on and off, the answer set
ordering, proxy mode, stats, the metric and the CLI. Four new browser tests (withheld then
revealed, blind, reload after a reveal, revealing an item that was superseded meanwhile),
and two existing ones now check exposure; all five fail against the previous `app.js`.
Locally (SQLite + PG 16 + Chromium, 4 workers): 1,126 passed, 2 skipped, 99.92% coverage.
ruff, format and strict mypy are clean.

**Limits:** withholding covers the review endpoints only; `GET /v1/decisions/{id}` still has
the answer, so reviewers should reach the API through the page or a proxy that limits them
to it. Without the authenticating proxy, `withheld` is only as good as the names clients
send. Refits don't yet treat assisted labels differently; that is the new "What I'd do
next" item.

**Next:** the "What I'd do next" items are treating assisted labels differently in fits,
and segments in shadow comparisons.

## Maintenance (2026-12-28): leaving assisted labels out

"Treat assisted labels differently in fits" from "What I'd do next". Since 2026-12-26 every
review label records whether the reviewer had revealed the model's answer, but refits,
threshold selection and drift checks still learned from those labels like any other.

**What changed**

- **`revealed_labels: exclude` on a routing policy** (new module `assisted_labels`).
  Threshold selection (auto, verify, answer sets), the worker's refits and the drift
  monitor's label checks and window re-selection leave out labels whose review was
  `revealed`. `withheld`/`sent` reviews, verify confirmations and outcomes from other
  sources still count. Unset or `use`: no change, and the policy fingerprint stays the same.
- **Labeled rows carry the exposure:** `labeled_rows` left-joins the review item (one per
  decision), so filtering and reporting need no second query.
- **By hand:** `exclude_revealed` on `POST /v1/calibrators/refit`, `/v1/thresholds/select`
  and `/v1/conformal/fit`, and `--exclude-revealed` on the matching CLI commands. Refits
  report `revealed_excluded` (also in the stored `evaluation`). The option is part of a
  refit's inputs only when set, so older fits still compare as `unchanged`. Selections report
  `basis.excluded_revealed`, and a rule's reason says the labels were left out.
- **`group_by=exposure`** on `GET /v1/calibration/metrics` and `--by exposure` on
  `dgate calibration report`.
- **Simulator:** `--reveal-rate` and `--anchoring` model reviewers who look at the model's
  answer on a share of human items and then take it with some chance, through the real
  reveal endpoint, and `--exclude-revealed` sets the policy. With neither, no random draw
  changes, and the committed seed-7 report regenerates byte for byte (checked).
- Docs: a GUIDE section with real output and the simulation table, REFERENCE rows, the
  example routing file, README. A new CI step runs a small simulation with reveals and checks
  that its refit left labels out.

**Measured** (simulator, seeds 1, 2, 3 and 7, 200 decisions per day, reveal rate 0.5,
anchoring 0.8, steady phase pooled over the seeds, true error from the simulation's ground
truth). `ticket.queue` (5% budget):

- blind reviewers: 70.5% automated, true auto error 382/7892 = 4.8%;
- assisted labels counted: 43.8% automated, 303/4907 = 6.2%, above 5% on seeds 1, 3 and 7;
- assisted labels left out: 21.7% automated, 77/2435 = 3.2%, within 5% on every seed.

`refund.eligible` erred about 4.9% in all three cases; its calibrated ECE was 0.015-0.023
with assisted labels counted and 0.006-0.009 with them left out. So the setting kept the
budget where counting them broke it, but it halves the labels, and the gate automated a
third as much as with blind reviewers. The GUIDE says so, and recommends keeping reviewers
blind where possible.

On the simulated ticket history, `dgate calibration report --by exposure` showed revealed
labels 98.6% right and blind ones 89.9% at the same mean confidence (0.995), and the raw
threshold for a 5% budget went from 0.9721 (94.1% automated) to 0.9990 (65.3%).

**Checks:** `tests/test_assisted_labels.py` (34 cases; the database ones run on SQLite and
PostgreSQL 16): the exposure on labeled rows (and none for unresolved items), the filter,
the policy and its fingerprint, selection and conformal sets on data where assisted labels
make middling answers look 92% right (blind: 70%), refits (counts, calibrated value,
evaluation, the `unchanged` inputs, the skipped reason), the worker passing the policy on,
the routing refresh, the drift monitor, the exposure report, the API, the CLI, `routing
check`, and the simulator (reveals happen only on human items, reports, rate validation,
the CLI flags). Locally (SQLite + PG 16, 2 workers, coverage on): 1,140 passed, 21 skipped
(20 browser tests without `DGATE_TEST_BROWSER`, one SQLite-only skip), 99% coverage. ruff,
format, strict mypy and build are clean.

**CI:** the first push (3d85e0f) was red on 3.13 only: the reviewer page test
`test_a_blind_label_is_recorded_as_withheld` saw the claim's response but not the
resolution's. The page was right; Playwright delivers response events to the test
asynchronously, so the assertion could run before the listener did. e5f549d makes the
three assertions on received responses wait for them; CI on it is green on 3.12 and 3.13
(1,160 passed, 99.94% coverage) and the Compose end-to-end job, and the new simulation step
passed.

**Limits:** labels are dropped, not down-weighted. `sent` counts as blind, on the client's
word. Shadow comparisons and the label delay report still read every label.

**Next:** the "What I'd do next" items are correcting assisted labels instead of dropping
them, and segments in shadow comparisons.

## Maintenance (2026-12-30): segments in shadow comparisons and the routing tail

"Segments in shadow comparisons" from "What I'd do next". Since 2026-12-18 a policy with
`min_segment_labeled` automates a decision only if its segment is automated, but the two
places that judge a change before it reaches routing still looked at pooled traffic:
promotion on the routing tail replayed a pooled auto tier, and shadow comparisons scored
pooled accuracy and pooled coverage. A candidate model better on average and much worse on
one kind of input could be promoted.

**What changed**

- **`segment_gate` module.** The gate's pieces (eligible segments, per-segment evidence,
  which segments a threshold may automate) moved out of `selection` into one module that
  routing refreshes, the routing-tail replay and shadow comparisons share. `gate_tier` runs
  the whole gate on arrays. `selection` re-exports the old names.
- **Routing tail.** `RoutingTail` takes the policy's `min_segment_labeled`
  (`RoutingPolicy.auto_tail()` passes it). When it is set and the decisions have segments,
  each side selects only on segments with enough labels in its own selection window and
  automates a measured decision only if that window's evidence allows its segment. Each
  side reports `held_back`, and `describe()` appends it. The rule's stored form includes
  the gate only when it is set, so fits made without it still compare as `unchanged`; a
  policy that already gated segments and promotes on routing refits once, because its
  rule now says more.
- **Shadow comparisons.** `PairedRow` carries the decision's stored segment. For a question
  with segments:
  - accuracy is also compared within each declared segment (McNemar, each at
    `alpha / k` for `k` segments), and a segment where the candidate is significantly worse
    blocks promotion;
  - with `min_segment_labeled`, each side's auto tier is selected and gated on the held-out
    half as a routing refresh would. Coverage, error rate and its bound count only the
    decisions the gate automates; the reason and the coverage line name the held-back
    segments.
  Calibration stays pooled on both sides. Questions without segments compare exactly as
  before.
- **Surfaces.** `dgate shadow compare` prints `held back: ...` per side and one line per
  segment; `--json` and `GET /v1/shadow/compare` return `segments` and each side's
  `auto.segments` / `auto.held_back`.
- Docs: GUIDE (routing tail, segments, shadow mode with a real run), STATISTICS section 7,
  REFERENCE, README.

**Measured** (PostgreSQL 16, `dgate shadow compare` over 1,600 stored synthetic pairs, every
fourth decision `digital`; primary right 75% on `apparel` and 85% on `digital`, candidate
95% and 55%; 15% budget, Platt on both sides): pooled, the candidate is +6.9% accuracy
(p=0.0008) and automates 91.9% against 85.0%, and the same rows without segments get
`promote`. Per segment it is -34.5% on `digital` (200 held-out pairs, p=4.2e-13 against
0.025), so the verdict is `keep`. With `min_segment_labeled: 50` its digital decisions are
over budget (60 of 158 above its threshold wrong), it holds them back and automates 72.1%,
less than the primary, which holds nothing back.

**Checks:** `tests/test_segment_gate.py` (17 cases; the database ones run on SQLite and
PostgreSQL 16): `gate_tier` (an over-budget segment held back, few-label segments left out
of selection, decisions without a segment never automated, too few labels to select), the
gated replay against hand counts, each side gated on its own evidence (a calibrator that
ranks a segment's errors low keeps it automated, one that does not loses it), no segments
or no eligible segment, the stored rule, the policy, a refit through the database that
records `held_back` on both sides, the per-segment blocker and its Bonferroni level, the
gated shadow tiers, and the CLI, JSON and API against stored decisions.
Locally (SQLite + PG 16, 2 workers, coverage on): 1,157 passed, 22 skipped (20 browser tests
without `DGATE_TEST_BROWSER`, two SQLite-only skips), 99% coverage. ruff, format, strict mypy
and build are clean.

**Limits:** shadow comparisons calibrate each side pooled, not with per-segment
corrections. The per-segment test has little power in small segments (Bonferroni), so a
segment that does not block is not shown to be as good. A gated replay never automates
decisions without a segment.

**Next:** the remaining "What I'd do next" item is correcting assisted labels instead of
dropping them.

## Maintenance (2027-01-01): correcting assisted labels for deference

"Correct assisted labels instead of dropping them" from "What I'd do next". Since
2026-12-28 `revealed_labels: exclude` drops every label a reviewer gave after revealing the
model's answer. That keeps the budget, but it also throws away the disagreements, which are
real evidence, and the blind-looking share of the agreements. In the simulator the gate then
automated `ticket.queue` a third as much as with blind reviewers.

**What changed**

- **`revealed_labels: correct`** (module `assisted_labels`). It assumes a reviewer who revealed
  the answer defers to it with probability `d` and otherwise answers as a blind one would. It
  keeps every assisted disagreement, and keeps each assisted agreement with probability
  `(1 - d)(1 - e) / (d + (1 - d)(1 - e))`, where `e` is the blind error rate at that
  confidence (an isotonic fit on raw confidence over every label that isn't assisted). What
  is kept is distributed like blind labels. `d = 1 - O / X` compares the observed
  disagreements with those the blind fit predicts on the same decisions. The correction uses
  a one-sided 95% upper bound on `d` (Clopper-Pearson on `O`), so with little evidence it
  keeps little. With no disagreements it keeps nothing, and with fewer than 50 other labels
  it leaves every assisted label out.
- **Stable sampling.** `LabeledRow` now carries the decision id. Kept agreements are chosen by
  a hash of it, so refits, selections and drift checks over the same labels keep the same
  ones, whatever the order. The drift monitor makes one estimate over both windows.
- **Everywhere `exclude` applies:** threshold selection (auto and verify), answer sets, the
  worker's refits and the drift monitor. Internally `exclude_revealed: bool` became
  `revealed_labels`. Requests still take `exclude_revealed`, and `revealed_labels` too; both
  together, contradicting, is a 422. The CLI takes `--correct-revealed` (with
  `--exclude-revealed`: exit 2) on `calibrators refit`, `thresholds select`,
  `conformal fit` and `simulate run`.
- **Reports:** `deference` (assisted labels read, disagreements observed and expected, the
  estimate, the bound used and how many were kept) on threshold and conformal bases, refit
  results and the stored fit's `evaluation`. The CLI prints it on one line. A corrected fit's
  inputs record `revealed_labels: correct`, so it is never `unchanged` against a fit that
  used or excluded the labels. Unset and `exclude` behave exactly as before: stored inputs,
  rule reasons and fingerprints are unchanged, and the committed seed-7 report regenerates
  byte for byte (checked).
- A new CI step runs a small simulation with `--correct-revealed` and checks every refit's
  stored estimate.
- Docs: a GUIDE section with real output and the simulation table, STATISTICS section 11,
  REFERENCE, README (the item is done; two narrower ones replace it), the example routing file.

**Measured** (simulator, seeds 1, 2, 3 and 7, 200 decisions per day, reviewers reveal the
answer on half of the human items, steady phase pooled, true error from the ground truth).
`ticket.queue`, 5% budget:

- reviewers who then take the answer 80% of the time: `correct` automated 32.4% at
  115/3626 = 3.2% true error, within 5% on every seed. `exclude`: 21.7% at 3.2%. Counted:
  43.8% at 6.2%.
- 40% of the time: `correct` 51.3% at 219/5751 = 3.8%, within 5% on every seed (3.6% to
  4.1%). `exclude`: 21.7% at 3.2% (the same run as at 80%, since it never reads those
  labels). Counted: 71.7% at 5.4%, above 5% on seeds 1 and 3.

The stored estimates were 75% to 86% deference for the 80% reviewers and 15% to 61% for the
40% ones. They are noisy and drift upward after the simulated drift. On seed 1 at 80%,
`correct` automated 2.0% against 2.2% for `exclude`. `refund.eligible` erred 4.9% to 5.0%
in every case, with a calibrated ECE of 0.004 to 0.011 (`exclude`: 0.006 to 0.009). On the
21-day ticket history, `thresholds select --raw --correct-revealed` kept 200 of 2,099
assisted labels: all 29 disagreements, where blind reviewers would have given 224.6. That
moved the automated share only from 65.3% to 66.2%.

**Checks:** `tests/test_deference.py` (30 cases; the database ones run on SQLite and
PostgreSQL 16). It checks the estimate on data with a known deference rate, that the kept
labels err at least like blind ones, and the edge cases: no deference, full deference, few
assisted labels, too few reference labels and no assisted labels. It also checks stable and
order-free sampling (with and without ids), that a larger bound keeps a subset, the stored
dict, and the setting's resolution. Then the decision id on stored rows, selection, refits
(calibrated value, evaluation, `unchanged` inputs, the skipped reason), the worker, the
policy and its fingerprint, the routing refresh, the drift monitor, the API (including the
422s), the CLI and `simulate`. `tests/test_assisted_labels.py` moved to the new signature.
Locally (SQLite + PG 16, 2 workers, coverage on): 1,187 passed, 22 skipped (20 browser tests
without `DGATE_TEST_BROWSER`, two SQLite-only skips), 99% coverage. ruff, format, strict mypy
and build are clean; I ran the new CI step locally too.
