# decision-gate guide

A walkthrough of every part of decision-gate, in the order a decision flows through it:
outcomes arrive, calibration is measured and fitted, thresholds are chosen, decisions are
routed and reviewed, drift is watched, candidates are compared in shadow, and the simulator
shows what all of it does to the true error rate. Commands and output are from real runs,
recorded on the day each part was built (see [PROGRESS.md](PROGRESS.md)).

For the endpoint list and every setting, see [REFERENCE.md](REFERENCE.md). For the
statistics behind each step, see [STATISTICS.md](STATISTICS.md).

## Contents

- [Outcomes](#outcomes)
  - [Kafka](#kafka)
  - [Label delay](#label-delay)
- [Calibration metrics](#calibration-metrics)
- [Calibrators and the refit job](#calibrators-and-the-refit-job)
- [Thresholds and conformal sets](#thresholds-and-conformal-sets)
- [Routing tiers](#routing-tiers)
  - [Segments](#segments)
- [Review queue](#review-queue)
  - [The reviewer page](#the-reviewer-page)
  - [Leaving assisted labels out](#leaving-assisted-labels-out)
  - [Correcting assisted labels for deference](#correcting-assisted-labels-for-deference)
  - [Reviewer identity](#reviewer-identity)
- [Drift monitoring](#drift-monitoring)
- [Shadow mode](#shadow-mode)
- [Simulator](#simulator)
- [Observability and resilience](#observability-and-resilience)
- [Maintenance worker](#maintenance-worker)
- [Reliability diagrams](#reliability-diagrams)

## Outcomes

The ground truth usually arrives later, from another system. Record it once per decision;
decision-gate scores it with the question's own rule (`correct`). Sending the same outcome
again is a harmless `200`; sending a *different* one is a `409`, because silently
rewriting a label would rewrite the history calibration is fitted on:

```console
$ curl -s -X POST localhost:8080/v1/outcomes -H 'content-type: application/json' \
    -d '{"decision_id": "ad9d1aff-f579-47b8-9b1b-0baf3497505d", "outcome": false, "source": "refund-desk"}'
{"decision_id":"ad9d1aff-f579-47b8-9b1b-0baf3497505d","outcome":false,"correct":false,
 "source":"refund-desk","observed_at":"2026-10-31T10:00:51.053205Z",
 "recorded_at":"2026-10-31T10:00:51.055387Z"}
```

For backfills, `POST /v1/outcomes/batch` takes up to 1,000 outcomes and reports each one
(`created`, `duplicate`, `conflict`, `unknown_decision` or `invalid`). Outcome events in a
file go through the same path with the CLI, which is safe to re-run:

```console
$ uv run dgate outcomes ingest outcomes.jsonl --dead-letter rejected.jsonl
line 4: invalid: ticket.queue@v1: answer must be one of ['billing', 'technical', 'account', 'shipping', 'other']
created 3, duplicate 0, rejected 1
  invalid: 1
$ uv run dgate outcomes ingest outcomes.jsonl
line 4: invalid: ticket.queue@v1: answer must be one of ['billing', 'technical', 'account', 'shipping', 'other']
created 0, duplicate 3, rejected 1
  invalid: 1
```

Each line is `{"decision_id", "outcome", "source"?, "observed_at"?}`. `GET
/v1/outcomes/stats` then shows label coverage and how raw confidence compares with raw
accuracy, per question version (this is what the calibrators will fix):

```console
$ curl -s localhost:8080/v1/outcomes/stats | jq '.questions[1]'
{
  "question": "ticket.queue",
  "question_version": 1,
  "decisions": 4,
  "labeled": 3,
  "label_rate": 0.75,
  "accuracy": 0.6666666666666666,
  "mean_confidence": 0.7819558140025135,
  "confidence_gap": 0.11528914733584683
}
```

### Kafka

With the optional extra (`uv sync --extra kafka`, or `pip install 'decision-gate[kafka]'`),
`dgate outcomes consume` reads outcome events from a topic. Offsets are committed manually,
one record at a time and only after it is handled, so delivery is at-least-once and
idempotent recording makes redeliveries harmless. Events that can never succeed as sent
(malformed, unknown decision, invalid or conflicting label) are published to a dead-letter
topic with `dgate-reason`, `dgate-detail` and `dgate-origin` headers, then committed, so
one bad event cannot block a partition. Anything else (say, the database is down) stops
the consumer without committing, and the event is redelivered on restart.

### Label delay

Outcomes rarely arrive at once. A reviewer answers in minutes; a chargeback, a reopened
ticket or a customer reply can take days. So the labels a recent decision already has are
only the fast ones, and if fast and slow labels disagree (wrong answers reported quickly,
right ones only confirmed by a later audit, or the other way round), selecting a threshold
on recent decisions measures the label pipeline, not the model.

`dgate outcomes delay` (or `GET /v1/outcomes/delay?question=...`) measures both. It reads
every decision of the question version from the last `--lookback-days` (28) and treats
decisions older than `--settle-hours` (168) as *settled*, their labels complete:

- **age cohorts**: the label rate and error rate by decision age, so you can see where the
  label rate stops rising;
- **delay quantiles**, overall and per outcome `source` (delay is `observed_at` minus the
  decision time), and a **suggested `label_maturity_hours`**: the delay within which
  `--coverage` (95%) of each source's settled labels arrived, the slowest source deciding.
  Reviews can outnumber a slow outcome feed many times over, and that slow feed is often
  the only one labelling the automated decisions an auto threshold is selected on;
- a **late-label test**: are labels arriving after `--split-hours` (default: the median
  delay) more or less often wrong than earlier ones *at the same score*? Fast and slow
  labels usually come from different tiers (reviewers see the low-confidence decisions),
  so a plain comparison mostly measures the score difference. A Cochran-Mantel-Haenszel
  test within confidence strata asks the question that matters; the
  [statistics page](STATISTICS.md#9-label-delay) has the details.

The command exits `3` when the test finds that late labels differ, so a cron job can flag
it. Real output against a simulation database (`dgate simulate run --drift-days 0`, kept
with `--database-url`; the simulated days end on 2026-02-09, hence `--at`):

```console
$ uv run dgate outcomes delay ticket.queue --at 2026-02-09T00:00:00 --lookback-days 35 \
    --bucket-hours 72 --split-hours 24
ticket.queue@v1: 7000 decisions in the last 35.0d, 5264 labeled; 5600 settled (older than 7.0d), 4588 of them labeled
delay (settled labels): p50 1.9h, p90 3.3h, p95 3.5h, p99 3.0d, max 3.0d
  source review         4478 labels  delay p50   1.9h, p95   3.4h  error rate 11.2%
  source simulator       110 labels  delay p50   3.0d, p95   3.0d  error rate 6.4%
age            decisions  labeled  label rate  error rate
  0m-3.0d            600      292       48.7%       19.5%  (settling)
  3.0d-6.0d          600      281       46.8%       16.0%  (settling)
  6.0d-9.0d          600      210       35.0%       14.3%  (settling)
  9.0d-12.0d         600      166       27.7%       28.9%
  12.0d-15.0d        600      315       52.5%       15.2%
  15.0d-18.0d        600      600      100.0%       10.0%
  ...
early labels (<= 24.0h): 502/4478 wrong (11.2%); late: 7/110 wrong (6.4%)
late-label test: no evidence that labels arriving after 24.0h differ from earlier ones at the same score (odds ratio 1.41, p = 0.527 over 9 confidence strata)
suggested label_maturity_hours: 72
95% of settled labels from each source arrive within 72h; late labels look like early ones at the same score, so recent decisions' early labels are a fair sample and a maturity is optional
```

Read it this way: reviewed decisions are labeled within hours and the simulator's delayed
outcomes after three days, so a maturity of 72 hours waits for both. Early labels look
much worse than late ones (11.2% against 6.4% wrong), but that is the score difference
between the tiers: at the same score the test finds no difference, so recent early labels
are a fair sample and a maturity is optional here. (Decisions older than 14 days are from
the history phase, when every decision went to a person and was reviewed.)

When the test does find a difference, set the suggestion on the question's routing policy:

```yaml
questions:
  refund.eligible:
    label_maturity_hours: 72   # select and refit only on decisions at least 72 hours old
```

Threshold selection, verify thresholds and conformal sets then read only decisions made
at least that long before the refresh, and the worker's refit uses the same cutoff (for
a refit by hand, `dgate calibrators refit --label-maturity-hours 72` or
`"label_maturity_hours": 72` in `POST /v1/calibrators/refit`). The cost is
fresh data: the newest decisions wait before they count. Drift checks still read the
current window, since their auto-error signal relies on the verify sample's reviews,
which arrive within hours.

## Calibration metrics

Once outcomes arrive, `GET /v1/calibration/metrics` and `dgate calibration report` measure
how far the raw confidence is from the real accuracy, per question version. Every metric
is computed on the pair every question kind reduces to: the confidence the backend gave
its answer, and whether the answer was right.

| Metric | What it tells you |
| --- | --- |
| Reliability bins | Mean confidence against accuracy in each confidence bin: the reliability diagram. `uniform` bins (equal width, right-closed, empty bins kept so models line up) or `quantile` bins (equal count). |
| ECE | Sample-weighted mean of `\|accuracy - confidence\|` over the bins. `bootstrap=N` adds a seeded 95% percentile-bootstrap interval. |
| MCE | The worst bin's gap. |
| Brier score, log loss | Binning-free scores of the same pairs. Log loss punishes confident mistakes hardest. |
| Multi-class Brier and log loss | For predicate and choice decisions with a full `probabilities` distribution, scored against the true label. |

Split by `backend` and/or `model_version` to compare models or prompt versions. Below,
the fake backend answered 1,000 synthetic inputs per question as `m1` (overconfident,
`overconfidence=2.0`) and again as `m2` (calibrated, `1.0`), with outcomes from the fake's
own ground truth recorded through the API:

```console
$ uv run dgate calibration report --by model_version --bootstrap 200
question                     model_version       n    acc   conf    ECE       ECE 95%    MCE  Brier logloss
refund.eligible@v1           m1               1000  0.754  0.850  0.098   0.079-0.129  0.175  0.178   0.569
refund.eligible@v1           m2               1000  0.754  0.752  0.010   0.009-0.040  0.016  0.166   0.498
ticket.handling_minutes@v1   m1               1000  0.754  0.829  0.075   0.056-0.103  0.105  0.168   0.521
ticket.handling_minutes@v1   m2               1000  0.754  0.735  0.022   0.017-0.052  0.050  0.162   0.485
ticket.queue@v1              m1               1000  0.585  0.787  0.210   0.187-0.240  0.332  0.252   0.826
ticket.queue@v1              m2               1000  0.585  0.597  0.032   0.025-0.068  0.068  0.198   0.575
```

Same answers, same accuracy; only the stated confidence differs, and every score sees it.
The calibrated model's interval sits above its point estimate because binned ECE is
biased upwards on finite samples (even a perfectly calibrated model shows a gap in each
bin), and resampling adds the same bias again. Read the interval as "how noisy is this",
not as a confidence interval for the true calibration error.

`--show-bins` prints each reliability table (empty bins trimmed here):

```console
$ uv run dgate calibration report --question refund.eligible --by model_version --show-bins
...
refund.eligible@v1 m1: reliability (uniform bins)
  bin                n   conf    acc     gap  accuracy
  0.50-0.60         96  0.550  0.562  -0.012  ###########
  0.60-0.70        109  0.652  0.550  +0.101  ###########
  0.70-0.80        127  0.756  0.685  +0.071  ##############
  0.80-0.90        160  0.857  0.681  +0.175  ##############
  0.90-1.00        508  0.970  0.874  +0.096  #################
```

The endpoint returns the same metrics as JSON, with every bin. Without `group_by`, a
report covers every backend and model version of the question (both `m1` and `m2` here):

```console
$ curl -s 'localhost:8080/v1/calibration/metrics?question=ticket.queue&bins=2' | jq '.reports[0] | del(.bins)'
{
  "question": "ticket.queue",
  "question_version": 1,
  "backend": null,
  "model_version": null,
  "count": 2000,
  "accuracy": 0.585,
  "mean_confidence": 0.692359296785496,
  "overconfidence": 0.10735929678549605,
  "ece": 0.10735929678549704,
  "ece_interval": null,
  "mce": 0.14741396512146432,
  "brier": 0.2251036955756147,
  "log_loss": 0.7002494720984769,
  "multiclass_brier": 0.5926296194695184,
  "multiclass_log_loss": 1.2755616319632312
}
```

Parameters: `question`, `version`, `group_by` (repeatable: `backend`, `model_version`),
`bins` (1-100, default 10), `strategy` (`uniform` or `quantile`), `since`/`until` (decision
time), `bootstrap` (0-1000 resamples) and `min_count` (skip smaller groups). The CLI takes
the same options (`--by`, `--bins`, `--strategy`, `--since`, `--until`, `--bootstrap`,
`--min-count`, `--json`). Metrics are plain numpy, implemented from scratch and tested
against hand-worked fixtures in [tests/test_metrics.py](../tests/test_metrics.py).

## Calibrators and the refit job

Metrics say how wrong the raw confidence is; calibrators fix it. Three are implemented
from scratch in [calibrators.py](../src/decision_gate/calibrators.py) (numpy only):

| Method | Fits | Use it when |
| --- | --- | --- |
| `platt` | `p = sigmoid(a * logit(c) + b)` by Newton's method, with Platt's smoothed targets so separable or one-class data still give finite parameters | Little data, or a distortion that is a stretch and shift in log-odds. Works for every question kind. |
| `isotonic` | The best non-decreasing step function (pool-adjacent-violators), interpolated linearly, kept within [0.001, 0.999] | Plenty of data and an irregular distortion. `auto` only tries it with 200+ training decisions. |
| `temperature` | One temperature `T` for the full distribution, `p_i ∝ p_i^(1/T)`, by golden-section search on `1/T` (the log loss is convex there) | Predicate and choice questions with a `probabilities` distribution. Never changes which answer ranks first. |

The refit job (`POST /v1/calibrators/refit`, `dgate calibrators refit`) works per question
version:

1. load the labeled decisions, oldest first, and hold out the newest 30% (`holdout`). A
   chronological split asks the question that matters: does a calibrator fitted on the
   past help on decisions it has never seen?
2. fit every candidate method on the older part (`method=auto`, or name one);
3. score the raw confidences, each candidate and the currently active calibrator on the
   held-out part, and keep the candidate with the lowest held-out log loss;
4. store it as the next version in the registry. It becomes `active` only if it beats
   both the raw confidences and the active calibrator on the same held-out decisions;
   otherwise it is stored as `rejected` with the reason (or `candidate` with
   `activate=false`). Fewer than `min_count` labels (default 100) stores nothing.

Every fit also stores a **paired comparison** with the incumbent (the active calibrator,
or the raw confidences when none is active) in `evaluation.comparison`: the mean
per-decision improvement in held-out log loss, its standard error, and the Brier
improvement. Two opt-in options make promotion stricter, to avoid replacing a calibrator
for a gain that is noise:

- `min_improvement`: the improvement must exceed this many nats per decision;
- `improvement_confidence` (e.g. 0.95): the one-sided lower confidence bound of the
  improvement must exceed `min_improvement`, not just the mean.

Both are waived when the active calibrator no longer beats the raw confidences on the
held-out decisions. They are off by default: in the seed-7 simulation the paired test kept
a calibrator whose auto tier then erred more, because log loss is a global measure and
routing depends on the scores near the threshold
([STATISTICS.md, section 3](STATISTICS.md#3-calibrators-and-honest-evaluation)).

The stored calibrator is the one fitted on the training split, so its recorded held-out
numbers describe exactly the model that runs. A partial unique index allows only one
active calibrator per question version, and `POST /v1/calibrators/{id}/activate` rolls
back to any earlier fit.

Each fit records what it was computed from (`evaluation.inputs`): a SHA-256 over the
labeled decisions it read, the options that change the result (`method`, `holdout`,
`activate`, `min_improvement`, `improvement_confidence`) and the calibrator it was compared
with. Fitting is deterministic, so a refit whose newest fit already used those inputs, while
that incumbent (or the fit itself) is still active, could only store a copy: it stores
nothing and reports `unchanged`. New labels, other options or a different active
calibrator refit as usual, and `force` (`--force`) refits anyway. This also keeps a
rollback in place: after you re-activate an older calibrator, the worker does not fit and
activate the same replacement again until new labels arrive. From the end-to-end stack,
after the worker had fitted v1 on 600 labels:

```console
$ uv run dgate calibrators refit refund.eligible
refund.eligible@v1           unchanged  n=600    v1 (active) was fitted on these 600 labeled decisions with the same options and active calibrator; nothing new to fit
```

With the same fake setup as above (1,000 labeled decisions per question from an
overconfident fake, `overconfidence=2.0`, recorded through the API into PostgreSQL):

```console
$ uv run dgate calibrators refit --all
refund.eligible@v1           activated  n=1000   temperature held-out log loss 0.4952 beats raw 0.5502  [v1 eba83f41-2b10-444c-bc04-15628886680d]
ticket.handling_minutes@v1   activated  n=1000   platt held-out log loss 0.4466 beats raw 0.4476  [v1 c0c9562b-0f8d-4ac5-8a14-586976069e71]
ticket.queue@v1              activated  n=1000   temperature held-out log loss 0.5667 beats raw 0.8228  [v1 dd6b5a54-d2cc-438a-9e32-5e603883daa2]
$ uv run dgate calibrators refit refund.eligible --method isotonic
refund.eligible@v1           rejected   n=1000   isotonic held-out log loss 0.5144 does not beat active v1 (temperature) 0.4952  [v2 3298abd8-02b7-43e0-a262-c75815593c3e]
$ uv run dgate calibrators list
question                      ver method       status      train holdout   raw LL   cal LL  cal ECE  id
refund.eligible@v1              2 isotonic     rejected      700     300   0.5502   0.5144    0.056  3298abd8-02b7-43e0-a262-c75815593c3e
refund.eligible@v1              1 temperature  active        700     300   0.5502   0.4952    0.023  eba83f41-2b10-444c-bc04-15628886680d
ticket.handling_minutes@v1      1 platt        active        700     300   0.4476   0.4466    0.041  c0c9562b-0f8d-4ac5-8a14-586976069e71
ticket.queue@v1                 1 temperature  active        700     300   0.8228   0.5667    0.043  dd6b5a54-d2cc-438a-9e32-5e603883daa2
```

The fitted temperature for `ticket.queue` is 2.15, close to the fake's built-in
overconfidence of 2 (for the fake's distributions, overconfidence `k` in log-odds is
exactly temperature `k`). Held-out ECE drops from 0.225 to 0.043. The score question shows
the honest flip side: on these 300 held-out decisions Platt scaling barely beats the raw
scores (0.4466 against 0.4476) and is still promoted, because the default rule is
"strictly better". With `--min-improvement 0.005` the fit, about 0.001 nats better, would
have been rejected and routing would have stayed on the raw scores.

Here is the paired test against an active calibrator, on a smaller database: 300 labeled
`refund.eligible` decisions from the same overconfident fake (90 held out), with a
hand-made active Platt calibrator of slope 0.6 that already removes most of the
overconfidence. The new fit is better by 0.0127 nats per decision, which 90 decisions
cannot tell apart from noise; without the test it is activated:

```console
$ uv run dgate calibrators refit refund.eligible --method platt --improvement-confidence 0.95
refund.eligible@v1           rejected   n=300    platt held-out log loss 0.5272 improves on active v1 (platt) 0.5399 by 0.0127, but its 95% lower bound -0.0091 does not clear the minimum improvement 0  [v2 d1155ecf-7b62-4431-b593-194f74d44ff8]
$ uv run dgate calibrators refit refund.eligible --method platt
refund.eligible@v1           activated  n=300    platt held-out log loss 0.5272 beats raw 0.6297, active v1 0.5399  [v3 43e21d85-8818-4617-8621-c5d61cd432f1]
```

`dgate fake-calibrate` runs the same comparison without a database, on fresh fake
decisions (5,000 per question, 30% held out):

```console
$ uv run dgate fake-calibrate -q examples/questions.yaml
question                         method           ECE   Brier  logloss  parameters
refund.eligible@v1               raw            0.087   0.170   0.5379
                                 platt          0.027   0.161   0.4849  a=0.439 b=0.102
                                 isotonic       0.024   0.161   0.4879  145 knots
                                 temperature    0.022   0.161   0.4849  temperature=2.113
ticket.queue@v1                  raw            0.185   0.230   0.7556
                                 platt          0.026   0.187   0.5509  a=0.480 b=-0.606
                                 isotonic       0.036   0.188   0.5537  152 knots
                                 temperature    0.025   0.187   0.5508  temperature=1.974
ticket.handling_minutes@v1       raw            0.114   0.191   0.6174
                                 platt          0.026   0.176   0.5241  a=0.503 b=0.049
                                 isotonic       0.033   0.177   0.5335  212 knots
```

Refit options: `question`, `version` (default: latest in the catalog), `method` (`auto`,
`platt`, `isotonic`, `temperature`), `holdout` (fraction, default 0.3), `min_count`
(default 100), `since`/`until` (decision time), `activate` (default true),
`min_improvement` (nats, default 0), `improvement_confidence` (default none; `0` turns
it off on the CLI), `label_maturity_hours`, `promote_on` (`log_loss` or `routing`, see
below) and `force` (default false). The CLI adds
`--all` to refit every question version that has labels, which is what a scheduled job
runs. Hand-worked fixtures, optimality checks and recovery of known distortions are in
[tests/test_calibrators.py](../tests/test_calibrators.py). `/v1/decide` applies the active calibrator
through the [routing tiers](#routing-tiers).

### Promotion on the routing tail

Held-out log loss judges a calibrator on every score, but the auto tier only depends on
the scores around its threshold. With `calibrator_promotion: routing` in a question's
routing policy (the worker and the simulator read it), or `--promote-on routing`
(`"promote_on": "routing"` in the API), a refit also replays the policy's threshold
selection for the new fit and for the active calibrator:

1. each one selects its auto threshold with the policy's own test (budget, confidence,
   bound, `min_labeled`, `min_accepted`) on the labeled decisions routing would let it
   use, up to the newer half of the held-out split. A calibrator that can reorder
   decisions (isotonic, or temperature over three or more labels) cannot select on its
   own training decisions, so a fresh isotonic fit has only the older half of the
   held-out split, while one fitted weeks ago also has everything since then;
2. both thresholds are applied to the newer half of the held-out split, and each
   decision there counts 1 if it is automated and right, `1 - 1/budget` if it is
   automated and wrong, and 0 if a person gets it. The mean is the **net coverage**,
   `coverage * (1 - error_rate / budget)`: automating at exactly the budget is worth
   nothing, erring above it costs;
3. the paired difference decides only when it is clear at the policy's `confidence`: a
   one-sided lower bound above zero promotes the new fit (it must still beat the raw
   scores on log loss), an upper bound below zero rejects it. Otherwise, and whenever
   both tiers make the same decisions (always the case for two strictly increasing
   calibrators, such as Platt with a positive slope), the usual log-loss rule decides and
   the reason says what the tail found.

With no active calibrator the new fit is compared with the raw scores, or, when the
policy has `require_calibrator: true` (the default), with a tier that automates nothing.
Every such fit stores the replay in `evaluation.routing_tail` (each side's threshold, how
many decisions it was selected on, coverage, errors and net coverage, and the bounds).

When the policy also gates [segments](#segments) (`min_segment_labeled`) and the decisions
have them, the replay gates them the way the next routing refresh would: each side selects
only on segments with enough labels in its own selection window, and a measured decision
counts as automated only if that window's evidence lets its segment be automated. Each side
lists the segments it held back (`held_back`), and the reason says so (`..., held back:
free`). Without the gate a calibrator could be credited or blamed for decisions in a
segment the router would send to `verify` anyway. Decisions without a segment are never
automated by a gated replay; run `dgate segments backfill` first on a question that
declared segments late.

On 3,000 labeled `ticket.queue` decisions from the overconfident fake, with a 20% budget
(`max_error_rate: 0.20` for `ticket.queue` in `loose.yaml`), isotonic regression loses on
log loss but gives the clearly better auto tier: the active temperature scaler's
threshold automates 40.4% of the newest 450 decisions at 15.9% wrong, close to the
budget, while the isotonic one automates 34.9% at 10.8%:

```console
$ uv run dgate calibrators refit ticket.queue
ticket.queue@v1              activated  n=3000   temperature held-out log loss 0.5461 beats raw 0.7285  [v1 80744c93-49fb-492f-8c3f-4e0307f3872b]
$ uv run dgate calibrators refit ticket.queue --method isotonic
ticket.queue@v1              rejected   n=3000   isotonic held-out log loss 0.5522 does not beat active v1 (temperature) 0.5461  [v2 35553a08-3e5f-49c6-9e01-64efa52f145d]
$ uv run dgate calibrators refit ticket.queue --method isotonic --promote-on routing -r loose.yaml
ticket.queue@v1              activated  n=3000   isotonic beats raw on held-out log loss (0.5522 < 0.7285) and routes better than active v1: net coverage 16.0% vs active v1 8.2%, 95% bounds +0.026..+0.130 (isotonic auto >= 0.6909: 34.9% automated, 10.8% wrong (17/157); active v1 auto >= 0.6618: 40.4% automated, 15.9% wrong (29/182))  [v3 2c0cc1a0-2c29-41e9-bb4c-08d7cabc49fd]
```

It is opt-in, and the bar is high on purpose. Each error costs `1/budget` decisions (20
at 5%), so a few hundred labeled decisions measure net coverage with a wide interval,
and once routing is live the labeled decisions are not a random sample of the traffic
(automated decisions are labeled only through delayed outcomes and the verify sample).
What it did in the simulator is in
[STATISTICS.md, section 3](STATISTICS.md#3-calibrators-and-honest-evaluation).

## Thresholds and conformal sets

A calibrated probability says how often a decision like this one is right. The routing
question is different: *from which score up can decisions be automated, so that the
automated ones are right at least 95% of the time, and how sure are we of that?*

**Threshold selection** (`POST /v1/thresholds/select`, `dgate thresholds select`) answers
it with a statistical guarantee, implemented from scratch in
[bounds.py](../src/decision_gate/bounds.py) and [thresholds.py](../src/decision_gate/thresholds.py):

- A decision is accepted when its score is at least the threshold. For each candidate
  threshold, `k` of the `n` accepted decisions were correct, and a one-sided lower
  confidence bound on that proportion is computed: **Clopper-Pearson** (exact, from the
  beta quantile, never below its nominal coverage) by default, or **Wilson** (closed form,
  tighter, but its coverage dips below nominal for some proportions, which a test
  demonstrates).
- Picking "the lowest threshold whose bound clears the target" after looking at all of
  them would be cherry-picking. Candidates are instead tested as a **fixed sequence**, from
  the highest threshold down, and the search stops at the first one whose bound misses
  the target. The order depends only on the scores, never on the labels, so the
  family-wise error stays at `1 - confidence` with no multiplicity correction.
- The guarantee: if the labeled decisions are representative (i.i.d.) of the traffic the
  threshold will run on, then with probability at least `confidence` the automated
  decisions have precision at least `target_precision`. Drift breaks that assumption;
  detecting it is the job of [drift monitoring](#drift-monitoring).
- `min_accepted` (default 100) is the smallest group a candidate may accept. It also sets
  where the sequence starts: starting on 30 decisions, a single error (29/30, bound 0.85)
  would end the search with nothing selected.

**Conformal prediction sets** (`POST /v1/conformal/fit`, `dgate conformal fit`,
[conformal.py](../src/decision_gate/conformal.py)) cover the other case: instead of one answer,
return a set of labels that contains the true one with probability at least `1 - alpha`,
however miscalibrated the model is. The quantile is the `ceil((n + 1)(1 - alpha))`-th
smallest nonconformity score of `n` calibration decisions (too few decisions gives an
infinite quantile: every label is in every set, and the response says so).

| Score | Nonconformity of label `y` | Behaviour |
| --- | --- | --- |
| `lac` (default) | `1 - p(y)` | Smallest sets on average. Can be empty when the model is unsure of everything, which routing treats as "send to a human". |
| `aps` | `p(y)` plus the mass of every more probable label | Sets adapt to difficulty and always include the top label. Larger on average, and of little use for two-label (predicate) questions, where it tends to return both labels. |

A singleton set is a confident answer; a larger set narrows down what a reviewer has to
consider. Both feed the [routing policy](#routing-tiers).

Both analyses score decisions with the **active calibrator** (`use_calibrator`, default
true) and skip the decisions it was trained on, since a score function evaluated on its
own training data looks better than it is. The remaining decisions are split by time: the
older 70% select the threshold (or calibrate the quantile) and the newest 30% (`holdout`)
check what it actually achieves. Only temperature scaling changes the distributions that
conformal sets use; Platt and isotonic recalibrate just the decided answer.

Real output, from 3,000 labeled decisions per question from the overconfident fake
(`overconfidence=2.0`), recorded through the API into PostgreSQL 16, after
`dgate calibrators refit --all` activated temperature scaling (`refund.eligible`,
`ticket.queue`) and Platt scaling (`ticket.handling_minutes`):

```console
$ uv run dgate thresholds select refund.eligible --target-precision 0.9 --curve 6
refund.eligible@v1: 3000 labeled, scores from calibrator v1 (temperature); 630 used, 270 held out, 2100 skipped (calibrator training data)
accept score >= 0.8668: 24.4% of decisions, precision 0.9481 (146/154), 95% lower bound 0.9082 >= target 0.9000; the next candidate 0.8613 failed
held out: 63/270 accepted (23.3%), precision 0.9048
 threshold  accepted  coverage  precision    bound
    0.9049       100     15.9%     0.9800   0.9384
    0.8668       154     24.4%     0.9481   0.9082  <- selected
    0.8613       159     25.2%     0.9371   0.8957
    0.8189       207     32.9%     0.9179   0.8794
    0.7391       314     49.8%     0.8599   0.8235
    0.6655       416     66.0%     0.8221   0.7884
    0.5898       523     83.0%     0.7801   0.7482
    0.5024       630    100.0%     0.7556   0.7257
$ uv run dgate thresholds select ticket.queue --target-precision 0.9
ticket.queue@v1: 3000 labeled, scores from calibrator v1 (temperature); 630 used, 270 held out, 2100 skipped (calibrator training data)
even the highest threshold 0.8678 has a 95% lower bound of 0.8482 on precision (91/100), below the target 0.9000
$ uv run dgate thresholds select ticket.queue --target-precision 0.9 --raw
ticket.queue@v1: 3000 labeled, scores from raw; 2100 used, 900 held out
accept score >= 0.9916: 19.2% of decisions, precision 0.9330 (376/403), 95% lower bound 0.9088 >= target 0.9000; the next candidate 0.9907 failed
held out: 169/900 accepted (18.8%), precision 0.9290
$ uv run dgate conformal fit refund.eligible --alpha 0.1
refund.eligible@v1: 3000 labeled, scores from calibrator v1 (temperature); 630 used, 270 held out, 2100 skipped (calibrator training data)
lac sets with quantile 0.6960 cover the true label with probability >= 90%
held out: coverage 0.904 (target 0.900), mean set size 1.43, singletons 56.7% (accuracy 0.830), empty 0.0%; sizes 1:153 2:117
$ uv run dgate conformal fit ticket.queue --alpha 0.1
ticket.queue@v1: 3000 labeled, scores from calibrator v1 (temperature); 630 used, 270 held out, 2100 skipped (calibrator training data)
lac sets with quantile 0.8914 cover the true label with probability >= 90%
held out: coverage 0.859 (target 0.900), mean set size 2.78, singletons 55.6% (accuracy 0.747), empty 0.0%; sizes 1:150 5:120
```

What this shows, warts included:

- For `refund.eligible` the calibrated scores now read as probabilities: automate at 0.87
  rather than at a raw 0.99-something. On the held-out decisions the threshold automated
  23% of traffic at precision 0.905, just above the 0.9 target.
- For `ticket.queue`, skipping the calibrator's 2,100 training decisions leaves 630 to
  select on, too few to prove 90% precision; on raw scores, with all 2,100 older
  decisions, the same target is met at 19% automation. Excluding training data is the
  cautious choice for any calibrator, but for a strictly increasing one (Platt, or
  temperature scaling on the fake's distributions, where the other options share the
  remaining probability equally) the accepted sets are exactly those of the raw scores, so
  the exclusion costs power without buying validity. The router now reuses those decisions
  when the calibrator cannot reorder them (see [Routing tiers](#routing-tiers)); this run
  is kept as it was recorded before that change.
- The `ticket.queue` held-out coverage of 0.859 is below the 0.9 target. The guarantee is
  on average over calibration sets; with 630 calibration and 270 held-out decisions the
  standard deviation of this number is about 0.02, so this run is roughly two standard
  deviations low. The test suite checks the average over 150 synthetic runs instead
  ([tests/test_conformal.py](../tests/test_conformal.py)). Sets are size 1 or 5 because the
  fake spreads the remaining probability evenly over the other options.

`dgate fake-gate` runs the whole pipeline without a database: on 6,000 fresh fake decisions
per question, 40% fit the calibrator, 30% select and 30% check.

```console
$ uv run dgate fake-gate -q examples/questions.yaml --target-precision 0.9
refund.eligible@v1  (calibrator: temperature, target precision 0.9)
  raw         threshold 0.9664  selection: 29.4% automated, bound 0.9027  check: 32.5% automated, precision 0.9385
  calibrated  threshold 0.8341  selection: 29.4% automated, bound 0.9027  check: 32.5% automated, precision 0.9385
  lac         sets for 90% coverage: quantile 0.6842  check: coverage 0.896, mean size 1.36, singletons 63.7%
  aps         sets for 90% coverage: quantile 1.0000  check: coverage 1.000, mean size 2.00, singletons 0.0%
ticket.queue@v1  (calibrator: temperature, target precision 0.9)
  raw         threshold 0.9966  selection: 14.2% automated, bound 0.9017  check: 13.0% automated, precision 0.9487
  calibrated  threshold 0.8896  selection: 14.2% automated, bound 0.9017  check: 13.0% automated, precision 0.9487
  lac         sets for 90% coverage: quantile 0.8974  check: coverage 0.909, mean size 3.07, singletons 48.2%
  aps         sets for 90% coverage: quantile 0.9196  check: coverage 0.993, mean size 4.50, singletons 12.5%
ticket.handling_minutes@v1  (calibrator: platt, target precision 0.9)
  raw         no threshold: even the highest threshold 0.9989 has a 95% lower bound of 0.8725 on precision (93/100), below the target 0.9000
  calibrated  no threshold: even the highest threshold 0.9744 has a 95% lower bound of 0.8725 on precision (93/100), below the target 0.9000
```

Raw and calibrated rows select the same decisions because both calibrators here are
strictly increasing; calibration changes what the threshold *means*, not the ranking.

Threshold options: `question`, `version`, `target_precision` (default 0.95) or
`max_error_rate`, `confidence` (0.95), `bound` (`clopper-pearson`, `wilson`),
`min_accepted` (100), `holdout` (0.3), `since`/`until`, `use_calibrator` (true) and
`curve_points` (10). Conformal options: `question`, `version`, `alpha` (0.1), `method`
(`lac`, `aps`), `holdout`, `since`/`until` and `use_calibrator`; the response includes the
`params` needed to rebuild the predictor. These endpoints only analyse; routing rules
(below) store the thresholds and quantile that decisions are actually routed with.

## Routing tiers

Every decision gets a tier, decided before it is stored and returned with it:

| Tier | Meaning | When |
| --- | --- | --- |
| `auto` | Use the answer as is | The calibrated probability is at or above the rule's auto threshold, and the decision was not sampled |
| `verify` | A person confirms the proposed answer | At or above the verify threshold but below auto, or sampled from the automatable decisions (`verify_sample_rate`) |
| `human` | A person decides from scratch | Everything the gate cannot vouch for: no policy, not calibrated, too few labels, a stale rule, or a score below every threshold |

The policy is configuration ([examples/routing.yaml](../examples/routing.yaml)); the
thresholds are data. `POST /v1/routing/refresh` (or `dgate routing refresh`) selects them
from labeled decisions with the fixed-sequence test above and stores them as the active
**routing rule** for each question version, keeping the old ones for audit:

```yaml
defaults:
  confidence: 0.95          # confidence that the auto tier meets its error budget
  min_labeled: 200          # nothing is automated on fewer eligible labeled decisions
  min_accepted: 100         # a threshold must accept at least this many of them
  verify_sample_rate: 0.05  # 5% of automatable decisions go to verify anyway, for labels
  require_calibrator: true  # route to a human until a calibrator is active
questions:
  refund.eligible:
    max_error_rate: 0.10        # auto tier: at most 10% wrong
    verify_max_error_rate: 0.25 # looser budget for the verify threshold
    conformal_alpha: 0.10       # answer sets for the people handling the rest
```

Design choices worth calling out:

- **Fail closed, and say why.** A routing problem never fails the request: the decision
  goes to `human` with a `reason` (`refund.eligible@v1 is not calibrated yet`, `the active
  calibrator changed since the thresholds were selected`, ...).
- **A threshold is only valid on the scores it was selected on.** Each rule records the
  policy fingerprint and the calibrator it was selected under. A refit that activates a
  new calibrator, a rollback, or an edited policy makes the rule stale, and every decision
  goes to a human until the rule is refreshed. `GET /v1/routing/status` shows which
  questions are `current` and which are not.
- **Verify sampling keeps the labels honest.** If only decisions people looked at got
  labels, calibration would only ever see the hard cases. A fixed fraction of automatable
  decisions is sent to `verify`; the draw is a hash of the decision id, so it is
  reproducible and auditable.
- **Replays are stable.** The tier is stored with the decision, so an idempotent retry
  returns the original tier even if the rule changed in between.
- **Training decisions are reused when that is safe.** A strictly increasing calibrator
  (Platt with a positive slope, temperature scaling on two labels) cannot change which
  decisions a threshold accepts, so threshold selection uses its training decisions too.
  Isotonic regression, and temperature scaling over three or more labels, keep the
  exclusion. The analysis responses report both counts (`excluded_training`,
  `reused_training`).

A real run against PostgreSQL 16: 3,000 decisions per question recorded through the API
with their fake ground truth, `dgate calibrators refit --all`, then a refresh with the
example policies:

```console
$ uv run dgate routing refresh
refund.eligible@v1: auto 0.8688, verify 0.5379, answer sets yes (3000 of 3000 labeled decisions used)
  scores from calibrator v1 (temperature); auto: accept score >= 0.8688: 24.8% of decisions, precision 0.9207 (685/744), 95% lower bound 0.9025 >= target 0.9000; the next candidate 0.8645 failed; verify: accept score >= 0.5379: 93.2% of decisions, precision 0.7639 (2135/2795), 95% lower bound 0.7503 >= target 0.7500; the next candidate 0.5340 failed; answer sets: lac sets with quantile 0.6902 cover the true label with probability >= 90%
ticket.queue@v1: auto none, verify 0.6554, answer sets yes (900 of 3000 labeled decisions used)
  scores from calibrator v1 (temperature); auto: none (even the highest threshold 0.8991 has a 95% lower bound of 0.9108 on precision (96/100), below the target 0.9500); verify: accept score >= 0.6554: 39.9% of decisions, precision 0.8384 (301/359), 95% lower bound 0.8030 >= target 0.8000; the next candidate 0.6488 failed; answer sets: lac sets with quantile 0.8980 cover the true label with probability >= 90%
ticket.handling_minutes@v1: auto 0.6109, verify none, answer sets no (3000 of 3000 labeled decisions used)
  scores from calibrator v1 (platt); auto: accept score >= 0.6109: 78.5% of decisions, precision 0.8162 (1923/2356), 95% lower bound 0.8026 >= target 0.8000; the next candidate 0.6046 failed
```

A decision now carries its routing:

```console
$ curl -s -X POST localhost:8080/v1/decide -H 'content-type: application/json' \
    -d '{"question": "refund.eligible", "input": {"order_age_days": 12, "item": "headphones"}}'
{"id":"2e1fd38f-97b2-431d-bd3a-402cccb672db","question":"refund.eligible","question_version":1,
 "answer":true,"confidence":0.7618304815842805,"calibrated_confidence":0.6344386674137995,
 "tier":"verify","reason":"calibrated probability 0.6344 >= verify threshold 0.5379",
 "answer_set":[true,false],"routing_rule_id":"a3455b09-3cf0-40b4-9982-ea0458ef5bb4", ...}
```

Then 2,000 fresh decisions per question, scored against the fake's ground truth (which the
gate never saw for these):

| Question | auto | verify | human | Answer sets |
| --- | --- | --- | --- | --- |
| `refund.eligible` (budget 10%) | 21.4%, accuracy 0.953 | 70.9%, accuracy 0.712 | 7.8%, accuracy 0.542 | mean size 1.53, contain the truth 90.5% |
| `ticket.queue` (budget 5%) | none | 41.9%, accuracy 0.840 | 58.1%, accuracy 0.448 | mean size 3.01, contain the truth 91.0% |
| `ticket.handling_minutes` (budget 20%) | 73.4%, accuracy 0.793 | 3.5%, accuracy 0.843 | 23.2%, accuracy 0.603 | n/a (score question) |

Reading it honestly:

- `refund.eligible` automates a fifth of the traffic at 95% accuracy against a 90% target.
- `ticket.handling_minutes` automated at 0.793 against a 0.80 target. The guarantee is
  that, with 95% confidence, the *long-run* precision above the threshold is at least
  0.80; one sample of 1,467 decisions has a standard error of about 0.011, so this is
  0.7 standard errors low, which is unremarkable. The selection itself was tight (lower
  bound 0.8026 against 0.80).
- `ticket.queue` automates nothing: 900 eligible decisions cannot prove a 5% error rate,
  and temperature scaling over five labels may reorder decisions, so its 2,100 training
  decisions stay excluded. More labels, or a looser budget, would change that.
- The verify threshold bounds the precision of *everything at or above it*, not of the
  verify band alone: for `refund.eligible` the band itself ran at 0.712, while auto and
  verify together ran at 0.768, above the 0.75 target. A verify threshold says "worth a
  quick check", not "almost right".

Policy fields (all optional): `max_error_rate` (0.05), `confidence` (0.95), `bound`
(`clopper-pearson`), `min_labeled` (200), `min_accepted` (100), `require_calibrator`
(true), `verify_max_error_rate` (unset: no verify threshold), `verify_sample_rate` (0.05),
`conformal_alpha` (unset: no answer sets), `conformal_method` (`lac`),
`label_maturity_hours` (unset: every labeled decision counts; see
[label delay](#label-delay)), `min_segment_labeled` (unset: segments are not gated; see
[segments](#segments)), `calibrator_promotion` (unset or `log_loss`: refits
promote on held-out log loss; `routing`: on the auto tier this policy would give, see
[promotion on the routing tail](#promotion-on-the-routing-tail)) and `revealed_labels`
(unset or `use`: every label counts; `exclude`: labels from reviewers who revealed the
model's answer are left out, see [leaving assisted labels out](#leaving-assisted-labels-out);
`correct`: they are corrected for how often those reviewers defer to the model, see
[correcting assisted labels](#correcting-assisted-labels-for-deference)). `defaults` is
merged into every question's policy; a `default` policy covers questions that are not
listed (without one they always go to a human). `dgate routing check` validates a file
against the catalog and flags policies for unknown questions. A running server caches each
question's rule and calibrator for `DGATE_ROUTING_CACHE_TTL_S` seconds; a refresh, refit or
activation through the API clears the cache at once.

### Segments

One threshold meets the error budget over all of a question's traffic together. That can
hide a kind of input the model is much worse at, and it says nothing about a kind it has
never been checked on. If a field of the input tells such kinds apart, declare it:

```yaml
questions:
  - id: refund.eligible
    kind: predicate
    prompt: Is this refund request eligible under the returns policy? Answer true or false.
    segment_by:
      field: category        # a key of the input, or a dotted path such as customer.tier
      values: [apparel, electronics, home, grocery, digital]
```

The list is closed: any other value, or a missing field, is the segment `_other`, so free
text cannot create segments and a new product line is visible as "not declared". Each
decision stores its segment, so this also works with `DGATE_STORE_INPUTS=false`. Declaring
segments does three things:

- **Metrics.** `dgate calibration report --by segment` and `?group_by=segment`.
- **Calibration.** Refits get one more candidate, `segmented`: the best pooled calibrator
  plus a correction (a slope and a shift in log-odds) for each segment with at least 30
  training labels, shrunk towards no correction so that a small segment stays close to the
  rest of the traffic. `auto` picks it only if it beats the pooled calibrator on the
  held-out decisions with 95% confidence (paired); `--method segmented` skips that check,
  but the fit must still beat the active calibrator. Other segments, and decisions without
  one, get the pooled probability.
- **Routing**, if the policy sets `min_segment_labeled`. A decision that clears the auto
  threshold is then automated only if its segment is. Otherwise it goes to `verify`, where
  its answer becomes a label. A segment is held back while it has fewer eligible labeled
  decisions than `min_segment_labeled` (those are also left out of threshold selection), or
  when its decisions above the threshold are wrong more often than the budget allows, at the
  policy's confidence.

For a question that is already running, `dgate segments backfill` gives earlier decisions
their segment from the stored inputs. A real run on 35 days of simulated refund history
(`dgate simulate run -d refund --drift-days 0 --database-url ...`), with the catalog above
and a policy with a 10% budget and `min_segment_labeled: 50`:

```console
$ uv run dgate segments backfill
refund.eligible@v1: 7000 decision(s) given a segment
$ uv run dgate calibration report --by segment
question                     segment             n    acc   conf    ECE       ECE 95%    MCE  Brier logloss
refund.eligible@v1           apparel          1625  0.962  0.997  0.036             -  0.263  0.037   0.228
refund.eligible@v1           digital           437  0.831  0.972  0.141             -  0.171  0.158   0.711
refund.eligible@v1           electronics      1097  0.973  0.997  0.025             -  0.167  0.026   0.157
refund.eligible@v1           grocery           457  0.950  0.996  0.049             -  0.114  0.050   0.307
refund.eligible@v1           home              937  0.965  0.997  0.032             -  0.084  0.035   0.228
$ uv run dgate calibrators refit refund.eligible
refund.eligible@v1           rejected   n=4553   isotonic held-out log loss 0.1926 does not beat active v1 (isotonic) 0.1923  [v4 f67fd031-850e-4062-a36c-20267a3e4bb2]
$ uv run dgate routing refresh refund.eligible
refund.eligible@v1: auto 0.6667, verify 0.6667, answer sets no (1613 of 4553 labeled decisions used)
  scores from calibrator v1 (isotonic); auto: accept score >= 0.6667: 100.0% of decisions, precision 0.9479 (1529/1613), 95% lower bound 0.9379 >= target 0.9000; not automated: digital (25 of 140 above the threshold were wrong, over the 10.0% budget); verify: accept score >= 0.6667: 100.0% of decisions, precision 0.9479 (1529/1613), 95% lower bound 0.9379 >= target 0.7500
```

Digital items were wrong 18% of the time inside an auto tier that met its 10% budget. The
refit did not take the corrections: they improved held-out log loss by 0.0017 (95% lower
bound -0.0004), not clearly enough. The gate does not depend on that, and holds the segment
back anyway. The evidence per segment is in the rule's `evaluation.segments`.

Things to know before turning the gate on:

- Decisions made before the declaration have no segment until the backfill, and labels
  without a segment do not count. Until the next refresh nothing is automated, because the
  policy changed; a rule with no evidence about segments automates none of them.
- Held-back segments cost reviewer time: everything in them that cleared the threshold is
  now verified.
- A segment that is not held back has no guarantee of its own, only no evidence against it
  ([STATISTICS.md](STATISTICS.md#10-segments)).
- Drift checks that read labels (outcome mix, ECE, auto error) look only at the automated
  segments while the gate is on, because a held-back segment is labeled in full and the auto
  tier is only sampled. The score PSI still covers all traffic.
- [Promotion on the routing tail](#promotion-on-the-routing-tail) replays the gate, and
  [shadow comparisons](#shadow-mode) gate each side's auto tier and compare accuracy per
  segment.

## Review queue

Routing decides who handles a decision; the review queue is where people handle it. Every
`verify` and `human` decision gets a review item **in the same transaction as the
decision**, so nothing a person must see can be stored without its place in the queue.

```text
 decide ──► verify / human ──► review item (open, due in 60m / 4h)
                                   │ claim (lease, 15m)        ▲ lease lapses or release
                                   ▼                           │
                                claimed ───────────────────────┘
                                   │ resolve {outcome | confirm}
                                   ▼
                    resolved ──► outcome (source "review") ──► refit, refresh
 an outcome from anywhere else ──► superseded (leaves the queue)
```

- **Earliest deadline first.** `POST /v1/reviews/claim` hands out the available item with
  the earliest SLA deadline, so overdue items come first and a 60-minute verify item is
  served before a 4-hour human item that arrived at the same time. Filter by `question`
  or `tier` to build per-team queues.
- **Claims are leases.** A claim lasts `DGATE_REVIEW_CLAIM_MINUTES` (or `lease_minutes`
  per request); an item abandoned mid-review returns to the queue on its own, and the
  holder can renew by claiming again. `claims` counts how often an item changed hands.
- **No double work.** On PostgreSQL the next item is picked with `FOR UPDATE SKIP LOCKED`,
  so concurrent reviewers get different items instead of queueing on one row; every state
  change is a conditional `UPDATE`, so a lost race is a `409`, never a silent overwrite.
- **Resolving records the truth.** `POST /v1/reviews/{id}/resolve` takes the correct
  answer (`outcome`) or `confirm: true` for the backend's answer, validates it against the
  question, and writes the outcome (`source: "review"`) and the resolution in one
  transaction. Verify items are `confirmed` or `corrected`, human items `decided`; every
  item records whether the backend was right (`agreed`). Retrying the same resolution is a
  `200`; a different answer for a resolved item is a `409`, because rewriting a label would
  rewrite what calibration was fitted on.
- **Labels from elsewhere win the race.** If an outcome arrives over HTTP or Kafka first
  (a chargeback, a ticket that was actually moved), the item is `superseded` in the same
  transaction and leaves the queue.
- **The verify sample closes the loop without bias.** Review labels come mostly from the
  hard cases. The `verify_sample_rate` slice of automatable decisions is what keeps
  labels flowing for the auto band, which is why the router samples it.

`GET /v1/reviews/stats` (and `dgate reviews stats`) reports, per question version and tier:
the backlog (available, claimed, overdue, oldest waiting), SLA performance (share resolved
on time, median and p90 minutes from decision to resolution) and how often reviewers agreed
with the backend, with a 95% Wilson interval. Agreement on the verify tier is a direct,
continuously measured check of the band's real accuracy.

A real run against PostgreSQL 16, starting from an empty database: 3,000 decisions per
question through the API (all `human`, nothing is calibrated), worked off by four
concurrent scripted reviewers that answer with the fake's ground truth, then
`refit` and `routing refresh` on **labels that all came from the review queue**, then
2,000 more decisions per question and the same reviewers again:

```console
$ uv run dgate reviews stats --since 2026-11-05T10:08:30
SLA: verify 60m, human 4.0h, claims last 15m
queue                                 avail  claim  late  oldest   done  on-time  median    p90  agree
refund.eligible@v1 human                  2      0     0      0m    170   100.0%      1m     1m  59.4%
refund.eligible@v1 verify                15      0     0      0m   1358   100.0%      0m     0m  70.8%
ticket.handling_minutes@v1 human          3      0     0      0m    417   100.0%      1m     1m  53.2%
ticket.handling_minutes@v1 verify         1      0     0      0m     79   100.0%      0m     0m  87.3%
ticket.queue@v1 human                    14      0     0      0m   1179   100.0%      1m     1m  43.0%
ticket.queue@v1 verify                    6      0     0      0m    821   100.0%      0m     0m  85.1%

$ uv run dgate reviews claim --reviewer ann --question ticket.queue
b926aba6-b8a4-4939-bba7-609810548c2f  ticket.queue@v1              verify claimed by ann  due 2026-11-05 11:09Z  answer "other" (calibrated 0.776)
  answer set: ["other"]
  input: {"item": 200004}
```

What it shows, and what it does not:

- The loop closes: the 13,024 outcomes in that database all have `source: "review"`, and
  the calibrators and routing rules fitted on them are the same ones the [routing tiers](#routing-tiers) run fitted
  on labels posted directly (same thresholds: 0.8688 auto and 0.5379 verify for
  `refund.eligible`).
- Four reviewers claimed concurrently and resolved 13,024 items with no `409`, and no
  item was claimed more than once.
- Reviewer agreement separates the tiers as the thresholds intend: on `refund.eligible`
  the verify band ran at 70.8% (95% interval 68.3% to 73.1%; the routing tiers run measured the
  same band at 71.2%), the human band at 59.4%.
- The SLA columns are trivially perfect here because the reviewers are a script: the
  median human item waited about a minute, behind the verify items whose deadlines were
  earlier. The 20 decisions left at the end are the backlog.

`POST /v1/reviews/backfill` (or `dgate reviews backfill`) enqueues verify and human
decisions recorded before the queue existed; their deadlines count from the decision time,
so they arrive overdue, which is the truth about how long they waited.

### The reviewer page

`/review` is a page for the people who work the queue. It is a plain client of the API
above: three static files served by the same process, no build step, no extra state.

![The reviewer page with a claimed support ticket](images/review-page.png)

Enter a name, optionally pick a question or tier, and claim. The page shows the question, the
decision's input and the answers to choose from; recording one resolves the item. `n` claims
the next item, `1`-`9` pick an answer, `Enter` records it and `s` skips.

Some of what it does is there to protect the labels, because calibration is fitted on them:

- **The model's answer is hidden on `human` items.** These are decided from scratch, and a
  person who has seen an answer tends to agree with it. "Show it" asks the API for the
  answer, its probability and the routing reason, and the API records that this reviewer saw
  it ([blind and assisted labels](#blind-and-assisted-labels)); after recording, the page says
  what the model had said.
  `verify` items show the answer from the start, since confirming it is the task.
- **The answer set is offered first, without giving the answer away.** Answers in the
  conformal set are highlighted, in the catalog's order: the stored set is sorted by
  probability, so its own order would name the model's pick. A set with one answer *is* the
  pick, so on a `human` item it stays hidden too, and a set of every answer is not marked.
- **Nothing is preselected**, and picking is separate from recording, because a recorded
  answer can't be changed.

And some is there because several people share a queue:

- **Skipping doesn't loop.** A released item keeps its deadline, so it would be the next one
  claimed again. The page sends the items skipped since it was loaded as `exclude`; they stay
  available to everyone else, and it offers them again once nothing else is waiting.
- **The claim is visible.** The page counts the lease down and "Keep it longer" renews it
  without losing a half-written answer. After a reload it goes on with the item in hand.
- **A lost item is said.** If somebody else took the item, or its outcome arrived from
  elsewhere, the page says that the answer was not recorded, and why.

Inputs are untrusted text shown to a person, so the page builds everything from text nodes,
and its content security policy allows no inline code, no HTML strings (trusted types), no
other origins and no framing.

**What it does not do.** By default the API has no authentication, and neither does the
page: the reviewer's name is whatever was typed. Put both behind a proxy that authenticates
people, and let it name the reviewer (next section), or turn the page off with
`DGATE_REVIEW_UI_ENABLED=false`. By default hiding the model's answer is up to the page:
the answer is in the API's responses. `DGATE_REVIEW_WITHHOLD_ANSWERS=true` makes the API
withhold it (next section).

### Blind and assisted labels

A `human` label is meant to be a person's own answer, and it is what the next calibrator
refit learns from. A reviewer who has seen the model's answer is anchored on it, so their
labels agree with the model more often than blind ones would, and the agreement rate (and
the calibrator) look better than they are. So every resolution records what its reviewer
could have seen, in `answer_exposure`:

- `revealed`: they asked to see the model's answer (`POST /v1/reviews/{id}/reveal`, which is
  what "Show it" does) before resolving;
- `withheld`: the API never sent it to them;
- `sent`: it was in the API's responses and nobody asked, so whether it was on screen was
  up to the client. The page hides it, so for labels given on the page `sent` means blind,
  on the page's word. `verify` items are always `sent`: confirming the answer is the task.

Items resolved before this was recorded (migration 0010) have none.

**Withholding the answer.** With `DGATE_REVIEW_WITHHOLD_ANSWERS=true`, `human` items queued
from then on leave the model's answer out of every queue response (listing, getting,
claiming, renewing, releasing) until they leave the queue: `answer`, `confidence`,
`calibrated_confidence`, `probabilities` and `routing_reason` (which quotes the confidence)
are null, and `decision.withheld` is true. The conformal set stays, because it is what helps
a reviewer, but in a fixed order (the stored order is by probability, so its first member is
the pick), and a set of one is left out. Only the reviewer who holds the item under a live
claim can reveal it, and from then on their own claims show it; everyone else, and plain
reads, still get it withheld. A resolved or superseded item shows everything.

The setting is recorded per item when it is queued (`answer_withheld`), so turning it on
doesn't claim items whose answer was already in responses were blind, and turning it off
doesn't send what was withheld.

A real run against a local server with `DGATE_REVIEW_WITHHOLD_ANSWERS=true` and the
example catalog, no routing file (so every decision goes to a person) and six
`refund.eligible` decisions:

```text
$ curl -X POST localhost:8093/v1/reviews/claim -d '{"reviewer":"ann"}' | jq -c ...
{"answer_withheld":true,"decision":{"withheld":true,"answer":null,"confidence":null,"routing_reason":null,"input":{"order_id":"o-1","days_since_delivery":7}}}
$ curl -X POST localhost:8093/v1/reviews/$ITEM/reveal -d '{"reviewer":"bob"}'
{"detail":"review item 284722b7-5eec-48c4-a71b-66e2054abd16 is claimed by ann until 2026-12-26T10:33:37.633600+00:00"}
$ curl -X POST localhost:8093/v1/reviews/$ITEM/reveal -d '{"reviewer":"ann"}' | jq -c ...
{"revealed_by":["ann"],"decision":{"withheld":false,"answer":true,"confidence":0.8090782566647761}}
$ curl localhost:8093/v1/reviews/$ITEM | jq -c .decision.withheld
true
$ curl -X POST localhost:8093/v1/reviews/$ITEM/resolve -d '{"reviewer":"ann","outcome":true}' | jq -c '.item | {resolution, agreed, answer_exposure}'
{"resolution":true,"agreed":true,"answer_exposure":"revealed"}
```

(The `content-type` headers are left out.) I then resolved the other five as bob: two after
revealing them and three blind. **The answers were chosen by hand** to show the report, so
the split below demonstrates the output, not a measurement of anchoring:

```text
$ dgate reviews stats
SLA: verify 60m, human 4.0h, claims last 15m
queue                                 avail  claim  late  oldest   done  on-time  median    p90  agree
refund.eligible@v1 human                  0      0     0       -      6   100.0%      0m     0m  66.7%
agreement by exposure to the model's answer (resolved items):
  refund.eligible@v1 human: revealed 3 (100.0%, 95% 43.9%-100.0%), withheld 3 (33.3%, 95% 6.1%-79.2%)
$ curl -s localhost:8093/metrics | grep ^dgate_review_reveals_total
dgate_review_reveals_total{question="refund.eligible",withheld="true"} 3.0
```

`GET /v1/reviews/stats` has the same split in each queue's `by_exposure`, and
`GET /v1/reviews?answer_exposure=revealed` and `dgate reviews list --exposure revealed` list
the assisted labels. On real traffic, a revealed agreement rate well above the withheld one
(with intervals that don't overlap) is the anchoring the hidden answer is meant to prevent,
and a reason to leave those labels out of a fit by hand.

The CLI withholds the same way, and `dgate reviews reveal` is its "Show it":

```text
$ dgate reviews claim --reviewer cli-carol
c5f71e65-0723-4b48-a8bc-1d74c1baa31b  ticket.queue@v1              human  claimed by cli-carol  due 2026-12-26 14:18Z  answer withheld (dgate reviews reveal)
  input: {"subject": "Parcel lost"}
$ dgate reviews reveal c5f71e65-0723-4b48-a8bc-1d74c1baa31b --reviewer cli-carol
c5f71e65-0723-4b48-a8bc-1d74c1baa31b  ticket.queue@v1              human  claimed by cli-carol  due 2026-12-26 14:18Z  answer "account" (calibrated -)
  routing reason: no routing policy covers ticket.queue
```

**Limits.** Withholding covers the review queue's endpoints. `GET /v1/decisions/{id}` and
the decide response still carry the answer, since the systems that ask for decisions need
it, so reviewers should reach the API only through the page or a proxy that limits them to
`/review` and `/v1/reviews`. Without a proxy, reviewer names are whatever the client sends,
so `withheld` is only as good as the names: someone could claim under another name to see
an answer that person revealed. Behind the [authenticating proxy](#reviewer-identity) it is
evidence. The CLI reads the database, so `withheld` means nothing for labels given by
someone who can query it. To keep assisted labels out of fits and thresholds, see the next
section.

### Leaving assisted labels out

`revealed_labels: exclude` on a routing policy leaves `revealed` labels out of everything
that learns from labels for that question: threshold selection (auto and verify), answer
sets, the worker's refits (training and held-out data alike) and the drift monitor's label
checks and window re-selection. Every other label still counts: `withheld` and `sent`
reviews, `verify` confirmations, and outcomes from business events or Kafka. The outcome
itself stays recorded; only fits and selections skip it. Unset (or `use`), nothing changes,
and the policy keeps its fingerprint, so existing rules stay valid.

By hand, `exclude_revealed` does the same: `POST /v1/calibrators/refit`,
`/v1/thresholds/select` and `/v1/conformal/fit` take `"exclude_revealed": true`, and
`dgate calibrators refit`, `dgate thresholds select` and `dgate conformal fit` take
`--exclude-revealed`. Refits report how many labels they left out (`revealed_excluded`, also
in the stored fit's `evaluation`), and a refit that excludes is never `unchanged` against
one that didn't. To see whether it matters, split the calibration report by exposure:
`GET /v1/calibration/metrics?group_by=exposure` or `dgate calibration report --by exposure`
(`(no review)` collects labels that didn't come from a reviewer).

A real run: the simulator's ticket history (21 days, every decision to a person), with
reviewers who reveal the model's answer on half of the `human` items and then take it 80%
of the time, kept in a SQLite file:

```text
$ dgate simulate run -d ticket --history-days 21 --steady-days 0 --drift-days 0 \
    --reveal-rate 0.5 --anchoring 0.8 --database-url sqlite+aiosqlite:///demo.db
$ dgate calibration report --question ticket.queue --by exposure
question                     exposure            n    acc   conf    ECE       ECE 95%    MCE  Brier logloss
ticket.queue@v1              revealed         2099  0.986  0.995  0.010             -  0.108  0.014   0.077
ticket.queue@v1              sent             2101  0.899  0.995  0.096             -  0.115  0.097   0.542
$ dgate thresholds select ticket.queue --max-error-rate 0.05 --holdout 0 --raw
ticket.queue@v1: 4200 labeled, scores from raw; 4200 used, 0 held out
accept score >= 0.9721: 94.1% of decisions, precision 0.9565 (3782/3954), 95% lower bound 0.9508 >= target 0.9500; the next candidate 0.9652 failed
$ dgate thresholds select ticket.queue --max-error-rate 0.05 --holdout 0 --raw --exclude-revealed
ticket.queue@v1: 4200 labeled, scores from raw; 2101 used, 0 held out, 2099 left out (answer revealed to the reviewer)
accept score >= 0.9990: 65.3% of decisions, precision 0.9599 (1318/1373), 95% lower bound 0.9501 >= target 0.9500; the next candidate 0.9990 failed
$ dgate calibrators refit ticket.queue --exclude-revealed --no-activate
ticket.queue@v1              candidate  n=2101   temperature held-out log loss 0.2637 beats raw 0.5372, active v1 0.2765 (2099 labels left out: answer revealed)  [v2 f0912467-768e-46c2-a0d3-f372504467b2]
```

The same raw confidence (0.995 on average) is right 98.6% of the time by the assisted labels
and 89.9% by the blind ones. Counting both, the selected threshold would automate 94.1% of
the traffic; on blind labels only, 65.3%. The calibrator the simulation had fitted on all the
labels (v1) scores worse on the blind held-out labels than a fit on blind labels alone.

**What it does to the gate.** The full simulation (49 days, both questions), with the same
reviewers and the example policies, seeds 1, 2, 3 and 7. True auto error is measured against
the simulation's ground truth over the steady phase, pooled over the four seeds:

| `ticket.queue` (5% budget) | automated (mean) | true auto error | seeds above 5% |
| --- | ---: | ---: | --- |
| blind reviewers (no reveals) | 70.5% | 382/7892 = 4.8% | 3 and 7, barely (5.2%, 5.3%) |
| reveals and anchoring, labels counted | 43.8% | 303/4907 = 6.2% | 1, 3 and 7 (6.2%, 6.8%, 6.8%) |
| the same, `revealed_labels: exclude` | 21.7% | 77/2435 = 3.2% | none (1.6% to 4.4%) |

For `refund.eligible` (10% budget) the auto tier errs about 4.9% either way (the model's
confident answers are right), but the calibrated ECE over the steady phase was 0.015-0.023
with assisted labels counted, against 0.006-0.009 with them left out (0.006-0.010 for blind
reviewers).

So leaving them out kept the auto tier within its budget where counting them did not, at a
real cost: half the history's labels are gone, and the gate automated a third as much as
with blind reviewers (seed 1 automated 2.2%). The setting is a repair for labels already
given in view of the answer. Keeping reviewers blind
(`DGATE_REVIEW_WITHHOLD_ANSWERS=true`, and a page that doesn't offer "Show it" lightly)
keeps the labels, and is the better fix where it is possible.

**Limits.** `sent` labels count as blind: the API can't know what a client showed. All of
the assisted labels are left out, including the disagreements, which are real evidence:
[`correct`](#correcting-assisted-labels-for-deference) keeps those and part of the
agreements. Shadow comparisons and the label delay report still read every label.

### Correcting assisted labels for deference

`revealed_labels: correct` keeps the part of the assisted labels that is blind evidence,
instead of dropping them all. It assumes a reviewer who revealed the answer either
*defers* (takes the model's answer as theirs), with some probability `d`, or answers as a
blind reviewer would. Then:

- an assisted label that **disagrees** with the model can't be deference, so it is kept;
- an assisted label that **agrees** is deference or a blind agreement. Where blind
  reviewers find the model wrong at rate `e`, a share
  `(1 - d)(1 - e) / (d + (1 - d)(1 - e))` of the agreements are blind ones, and each
  agreement is kept with that probability.

What is kept then errs, at every confidence, like the reviews of those who didn't defer:
like blind labels, on about `1 - d` of the assisted decisions. `e` comes from an isotonic
fit of correctness on raw confidence over every label that is not assisted. `d` compares
the disagreements the assisted labels show (`O`) with the errors blind reviewers would have
found on the same decisions (`X`, the sum of `e`): `d = 1 - O / X`. The correction uses a
one-sided 95% upper bound on `d` (from a Clopper-Pearson lower bound on `O`). A larger `d`
keeps fewer agreements, so the kept labels can only err more than blind ones, never less.
With few assisted labels the bound is wide and the correction keeps little. With no
disagreements at all (everyone deferred) it keeps nothing, as `exclude` does. With fewer
than 50 other labels to fit `e` on, it leaves every assisted label out and says so.

Which agreements are kept is decided by a hash of the decision id, not a random draw. So
refits, threshold selections and drift checks over the same labels keep the same ones, a
refresh that reads the same labels gives the same rule, and as the estimate moves the kept
set only gains or loses agreements at the margin. The drift monitor makes one estimate over
its reference and current windows together, so a window full of assisted labels doesn't
change which of them count.

It applies wherever `exclude` does: threshold selection (auto and verify), answer sets,
the worker's refits and the drift monitor. By hand: `"revealed_labels": "correct"` on
`POST /v1/calibrators/refit`, `/v1/thresholds/select` and `/v1/conformal/fit`, and
`--correct-revealed` on `dgate calibrators refit`, `dgate thresholds select`, `dgate
conformal fit` and `dgate simulate run`. Responses carry the estimate (`deference`: the
assisted labels read, disagreements observed and expected, the estimate, the bound used
and how many were kept). `revealed_excluded` / `excluded_revealed` count the agreements it
dropped, and a stored fit keeps the estimate in its `evaluation`.

The same simulated ticket history as above:

```text
$ dgate thresholds select ticket.queue --max-error-rate 0.05 --holdout 0 --raw --correct-revealed
ticket.queue@v1: 4200 labeled, scores from raw; 2301 used, 0 held out, 1899 left out (2099 assisted, deference 87% (<= 91% at 95%), 200 kept)
accept score >= 0.9990: 66.2% of decisions, precision 0.9599 (1462/1523), 95% lower bound 0.9507 >= target 0.9500; the next candidate 0.9989 failed
$ dgate calibrators refit ticket.queue --correct-revealed --no-activate
ticket.queue@v1              candidate  n=2301   isotonic held-out log loss 0.2743 beats raw 0.5719, active v1 0.2908 (2099 assisted, deference 87% (<= 91% at 95%), 200 kept)  [v2 f726ef11-1891-459e-8f77-4f8e7fe07436]
```

The 2,099 assisted labels hold 29 disagreements where blind reviewers would have given
224.6, so the estimate is 87% deference. The simulated reviewers take the answer 80% of
the time; this history happens to hold fewer of their own disagreements than that predicts
(about 45). The correction keeps the 29 and 171 of the 2,070 agreements. Here that changes
little: the labels it adds barely move the threshold (65.3% automated with `exclude`, 66.2%
here).

**What it does to the gate.** The full simulation, as in the table above (seeds 1, 2, 3
and 7, reviewers reveal the answer on half of the `human` items, steady phase pooled over
the seeds, true error from the simulation's ground truth). `ticket.queue`, 5% budget; blind
reviewers automate 70.5% at 4.8%:

| reviewers who revealed take the answer | `revealed_labels` | automated (mean) | true auto error | seeds above 5% |
| --- | --- | ---: | ---: | --- |
| 80% of the time | unset (counted) | 43.8% | 303/4907 = 6.2% | 1, 3 and 7 |
| | `exclude` | 21.7% | 77/2435 = 3.2% | none |
| | `correct` | 32.4% | 115/3626 = 3.2% | none (0.0% to 4.1%) |
| 40% of the time | unset (counted) | 71.7% | 432/8028 = 5.4% | 1 and 3 (6.7%, 5.6%) |
| | `exclude` | 21.7% | 77/2435 = 3.2% | none |
| | `correct` | 51.3% | 219/5751 = 3.8% | none (3.6% to 4.1%) |

`exclude` gives the same run whatever the reviewers do once they've looked, because it never
reads their labels. Per seed at 80%, `correct` automated 2.0%, 55.0%, 38.8% and 33.7%, against
2.2%, 30.6%, 20.9% and 33.4% with `exclude`: more on two seeds, about the same on the other
two. At 40% it automated 43% to 56% on every seed, where `exclude` ranged from 2.2% to 33.4%.
The estimates the refits stored were 75% to 86% deference for the 80% reviewers and 15% to
61% for the 40% ones. They are noisy, with a few hundred expected disagreements, and they
rise after the drift, when the blind labels err more at the same confidence. For
`refund.eligible` (10% budget) the auto tier erred 4.9% to 5.0% in every case, and the
calibrated ECE over the steady phase was 0.004 to 0.011 with `correct`, against 0.006 to
0.009 with `exclude`.

So with reviewers who defer often, `correct` keeps about what the disagreements are worth.
With reviewers who mostly answer for themselves, it keeps most of their labels, and the gate
automates more than twice as much as with `exclude`, within the budget on every seed. Blind
reviewers are still better: nothing needs estimating.

**Limits.** The model is one deference rate for everyone. It assumes a reviewer defers as
often when the model is wrong as when it is right, given its confidence. A reviewer who
defers more when the model is wrong makes `d` look smaller than it is, and the split by
exposure in the calibration report is the place to look for that. Reviewers who don't
defer are assumed to be as accurate as blind ones. The error rates `e` come from all other
labels in the window, pooled over time and segments.

### Reviewer identity

Every resolution becomes a label, and `resolved_by` says who gave it. By default that is
the name the client sent, which is a claim. Behind an authenticating proxy (oauth2-proxy, a
cloud load balancer with sign-in, an identity-aware proxy) it can be evidence instead:

```bash
export DGATE_REVIEWER_HEADER=X-Auth-Request-Email      # the header your proxy sets
export DGATE_REVIEWER_PROXY_SECRET=change-me-proxy-secret  # optional, see below
```

With `DGATE_REVIEWER_HEADER` set, claims, releases and resolutions take the reviewer from
that header and are refused without it. `reviewer` in the body becomes optional: if it is
sent, it must be the signed-in name, so a script written for the old mode fails with `403`
instead of acting under a name nobody checked. Reading the queue (`GET /v1/reviews`,
`/backlog`, `/stats`) stays as open as the rest of the API; only actions are attributed.
The reviewer page asks `GET /v1/reviews/identity` who is signed in, shows that name in
place of the name field, and says so when nobody is.

A run against a local server with both settings (curl stands in for the proxy):

```text
$ curl -X POST localhost:8091/v1/reviews/claim -d '{"reviewer":"ann@example.com"}' \
    -H 'X-Auth-Request-Email: ann@example.com'
{"detail":"this request did not come through the authenticating proxy"} 401
$ P='X-Dgate-Proxy-Secret: change-me-proxy-secret'
$ curl -X POST localhost:8091/v1/reviews/claim -d '{}' -H "$P"
{"detail":"sign in first: the authenticating proxy sent no X-Auth-Request-Email header"} 401
$ curl localhost:8091/v1/reviews/identity -H "$P" -H 'X-Auth-Request-Email: ann@example.com'
{"mode":"proxy","reviewer":"ann@example.com","header":"X-Auth-Request-Email"}
$ curl -X POST localhost:8091/v1/reviews/claim -d '{}' -H "$P" -H 'X-Auth-Request-Email: ann@example.com'
{"id":"83625ee8-4c8c-4b56-936f-5e6eaf38fb6e","state":"claimed","claimed_by":"ann@example.com"}
$ curl -X POST localhost:8091/v1/reviews/$ITEM/resolve -d '{"reviewer":"bob@example.com","confirm":true}' \
    -H "$P" -H 'X-Auth-Request-Email: ann@example.com'
{"detail":"you are signed in as ann@example.com, so you can't act as bob@example.com"} 403
$ curl -X POST localhost:8091/v1/reviews/$ITEM/resolve -d '{"confirm":true}' \
    -H "$P" -H 'X-Auth-Request-Email: ann@example.com' | jq -c '.item | {state,resolved_by,resolved_via}'
{"state":"resolved","resolved_by":"ann@example.com","resolved_via":"proxy"}
$ curl -s localhost:8091/metrics | grep ^dgate_review_identity_rejected_total
dgate_review_identity_rejected_total{reason="no_proxy_secret"} 1.0
dgate_review_identity_rejected_total{reason="missing"} 1.0
dgate_review_identity_rejected_total{reason="mismatch"} 1.0
$ dgate reviews list --via proxy
83625ee8-…  refund.eligible@v1  human  resolved by ann@example.com (via proxy)  due 2026-12-24 13:57Z  answer true (calibrated -) -> true [decided]
```

(The `content-type` headers are left out above; the item id is shortened in the last line.)

**How each resolution was known.** Every resolved item records `resolved_via`: `proxy` (the
proxy vouched for the person), `client` (the API client named them) or `cli` (`dgate
reviews resolve`, run by someone with database access). Items resolved before this was
recorded (migration 0009) have none. `GET /v1/reviews?resolved_via=client` and `dgate
reviews list --via client` list the labels nobody verified, for example the ones given
before the proxy went in.

**The header is only evidence if only the proxy can set it.** Three things make it so:

1. The proxy **replaces** the header on every request instead of passing a client's copy
   through. A request that carries it twice (what a proxy that appends produces) is refused.
2. Clients can't reach the API around the proxy. Where the network doesn't ensure that, set
   `DGATE_REVIEWER_PROXY_SECRET` and have the proxy send it in `X-Dgate-Proxy-Secret`. A
   request without the right value is refused before its identity header is read, and the
   value is compared in constant time. It never appears in a response or in `/openapi.json`.
3. Names are compared exactly as the proxy sends them, after trimming spaces, so configure it
   to send one stable form (an email in lower case, say). A header value must be 1 to 200
   printable characters.

With oauth2-proxy in front of nginx, that is the usual `auth_request` setup plus a
`proxy_set_header`, which replaces whatever the client sent. This is an example of the
pattern; it is not part of CI:

```nginx
location / {
    auth_request /oauth2/auth;
    auth_request_set $email $upstream_http_x_auth_request_email;
    proxy_set_header X-Auth-Request-Email $email;
    proxy_set_header X-Dgate-Proxy-Secret "change-me-proxy-secret";
    proxy_pass http://decision-gate:8080;
}
```

`dgate_review_identity_rejected_total{reason}` counts refusals: `no_proxy_secret` (a request
around the proxy), `missing`, `repeated` or `invalid` (the header), `mismatch` (a body naming
someone else) and `unnamed` (client mode, no reviewer at all). A steady `no_proxy_secret`
rate means something reaches the API directly.

**Limits.** Only the review queue's actions are attributed; recording an outcome over
`/v1/outcomes` or Kafka is not tied to a person. The CLI talks to the database, so whoever
runs it is trusted and recorded as `cli`. The page can't tell an expired proxy session from
a network failure if the proxy answers the page's requests with a redirect to its sign-in
page; reloading the page signs in again.

## Drift monitoring

Thresholds are selected on yesterday's traffic and applied to today's. A drift check
compares two windows of stored decisions for one question version:

- the **current window**: the last `window_hours` (default a week);
- the **reference window**: `reference_hours` long (default four weeks), ending where the
  active routing rule was selected, or where the current window starts if that is
  earlier. The thresholds in force were chosen on traffic like the reference, so that is
  what today's traffic has to resemble.

Four signals, each `ok`, `drift` or `insufficient` (too little data to say):

| Signal | What it measures | Needs labels | Fires when |
| --- | --- | --- | --- |
| `score_psi` | Population stability index of the backend's raw confidence over every decision, in quantile bins of the reference. Rank-based, so it reads the same on calibrated scores | no | PSI > `max_score_psi` (0.25) |
| `label_psi` | PSI of the true answers among labeled decisions (the outcome mix). Not for score questions | yes | PSI > `max_label_psi` (0.25) |
| `ece` | Calibration error of the window's labeled decisions, scored with the active calibrator, with a 95% bootstrap interval | yes | the interval's *lower* end > `max_ece` (0.05): small samples inflate ECE, so the point estimate alone would cry wolf |
| `auto_error` | Error rate of the window's labeled decisions that clear the active auto threshold. These labels come mostly from the random verify sample, so they are an unbiased look at the auto tier | yes | the lower confidence bound on the error rate (the policy's bound and confidence) exceeds the policy's `max_error_rate`: the budget is *confidently* broken |

A check is `drift` if any signal drifted. With `action: tighten` (the default) the monitor
then re-selects the auto threshold **on the current window's labels alone** and installs
it only if it is stricter than the one in force. When the window has too few labels to
select anything (a score shift seen before labels arrive), or no threshold meets the
budget on recent traffic, the auto tier is **suspended**: the new rule has no auto
threshold, so those decisions go to verify or to a human. If the window's labels support
the current threshold, nothing changes (`not_tightened`). The tightened rule keeps the
policy fingerprint and calibrator of the rule it replaces, so the router applies it at
once; it records which check installed it (`drift_check_id`), and it replaces the old rule
only if that rule is still the active one, in the same transaction as the check is stored.

A routing refresh selects on every label, most of them from before the drift, so on its
own it would undo the tightening. While the latest check for a question still says
`drift`, a refresh keeps the stricter of the two auto thresholds. Once a check comes back
`ok`, the next refresh may loosen again.

**A new calibrator during drift.** A refit can activate a new calibrator while drift is
still open. The floor the drift check set is a score under the old calibrator, so it cannot
be carried over, and the threshold the refresh selects is the loose one it would pick from
mostly pre-drift labels. So the refresh **holds** the auto tier instead: the new rule
automates nothing, keeps the drift link, and records the hold under `evaluation.drift_hold`
(the old threshold and the one the refresh selected). Decisions route to verify or to a
human ("the auto tier is held"). The next drift check decides:

- still drift, and the tier was automating before the refit: the check re-selects the auto
  threshold on the window's labels, scored with the new calibrator, never below the
  threshold the refresh selected (`reselected`, with an alert). If the window cannot
  support a threshold yet, the tier stays held and the next check tries again;
- still drift, and the tier was already suspended before the refit: it stays suspended;
- no drift: the next refresh restores the tier as usual.

The API never routes on a rule looser than the drift allows, even between the refresh and
the check in one worker pass. (In the seed-7 simulation, `refund.eligible` was suspended
when calibrator v5 was activated on day 49; before this hold, that refresh installed an
auto threshold of 0.7652 until the check in the same pass raised it to 0.7668.)

**Alerts.** Set `DGATE_DRIFT_WEBHOOK_URL` and the monitor POSTs JSON when a question enters
drift, when it changes routing, and when a drifting question checks out `ok` again
(`drift.detected`, `drift.recovered`); repeated checks of the same drift stay quiet. With
`DGATE_DRIFT_WEBHOOK_SECRET` set, `X-Dgate-Signature: sha256=<hex>` is the HMAC-SHA256 of
the body. `X-Dgate-Delivery` is unique per alert and stable across retries; timeouts, 5xx
and 429 are retried with backoff. Whether the alert was `sent`, `failed` or
`unconfigured` is stored on the check.

Drift settings live in a `drift:` section of the routing file (see
[`examples/routing.yaml`](../examples/routing.yaml)), with per-question overrides. They are
deliberately not part of any routing policy, so tuning a limit never changes a policy
fingerprint and never sends traffic to a human. Run checks on a schedule with
`dgate drift check` (exit status 3 when anything drifts, so a cron job can flag it) or
`POST /v1/drift/check`.

A real run against PostgreSQL 16, through the HTTP API. Phase 1: 3,000 decisions per
question from the fake backend at its default miscalibration, every one labeled by an
outcome event, then `refit` and `routing refresh`. Phase 2: the backend is "updated" to a
much more overconfident model (`DGATE_FAKE_OVERCONFIDENCE` 2.0 to 5.0) and 3,000 more
decisions per question are routed with the phase 1 thresholds; the only labels are the
review queue's, resolved by a scripted reviewer (2,174 items: the verify and human tiers
plus the 5% verify sample of automatable decisions). Then one drift check, with windows
shrunk to fit a run that took minutes and a local webhook receiver:

```console
$ curl -s -X POST localhost:8088/v1/drift/check -H 'content-type: application/json' -d '{}'
refund.eligible  drift  action suspended  alert sent (drift.detected)
  score_psi   drift  confidence PSI 0.852 > 0.25 (mean 0.848 -> 0.934)
  label_psi   ok     outcome PSI 0.000 <= 0.25 (largest change: 'true' 48.1% -> 48.7%)
  ece         drift  ECE 0.092 (95% interval 0.067 to 0.118) on 918 labeled decisions,
                     lower end above 0.05; mean calibrator v1 score 0.697 vs accuracy 0.605
  auto_error  drift  17 of 108 labeled decisions above the auto threshold 0.8054 were wrong
                     (15.7%); at 95% confidence the error rate is at least 10.3%, above the
                     10.0% budget
  -> auto tier suspended (was 0.8054): no threshold on the window's labels: even the highest
     threshold 0.8501 has a 95% lower bound of 0.8013 on precision (87/100), below the
     target 0.9000
ticket.queue  drift  action suspended  alert sent (drift.detected)
  score_psi   drift  confidence PSI 1.267 > 0.25 (mean 0.792 -> 0.924)
  label_psi   ok     outcome PSI 0.002 <= 0.25 (largest change: 'other' 19.5% -> 20.9%)
  ece         drift  ECE 0.238 (95% interval 0.214 to 0.264) on 1256 labeled decisions,
                     lower end above 0.05; mean calibrator v1 score 0.617 vs accuracy 0.379
  auto_error  drift  16 of 77 labeled decisions above the auto threshold 0.8888 were wrong
                     (20.8%); at 95% confidence the error rate is at least 13.5%, above the
                     5.0% budget
  -> auto tier suspended (was 0.8888): no threshold on the window's labels: even the highest
     threshold 0.8828 has a 95% lower bound of 0.6687 on precision (75/100), below the
     target 0.9500
```

(The JSON response, condensed to its signal messages.) The receiver got two
`drift.detected` alerts, both with valid signatures. The next 500 decisions per question:

| Question | Tiers in phase 2 (old thresholds) | Tiers after the check |
| --- | --- | --- |
| `refund.eligible` | 2,082 auto, 845 verify, 73 human | 0 auto, 488 verify, 12 human |
| `ticket.queue` | 1,744 auto, 605 verify, 651 human | 0 auto, 405 verify, 95 human |

A `routing refresh` right after the check, on all 4,000-odd labels, would have
re-automated `refund.eligible`; it kept the suspension instead:
`auto threshold suspended: drift check 52cc9d50-... still reports drift; scores from
calibrator v1 (temperature); auto: accept ...`.

What the run does and does not show:

- Phase 2 automated 2,082 `refund.eligible` decisions with a threshold that no longer
  held: on the 108 that were labeled, 15.7% were wrong against a 10% budget. The check
  catches that from the verify sample alone, without labeling the auto tier.
- The label mix did not move (the fake's ground truth is the same in both phases), and
  `label_psi` correctly stayed quiet.
- The ECE is measured on labeled decisions, which here are mostly the hard cases the
  review queue sees. Calibration *given a score* is unaffected by which scores get
  labeled, but the ECE weights its bins by the labeled mix, so it is not the ECE of all
  traffic. The `auto_error` check is the one tied to the error budget.
- The windows were minutes long because the whole run was; the defaults are a week
  against the four weeks before the rule.

## Shadow mode

Swapping the model behind a question (a new version, a new prompt, another vendor) is the
riskiest change this service sees: the calibrator and the thresholds were fitted to the old
model's scores. Shadow mode answers "is the candidate better?" with the same evidence the
gate already collects, before anything is switched.

**Collecting.** Set `DGATE_SHADOW_BACKEND` (and `DGATE_SHADOW_NAME`, e.g. `prompt-v3`).
After each new decision is stored, the candidate is asked the same input in a background
task. It never affects the response: a slow, failing or invalid candidate is recorded as
`timeout` or `error`, and `/v1/decide` answers exactly as before. At most
`DGATE_SHADOW_MAX_PENDING` calls are in flight; beyond that decisions are not shadowed
(counted as `dropped`) rather than queued without bound. `DGATE_SHADOW_SAMPLE_RATE`
shadows a fraction of decisions by a hash of the decision id with its own salt, so the
sample is reproducible and independent of verify sampling. Idempotent replays are not
shadowed twice; each candidate answers each decision at most once.

To compare without waiting for new traffic, `dgate shadow replay` (or `POST
/v1/shadow/replay`) runs the candidate over stored decisions that already have outcomes,
oldest first. It needs stored inputs (`DGATE_STORE_INPUTS`); decisions without one are
counted and skipped.

**Comparing.** A candidate's answers are scored against the primary decision's outcome,
so both models are judged on the same inputs and the same ground truth. Raw confidences
are not comparable across models, so each side is treated identically: the paired
decisions are split by time, a calibrator is fitted to each side on the older half (`auto`
picks the method with an inner split of that half, never by peeking at the rest), and the
newer half is scored:

- **Accuracy**, with McNemar's exact test: only the decisions where exactly one model was
  right carry information, which makes paired comparison far more sensitive than two
  separate accuracy figures. Reported with a paired 95% interval.
- **Auto-tier coverage**: the router's own fixed-sequence threshold selection under the
  question's routing policy, on each side's calibrated scores. Both sides are selected and
  evaluated on the same held-out half, which flatters both equally; the difference is what
  counts.
- Raw and calibrated ECE, Brier and log loss, and latency percentiles, for information.
  Per-answer Brier is not a verdict input: each model forecasts the correctness of its own
  answer, which are different events.

For a question with [segments](#segments) (the decisions' stored segments are used, so it
works with `DGATE_STORE_INPUTS=false` too), two more checks run on the held-out half:

- **Accuracy per segment**, always: McNemar's test within each declared segment, each at
  `alpha` divided by the number of segments (Bonferroni: with five segments, one of them
  failing a 5% test by chance is likely). A segment where the candidate is significantly
  less accurate blocks promotion, however much better it is overall.
- **The segment gate**, when the routing policy sets `min_segment_labeled`: each side's
  threshold is selected on the segments with at least that many held-out labels, and its
  coverage counts only the segments its own evidence lets it automate, as a routing refresh
  would. The error rate and its bound are those of the decisions the gate automates.

Calibration stays pooled on both sides (no per-segment corrections), so the comparison
judges the models, not the `segmented` calibrator.

The verdict is `promote` only if the candidate's failure rate is within
`max_failure_rate` (1%), it is not significantly less accurate (overall or in any declared
segment), it does not automate more than `min_coverage_gain` (2 points) less, and it is
either significantly more accurate or automates at least that much more. Otherwise `keep`, with the reasons; `insufficient`
below `min_paired` (200) labeled pairs. `dgate shadow compare` exits 0, 3 or 4 for those, so
a pipeline can gate a rollout on it. Promotion itself is a configuration change
(`DGATE_BACKEND`); refit the calibrator and refresh routing right after it.

**Real run** (PostgreSQL 16, through the HTTP API): the primary is the fake at
overconfidence 2.0; the candidate `fake-2` is a fake with a higher skill floor
(`DGATE_SHADOW_FAKE_MIN_SKILL=0.75`) and overconfidence 3.0. 3,000 decisions per question,
every one shadowed live (6,000 submitted, 6,000 completed, none dropped), then all labeled
through `/v1/outcomes/batch`:

```console
$ dgate shadow compare refund.eligible --candidate fake-2
refund.eligible@v1 primary vs fake-2: PROMOTE (3000 paired: 1500 train, 1500 held out)
  - significantly more accurate: +12.3% accuracy (McNemar p=8.16e-56)
  - automates more: auto coverage 65.1% vs 31.2% at the error budget
  accuracy delta +0.123 [+0.106, +0.139]  primary-only 0, candidate-only 184, p=8.16e-56
  primary    temperature  raw ece 0.098  calibrated ece 0.011  brier 0.166  accuracy 0.759  auto 31.2% (threshold 0.840)  p95 0.1 ms
  candidate  temperature  raw ece 0.111  calibrated ece 0.007  brier 0.100  accuracy 0.881  auto 65.1% (threshold 0.839)  p95 0.1 ms
  candidate failures 0/3000 (0.0%)
ticket.queue@v1 primary vs fake-2: PROMOTE (3000 paired: 1500 train, 1500 held out)
  - significantly more accurate: +25.9% accuracy (McNemar p=1.59e-117)
  - automates more: auto coverage 23.3% vs 9.5% at the error budget
  accuracy delta +0.259 [+0.237, +0.282]  primary-only 0, candidate-only 389, p=1.59e-117
  primary    platt        raw ece 0.176  calibrated ece 0.028  brier 0.187  accuracy 0.615  auto 9.5% (threshold 0.919)  p95 0.1 ms
  candidate  temperature  raw ece 0.125  calibrated ece 0.017  brier 0.104  accuracy 0.875  auto 23.3% (threshold 0.938)  p95 0.1 ms
  candidate failures 0/3000 (0.0%)
```

The candidate is *more* overconfident raw (ECE 0.111 against 0.098 on `refund.eligible`)
and is still the better model once both are calibrated: it doubles the share of traffic
that can be automated within the 10% error budget. `primary-only 0` is a property of the
fake, not of the test: both fakes share a seed, so the candidate is right wherever the
primary is; real models disagree in both directions, and McNemar uses both counts.

A second candidate replayed over the same stored decisions: the same model, only louder
(overconfidence 4.0, same skill):

```console
$ DGATE_SHADOW_BACKEND=fake DGATE_SHADOW_NAME=fake-loud DGATE_SHADOW_FAKE_OVERCONFIDENCE=4.0 \
    dgate shadow replay refund.eligible --limit 5000
refund.eligible@v1 fake-loud: 3000 replayed, 3000 ok, 0 failed, 0 already answered, 0 skipped (no stored input)
$ dgate shadow status
question                     candidate              total      ok  failed  labeled
refund.eligible@v1           fake-2                  3000    3000       0     3000
refund.eligible@v1           fake-loud               3000    3000       0     3000
ticket.queue@v1              fake-2                  3000    3000       0     3000
$ dgate shadow compare refund.eligible
refund.eligible@v1 primary vs fake-loud: KEEP (3000 paired: 1500 train, 1500 held out)
  - no meaningful improvement
  - no significant accuracy difference: +0.0% accuracy (McNemar p=1)
  - similar automation: auto coverage 31.2% vs 31.2% at the error budget
  accuracy delta +0.000 [+0.000, +0.000]  primary-only 0, candidate-only 0, p=1
  primary    temperature  raw ece 0.098  calibrated ece 0.011  brier 0.166  accuracy 0.759  auto 31.2% (threshold 0.840)  p95 0.1 ms
  candidate  temperature  raw ece 0.159  calibrated ece 0.010  brier 0.166  accuracy 0.759  auto 31.2% (threshold 0.844)  p95 0.1 ms
  candidate failures 0/3000 (0.0%)
```

Its raw calibration is much worse (ECE 0.159), but calibration removes the difference and
it automates exactly as much, so it is kept: there is nothing to gain from switching, and
a raw-calibration comparison would have called it worse when it is not.

**Segments, real run** (PostgreSQL 16, synthetic pairs from
[tests/test_segment_gate.py](../tests/test_segment_gate.py)): 1,600 labeled refund
decisions with stored segments, every fourth one `digital`. The primary is right 75% of
the time on `apparel` and 85% on `digital`; the candidate 95% and 55%. The policy has a
15% budget and `min_accepted: 30`, without and then with `min_segment_labeled: 50`:

```console
$ dgate shadow compare refund.eligible --candidate c --method platt -r pooled.yaml
refund.eligible@v1 primary vs c: KEEP (1600 paired: 800 train, 800 held out)
  - significantly less accurate in segment 'digital': -34.5% accuracy over 200 held-out decisions (McNemar p=4.22e-13 < 0.025, alpha over 2 segments)
  - significantly more accurate: +6.9% accuracy (McNemar p=0.000798)
  - automates more: auto coverage 91.9% vs 85.0% at the error budget
  accuracy delta +0.069 [+0.029, +0.108]  primary-only 103, candidate-only 158, p=0.000798
  primary    platt        raw ece 0.112  calibrated ece 0.037  brier 0.107  accuracy 0.779  auto 85.0% (threshold 0.438)  p95 1.0 ms
  candidate  platt        raw ece 0.101  calibrated ece 0.025  brier 0.091  accuracy 0.848  auto 91.9% (threshold 0.469)  p95 1.0 ms
  segment apparel      n=600   accuracy primary 0.752 candidate 0.958  delta +0.207  p=2.41e-24
  segment digital      n=200   accuracy primary 0.860 candidate 0.515  delta -0.345  p=4.22e-13
  candidate failures 0/1600 (0.0%)
$ dgate shadow compare refund.eligible --candidate c --method platt -r gated.yaml
refund.eligible@v1 primary vs c: KEEP (1600 paired: 800 train, 800 held out)
  - significantly less accurate in segment 'digital': -34.5% accuracy over 200 held-out decisions (McNemar p=4.22e-13 < 0.025, alpha over 2 segments)
  - automates less: auto coverage 72.1% vs 85.0% at the error budget (segments gated; held back: candidate digital, primary none)
  - significantly more accurate: +6.9% accuracy (McNemar p=0.000798)
  ...
  primary    platt        raw ece 0.112  calibrated ece 0.037  brier 0.107  accuracy 0.779  auto 85.0% (threshold 0.438)  p95 1.0 ms  held back: none
  candidate  platt        raw ece 0.101  calibrated ece 0.025  brier 0.091  accuracy 0.848  auto 72.1% (threshold 0.469)  p95 1.0 ms  held back: digital
  ...
```

Pooled, the candidate is 6.9 points more accurate and seems to automate 7 points more, so
the same rows without their segments are a `promote` (the test checks this). Per segment it
is 34.5 points worse on digital goods, which blocks it. With the gate, the candidate's
digital decisions are over budget (60 of 158 above its threshold wrong), so routing would
verify them, and it automates 12.9 points *less* than the primary.

## Simulator

A gate like this is hard to judge in production, because the one number that matters, the
auto tier's real error rate, is exactly what production cannot see: most automated
decisions never get a label. `dgate simulate run` runs the whole system on synthetic
traffic whose ground truth is known for every decision, and reports what really happened.

Nothing is re-implemented for the simulation. Decisions go through the real
`DecisionService` and router, reviews through the real queue, labels through outcome
ingestion, and the refit job, routing refresh and drift monitor run as they would from a
scheduler, against a real database (a temporary SQLite file, or PostgreSQL with
`--database-url`). Only the clock, the traffic, the model and the people are simulated:

- **Datasets** (`decision_gate.simulator.datasets`): refund requests judged by a written
  returns policy (category, reason, opened, order age) and support tickets whose subject
  determines the queue. Each item has a segment: `easy`, `hard` (near a policy boundary or
  ambiguously worded) or `novel`.
- **Drift**: after the steady phase the population changes without warning. Refunds get
  holiday-season order ages and a new marketplace line with its own 14-day window;
  tickets get a release that floods the technical queue with questions about a feature the
  model has never seen.
- **The model** (`SimulatedModel`) answers each segment with its own skill and
  overconfidence: hard items with less skill and more bravado, novel ones at chance and
  louder still. A calibrator fitted on one mix of segments is wrong for another, which is
  what drift does to a deployed model.
- **The timeline**: `history` days with no calibrator (everything goes to a person, whose
  answers are the first labels), then a refit and the first routing rule, `steady` days of
  routed traffic, then `drift` days. Reviewers resolve verify and human items within
  their SLA; the true outcome of a share of auto decisions arrives a few days later. The
  drift check runs every night, and the refit and refresh on a schedule.

Same seed, same run: traffic, model answers and decision ids (which drive verify
sampling) are all derived from the seed. A real run with the defaults (seed 7, 200
decisions per question per day, 21 + 14 + 14 days; about three minutes on SQLite), first
lines of each question's report:

```text
$ dgate simulate run --markdown report.md --json report.json
refund.eligible@v1 (predicate, auto error budget 10%)
  steady: 94.4% automated, true auto error 130/2643 = 4.9% (95% CI 4.1%-5.8%), within the 10% budget
  drift from day 36: detected at the end of day 42 (7 day(s) of drifted traffic), auto tier suspended at the end of day 42
  drift, until the action: true auto error 153/1332 = 11.5% (95% CI 9.8%-13.3%)
  drift, after the action: nothing automated

  phase       days decisions   auto verify  human hard+novel ECE raw ECE cal  true auto error
  history    1-21       4200   0.0%   0.0% 100.0%      15.4%   0.043       -  -
  steady    22-35       2800  94.4%   5.6%   0.0%      15.7%   0.045   0.007  130/2643 = 4.9% (95% CI 4.1%-5.8%)
  drift     36-49       2800  47.6%  52.4%   0.0%      45.1%   0.092   0.034  153/1332 = 11.5% (95% CI 9.8%-13.3%)

  [events omitted; daily rows from day 34, * = drifted traffic]
    day  auto >=   auto  auto err  check
     34   0.6667  95.5%      4.7%   ok
     35   0.6667  94.5%      3.2%   ok
     36   0.6667  96.5%     11.9%  *ok
     37   0.6667  95.5%     13.1%  *ok
     38   0.6667  96.0%      8.9%  *ok
     39   0.6667  94.0%     11.7%  *ok
     40   0.6667  95.5%     13.1%  *ok
     41   0.6667  94.5%     10.1%  *ok
     42   0.6667  94.0%     11.7%  *drift (label_psi) -> suspended
     43        -   0.0%         -  *drift (label_psi)
     44        -   0.0%         -  *drift (label_psi)
     45        -   0.0%         -  *drift (label_psi)
     46        -   0.0%         -  *ok
     47        -   0.0%         -  *drift (label_psi)
     48        -   0.0%         -  *drift (label_psi)
     49        -   0.0%         -  *drift (label_psi) -> tightened

ticket.queue@v1 (choice, auto error budget 5%)
  steady: 67.4% automated, true auto error 100/1888 = 5.3% (95% CI 4.3%-6.4%), not distinguishable from the 5% budget
  drift from day 36: detected at the end of day 39 (4 day(s) of drifted traffic), auto tier suspended at the end of day 39
  drift, until the action: true auto error 47/433 = 10.9% (95% CI 8.1%-14.2%)
  drift, after the action: nothing automated

  phase       days decisions   auto verify  human hard+novel ECE raw ECE cal  true auto error
  history    1-21       4200   0.0%   0.0% 100.0%      26.6%   0.094       -  -
  steady    22-35       2800  67.4%  32.6%   0.0%      26.9%   0.102   0.016  100/1888 = 5.3% (95% CI 4.3%-6.4%)
  drift     36-49       2800  15.5%  84.5%   0.0%      50.8%   0.175   0.075  47/433 = 10.9% (95% CI 8.1%-14.2%)
  [...]
```

The full report is in [docs/reports/simulation-seed-7.md](reports/simulation-seed-7.md).
What it shows:

- **Steady state works.** Refunds: 94% automated with a true error of 4.9% against a 10%
  budget. Tickets: 67% automated at 5.3% (95% interval 4.3%-6.4%) against 5%: the
  thresholds are selected so the error rate is within budget with 95% confidence on the
  labels they were selected on, and on fresh traffic the realised rate sits at the budget.
  The report says "not distinguishable" rather than calling a pass or a fail on noise.
- **Calibration matters.** Raw ECE 0.045 and 0.102 drop to 0.007 and 0.016 after
  calibration in the steady phase.
- **Drift is caught, but not instantly.** Tickets: the auto tier's own error check and
  the ECE signal fired after 4 days and suspended the auto tier. Refunds: only the
  outcome-mix PSI fired, after 7 days; meanwhile the true auto error was 11.5% against a
  10% budget. The labeled sample above the threshold (5% verify sampling plus delayed
  outcomes) was too small for the error check to prove a 1.5-point overshoot. The levers
  are in the routing file: a higher `verify_sample_rate` buys faster detection with
  reviewer time.
- **Suspension, not guesswork.** Once drift is confirmed and the window's labels cannot
  support any threshold, the auto tier is suspended rather than tuned on too little data;
  decisions go to verify and human until enough new labels exist.

Options: `--dataset/-d` (repeatable), `--per-day`, `--history-days`, `--steady-days`,
`--drift-days`, `--seed`, `--overconfidence`, `--reviewer-accuracy`, `--outcome-rate`,
`--outcome-delay-days`, `--refit-every`, `--min-improvement` and `--improvement-confidence`
(the refit promotion rule), `--reveal-rate` and `--anchoring` (reviewers who look at the
model's answer on that share of human items, and then take it with that chance; see
[leaving assisted labels out](#leaving-assisted-labels-out)), `--exclude-revealed`
(`revealed_labels: exclude` on the example policies), `--correct-revealed`
(`revealed_labels: correct`), `--segments` (declare the refund category and the ticket channel
as [segments](#segments), gate them, and report the true error of each; see the
[seed-7 report](reports/simulation-segments-seed-7.md)), `--routing` (defaults to the example policies; a policy's
`calibrator_promotion: routing` applies to the simulated refits),
`--database-url` (must hold no decisions for the simulated questions; afterwards `dgate
serve` against it shows the whole history), `--markdown` and `--json`.
`dgate simulate export refund -n 1000 [--drifted]` prints items as JSON lines (input,
truth, segment) for use elsewhere.

## Observability and resilience

**Metrics.** `GET /metrics` serves Prometheus metrics for the process
(`DGATE_METRICS_ENABLED=false` turns it off):

| Metric | Labels | What it measures |
| --- | --- | --- |
| `dgate_http_requests_total`, `dgate_http_request_duration_seconds` | `method`, `route`, `status` | Every request, by route *template* (`/v1/decisions/{decision_id}`); unknown paths are `unmatched` |
| `dgate_decisions_total` | `question`, `tier`, `replay` | Decisions per tier; idempotent replays are counted separately |
| `dgate_backend_calls_total` | `backend`, `result` | `ok`, `error`, `timeout`, `cancelled`, or `rejected` by the circuit breaker |
| `dgate_backend_latency_seconds` | `backend` | Duration of the backend calls that were made |
| `dgate_circuit_state`, `dgate_circuit_transitions_total` | `backend`, `to` | `0` closed, `1` half-open, `2` open; and every change |
| `dgate_rate_limited_total` | `route` | Requests answered `429` |
| `dgate_outcomes_recorded_total` | `source`, `created` | Outcomes over HTTP; `created="false"` for duplicates |
| `dgate_review_identity_rejected_total` | `reason` | Review actions refused because the reviewer couldn't be established ([reviewer identity](#reviewer-identity)) |
| `dgate_review_reveals_total` | `question`, `withheld` | Reviewers who asked to see the model's answer of a human item they held, once per reviewer and item ([blind and assisted labels](#blind-and-assisted-labels)) |
| `dgate_build_info` | `version` | |

Labels stay low-cardinality: question ids come from the catalog and routes are templates,
never ids. Real output after one decision and its replay (from the CI smoke test's steps):

```text
dgate_build_info{version="0.1.0"} 1.0
dgate_http_requests_total{method="POST",route="/v1/decide",status="201"} 1.0
dgate_http_requests_total{method="POST",route="/v1/decide",status="200"} 1.0
dgate_decisions_total{question="ticket.queue",replay="false",tier="human"} 1.0
dgate_decisions_total{question="ticket.queue",replay="true",tier="human"} 1.0
dgate_backend_calls_total{backend="fake",result="ok"} 1.0
dgate_circuit_state{backend="fake"} 0.0
```

**Traces.** Each request is a server span that continues the caller's W3C `traceparent`,
with `dgate.decide` inside it and `dgate.backend.decide`, `dgate.route` and `dgate.store`
inside that (question, tier, decision id and backend as attributes). The service depends
only on the OpenTelemetry API, which does nothing until a provider is installed. Install
the `otel` extra (`uv sync --extra otel` or `pip install 'decision-gate[otel]'`) and set `DGATE_OTEL_ENABLED=true` to export over OTLP/HTTP; the endpoint
and headers come from the standard `OTEL_EXPORTER_OTLP_*` variables.

**Circuit breaker.** After `DGATE_CIRCUIT_FAILURE_THRESHOLD` consecutive backend failures
(errors, invalid answers or timeouts; default 5), calls are rejected at once for
`DGATE_CIRCUIT_RESET_S` seconds (default 30) instead of each waiting out the timeout. Then
one probe call is let through: success closes the circuit, failure opens it for another
period. Real output with the `http` backend pointed at a port where nothing listens and a
threshold of 3:

```text
HTTP/1.1 502 Bad Gateway
{"detail":"http: request failed: ConnectError('All connection attempts failed')","fallback_tier":"human"}
HTTP/1.1 502 Bad Gateway
{"detail":"http: request failed: ConnectError('All connection attempts failed')","fallback_tier":"human"}
HTTP/1.1 502 Bad Gateway
{"detail":"http: request failed: ConnectError('All connection attempts failed')","fallback_tier":"human"}
HTTP/1.1 503 Service Unavailable
retry-after: 30
{"detail":"http: circuit open after 3 consecutive failures; retry in 30.0s","fallback_tier":"human"}
```

**Falling back to a human.** When no answer can be had from the backend (`502`, `503`,
`504`), the body says `"fallback_tier": "human"`, so a caller needs one rule: anything but
a decision means the case goes to a person. The gate does not store a decision in that case.
A row with no model answer and no confidence would have nothing to calibrate and would
have to be filtered out of every calibration, threshold and drift query. Idempotent replays of
stored decisions keep working while the circuit is open, because they never reach the
backend. `/readyz` reports the circuit state but stays ready while it is open: taking every
replica out of the load balancer because the backend is down would also stop replays,
outcomes and the review queue.

**Rate limits.** Set `DGATE_RATE_LIMIT_PER_S` (and `DGATE_RATE_LIMIT_BURST`, default 20)
to limit `POST /v1/decide` per caller with a token bucket; excess requests get `429` with
`Retry-After`. The caller is the client address, or the header named by
`DGATE_RATE_LIMIT_KEY_HEADER` (e.g. `X-Client-Id`) when a trusted gateway sets it. Limits
and the breaker are per replica, in memory: with N replicas the overall limit is N times
the setting, and a shared limit belongs in the gateway.

## Maintenance worker

Refits, routing refreshes and drift checks can each be run by hand (CLI or HTTP), but in
production they have to happen on their own and in the right order. `dgate worker` runs a
pass every `--interval` seconds:

1. **refit** every question version (a fit is activated only if it wins on held-out data;
   `--min-improvement` and `--improvement-confidence` make that stricter, as for
   `dgate calibrators refit`; a routing policy's `label_maturity_hours`,
   `calibrator_promotion` and `revealed_labels` apply to the refit too);
2. **refresh routing** for every routed question, so thresholds are selected on the newest
   calibrator;
3. **check drift** for every monitored question, so a tightening lands on the rule just
   stored instead of being replaced by a refresh later in the same pass;
4. **prune the history**, only with `--retention-days` (see below).

A refit whose newest fit already used the same labels and options against the calibrator
active now, and a refresh whose selection comes out exactly as the active rule (no new
labels, same calibrator, same policy, same drift state), store nothing and report
`unchanged`. Both are deterministic, so a copy would add a row every pass without saying
anything new; a worker on a 5-minute interval would otherwise store 288 fits and 288 rules
a day for a question whose labels arrive once a day.

A failure in one question's step is logged and recorded, and the pass carries on with the
rest. On PostgreSQL each pass takes a session advisory lock (`pg_try_advisory_lock`), so
extra replicas skip a pass instead of running it twice. SIGTERM finishes the pass in
progress before stopping. Each pass prints one JSON line; `--once` runs a single pass and
exits `1` if a step failed or `3` if a question is drifting, for a cron job or a
Kubernetes CronJob.

Real output from the end-to-end flow (600 labeled `refund.eligible` decisions, nothing
labeled for the ticket questions yet), one step per line and details shortened:

```text
refit   refund.eligible@v1          activated     temperature held-out log loss 0.4677 beats raw 0.5011
refit   ticket.queue@v1             skipped       0 labeled decisions, fewer than min_count=100
refit   ticket.handling_minutes@v1  skipped       0 labeled decisions, fewer than min_count=100
routing refund.eligible@v1          refreshed     auto 0.8976, verify 0.5690: scores from calibrator v1 (temperature); ...
routing ticket.queue@v1             refreshed     auto none, verify none: no active calibrator; every decision goes to a human ...
routing ticket.handling_minutes@v1  refreshed     auto none, verify none: no active calibrator; ...
drift   refund.eligible@v1          ok            action none
drift   ticket.queue@v1             insufficient  action none
drift   ticket.handling_minutes@v1  insufficient  action none
```

**Metrics.** `--metrics-port 9102` serves Prometheus metrics from the loop: passes
completed or skipped (another replica held the lock), pass duration, when the last pass
finished, failed steps in the last pass, every step's outcome per question, whether each
question is drifting, and records deleted by retention per history. The full list and the
alerts worth setting are in the [reference](REFERENCE.md#worker-metrics). From the
end-to-end flow against a local stack (API, worker on a 5-second interval with
`--retention-days 1`, PostgreSQL 16), after five passes, the first three before any label
arrived (excerpt):

```text
dgate_worker_passes_total{result="completed"} 5.0
dgate_worker_last_pass_errors 0.0
dgate_worker_steps_total{question="refund.eligible@v1",status="skipped",step="refit"} 3.0
dgate_worker_steps_total{question="refund.eligible@v1",status="activated",step="refit"} 1.0
dgate_worker_steps_total{question="refund.eligible@v1",status="unchanged",step="refit"} 1.0
dgate_worker_steps_total{question="refund.eligible@v1",status="refreshed",step="routing"} 2.0
dgate_worker_steps_total{question="refund.eligible@v1",status="unchanged",step="routing"} 3.0
dgate_worker_steps_total{question="ticket.queue@v1",status="unchanged",step="routing"} 4.0
dgate_worker_steps_total{question="refund.eligible@v1",status="kept",step="retention"} 5.0
dgate_worker_drifting{question="refund.eligible@v1"} 0.0
```

Those five passes stored one calibrator and four routing rules (two for `refund.eligible`,
one for each ticket question). Drift checks are stored on every pass; retention is what
bounds them.

**Retention.** History is kept for audit, so nothing is deleted unless you ask.
`--retention-days N` makes each pass delete records older than `N` days from three
histories, and `dgate routing prune`, `dgate calibrators prune` and `dgate drift prune`
(each `--older-than-days N`, `--dry-run` only counts) do the same once for one history:

- **retired routing rules**, except any rule a drift check names as the rule it installed
  or replaced, since the drift history explains routing changes through them. Decisions
  keep their tier, calibrated score and routing reason; only their `routing_rule_id` may
  then name a deleted rule;
- **rejected fits**, which never routed a decision. Active, retired and candidate fits are
  never deleted, nor is a fit a routing rule names or the newest fit (version numbers
  continue from it, and the next refit compares its inputs with it);
- **quiet drift checks**: no drift found (`ok` or `insufficient`), action `none`, no alert.
  Checks that found drift, acted, were skipped or alerted (recoveries included) are the
  drift history and stay, as do a check a routing rule names and the newest check (the
  next one compares itself with it to decide whether to alert).

In each history the newest `--keep-last` prunable records per question version (default 10)
stay whatever their age; the worker's `--keep-last` applies to all three. The older names
`--rule-retention-days` and `--rule-keep-last` still work. On the same stack:

```text
$ dgate drift prune --older-than-days 0 --keep-last 2 --dry-run
refund.eligible@v1: would delete 4 quiet drift checks created before 2026-12-12 10:04Z (kept 0 still referenced or newest, 2 among the newest 2)
ticket.queue@v1: would delete 4 quiet drift checks created before 2026-12-12 10:04Z (kept 0 still referenced or newest, 2 among the newest 2)
ticket.handling_minutes@v1: would delete 4 quiet drift checks created before 2026-12-12 10:04Z (kept 0 still referenced or newest, 2 among the newest 2)
```

## Reliability diagrams

`dgate calibration diagram DIR` writes one SVG per question version: raw confidence and,
when one is active, the calibrated confidence, with the number of decisions in each bin
underneath. No plotting library is involved and the output is deterministic, so diagrams
can be committed and diffed. `dgate simulate run --diagrams DIR` draws one per question and
phase, scored with the calibrator that was active at each decision. From the committed
seed-7 simulation, `ticket.queue` before and after drift:

| steady | drift |
| --- | --- |
| ![ticket.queue, steady phase](reports/diagrams/ticket.queue-steady.svg) | ![ticket.queue, drift phase](reports/diagrams/ticket.queue-drift.svg) |

[docs/STATISTICS.md](STATISTICS.md) explains every statistical method in the project,
what each one guarantees and where each guarantee stops.
