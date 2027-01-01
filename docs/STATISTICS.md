# The statistics behind decision-gate

decision-gate makes one promise: *the decisions it automates are wrong no more often than
the error budget you set, with a stated confidence, on traffic like the traffic it learned
from.* This page explains every statistical piece that promise rests on, what each one
guarantees, and where each guarantee stops. Everything is implemented in plain numpy in
this repository (no scipy, no scikit-learn), and every guarantee below comes with its
assumption spelled out.

Contents: [the core quantity](#1-the-core-quantity) ·
[measuring calibration](#2-measuring-calibration) ·
[calibrators](#3-calibrators-and-honest-evaluation) ·
[thresholds with a guarantee](#4-thresholds-with-a-guarantee) ·
[conformal answer sets](#5-conformal-answer-sets) ·
[drift](#6-drift-when-the-guarantee-stops-holding) ·
[shadow comparisons](#7-comparing-two-models) ·
[what the simulator shows](#8-what-the-simulator-shows) ·
[label delay](#9-label-delay) ·
[segments](#10-segments) ·
[assisted labels](#11-assisted-labels) ·
[limits](#12-what-is-not-guaranteed)

## 1. The core quantity

Every question kind (`predicate`, `choice`, `score`) reduces to one pair per decision:

- `c`: the confidence the backend gave *its own answer*;
- `y`: whether that answer turned out correct (for `score` questions, within the
  question's `tolerance`).

Calibration, thresholds and drift are all statements about the relationship between `c`
and `y`. A model is *calibrated* when, among decisions where it says `c = 0.8`, about 80%
are correct. Models that report their own confidence, LLMs especially, are usually
overconfident; the fake backend is overconfident by default (`overconfidence=2.0`) so that
the problem is always visible in the demo.

## 2. Measuring calibration

`dgate calibration report`, `GET /v1/calibration/metrics` and `src/decision_gate/metrics.py`.

| Metric | Definition | Why it is there |
| --- | --- | --- |
| Reliability bins | Group decisions by `c`; per bin, mean `c` vs. observed accuracy | The picture: the reliability diagram |
| ECE | `sum_b (n_b / n) * abs(acc_b - conf_b)` | One number for "how far off" |
| MCE | `max_b abs(acc_b - conf_b)` | The worst bin, which ECE averages away |
| Brier score | `mean((c - y)^2)` | No binning choice; rewards calibration and sharpness |
| Log loss | `-mean(y log c + (1 - y) log(1 - c))` | Punishes confident mistakes hardest |

ECE depends on the binning and is biased upward on small samples (sampling noise alone puts
points off the diagonal). Two mitigations are built in: a seeded **percentile bootstrap**
gives a 95% interval for ECE, and the drift monitor acts on the *lower* end of that
interval, not the point estimate. Reports can split by backend and model version, so two
models are always compared on their own decisions.

`dgate calibration diagram` draws the reliability diagram as a standalone SVG: raw
confidence against the active calibrator, with a strip showing how many decisions fell in
each bin, because a point far from the diagonal backed by a handful of decisions means
little.

## 3. Calibrators and honest evaluation

`src/decision_gate/calibrators.py`, `src/decision_gate/refit.py`.

A calibrator maps `c` to a probability that can be trusted. Three are implemented:

- **Platt scaling**: `p = sigmoid(a * logit(c) + b)`, fitted by Newton's method on the
  cross-entropy with Platt's smoothed targets. Two parameters: little data needed, but it
  can only stretch and shift the curve.
- **Isotonic regression**: the best non-decreasing step function (pool adjacent
  violators), interpolated between steps. Fixes any monotone distortion; needs more data
  (the `auto` method only considers it from 200 training decisions).
- **Temperature scaling**: divides the log-probabilities of the full answer distribution
  by one temperature `T`. It never changes which answer wins, only its probability.
  Predicate and choice questions only.

**Evaluation is chronological and held out.** The refit job sorts labeled decisions by
decision time, fits on the oldest 70% and scores on the newest 30%. A random split would
leak future traffic into training and flatter every method. A new fit is activated only
if its held-out log loss beats both the raw confidences and the incumbent: the currently
active calibrator, or the raw confidences when none is active (Brier breaks exact ties).
The registry keeps every fit, so a bad activation can be rolled back.

**The paired comparison with the incumbent.** Every fit stores a paired comparison
(`evaluation.comparison`): on each held-out decision `i`, `d_i = loss_incumbent(i) -
loss_candidate(i)`, the difference in per-decision log loss. Its mean is the improvement
in held-out log loss; its standard error is `sd(d) / sqrt(n)`. Pairing matters: most of
the decision-to-decision variation in log loss (hard items are expensive for every
calibrator) is shared and cancels, so the comparison is far more sensitive than comparing
two separately estimated means.

Two opt-in knobs turn the comparison into a stricter promotion rule, to avoid replacing a
calibrator for a negligible gain (every activation moves the scores the routing thresholds
were selected on):

- `min_improvement` (nats per decision): the improvement must exceed this margin.
- `improvement_confidence` (e.g. 0.95): the one-sided lower confidence bound
  `mean(d) - z * sd(d) / sqrt(n)` must exceed the margin, instead of the mean itself. The
  bound is a normal approximation to the mean, reasonable for the hundreds of held-out
  decisions a refit normally has; with one held-out decision there is no spread and
  nothing can be promoted.

Both are waived when the active calibrator no longer beats the raw confidences on the
held-out data: it has no gain left to protect, and keeping it would be worse than no
calibrator at all.

**Why they are off by default.** Log loss averages over every score, while routing depends
on how well the calibrator ranks and scales the few scores near the auto threshold. In the
seed-7 simulation, `--improvement-confidence 0.95` kept `ticket.queue`'s Platt calibrator
on day 28 instead of an isotonic fit that improved held-out log loss by only 0.0020 nats
(95% lower bound -0.0027). That is the rule doing its job by its own measure, but the auto
tier under the kept calibrator then automated more and erred more in days 29-35: 71/1133
= 6.3% (95% CI 4.9%-7.8%) against 41/766 = 5.4% (3.9%-7.2%) in the default run, with a 5%
budget. One seed and overlapping intervals are not proof of harm, but they are no evidence
of a benefit either, so the default stays "strictly better" and the stricter rule is there
for teams whose refits churn on noise. `dgate simulate run --improvement-confidence 0.95`
reproduces the comparison.

**Promotion on the routing tail (opt-in).** `calibrator_promotion: routing` on a routing
policy measures what the scores are used for. The refit replays the policy's threshold
selection for the candidate and the incumbent: each selects an auto threshold with the
fixed-sequence test of section 4 on the labeled decisions routing would let it use (a
calibrator that can reorder decisions loses its own training decisions, so a fresh
isotonic fit selects on far fewer than one fitted weeks ago), up to the newer half of the
held-out split. On that newer half, decision `i` is worth

```
v_i = 1                 if automated and right
v_i = 1 - 1/budget      if automated and wrong
v_i = 0                 if routed to a person
```

and `mean(v)`, the net coverage, is `coverage * (1 - error_rate / budget)`: zero for a tier
that errs at exactly the budget, negative above it. The paired difference
`d_i = v_i(candidate) - v_i(incumbent)` gets a normal-theory interval at the policy's
`confidence`. A lower bound above zero promotes the candidate (it must still beat the raw
scores on log loss), an upper bound below zero rejects it, and anything else, including a
tie (two strictly increasing calibrators always automate the same decisions), leaves the
decision to the log-loss rule above. Without an active calibrator the incumbent is the
raw scores, or, under `require_calibrator: true`, a tier that automates nothing.

The bar is high because the measurement is noisy: an error costs `1/budget` decisions (20
at 5%), and the labeled decisions are not a random sample once routing is live. A first
version that promoted on any positive difference acted on that noise. On seed 1 it
rejected the first `ticket.queue` calibrator against the raw scores (net coverage gain
-0.106, standard error 0.081), so with `require_calibrator` nothing was automated for a
week. On day 28 it promoted an isotonic fit on a gain well inside the noise (+0.045,
standard error 0.114) whose live auto tier was much smaller, then rejected the fits log
loss preferred. Steady-phase coverage fell from 64.2% to 12.2% (true error 4.3% to 1.5%,
both within the 5% budget).

With the shipped rule, the default simulation (seed 7) and seeds 1-3, both questions, ran
40 refits with `calibrator_promotion: routing`. The tail was clear 10 times (better each
time, never worse), inconclusive 9 times and tied 21 times. It overruled log loss once:
seed 7, `ticket.queue`, day 42, while drift had already suspended the auto tier, an
isotonic fit 0.0030 nats worse on log loss was promoted with a net-coverage gain of +0.505
(95% bounds +0.284 to +0.725). The auto tiers' coverage and true error were identical to
the default runs in all four seeds; the only visible change was seed 7's drift phase,
where the new calibrator's verify threshold sent 4.3% of drifted decisions to a person
instead of verify. So in the simulator the rule is safe and rarely changes anything: the
simulated model's miscalibration is smooth enough that log loss and the auto tier agree.
Where they clearly disagree, as in the guide's 20%-budget example (an isotonic fit worse
on log loss whose auto tier erred 10.8% against the incumbent's 15.9%), the tail decides.

A diagram drawn with `dgate calibration diagram` scores the active calibrator on *all*
labels, including the ones it was fitted on, so it looks better than the held-out numbers;
those held-out numbers, stored with every fit, are the honest ones. The simulator's
diagrams (section 8) do not have this problem: each decision is scored with the calibrator
that was active when it was made.

## 4. Thresholds with a guarantee

`src/decision_gate/thresholds.py`, `src/decision_gate/bounds.py`, `src/decision_gate/selection.py`.

The routing policy states an error budget, e.g. `max_error_rate: 0.05` at `confidence:
0.95`. A decision is automated when its calibrated score is at least the auto threshold.
The question is which threshold to pick.

**The naive answer overfits.** "The lowest threshold whose observed precision is at least
95%" tests many thresholds on the same labels; some pass by luck, and the lowest lucky one
is selected.

**What decision-gate does instead: fixed-sequence testing with an exact bound.**

1. Order the candidate thresholds from highest to lowest. The order depends only on the
   scores, never on the labels.
2. For each candidate, accept the decisions at or above it: `k` correct out of `n`. Test
   the null hypothesis "precision below the target" by computing a one-sided lower
   confidence bound on precision. The default is the **Clopper-Pearson** bound, the exact
   inversion of the binomial test, computed by bisection on the regularized incomplete
   beta function. **Wilson** (closed form, tighter, but its coverage can dip below nominal)
   is available.
3. Reject while the bound is at least the target; stop at the first candidate that fails.
   The last rejected candidate is the threshold.

Because the sequence is fixed in advance, testing it this way controls the family-wise
error rate at `1 - confidence` with no multiplicity correction. **The guarantee:** if the
labeled decisions are an i.i.d. sample of the traffic the threshold will be used on, then
with probability at least `confidence` the selected threshold's true precision is at least
the target. Minimum sample sizes (`min_labeled`, `min_accepted`) keep it from automating on
a thin slice of data, and below them nothing is automated.

**Data hygiene.** Scores used for selection come from the active calibrator, so the
calibrator's own training decisions would make the selection optimistic. They are
excluded, except where the calibrator provably cannot change which decisions are accepted
(a strictly increasing map such as Platt with a positive slope, or temperature scaling on
two labels); then the accepted sets are identical to the raw ones and the test is the same
test, so the data is reused. A chronological holdout then reports what the selected
threshold achieved on newer decisions.

The verify tier uses the same procedure with its own, looser budget
(`verify_max_error_rate`); a share of automatable decisions (`verify_sample_rate`) is sent
to verify anyway, so the auto tier keeps producing labels.

## 5. Conformal answer sets

`src/decision_gate/conformal.py`.

For decisions that go to a person, decision-gate can attach a *set* of answers that
contains the true one with probability at least `1 - alpha`, whatever the model and
however badly calibrated it is. Split conformal on `n` labeled decisions:

1. score each decision's true label with a nonconformity score;
2. take `q`, the `ceil((n + 1)(1 - alpha))`-th smallest score (infinite if that rank is
   above `n`: too few decisions to promise the coverage, so every label is in);
3. a new decision's set is every label scoring at most `q`.

Then `P(true label in set) >= 1 - alpha`, and at most `1 - alpha + 1/(n + 1)` without
ties. Two scores: **LAC** (`1 - p(label)`, the smallest sets on average, possibly empty)
and **APS** (cumulative probability of this and every more probable label; never empty,
larger on hard inputs). The guarantee is *marginal* (on average over decisions) and
assumes exchangeability between calibration and future decisions.

## 6. Drift: when the guarantee stops holding

`src/decision_gate/drift.py`, `src/decision_gate/drift_monitor.py`.

Sections 4 and 5 assume tomorrow looks like yesterday. Drift monitoring checks that
assumption with four signals over a current window against a reference window:

| Signal | Needs labels? | Fires when |
| --- | --- | --- |
| Score PSI | no | PSI of raw confidences > `max_score_psi` (0.25) |
| Outcome-mix PSI | yes | PSI of the true-answer distribution > `max_label_psi` (0.25) |
| ECE | yes | the *lower* end of the window's 95% bootstrap ECE interval > `max_ece` (0.05) |
| Auto-tier error | yes | the lower confidence bound on the error rate above the auto threshold > the budget |

PSI is `sum((q - p) * ln(q / p))` over bins whose edges are the reference window's
quantiles (so each bin holds a similar share of the reference, and the PSI depends only on
ranks); empty bins are floored at `1e-4`. The score PSI needs no labels, so it is the
earliest warning; the auto-tier error check is the one tied directly to the promise.

On drift, the default action is to **tighten**: re-select the auto threshold on the
window's own labels, or **suspend** the auto tier when there are too few of them. A routing
refresh cannot loosen a tightened rule while drift lasts, and when a refit activates a new
calibrator during drift, the refresh holds the auto tier until a drift check under the new
calibrator re-selects the threshold on the window's labels. Signed webhooks report
`drift.detected` and `drift.recovered`.

## 7. Comparing two models

`src/decision_gate/shadow.py`.

A candidate backend answers the same inputs in shadow. Raw confidences are not comparable
across models, so each side gets its own calibrator, fitted and evaluated with the same
chronological split, and then:

- **accuracy** is compared with **McNemar's exact test** on the paired decisions (only the
  items where exactly one model was right carry information; under the null each such
  item is a fair coin, so the smaller count is `Binomial(b + c, 1/2)`);
- **auto-tier coverage** is compared by running the router's threshold selection for each
  side under the question's policy.

The verdict is `promote` only if the candidate is not significantly less accurate, does not
automate meaningfully less, and is significantly more accurate or automates meaningfully
more; `keep` otherwise; `insufficient` with too few paired labels.

**Per segment.** For a question with segments, McNemar's test also runs within each of the
`k` declared segments, each at `alpha / k`. Bonferroni keeps the chance that *any* segment
blocks a candidate that is truly as good everywhere at most `alpha`, whatever the
dependence between segments, at the cost of power in small segments: 200 held-out pairs
with 30 discordant ones can detect a large regression, not a few points. A segment that
does not block is not shown to be as good, only not shown to be worse. With the policy's
segment gate (section 10), each side's auto tier is also selected and gated on the held-out
half as a routing refresh would gate it; as for the pooled tiers, selecting and measuring
on the same half flatters both sides equally.

## 8. What the simulator shows

`dgate simulate run` drives the real service, review queue, refit job, routing refresh and
drift monitor over synthetic traffic whose true answers are known, so it can report the
auto tier's **true** error rate rather than an estimate. The committed run
([simulation-seed-7.md](reports/simulation-seed-7.md), seed 7, 200 decisions per day per
question, model overconfidence 2.0) gives:

- `refund.eligible` (10% budget): 94.4% automated in the steady phase with a true error
  rate of 4.9% (95% CI 4.1%-5.8%). After drift starts, the error on automated decisions
  rises to 11.5% until the monitor suspends the auto tier at the end of day 42.
- `ticket.queue` (5% budget): 67.4% automated at a true error of 5.3% (95% CI
  4.3%-6.4%), which the report flags as *not distinguishable* from the budget rather than
  within it. Drift is detected after four days of drifted traffic.

The second case is the guarantee working as stated, not a failure of it: thresholds are
selected with 95% confidence on a finite sample, so a true rate at or slightly above the
budget is possible some of the time, and the report shows the interval instead of hiding
it. The window between the start of drift and detection is the cost of needing enough new
labels to be sure; smaller windows react faster and raise more false alarms.

Reliability diagrams for every phase of that run, drawn with the calibrator active at each
decision (so out of sample), are in [reports/diagrams](reports/diagrams):

| | steady | drift |
| --- | --- | --- |
| `refund.eligible` | ![refund steady](reports/diagrams/refund.eligible-steady.svg) | ![refund drift](reports/diagrams/refund.eligible-drift.svg) |
| `ticket.queue` | ![ticket steady](reports/diagrams/ticket.queue-steady.svg) | ![ticket drift](reports/diagrams/ticket.queue-drift.svg) |

In the steady phase the calibrated curve sits close to the diagonal (ECE 0.007 and 0.016
against 0.045 and 0.102 raw); under drift both curves fall below it, which is exactly what
the ECE and auto-error signals pick up.

Regenerate them with:

```bash
uv run dgate simulate run --markdown docs/reports/simulation-seed-7.md --diagrams docs/reports/diagrams
```

## 9. Label delay

`src/decision_gate/label_delay.py`.

Every estimate above treats the labeled decisions as a sample of the traffic. Labels that
arrive late break that in a specific way: at any moment, a recent decision carries only
its fast labels. If the fast and the slow labels have the same error rate at a given
score, recent decisions are still a fair (smaller) sample. If they do not, recent labeled
decisions are biased: towards errors when wrong answers are reported first (complaints),
away from them when errors surface later (chargebacks, audits), which is the case that
makes an auto threshold look safer than it is.

**Measuring the delay.** The delay of a label is `observed_at` minus the decision time.
Decisions older than a settle period (default 7 days) are treated as settled, and only
their labels enter the quantiles, the test and the suggestion: a younger decision could
contribute only its fast labels and would pull every number towards zero. A label slower
than the settle period itself is reported as a note, since the settle period then hides
part of the pipeline. The suggested maturity is the 95th percentile of each outcome
source's settled delays, the slowest source deciding, rounded up to an hour. Taking it
per source matters: in the simulator, reviews outnumber delayed outcomes about 40 to 1,
so the pooled 95th percentile is under four hours, while the outcome feed that labels the
auto tier takes three days.

**Testing whether late labels differ.** Split the settled labels at a delay `s` (default:
the median) into early and late. Comparing their error rates directly is confounded:
early labels mostly come from reviews of low-confidence decisions and late ones from
outcomes of automated, high-confidence ones, so late labels look better whatever the
pipeline does. The test therefore stratifies by raw confidence (ten equal-count strata,
chosen from the scores only) and builds one 2x2 table per stratum `k`: `a_k` late errors,
`b_k` late correct, `c_k` early errors, `d_k` early correct, `n_k` in all. The
Cochran-Mantel-Haenszel statistic

`CMH = (|Σ (a_k - E[a_k])| - 1/2)² / Σ Var(a_k)`, with
`E[a_k] = (a_k + b_k)(a_k + c_k) / n_k` and
`Var(a_k) = (a_k + b_k)(c_k + d_k)(a_k + c_k)(b_k + d_k) / (n_k² (n_k - 1))`,

is chi-square with one degree of freedom under "at the same score, late labels are as
often wrong as early ones"; strata without both groups or both outcomes carry no
information and drop out. The Mantel-Haenszel common odds ratio
`Σ (a_k d_k / n_k) / Σ (b_k c_k / n_k)` gives the direction: above 1, late labels are
more often wrong. The test is about the pooled direction; differences that cancel across
strata are not detected.

In the seed-7 simulation (35 days, no drift), `ticket.queue`'s early labels were 11.2%
wrong and its late ones 6.4%, but within strata the test found nothing (odds ratio 1.41,
p = 0.53): the gap was the score difference between the tiers, which is how the
simulator generates labels.

**Using it.** `label_maturity_hours` on a routing policy makes the routing refresh select
thresholds (and conformal sets) only on decisions at least that old, and the worker
refits on the same cutoff. The guarantee of section 4 then applies to settled traffic: a
sample without the delay bias, but older by the maturity, so it leans more on drift
monitoring for what changed since. In the default seed-7 run with
`label_maturity_hours: 72` added to the `defaults` of a copy of
[examples/routing.yaml](../examples/routing.yaml) (`dgate simulate run -r <copy>`), the day-21 calibrators were fitted on 3,600 labeled decisions instead of
4,200, and the steady auto tiers erred about as often as in the default run
(`refund.eligible` 130/2643 in both; `ticket.queue` 88/1843 = 4.8%, 95% CI 3.8%-5.8%,
against 100/1888 = 5.3%, 4.3%-6.4%). That is one seed with overlapping intervals, and the
simulator's delay is not informative, so the run shows the cost (fewer, older labels) and
that nothing breaks, not a benefit. The maturity is for pipelines where the test fires.

## 10. Segments

A question can declare a field of its input that splits its traffic into segments (see the
[guide](GUIDE.md#segments)).

**The corrections.** With `q` the pooled calibrated probability, segment `s` gets
`sigmoid(a_s * logit(q) + b_s)`. `a_s` and `b_s` maximise the likelihood of the segment's
training labels times a Gaussian prior centred on "no correction": `a_s ~ N(1, 0.25^2)`,
`b_s ~ N(0, 0.5^2)`. At 80% accuracy one label carries 0.8 * 0.2 = 0.16 units of Fisher
information on the shift and the prior carries `1 / 0.5^2 = 4`, so the prior on the shift
weighs about as much as 25 labels. The prior is a fixed choice, not one estimated from the
data.

**When they are used.** Splitting traffic always fits the training data better, so `auto`
asks for a clear held-out gain over the pooled calibrator: a one-sided 95% lower bound on
the paired log-loss difference above zero. Simply taking the lower held-out log loss is not
enough. On 60 simulated datasets per row (70% training, 30% held out):

| Segment | Labels | Mean gain (nats) | Lower log loss | Clear at 95% |
| --- | ---: | ---: | ---: | ---: |
| refund category | 1,400 | -0.0012 | 35% | 2% |
| refund category | 4,200 | +0.0007 | 65% | 12% |
| refund category, second half drifted | 5,600 | +0.0189 | 100% | 97% |
| ticket channel (uninformative) | 1,400 | -0.0018 | 25% | 0% |
| ticket channel (uninformative) | 4,200 | -0.0005 | 32% | 5% |

The test is conservative when segments differ a little, and decisive when the mix has moved,
which is when a pooled calibrator is most wrong. A segmented calibrator can reorder
decisions, so its training decisions are never reused for threshold selection.

**The gate** (`min_segment_labeled`). Segments with too few eligible labels are removed
*before* selection. That depends on how many labels there are, not on what they say, so the
fixed-sequence test keeps its guarantee for the traffic that remains. A segment is then also
held back if the one-sided bound puts its precision above the threshold below the target.
This step looks at outcomes, but when the segment really is over budget, removing it can
only lower the error rate of the rest: if the whole is within the budget and one part is
above it, the remainder is below it. With probability up to one minus the confidence, a
segment exactly at the budget is held back by chance, which costs reviews, and can leave the
remainder slightly worse than the whole.

**What it does not give you.** `auto` for a segment means "enough labels and no evidence
against it". A segment with 50 labels and a true error rate of 15% against a 10% budget will
often pass. Budgets per segment need the segment to be its own question.

**In the simulator** (`--segments`, totals over seeds 7, 1, 2 and 3), the true auto error on
`refund.eligible` fell from 4.9% to 3.7% in the steady phase and from 9.4% to 3.6% under
drift. Coverage fell from 94.8% to 85.2% and from 47.0% to 43.3%. Most of the drift effect is
the marketplace line, which nobody declared: all 2,780 of its decisions went to people. The
simulator's category is a good segment by construction. On `ticket.queue` the declared
channel says nothing about difficulty; its corrections were never activated, no channel was held
back, and the results are the same as without segments, including a 9.2% true error under
drift that segments on the wrong field do nothing about.

## 11. Assisted labels

A reviewer who revealed the model's answer before deciding (see the
[guide](GUIDE.md#blind-and-assisted-labels)) gives an assisted label. Model it as: with
probability `d` they *defer* (take the model's answer), otherwise they answer as a blind
reviewer would, and whether they defer does not depend on whether the model is right at a
given confidence. At a decision where blind reviewers find the model wrong with probability
`e`:

- `P(disagree) = (1 - d) e`. Every disagreement is blind evidence;
- `P(agree) = d + (1 - d)(1 - e)`, of which `(1 - d)(1 - e)` is blind agreement.

`revealed_labels: correct` keeps every disagreement and keeps each agreement with
probability `pi = (1 - d)(1 - e) / (d + (1 - d)(1 - e))`. The kept labels then hold
disagreements at rate `(1 - d) e` and agreements at rate `(1 - d)(1 - e)` per assisted
decision: a blind sample of `1 - d` of them, with error rate `e`. So fits and the
fixed-sequence test (section 4) see data distributed like blind labels. The test stays
exact because the kept labels are still whole labels, not weights.

`d` is estimated from `O`, the disagreements observed, and `X = sum of e_i` over the
assisted decisions, with `e_i` from an isotonic fit on every other label:
`E[O] = (1 - d) X`, so `d = 1 - O / X`. `O` is a sum of independent Bernoulli variables, and
a binomial with the same mean is at least as spread out (Hoeffding, 1956). So a
Clopper-Pearson lower bound `O_low` on the binomial count gives a one-sided upper bound
`d_up = 1 - O_low / X`, and the correction uses `d_up`. `pi` falls as `d` rises, so an
overestimate keeps fewer agreements and makes the kept labels err *more* than blind ones,
which errs on the side of automating less. The uncertainty in the `e_i` themselves is not
in the bound: they come from an isotonic fit on the labels that are not assisted, and an
`e` that is too low makes `d` look smaller (the risky way), one that is too high makes it
look larger.

Kept agreements are chosen by comparing a hash of the decision id with `pi`, not by a
random draw, so the same labels always give the same kept set. In the simulator (guide,
[correcting assisted labels](GUIDE.md#correcting-assisted-labels-for-deference)), the
correction kept `ticket.queue` within its 5% budget on all four seeds, at 3.2% true error
with reviewers who defer 80% of the time and 3.8% at 40%. It automated 32.4% and 51.3% of
the traffic, against 21.7% when assisted labels are left out.

## 12. What is not guaranteed

- **Non-i.i.d. labels.** If outcomes arrive only for some kinds of decisions (for example,
  only disputed refunds get a label), every estimate above is biased toward that subset.
  The verify sample exists to keep an unbiased trickle of labels from the auto tier, but
  it cannot fix labels that are missing for reasons tied to correctness. Label maturity
  (section 9) fixes labels that are *late* for such reasons, not labels that never come.
- **Wrong labels.** Reviewer mistakes are counted as truth. The simulator's
  `--reviewer-accuracy` shows the effect; decision-gate does not model label noise.
- **Per-decision coverage.** Conformal sets and thresholds are guarantees on average over
  decisions, not for any single one, and not per segment (section 10) unless a segment is
  its own question.
- **Sudden drift.** Detection needs a window of new traffic and labels; decisions made
  between the change and its detection are covered only by the old guarantee.
- **Repeated selection.** Each refresh is a new test on overlapping data. The per-refresh
  guarantee holds, but over many refreshes the chance that *some* selection was unlucky
  grows; drift monitoring on fresh labels is the backstop.
