"""Routing tiers: whether a decision is automated, checked by a person, or decided by one.

Every decision lands in one of three tiers:

* ``auto``: the calibrated probability that the answer is correct clears the threshold
  selected for the question's error budget, so the answer is used as is;
* ``verify``: a person confirms the proposed answer (cheap: they check, not decide). This
  covers scores between the verify and auto thresholds, plus a random sample of
  automatable decisions, which keeps an unbiased stream of labels flowing from the auto
  tier. Without it the only labels would come from decisions people already looked at,
  and calibration would drift toward the hard cases;
* ``human``: a person decides from scratch. Anything the gate cannot vouch for goes here:
  no policy, no calibrator yet, too few labels, a rule selected under a different policy
  or calibrator, or a score below every threshold.

For a question that declares segments, ``min_segment_labeled`` also asks for evidence about
the *kind* of input: a decision that clears the auto threshold still goes to ``verify``
while its segment has too few labels, or its labels say it errs above the budget.

The policy (error budget, confidence, minimum sample sizes, sampling rate) is
configuration, kept in a YAML file. The thresholds are *data*: a refresh job selects
them from labeled decisions with the fixed-sequence test in :mod:`decision_gate.thresholds`
and stores them as a routing rule. A rule remembers the policy fingerprint and the
calibrator it was selected under, and the router refuses to apply it once either has
changed: a threshold only means something on the scores it was selected on.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from decision_gate.assisted_labels import RevealedLabels, describe_mode
from decision_gate.backends.base import answer_key
from decision_gate.bounds import BoundMethod
from decision_gate.calibrators import (
    AnyCalibrator,
    CalibrationError,
    TemperatureScaler,
    load_calibrator,
)
from decision_gate.conformal import ConformalError, ConformalMethod, ConformalPredictor
from decision_gate.db.models import CalibratorRecord, RoutingRuleRecord
from decision_gate.db.repository import (
    CalibratorRepository,
    DriftCheckRepository,
    RoutingRuleRepository,
)
from decision_gate.drift import DriftConfig, DriftConfigError, parse_drift
from decision_gate.label_delay import maturity_cutoff
from decision_gate.questions import Answer, ChoiceQuestion, QuestionCatalog, ScoreQuestion
from decision_gate.refit import RoutingTail
from decision_gate.reviews import Clock, as_utc, utc_now
from decision_gate.selection import AnyQuestion, GateAnalyzer, SelectionError

Tier = Literal["auto", "verify", "human"]
TIERS: tuple[Tier, ...] = ("auto", "verify", "human")


class RoutingConfigError(ValueError):
    """The routing file is missing, unreadable or invalid."""


class RoutingPolicy(BaseModel):
    """How one question is routed. Every field has a conservative default."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_error_rate: float = Field(
        default=0.05,
        gt=0,
        lt=1,
        description="Error budget of the auto tier: the highest tolerated error rate.",
    )
    confidence: float = Field(
        default=0.95,
        ge=0.5,
        lt=1,
        description="Confidence that the auto tier's error rate is within the budget.",
    )
    bound: BoundMethod = "clopper-pearson"
    min_labeled: int = Field(
        default=200,
        ge=1,
        description="Fewest eligible labeled decisions before anything is automated.",
    )
    min_accepted: int = Field(
        default=100, ge=1, description="Fewest decisions a candidate threshold must accept."
    )
    require_calibrator: bool = Field(
        default=True,
        description="Send everything to a human until a calibrator is active. Turning this "
        "off routes on raw backend confidence, which is only safe for a backend already "
        "known to be calibrated.",
    )
    verify_max_error_rate: float | None = Field(
        default=None,
        gt=0,
        lt=1,
        description="Looser error budget for the verify tier. Unset: no verify threshold, so "
        "decisions below the auto threshold go to a human.",
    )
    verify_sample_rate: float = Field(
        default=0.05,
        ge=0,
        le=1,
        description="Fraction of automatable decisions sent to verify anyway, for labels.",
    )
    conformal_alpha: float | None = Field(
        default=None,
        gt=0,
        lt=1,
        description="Attach split-conformal answer sets (miss rate alpha) to decisions a "
        "person handles. Choice and predicate questions only.",
    )
    conformal_method: ConformalMethod = "lac"
    label_maturity_hours: float | None = Field(
        default=None,
        gt=0,
        le=24 * 366,
        description="Select thresholds and refit only on decisions at least this many hours "
        "old, so their slow labels have arrived. 'dgate outcomes delay' suggests a value and "
        "tests whether late labels differ. Unset: every labeled decision counts.",
    )
    calibrator_promotion: Literal["log_loss", "routing"] | None = Field(
        default=None,
        description="How the worker's refits decide whether a new calibrator replaces the "
        "active one. 'routing' also replays this policy's auto-threshold selection on the "
        "held-out labels, and lets a clear difference in the resulting auto tiers (at this "
        "policy's confidence) promote or reject the new fit; otherwise held-out log loss "
        "decides, as with 'log_loss' (the same as unset).",
    )
    revealed_labels: RevealedLabels | None = Field(
        default=None,
        description="What threshold selection, the worker's refits and drift re-selection "
        "do with labels from reviewers who asked to see the model's answer before deciding "
        "a human item (answer_exposure 'revealed'). Those labels tend to agree with the "
        "model, so they make it look better than it is. 'exclude' leaves them out; every "
        "other label still counts. 'correct' estimates how often those reviewers deferred "
        "to the model (against the other labels) and keeps every disagreement and the "
        "share of agreements a blind reviewer would have given. 'use' (the same as unset) "
        "counts them like any other.",
    )
    min_segment_labeled: int | None = Field(
        default=None,
        ge=1,
        description="For questions that declare segments (segment_by): automate a segment "
        "only with at least this many eligible labeled decisions of its own and no evidence "
        "that it errs above the budget. Its other decisions that clear the auto threshold "
        "go to verify, which labels them. Unset: segments are not gated.",
    )

    @model_validator(mode="after")
    def _check_budgets(self) -> RoutingPolicy:
        if self.verify_max_error_rate is not None and (
            self.verify_max_error_rate <= self.max_error_rate
        ):
            raise ValueError("verify_max_error_rate must be larger than max_error_rate")
        return self

    @property
    def exclude_revealed(self) -> bool:
        """Whether labels given with the model's answer revealed are left out."""
        return self.revealed_labels == "exclude"

    @property
    def target_precision(self) -> float:
        return 1.0 - self.max_error_rate

    def routing_tail(self) -> RoutingTail | None:
        """The auto-tier rule refits promote on, when ``calibrator_promotion`` is 'routing'."""
        if self.calibrator_promotion != "routing":
            return None
        return self.auto_tail()

    def auto_tail(self) -> RoutingTail:
        """This policy's auto-tier budget and selection settings, as a refit reads them."""
        return RoutingTail(
            max_error_rate=self.max_error_rate,
            confidence=self.confidence,
            bound=self.bound,
            min_labeled=self.min_labeled,
            min_accepted=self.min_accepted,
            require_calibrator=self.require_calibrator,
            min_segment_labeled=self.min_segment_labeled,
        )

    def stored(self) -> dict[str, Any]:
        """The policy as rules store it and as its fingerprint hashes it.

        Fields added after rules were first stored are left out while unset, so a policy
        that does not use them keeps its fingerprint (and its rules stay valid) on upgrade.
        """
        data = self.model_dump(mode="json")
        for name in _OPTIONAL_SINCE_RELEASE:
            if data.get(name) is None:
                data.pop(name, None)
        return data

    def fingerprint(self) -> str:
        """Stable hash of the policy; a rule is only valid under the policy it was made for."""
        canonical = json.dumps(self.stored(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]


_OPTIONAL_SINCE_RELEASE = (
    "label_maturity_hours",
    "calibrator_promotion",
    "min_segment_labeled",
    "revealed_labels",
)


class RoutingConfig(BaseModel):
    """Routing policies by question id. ``default`` covers questions not listed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    default: RoutingPolicy | None = None
    questions: dict[str, RoutingPolicy] = Field(default_factory=dict)
    drift: DriftConfig = Field(default_factory=DriftConfig)

    def policy_for(self, question_id: str) -> RoutingPolicy | None:
        return self.questions.get(question_id, self.default)

    def unknown_questions(self, catalog: QuestionCatalog) -> list[str]:
        """Policies that name a question the catalog does not have (likely a typo)."""
        known = {q.id for q in catalog.questions}
        return sorted((set(self.questions) | set(self.drift.questions)) - known)


def parse_routing(raw: Any, *, source: str = "<data>") -> RoutingConfig:
    """Build the config, merging ``defaults`` into every per-question policy.

    The file has an optional ``defaults`` mapping (fields shared by every policy), an
    optional ``default`` policy for unlisted questions (``default: {}`` routes every
    question with the defaults; leave it out and unlisted questions always go to a human),
    and ``questions``, a mapping of question id to policy overrides. An optional ``drift``
    section configures drift monitoring (see :func:`decision_gate.drift.parse_drift`);
    it is not part of any policy fingerprint.
    """
    if raw is None:
        return RoutingConfig()
    if not isinstance(raw, dict):
        raise RoutingConfigError(f"{source}: expected a mapping")
    unknown = set(raw) - {"defaults", "default", "questions", "drift"}
    if unknown:
        raise RoutingConfigError(f"{source}: unknown keys {sorted(unknown)}")
    shared = raw.get("defaults") or {}
    questions = raw.get("questions") or {}
    if not isinstance(shared, dict) or not isinstance(questions, dict):
        raise RoutingConfigError(f"{source}: 'defaults' and 'questions' must be mappings")
    data: dict[str, Any] = {}
    if "default" in raw:
        data["default"] = {**shared, **(raw["default"] or {})}
    data["questions"] = {qid: {**shared, **(policy or {})} for qid, policy in questions.items()}
    try:
        drift = parse_drift(raw.get("drift"), source=source)
    except DriftConfigError as exc:
        raise RoutingConfigError(str(exc)) from exc
    try:
        return RoutingConfig.model_validate(data).model_copy(update={"drift": drift})
    except ValidationError as exc:
        raise RoutingConfigError(f"{source}: invalid routing policy\n{exc}") from exc


def load_routing(path: Path) -> RoutingConfig:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RoutingConfigError(f"cannot read {path}: {exc.strerror or exc}") from exc
    try:
        raw = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise RoutingConfigError(f"{path}: not valid YAML or JSON: {exc}") from exc
    return parse_routing(raw, source=str(path))


def sample_unit(decision_id: uuid.UUID) -> float:
    """A uniform number in [0, 1) derived from the decision id.

    Verify sampling uses this rather than a random draw so it is reproducible: the same
    decision always gets the same tier, and an auditor can recompute who was sampled.
    """
    digest = hashlib.sha256(b"dgate-verify-sample:" + decision_id.bytes).digest()
    return int.from_bytes(digest[:8], "big") / 2.0**64


# --- Refreshing rules -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RefreshResult:
    question_key: str
    rule: RoutingRuleRecord
    unchanged: bool = False
    """The refresh selected exactly the active rule again, so nothing new was stored and
    ``rule`` is the active one."""


# Every field of a rule that describes what was selected and why. Two rules that agree on
# all of them differ only in their id and creation time.
_RULE_CONTENT = (
    "policy_fingerprint",
    "policy",
    "calibrator_id",
    "auto_threshold",
    "verify_threshold",
    "conformal",
    "labeled",
    "eligible",
    "reason",
    "evaluation",
    "drift_check_id",
)


def _rule_content(rule: RoutingRuleRecord) -> str:
    """A canonical form of a rule's content. JSON columns come back from the database as
    plain lists and dicts (and PostgreSQL ``jsonb`` re-orders keys), so both sides go
    through the same JSON round trip before they are compared."""
    content = {name: getattr(rule, name) for name in _RULE_CONTENT}
    return json.dumps(content, sort_keys=True, default=str)


def same_rule(a: RoutingRuleRecord, b: RoutingRuleRecord) -> bool:
    """Whether two rules select the same thresholds from the same data for the same reason."""
    return _rule_content(a) == _rule_content(b)


class RoutingRefresher:
    """Select thresholds (and conformal sets) for each routed question and store them."""

    def __init__(
        self,
        config: RoutingConfig,
        analyzer: GateAnalyzer,
        calibrators: CalibratorRepository,
        rules: RoutingRuleRepository,
        drift_checks: DriftCheckRepository | None = None,
        *,
        clock: Clock = utc_now,
    ) -> None:
        self._config = config
        self._analyzer = analyzer
        self._calibrators = calibrators
        self._rules = rules
        self._drift_checks = drift_checks
        self._clock = clock

    async def active_calibrator_id(self, question: AnyQuestion) -> uuid.UUID | None:
        record = await self._calibrators.active(question.id, question.version)
        return record.id if record else None

    async def refresh(self, question: AnyQuestion) -> RefreshResult:
        policy = self._config.policy_for(question.id)
        if policy is None:
            raise SelectionError(f"no routing policy covers {question.id}")
        rule = await self._select(question, policy)
        await self._respect_drift(question, rule)
        active = await self._rules.active(question.id, question.version)
        if active is not None and same_rule(active, rule):
            # No new labels, same calibrator, same policy: the selection is deterministic,
            # so storing it again would only add a copy to the history every pass.
            return RefreshResult(question_key=question.key, rule=active, unchanged=True)
        stored = await self._rules.add_active(rule)
        return RefreshResult(question_key=question.key, rule=stored)

    async def _select(self, question: AnyQuestion, policy: RoutingPolicy) -> RoutingRuleRecord:
        rule = RoutingRuleRecord(
            id=uuid.uuid4(),
            question_id=question.id,
            question_version=question.version,
            policy_fingerprint=policy.fingerprint(),
            policy=policy.stored(),
            labeled=0,
            eligible=0,
            evaluation={},
            created_at=as_utc(self._clock()),
        )
        active = await self._calibrators.active(question.id, question.version)
        if active is None and policy.require_calibrator:
            rule.calibrator_id = None
            rule.reason = "no active calibrator; every decision goes to a human until one is fitted"
            return rule

        # With a label maturity, only decisions old enough for their slow labels to have
        # arrived are read; younger ones would contribute only their fast labels.
        until = maturity_cutoff(self._clock(), policy.label_maturity_hours)
        gate = policy.min_segment_labeled if question.segment_by is not None else None
        report = await self._analyzer.thresholds(
            question,
            target_precision=policy.target_precision,
            confidence=policy.confidence,
            bound=policy.bound,
            min_accepted=policy.min_accepted,
            holdout=0.0,
            until=until,
            min_segment_labeled=gate,
            revealed_labels=policy.revealed_labels,
        )
        basis = report.basis
        rule.calibrator_id = basis.calibrator.id if basis.calibrator else None
        rule.labeled = basis.labeled
        rule.eligible = basis.selection_count
        scores = basis.score_source
        if policy.label_maturity_hours is not None:
            # The hours, not the moving cutoff: a refresh that reads the same decisions
            # must produce the same rule (see same_rule).
            scores += f", decisions at least {policy.label_maturity_hours:g}h old"
        mode = describe_mode(policy.revealed_labels)
        if mode is not None:
            # The setting, not the count: the count changes only with the labels read.
            scores += f", {mode}"
        notes: list[str] = []
        evidence: dict[str, Any] = {}
        if report.segments is not None:
            evidence = {SEGMENTS_KEY: {n: e.as_dict() for n, e in report.segments.items()}}
            rule.evaluation = dict(evidence)
        if rule.eligible < policy.min_labeled:
            rule.reason = (
                f"{rule.eligible} eligible labeled decisions, fewer than min_labeled="
                f"{policy.min_labeled}; nothing is automated yet"
            )
            if basis.excluded_segments:
                rule.reason += (
                    f" ({basis.excluded_segments} more are in segments with fewer than "
                    f"min_segment_labeled={gate}, or in none)"
                )
            return rule

        selection = report.selection
        assert selection is not None  # eligible >= min_labeled >= 1
        rule.auto_threshold = selection.threshold
        rule.evaluation = {"auto": _selection_summary(selection), **evidence}
        if selection.threshold is None:
            notes.append(f"auto: none ({selection.reason})")
        else:
            notes.append(f"auto: {selection.reason}")
            held = [
                f"{name} ({_segment_why(e.as_dict(), policy)})"
                for name, e in (report.segments or {}).items()
                if e.status != "auto"
            ]
            if held:
                notes.append(f"not automated: {', '.join(held)}")

        if policy.verify_max_error_rate is not None:
            verify = await self._analyzer.thresholds(
                question,
                target_precision=1.0 - policy.verify_max_error_rate,
                confidence=policy.confidence,
                bound=policy.bound,
                min_accepted=policy.min_accepted,
                holdout=0.0,
                until=until,
                revealed_labels=policy.revealed_labels,
            )
            assert verify.selection is not None
            threshold = verify.selection.threshold
            if threshold is not None and rule.auto_threshold is not None:
                threshold = min(threshold, rule.auto_threshold)
            rule.verify_threshold = threshold
            rule.evaluation["verify"] = _selection_summary(verify.selection)
            notes.append(
                f"verify: {verify.selection.reason}" if threshold is not None else "verify: none"
            )

        if policy.conformal_alpha is not None and not isinstance(question, ScoreQuestion):
            try:
                conformal = await self._analyzer.conformal(
                    question,
                    alpha=policy.conformal_alpha,
                    method=policy.conformal_method,
                    holdout=0.0,
                    until=until,
                    revealed_labels=policy.revealed_labels,
                )
            except SelectionError as exc:
                notes.append(f"answer sets: none ({exc})")
            else:
                if conformal.predictor is not None and not conformal.predictor.is_trivial:
                    rule.conformal = conformal.predictor.params()
                notes.append(f"answer sets: {conformal.reason}")

        rule.reason = _clip(f"scores from {scores}; " + "; ".join(notes), 1000)
        return rule

    async def _respect_drift(self, question: AnyQuestion, rule: RoutingRuleRecord) -> None:
        """Never loosen a threshold that drift tightened while the drift is still there.

        A refresh selects on every labeled decision, most of them from before the drift, so
        on its own it would undo the tightening. While the latest drift check for the
        question still says ``drift``, the new rule keeps the stricter of the two auto
        thresholds (no threshold is the strictest). If the calibrator changed since the
        active rule, the auto tier is held instead (see :meth:`_hold_for_new_calibrator`).
        Once a check comes back ``ok``, a refresh may loosen again.
        """
        if self._drift_checks is None:
            return
        active = await self._rules.active(question.id, question.version)
        if active is None or active.drift_check_id is None:
            return
        latest = await self._drift_checks.latest(question.id, question.version)
        if latest is None or latest.status != "drift":
            return
        if active.calibrator_id != rule.calibrator_id:
            self._hold_for_new_calibrator(rule, active, latest.id)
            return
        hold = drift_hold(active)
        if hold is not None and rule.auto_threshold is not None:
            # Still waiting for a drift check under this calibrator: stay held, and keep
            # what the next check needs to re-select.
            self._hold_for_new_calibrator(rule, active, latest.id, hold=hold)
            return
        floor = active.auto_threshold
        if floor is None:
            stricter: float | None = None
        elif rule.auto_threshold is None:
            stricter = None
        else:
            stricter = max(floor, rule.auto_threshold)
        if stricter == rule.auto_threshold:
            rule.drift_check_id = active.drift_check_id
            return
        rule.auto_threshold = stricter
        if rule.verify_threshold is not None and stricter is not None:
            rule.verify_threshold = min(rule.verify_threshold, stricter)
        rule.drift_check_id = active.drift_check_id
        kept = "suspended" if stricter is None else f"kept at {stricter:.4f}"
        rule.reason = _clip(
            f"auto threshold {kept}: drift check {latest.id} still reports drift; " + rule.reason,
            1000,
        )

    @staticmethod
    def _hold_for_new_calibrator(
        rule: RoutingRuleRecord,
        active: RoutingRuleRecord,
        check_id: uuid.UUID,
        *,
        hold: dict[str, Any] | None = None,
    ) -> None:
        """Hold the auto tier when the calibrator changes while drift is still open.

        The floor a drift check set is a score under the calibrator it was set under, so it
        cannot be carried over to a new one. The threshold this refresh selected cannot be
        trusted either: it was selected on every label, most of them from before the drift.
        Installing it would let the API route on a looser rule until the next drift check
        replaced it. So the new rule automates nothing, keeps the drift link and records
        what the next drift check needs: whether the tier was automating at all (a
        suspended tier stays suspended) and the threshold this refresh selected (a
        re-selection on the drift window never goes below it).
        """
        rule.drift_check_id = active.drift_check_id
        selected = rule.auto_threshold
        if selected is None:
            # Nothing is automated anyway; keeping the drift link is all that is needed.
            return
        if hold is None:
            hold = {
                "previous_calibrator_id": (
                    str(active.calibrator_id) if active.calibrator_id else None
                ),
                "previous_auto_threshold": active.auto_threshold,
            }
        rule.evaluation = {
            **(rule.evaluation or {}),
            HOLD_KEY: {**hold, "check_id": str(check_id), "selected_auto_threshold": selected},
        }
        rule.auto_threshold = None
        rule.reason = _clip(
            f"auto tier held (selected {selected:.4f}): the calibrator changed while drift "
            f"check {check_id} still reports drift; a drift check under the new calibrator "
            "decides; " + rule.reason,
            1000,
        )


HOLD_KEY = "drift_hold"
"""Where a rule held by a calibrator change during drift records why (in ``evaluation``)."""


def drift_hold(rule: RoutingRuleRecord | None) -> dict[str, Any] | None:
    """The hold a refresh put on ``rule``'s auto tier when the calibrator changed during
    drift, or ``None`` if the rule is not held."""
    if rule is None or rule.auto_threshold is not None or rule.drift_check_id is None:
        return None
    hold = (rule.evaluation or {}).get(HOLD_KEY)
    return hold if isinstance(hold, dict) else None


SEGMENTS_KEY = "segments"
"""Where a rule keeps its evidence per segment (in ``evaluation``), when they are gated."""


def automated_segments(rule: RoutingRuleRecord) -> set[str] | None:
    """The segments ``rule`` may automate, or ``None`` when it does not gate segments."""
    evidence = (rule.evaluation or {}).get(SEGMENTS_KEY)
    if not isinstance(evidence, dict):
        return None
    return {name for name, e in evidence.items() if e.get("status") == "auto"}


def _segment_why(evidence: Mapping[str, Any] | None, policy: RoutingPolicy) -> str:
    labeled = evidence["labeled"] if evidence else 0
    if evidence is None or evidence["status"] == "few_labels":
        return f"{labeled} labeled, min_segment_labeled {policy.min_segment_labeled}"
    return (
        f"{evidence['errors']} of {evidence['accepted']} above the threshold were wrong, over "
        f"the {policy.max_error_rate:.1%} budget"
    )


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _selection_summary(selection: Any) -> dict[str, Any]:
    point = selection.selected
    return {
        "target_precision": selection.target_precision,
        "confidence": selection.confidence,
        "bound": selection.bound,
        "total": selection.total,
        "tested": selection.tested,
        "threshold": selection.threshold,
        "accepted": point.accepted if point else 0,
        "coverage": point.coverage if point else 0.0,
        "precision": point.precision if point else None,
        "lower_bound": point.lower_bound if point else None,
    }


# --- Routing at decision time -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Route:
    tier: Tier
    reason: str
    calibrated_confidence: float | None = None
    calibrator_id: uuid.UUID | None = None
    rule_id: uuid.UUID | None = None
    answer_set: list[Answer] | None = None


@dataclass(frozen=True, slots=True)
class _State:
    rule: RoutingRuleRecord | None
    calibrator_record: CalibratorRecord | None
    calibrator: AnyCalibrator | None
    calibrator_error: str | None
    predictor: ConformalPredictor | None


class Router:
    """Assign a tier to each new decision. Never raises for a routing problem: it routes
    the decision to a human and says why, because the gate failing closed must not mean
    the caller's request failing."""

    def __init__(
        self,
        config: RoutingConfig,
        rules: RoutingRuleRepository,
        calibrators: CalibratorRepository,
        *,
        cache_ttl_s: float = 5.0,
    ) -> None:
        self.config = config
        self._rules = rules
        self._calibrators = calibrators
        self._ttl = cache_ttl_s
        self._cache: dict[str, tuple[float, _State]] = {}

    def invalidate(self) -> None:
        """Forget cached rules and calibrators, e.g. right after a refresh or activation."""
        self._cache.clear()

    async def _state(self, question: AnyQuestion) -> _State:
        now = time.monotonic()
        cached = self._cache.get(question.key)
        if cached is not None and cached[0] > now:
            return cached[1]
        rule = await self._rules.active(question.id, question.version)
        record = await self._calibrators.active(question.id, question.version)
        calibrator: AnyCalibrator | None = None
        error: str | None = None
        if record is not None:
            try:
                calibrator = load_calibrator(record.method, record.params)
            except CalibrationError as exc:
                error = str(exc)
        predictor: ConformalPredictor | None = None
        if rule is not None and rule.conformal is not None:
            try:
                predictor = ConformalPredictor.from_params(rule.conformal)
            except (ConformalError, KeyError, TypeError, ValueError):
                predictor = None
        state = _State(rule, record, calibrator, error, predictor)
        if self._ttl > 0:
            self._cache[question.key] = (now + self._ttl, state)
        return state

    async def route(
        self,
        question: AnyQuestion,
        decision_id: uuid.UUID,
        answer: Answer,
        confidence: float,
        probabilities: Mapping[str, float] | None,
        segment: str | None = None,
    ) -> Route:
        policy = self.config.policy_for(question.id)
        if policy is None:
            return Route("human", f"no routing policy covers {question.id}")
        state = await self._state(question)
        record = state.calibrator_record

        calibrated: float | None = None
        if record is not None:
            if state.calibrator is None:
                return Route(
                    "human",
                    f"the active calibrator v{record.version} cannot be loaded: "
                    f"{state.calibrator_error}",
                    calibrator_id=record.id,
                )
            try:
                calibrated = state.calibrator.calibrate(
                    confidence, probabilities, answer_key(answer), segment
                )
            except CalibrationError as exc:
                return Route(
                    "human",
                    f"calibrator v{record.version} cannot score this decision: {exc}",
                    calibrator_id=record.id,
                )
        elif policy.require_calibrator:
            return Route("human", f"{question.key} is not calibrated yet")

        def route(tier: Tier, reason: str, *, with_set: bool = True) -> Route:
            answer_set = None
            if with_set and state.predictor is not None and probabilities is not None:
                answer_set = self._answer_set(question, state, probabilities)
            return Route(
                tier,
                reason,
                calibrated_confidence=calibrated,
                calibrator_id=record.id if record else None,
                rule_id=state.rule.id if state.rule else None,
                answer_set=answer_set,
            )

        rule = state.rule
        if rule is None:
            return route("human", f"no routing rule for {question.key} yet; refresh routing")
        if rule.policy_fingerprint != policy.fingerprint():
            return route("human", "the routing policy changed since the rule was selected")
        if rule.calibrator_id != (record.id if record else None):
            return route(
                "human", "the active calibrator changed since the thresholds were selected"
            )

        score = calibrated if calibrated is not None else confidence
        label = "calibrated probability" if calibrated is not None else "raw confidence"
        if rule.auto_threshold is not None and score >= rule.auto_threshold:
            if policy.min_segment_labeled is not None and segment is not None:
                evidence = (rule.evaluation or {}).get(SEGMENTS_KEY)
                mine = evidence.get(segment) if isinstance(evidence, dict) else None
                if mine is None or mine["status"] != "auto":
                    # Also a rule selected before the question declared segments: it holds
                    # no evidence about any of them until the next refresh.
                    return route(
                        "verify",
                        f"{label} {score:.4f} clears the auto threshold "
                        f"{rule.auto_threshold:.4f}, but segment '{segment}' is not automated "
                        f"({_segment_why(mine, policy)})",
                    )
            if sample_unit(decision_id) < policy.verify_sample_rate:
                return route(
                    "verify",
                    f"{label} {score:.4f} clears the auto threshold "
                    f"{rule.auto_threshold:.4f}, but the decision was sampled for "
                    f"verification ({policy.verify_sample_rate:.0%} of automatable decisions)",
                )
            return route(
                "auto",
                f"{label} {score:.4f} >= auto threshold {rule.auto_threshold:.4f} "
                f"(error budget {policy.max_error_rate:.1%} at {policy.confidence:.0%} "
                "confidence)",
                with_set=False,
            )
        if rule.verify_threshold is not None and score >= rule.verify_threshold:
            return route(
                "verify",
                f"{label} {score:.4f} >= verify threshold {rule.verify_threshold:.4f}",
            )
        if rule.auto_threshold is None:
            hold = drift_hold(rule)
            if hold is not None:
                why = (
                    "the auto tier is held: the calibrator changed during drift (check "
                    f"{hold.get('check_id')}) and no drift check has run under the new one yet"
                )
            elif rule.drift_check_id is not None:
                why = f"the auto tier is suspended after drift check {rule.drift_check_id}"
            elif rule.eligible < policy.min_labeled:
                why = (
                    f"only {rule.eligible} eligible labeled decisions "
                    f"(min_labeled {policy.min_labeled})"
                )
            else:
                why = f"no auto threshold meets the {policy.max_error_rate:.1%} error budget"
            if rule.verify_threshold is not None:
                why += f"; {label} {score:.4f} is below the verify threshold"
                why += f" {rule.verify_threshold:.4f}"
            return route("human", why)
        floor = rule.verify_threshold if rule.verify_threshold is not None else rule.auto_threshold
        return route("human", f"{label} {score:.4f} is below every threshold ({floor:.4f})")

    @staticmethod
    def _answer_set(
        question: AnyQuestion, state: _State, probabilities: Mapping[str, float]
    ) -> list[Answer] | None:
        assert state.predictor is not None
        distribution = dict(probabilities)
        try:
            if isinstance(state.calibrator, TemperatureScaler):
                distribution = state.calibrator.scale(distribution)
            labels = state.predictor.predict_set(distribution)
        except (CalibrationError, ConformalError):
            return None
        if isinstance(question, ChoiceQuestion):
            return list(labels)
        return [label == "true" for label in labels]


__all__ = [
    "HOLD_KEY",
    "SEGMENTS_KEY",
    "TIERS",
    "RefreshResult",
    "Route",
    "Router",
    "RoutingConfig",
    "RoutingConfigError",
    "RoutingPolicy",
    "RoutingRefresher",
    "Tier",
    "automated_segments",
    "drift_hold",
    "load_routing",
    "parse_routing",
    "same_rule",
    "sample_unit",
]
