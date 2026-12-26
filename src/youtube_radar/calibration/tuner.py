"""Threshold calibration from rated alerts and near-misses.

Section 5 of the handover spec says the starting thresholds in config are
guesses to be calibrated after a week of collecting.  Section 9 constrains
how the optional AI (or the deterministic fallback here) may change them:

* ``ai.auto_apply_thresholds`` defaults to ``False`` -- changes are
  suggestions awaiting owner approval unless explicitly enabled.
* When ``True``: owner-set bounds, at most 20% per weekly change, at least 30
  ratings first, and auto rollback / undo support.
* Every change is versioned in ``config_changelog`` and can be rolled back.

This module keeps the *suggestion* logic deterministic (no LLM required) and
delegates every guardrail decision to
:class:`youtube_radar.ai.validator.AIProposalValidator`.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Iterable, Literal, Mapping, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

from youtube_radar.ai.client import AIConfig
from youtube_radar.ai.validator import (
    AIProposalValidator,
    ThresholdDecision,
    is_protected_field,
)
from youtube_radar.db.models import ConfigChangeLog, ensure_utc, utcnow
from youtube_radar.db.repositories import Repository
from youtube_radar.learning.rewards import normalize_feedback_action

#: Changelog key prefix for threshold changes (``thresholds.<key>``).
THRESHOLD_CHANGELOG_PREFIX = "thresholds."

#: Default fraction one weekly calibration step may move a threshold.
DEFAULT_MAX_WEEKLY_CHANGE_FRACTION = 0.2

_EPSILON = 1e-9

__all__ = [
    "DEFAULT_MAX_WEEKLY_CHANGE_FRACTION",
    "THRESHOLD_CHANGELOG_PREFIX",
    "ThresholdCalibrationProposal",
    "apply_threshold_calibration",
    "current_thresholds",
    "get_current_thresholds",
    "propose_threshold_calibration",
    "rollback_threshold_calibration",
]


# ---------------------------------------------------------------------------
# Flexible record field access
# ---------------------------------------------------------------------------


def _field(record: Any, name: str, default: Any = None) -> Any:
    if record is None:
        return default
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


def _first(record: Any, names: Iterable[str], default: Any = None) -> Any:
    for name in names:
        value = _field(record, name, None)
        if value is not None:
            return value
    return default


def _as_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return number


def _format_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


# ---------------------------------------------------------------------------
# Repository / database helpers
# ---------------------------------------------------------------------------


def _db_of(repo: Any) -> Any:
    if repo is None:
        return None
    if hasattr(repo, "list_collection_names") or hasattr(repo, "db_name"):
        return repo
    db = getattr(repo, "db", None)
    if db is not None and (
        hasattr(db, "list_collection_names") or hasattr(db, "db_name")
    ):
        return db
    return None


def _repo_of(repo: Any) -> Any:
    """Return an object exposing the ``Repository`` config-changelog methods."""

    if repo is None:
        return None
    if isinstance(repo, Repository):
        return repo
    # Check raw pymongo/mongomock Databases before duck-typing methods:
    # attribute access on a Database returns a Collection for any name.
    if hasattr(repo, "list_collection_names") or hasattr(repo, "db_name"):
        return Repository(repo)
    if callable(getattr(repo, "add_config_change", None)) and callable(
        getattr(repo, "list_config_changes", None)
    ):
        return repo
    return repo


def _change_key(key: str) -> str:
    key = str(key).strip()
    if key.startswith(THRESHOLD_CHANGELOG_PREFIX):
        return key
    return f"{THRESHOLD_CHANGELOG_PREFIX}{key}"


def _threshold_key_from_change_key(key: str) -> str:
    key = str(key).strip()
    if key.startswith(THRESHOLD_CHANGELOG_PREFIX):
        return key[len(THRESHOLD_CHANGELOG_PREFIX) :]
    return key


def _threshold_changes(
    repo: Any,
    *,
    key: Optional[str] = None,
    niche: Optional[str] = None,
) -> list[ConfigChangeLog]:
    repo_obj = _repo_of(repo)
    if repo_obj is None:
        return []
    full_key = _change_key(key) if key is not None else None
    try:
        changes = repo_obj.list_config_changes(key=full_key)
    except TypeError:  # pragma: no cover - defensive for custom doubles
        changes = repo_obj.list_config_changes()
    result: list[ConfigChangeLog] = []
    for change in changes or ():
        change_key = str(getattr(change, "key", "") or "")
        if not change_key.startswith(THRESHOLD_CHANGELOG_PREFIX):
            continue
        if full_key is not None and change_key != full_key:
            continue
        change_niche = getattr(change, "niche", None)
        if niche is not None and change_niche not in (None, niche):
            continue
        result.append(change)
    result.sort(
        key=lambda c: (
            int(getattr(c, "version", 0) or 0),
            ensure_utc(getattr(c, "changed_at", None)) or utcnow(),
        )
    )
    return result


def _load_current_thresholds(
    repo: Any, *, niche: Optional[str] = None
) -> dict[str, float]:
    values: dict[str, float] = {}
    for change in _threshold_changes(repo, niche=niche):
        number = _as_float(change.new_value)
        if number is None:
            continue
        values[_threshold_key_from_change_key(str(change.key))] = number
    return values


def current_thresholds(
    repo: Any, *, niche: Optional[str] = None
) -> dict[str, float]:
    """Return the latest applied threshold values recorded in the changelog."""

    return _load_current_thresholds(repo, niche=niche)


#: Alias for callers that prefer an explicit getter name.
get_current_thresholds = current_thresholds


def _next_version(repo: Any, key: str, *, niche: Optional[str] = None) -> int:
    changes = _threshold_changes(repo, key=key, niche=niche)
    if not changes:
        # A change logged without a niche for this key still occupies v1.
        changes = _threshold_changes(repo, key=key)
    highest = 0
    for change in changes:
        try:
            highest = max(highest, int(change.version or 0))
        except (TypeError, ValueError):
            continue
    return highest + 1


def _weekly_used_fraction(
    repo: Any, key: str, *, niche: Optional[str] = None, now: Optional[datetime] = None
) -> float:
    """Cumulative threshold movement over the last 7 days for ``key``."""

    current = ensure_utc(now) or utcnow()
    cutoff = current - timedelta(days=7)
    used = 0.0
    for change in _threshold_changes(repo, key=key, niche=niche):
        changed_at = ensure_utc(change.changed_at) or utcnow()
        if changed_at < cutoff:
            continue
        old = _as_float(change.old_value)
        new = _as_float(change.new_value)
        if old is None or new is None or old == 0:
            continue
        used += abs(new - old) / abs(old)
    return used


# ---------------------------------------------------------------------------
# Proposal model
# ---------------------------------------------------------------------------


class ThresholdCalibrationProposal(BaseModel):
    """One suggested (or applied) threshold adjustment."""

    model_config = ConfigDict(extra="ignore")

    key: str = Field(min_length=1)
    niche: Optional[str] = None
    current_value: float
    proposed_value: float
    rationale: str = ""
    direction: Literal["increase", "decrease", "hold"] = "hold"
    rating_count: int = 0
    positive_count: int = 0
    negative_count: int = 0
    near_miss_count: int = 0
    change_fraction: float = 0.0
    meets_min_ratings: bool = False
    applied: bool = False
    applied_value: Optional[float] = None
    requires_approval: bool = True
    code: str = "ok"
    reason: str = ""
    rollback_value: Optional[float] = None
    rollback_token: Optional[str] = None
    version: Optional[int] = None

    @field_validator("key", mode="before")
    @classmethod
    def _clean_key(cls, value: Any) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            raise ValueError("threshold key must not be blank")
        return cleaned

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()

    def to_decision(self) -> ThresholdDecision:
        """Return the validator decision represented by this proposal."""

        return ThresholdDecision(
            key=self.key,
            current_value=self.current_value,
            proposed_value=self.proposed_value,
            applied_value=self.applied_value,
            applied=self.applied,
            requires_approval=self.requires_approval,
            code=self.code,
            reason=self.reason,
            rollback_value=self.rollback_value,
            rollback_token=self.rollback_token,
            rating_count=self.rating_count,
            change_fraction=self.change_fraction,
        )


# ---------------------------------------------------------------------------
# Input extraction
# ---------------------------------------------------------------------------


def _resolve_key(
    record: Any,
    *,
    current: Mapping[str, float],
    threshold: Optional[float],
) -> Optional[str]:
    explicit = _first(
        record,
        (
            "key",
            "threshold_key",
            "bucket",
            "bucket_key",
            "threshold_name",
            "name",
        ),
    )
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()
    if threshold is not None:
        for candidate_key, value in current.items():
            if abs(float(value) - threshold) <= _EPSILON:
                return candidate_key
        if len(current) == 1:
            return next(iter(current))
        return f"min_views_{_format_number(threshold)}"
    if len(current) == 1:
        return next(iter(current))
    return None


def _rating_polarity(record: Any) -> Optional[str]:
    raw = _first(
        record,
        ("action", "rating", "feedback", "reaction", "label", "verdict", "thumb"),
    )
    if raw is None:
        return None
    if isinstance(raw, bool):
        return "positive" if raw else "negative"
    if isinstance(raw, (int, float)):
        number = float(raw)
        if 0.0 <= number <= 1.0:
            return "positive" if number >= 0.5 else "negative"
        if 1.0 < number <= 5.0:
            if number >= 4.0:
                return "positive"
            if number <= 2.0:
                return "negative"
            return None
        return "positive" if number > 0 else "negative"

    action = normalize_feedback_action(raw)
    if action in ("like", "made"):
        return "positive"
    if action == "dislike":
        return "negative"
    text = str(raw).strip().lower()
    if text in {"positive", "good", "useful", "up", "yes", "true", "1"}:
        return "positive"
    if text in {"negative", "bad", "not_useful", "down", "no", "false", "0"}:
        return "negative"
    return None


def _record_threshold(record: Any) -> Optional[float]:
    return _as_float(
        _first(
            record,
            (
                "threshold",
                "threshold_value",
                "min_views",
                "current_value",
                "bucket_value",
            ),
        )
    )


def _normalise_bound(value: Any) -> tuple[float, float]:
    if isinstance(value, Mapping):
        low = value.get("min", value.get("min_value", value.get("lower")))
        high = value.get("max", value.get("max_value", value.get("upper")))
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        low, high = value
    else:  # pragma: no cover - mirrors validator error
        raise ValueError(f"invalid threshold bounds: {value!r}")
    if low is None or high is None:
        raise ValueError(f"threshold bounds require min and max: {value!r}")
    low_f, high_f = float(low), float(high)
    if low_f > high_f:
        raise ValueError("threshold bounds min must be <= max")
    return (low_f, high_f)


def _bound_for(
    validator: AIProposalValidator,
    key: str,
    bounds: Optional[Mapping[str, Any]],
) -> Optional[tuple[float, float]]:
    if bounds and key in bounds:
        return _normalise_bound(bounds[key])
    if bounds:
        for bound_key, value in bounds.items():
            if str(bound_key) == key:
                return _normalise_bound(value)
    return validator.bounds.get(key)


def _clamp_proposed(
    current: float,
    target: float,
    *,
    max_fraction: float,
    bound: Optional[tuple[float, float]],
) -> float:
    """Keep a candidate inside the weekly cap and owner-set bounds."""

    if current == 0:
        return target
    max_delta = abs(current) * max_fraction
    low = current - max_delta
    high = current + max_delta
    if bound is not None:
        low = max(low, bound[0])
        high = min(high, bound[1])
    if low <= high:
        target = min(max(target, low), high)
    if float(current).is_integer() and abs(current) >= 10:
        rounded = float(round(target))
        if (
            abs(rounded - current) <= max_delta + _EPSILON
            and (bound is None or bound[0] - _EPSILON <= rounded <= bound[1] + _EPSILON)
        ):
            use_rounded = rounded
        else:
            use_rounded = target
    else:
        use_rounded = round(target, 4)
    # Re-verify the cap after rounding; never let rounding overshoot 20%.
    if (
        abs(use_rounded - current) > max_delta + _EPSILON
        and low <= high
    ):
        use_rounded = round(min(max(use_rounded, low), high), 4)
    return use_rounded


# ---------------------------------------------------------------------------
# Proposal generation
# ---------------------------------------------------------------------------


def _collect_groups(
    rated_alerts: Iterable[Any],
    near_misses: Iterable[Any],
    current: Mapping[str, float],
) -> dict[str, dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    observed_thresholds: dict[str, Optional[float]] = {}

    def ensure(key: str) -> dict[str, Any]:
        if key not in groups:
            groups[key] = {
                "rating_count": 0,
                "positive_count": 0,
                "negative_count": 0,
                "near_miss_count": 0,
                "positive_near_misses": 0,
            }
            observed_thresholds.setdefault(key, None)
        return groups[key]

    for record in rated_alerts or ():
        threshold = _record_threshold(record)
        key = _resolve_key(record, current=current, threshold=threshold)
        if key is None:
            continue
        polarity = _rating_polarity(record)
        is_near_miss = bool(
            _first(record, ("near_miss", "is_near_miss", "narrowly_failed"), False)
        )
        if polarity is None and not is_near_miss:
            continue
        group = ensure(key)
        if threshold is not None and observed_thresholds.get(key) is None:
            observed_thresholds[key] = threshold
        if polarity == "positive":
            group["rating_count"] += 1
            group["positive_count"] += 1
        elif polarity == "negative":
            group["rating_count"] += 1
            group["negative_count"] += 1
        if is_near_miss:
            group["near_miss_count"] += 1
            if polarity == "positive":
                group["positive_near_misses"] += 1

    for record in near_misses or ():
        threshold = _record_threshold(record)
        key = _resolve_key(record, current=current, threshold=threshold)
        if key is None:
            continue
        group = ensure(key)
        if threshold is not None and observed_thresholds.get(key) is None:
            observed_thresholds[key] = threshold
        group["near_miss_count"] += 1
        polarity = _rating_polarity(record)
        valuable = bool(
            _first(record, ("valuable", "would_have_been_useful", "useful"), False)
        )
        if polarity == "positive" or valuable:
            group["positive_near_misses"] += 1

    for key, group in groups.items():
        group["observed_threshold"] = observed_thresholds.get(key)
    return groups


def propose_threshold_calibration(
    rated_alerts: Iterable[Any] = (),
    near_misses: Iterable[Any] = (),
    *,
    ratings: Optional[Iterable[Any]] = None,
    current_thresholds: Optional[Mapping[str, float]] = None,
    bounds: Optional[Mapping[str, Any]] = None,
    config: Optional[AIConfig] = None,
    validator: Optional[AIProposalValidator] = None,
    repo: Any = None,
    niche: Optional[str] = None,
    min_ratings: Optional[int] = None,
    max_change_fraction: Optional[float] = None,
    min_change_fraction: float = 0.01,
    now: Optional[datetime] = None,
    weekly_used_fraction: Optional[float] = None,
) -> list[ThresholdCalibrationProposal]:
    """Suggest threshold adjustments from rated alerts and near-misses.

    Rated alerts count as positive when the owner pressed 👍 / "I made this"
    (or gave a high numeric rating) and negative for 👎.  A healthy positive
    rate lets the threshold rise; a low positive rate lowers it.  Near-misses
    pull the threshold down slightly because valuable videos are slipping
    just below it.

    Every candidate is clamped to the owner-set bounds and the per-week
    change cap (20% by default), then validated through
    :class:`AIProposalValidator`.  With ``auto_apply_thresholds=False`` (the
    default) the returned proposals carry ``requires_approval=True`` and
    ``applied=False``; nothing is persisted until
    :func:`apply_threshold_calibration` runs.
    """

    if ratings is not None and not rated_alerts:
        rated_alerts = ratings

    resolved_config = config or AIConfig()
    updates: dict[str, Any] = {}
    if min_ratings is not None:
        updates["min_ratings_for_auto_apply"] = int(min_ratings)
    if max_change_fraction is not None:
        updates["max_weekly_threshold_change_fraction"] = float(max_change_fraction)
    if updates:
        resolved_config = resolved_config.model_copy(update=updates)

    if validator is None:
        validator = AIProposalValidator(config=resolved_config, bounds=bounds)

    max_fraction = float(validator.max_weekly_threshold_change_fraction)
    min_fraction = max(0.0, float(min_change_fraction))
    effective_min_ratings = int(validator.min_ratings_for_auto_apply)

    current: dict[str, float] = {}
    if repo is not None:
        current.update(_load_current_thresholds(repo, niche=niche))
    if current_thresholds:
        for key, value in current_thresholds.items():
            number = _as_float(value)
            if number is not None:
                current[str(key)] = number

    groups = _collect_groups(rated_alerts, near_misses, current)
    proposals: list[ThresholdCalibrationProposal] = []

    for key in sorted(groups):
        group = groups[key]
        if is_protected_field(key):
            # The validator would reject this; never emit a proposal for it.
            continue
        current_value = current.get(key)
        if current_value is None:
            observed = group.get("observed_threshold")
            if observed is not None:
                current_value = float(observed)
            else:
                continue

        rating_count = int(group["rating_count"])
        positive_count = int(group["positive_count"])
        negative_count = int(group["negative_count"])
        near_miss_count = int(group["near_miss_count"])
        positive_near_misses = int(group["positive_near_misses"])

        if rating_count <= 0 and near_miss_count <= 0:
            continue

        adjustment = 0.0
        reasons: list[str] = []
        if rating_count > 0:
            positive_rate = positive_count / rating_count
            adjustment += (positive_rate - 0.5) * 0.4
            reasons.append(
                f"{positive_count}/{rating_count} positive ratings "
                f"({positive_rate:.0%})"
            )
        if near_miss_count > 0:
            near_miss_pull = min(
                0.1,
                0.02 * near_miss_count + 0.03 * positive_near_misses,
            )
            adjustment -= near_miss_pull
            reasons.append(
                f"{near_miss_count} near-miss(es)"
                + (
                    f", {positive_near_misses} valuable"
                    if positive_near_misses
                    else ""
                )
            )

        if abs(adjustment) < min_fraction - _EPSILON:
            continue
        adjustment = max(-max_fraction, min(max_fraction, adjustment))

        target = current_value * (1.0 + adjustment)
        bound = _bound_for(validator, key, bounds)
        proposed = _clamp_proposed(
            current_value,
            target,
            max_fraction=max_fraction,
            bound=bound,
        )
        change_fraction = (
            abs(proposed - current_value) / abs(current_value)
            if current_value != 0
            else 0.0
        )
        if change_fraction < min_fraction - _EPSILON:
            continue
        direction: Literal["increase", "decrease", "hold"]
        if proposed > current_value + _EPSILON:
            direction = "increase"
        elif proposed < current_value - _EPSILON:
            direction = "decrease"
        else:
            direction = "hold"

        meets_min_ratings = rating_count >= effective_min_ratings
        rationale = "; ".join(reasons)
        if not meets_min_ratings and effective_min_ratings > 0:
            rationale += (
                f"; only {rating_count}/{effective_min_ratings} ratings so far"
            )

        used_fraction = 0.0
        if weekly_used_fraction is not None:
            used_fraction = max(0.0, float(weekly_used_fraction))
        elif repo is not None:
            used_fraction = _weekly_used_fraction(
                repo, key, niche=niche, now=now
            )

        decision = validator.validate_threshold(
            key=key,
            value=proposed,
            current_value=current_value,
            rating_count=rating_count,
            bounds=bounds,
            weekly_used_fraction=used_fraction,
        )

        if decision.applied:
            code = "eligible"
            reason = (
                "eligible for auto-apply within owner-set bounds and weekly cap"
            )
            requires_approval = False
        else:
            code = decision.code
            reason = decision.reason
            requires_approval = decision.requires_approval

        proposals.append(
            ThresholdCalibrationProposal(
                key=key,
                niche=niche,
                current_value=current_value,
                proposed_value=proposed,
                rationale=rationale,
                direction=direction,
                rating_count=rating_count,
                positive_count=positive_count,
                negative_count=negative_count,
                near_miss_count=near_miss_count,
                change_fraction=round(change_fraction, 6),
                meets_min_ratings=meets_min_ratings,
                applied=False,
                applied_value=None,
                requires_approval=requires_approval,
                code=code,
                reason=reason,
                rollback_value=current_value,
                rollback_token=None,
                version=None,
            )
        )

    return proposals


# ---------------------------------------------------------------------------
# Applying / rolling back
# ---------------------------------------------------------------------------


def _coerce_proposal(
    obj: Any, *, fallback_current: Optional[float] = None
) -> ThresholdCalibrationProposal:
    if isinstance(obj, ThresholdCalibrationProposal):
        return obj
    if isinstance(obj, ThresholdDecision):
        return ThresholdCalibrationProposal(
            key=obj.key,
            current_value=obj.current_value if obj.current_value is not None else (
                fallback_current if fallback_current is not None else 0.0
            ),
            proposed_value=obj.proposed_value,
            rating_count=int(obj.rating_count or 0),
            applied=obj.applied,
            applied_value=obj.applied_value,
            requires_approval=obj.requires_approval,
            code=obj.code,
            reason=obj.reason,
            rollback_value=obj.rollback_value,
            rollback_token=obj.rollback_token,
            change_fraction=float(obj.change_fraction or 0.0),
        )
    if isinstance(obj, Mapping):
        key = obj.get("key") or obj.get("threshold_key")
        proposed = obj.get(
            "proposed_value",
            obj.get("value", obj.get("proposed")),
        )
        if proposed is None:
            # A bare {key, value} threshold proposal.
            proposed = obj.get("new_value")
        current = obj.get(
            "current_value",
            obj.get("old_value", fallback_current),
        )
        if current is None:
            current = 0.0
        return ThresholdCalibrationProposal(
            key=str(key or ""),
            niche=obj.get("niche"),
            current_value=float(current),
            proposed_value=float(proposed),
            rationale=str(obj.get("rationale") or obj.get("reason") or ""),
            rating_count=int(obj.get("rating_count") or 0),
            applied=bool(obj.get("applied", False)),
            applied_value=obj.get("applied_value"),
            requires_approval=bool(obj.get("requires_approval", True)),
            code=str(obj.get("code") or "ok"),
            reason=str(obj.get("reason") or ""),
            rollback_value=obj.get("rollback_value"),
            rollback_token=obj.get("rollback_token"),
            version=obj.get("version"),
        )
    raise TypeError(f"unsupported threshold proposal: {type(obj).__name__}")


def _approved_validator(validator: AIProposalValidator) -> AIProposalValidator:
    """Owner-approved path: skip the auto-apply/ratings gate, keep bounds/cap."""

    return AIProposalValidator(
        config=validator.config,
        bounds=validator.bounds,
        auto_apply_thresholds=True,
        min_ratings_for_auto_apply=0,
        max_weekly_threshold_change_fraction=(
            validator.max_weekly_threshold_change_fraction
        ),
    )


def _looks_like_repo(value: Any) -> bool:
    if value is None:
        return False
    return any(
        hasattr(value, attr)
        for attr in ("add_config_change", "list_config_changes", "list_collection_names")
    )


def apply_threshold_calibration(
    proposals: Any = None,
    repo: Any = None,
    *,
    niche: Optional[str] = None,
    validator: Optional[AIProposalValidator] = None,
    config: Optional[AIConfig] = None,
    bounds: Optional[Mapping[str, Any]] = None,
    auto_apply_thresholds: Optional[bool] = None,
    rating_count: Optional[int] = None,
    weekly_used_fraction: Optional[float] = None,
    approved: bool = False,
    approve: Optional[bool] = None,
    changed_by: str = "threshold_calibration",
    now: Optional[datetime] = None,
) -> list[ThresholdCalibrationProposal]:
    """Apply validated threshold proposals and version them in the changelog.

    With ``auto_apply_thresholds=False`` (default) only ``approved=True``
    proposals (the owner pressed the approve/undo button) are persisted.
    Owner bounds and the 20% weekly cap are always enforced; the >=30 ratings
    gate applies to automatic changes only.  Every applied change appends a
    ``ConfigChangeLog`` entry under ``thresholds.<key>`` with an incrementing
    ``version`` so it can be rolled back.
    """

    # Tolerate both ``apply(proposals, repo)`` and ``apply(repo, proposals)``.
    if _looks_like_repo(proposals) and (
        repo is None or not _looks_like_repo(repo)
    ):
        proposals, repo = repo, proposals

    if repo is None:
        raise ValueError("repository is required to apply threshold calibration")

    repo_obj = _repo_of(repo)
    if repo_obj is None:
        raise ValueError("repository is required to apply threshold calibration")

    if approve is not None:
        approved = bool(approve)

    resolved_config = config or AIConfig()
    if auto_apply_thresholds is not None:
        resolved_config = resolved_config.model_copy(
            update={"auto_apply_thresholds": bool(auto_apply_thresholds)}
        )
    if validator is None:
        validator = AIProposalValidator(config=resolved_config, bounds=bounds)
    elif auto_apply_thresholds is not None and (
        bool(validator.auto_apply_thresholds) != bool(auto_apply_thresholds)
    ):
        validator = AIProposalValidator(
            config=resolved_config,
            bounds=validator.bounds,
            auto_apply_thresholds=bool(auto_apply_thresholds),
            min_ratings_for_auto_apply=validator.min_ratings_for_auto_apply,
            max_weekly_threshold_change_fraction=(
                validator.max_weekly_threshold_change_fraction
            ),
        )

    if isinstance(proposals, (ThresholdCalibrationProposal, ThresholdDecision, Mapping)):
        items: list[Any] = [proposals]
    else:
        items = list(proposals or ())

    stored_thresholds = current_thresholds(repo_obj, niche=niche)
    if bounds:
        # No thresholds are invented from bounds; only values already known
        # or supplied on the proposal are used.
        pass
    current_time = ensure_utc(now) or utcnow()

    results: list[ThresholdCalibrationProposal] = []
    for raw in items:
        fallback_current = None
        if isinstance(raw, Mapping):
            raw_key = raw.get("key") or raw.get("threshold_key")
            if raw_key is not None:
                fallback_current = stored_thresholds.get(str(raw_key))
        proposal = _coerce_proposal(raw, fallback_current=fallback_current)
        if proposal.niche is None:
            proposal.niche = niche

        current_value = proposal.current_value
        if current_value is None and proposal.key in stored_thresholds:
            current_value = stored_thresholds[proposal.key]

        rc = int(rating_count) if rating_count is not None else int(
            proposal.rating_count
        )
        used_fraction = weekly_used_fraction
        if used_fraction is None:
            used_fraction = _weekly_used_fraction(
                repo_obj, proposal.key, niche=niche, now=current_time
            )
        used_fraction = max(0.0, float(used_fraction))

        decision = validator.validate_threshold(
            key=proposal.key,
            value=proposal.proposed_value,
            current_value=current_value,
            rating_count=rc,
            bounds=bounds,
            weekly_used_fraction=used_fraction,
        )

        if (
            not decision.applied
            and approved
            and decision.code
            in {
                "requires_approval",
                "insufficient_ratings",
                "eligible",
                "missing_bounds",
            }
        ):
            # Owner approval: bypass the auto-apply/ratings gate, but keep
            # every configured owner bound and the weekly change cap.
            merged_bounds: dict[str, Any] = dict(validator.bounds)
            if bounds:
                for bound_key, bound_value in bounds.items():
                    merged_bounds[str(bound_key)] = _normalise_bound(bound_value)
            if proposal.key not in merged_bounds:
                merged_bounds[proposal.key] = (-1e18, 1e18)
            decision = _approved_validator(validator).validate_threshold(
                key=proposal.key,
                value=proposal.proposed_value,
                current_value=current_value,
                rating_count=rc,
                bounds=merged_bounds,
                weekly_used_fraction=used_fraction,
            )

        if decision.applied:
            full_key = _change_key(proposal.key)
            version = _next_version(repo_obj, proposal.key, niche=niche)
            old_value = (
                decision.current_value
                if decision.current_value is not None
                else current_value
            )
            new_value = decision.applied_value
            log_key_niche = proposal.niche or niche
            repo_obj.add_config_change(
                ConfigChangeLog(
                    key=full_key,
                    old_value=old_value,
                    new_value=new_value,
                    changed_by=changed_by,
                    reason=proposal.rationale or decision.reason,
                    niche=log_key_niche,
                    version=version,
                    changed_at=current_time,
                )
            )
            proposal.current_value = (
                float(old_value) if old_value is not None else 0.0
            )
            proposal.applied = True
            proposal.applied_value = (
                float(new_value) if new_value is not None else None
            )
            proposal.requires_approval = False
            proposal.code = "applied"
            proposal.reason = decision.reason
            proposal.rollback_value = (
                float(old_value) if old_value is not None else None
            )
            proposal.rollback_token = decision.rollback_token or (
                f"threshold:{proposal.key}:{old_value}->{new_value}"
            )
            proposal.version = version
            if decision.change_fraction is not None:
                proposal.change_fraction = round(
                    float(decision.change_fraction), 6
                )
        else:
            proposal.applied = False
            proposal.applied_value = None
            proposal.requires_approval = decision.requires_approval
            proposal.code = decision.code
            proposal.reason = decision.reason
            if decision.rollback_value is not None:
                proposal.rollback_value = float(decision.rollback_value)
            if decision.change_fraction is not None:
                proposal.change_fraction = round(
                    float(decision.change_fraction), 6
                )
        results.append(proposal)

    return results


def rollback_threshold_calibration(
    repo: Any,
    key: Optional[str] = None,
    *,
    version: Optional[int] = None,
    change: Any = None,
    niche: Optional[str] = None,
    reason: Optional[str] = None,
    changed_by: str = "threshold_rollback",
    validator: Optional[AIProposalValidator] = None,
    now: Optional[datetime] = None,
) -> ThresholdCalibrationProposal:
    """Restore a threshold to the value before a logged change.

    Writes a new ``config_changelog`` version (does not rewrite history), so
    the undo itself can be audited or rolled back again.
    """

    if repo is None:
        raise ValueError("repository is required to roll back a threshold")
    repo_obj = _repo_of(repo)
    if repo_obj is None:
        raise ValueError("repository is required to roll back a threshold")

    target: Optional[ConfigChangeLog] = None
    if change is not None:
        if isinstance(change, ConfigChangeLog):
            target = change
        elif isinstance(change, Mapping):
            target = ConfigChangeLog.model_validate(change)
        else:
            raise TypeError("change must be a ConfigChangeLog or mapping")

    threshold_key = key
    if target is not None:
        threshold_key = threshold_key or _threshold_key_from_change_key(
            str(target.key)
        )
        if niche is None:
            niche = target.niche
    if not threshold_key:
        raise ValueError("threshold key is required for rollback")

    candidates = _threshold_changes(repo_obj, key=threshold_key, niche=niche)
    if not candidates:
        candidates = _threshold_changes(repo_obj, key=threshold_key)
    if target is None:
        if version is not None:
            matching = [c for c in candidates if int(c.version or 0) == int(version)]
            candidates = matching
        if not candidates:
            raise ValueError(
                f"no threshold change found for key={threshold_key!r} "
                f"version={version!r}"
            )
        target = candidates[-1]

    validator_obj = validator or AIProposalValidator()
    rb = validator_obj.auto_rollback(
        {
            "key": threshold_key,
            "rollback_value": target.old_value,
            "applied_value": target.new_value,
        },
        reason=reason or f"rollback to version {target.version}",
    )
    current_value = _as_float(target.new_value)
    if rb.restored_value is None:
        return ThresholdCalibrationProposal(
            key=threshold_key,
            niche=niche or target.niche,
            current_value=current_value if current_value is not None else 0.0,
            proposed_value=current_value if current_value is not None else 0.0,
            applied=False,
            requires_approval=False,
            code="cannot_rollback",
            reason=rb.reason,
            rollback_value=target.old_value,
        )

    restored = float(rb.restored_value)
    latest_changes = _threshold_changes(
        repo_obj, key=threshold_key, niche=niche or target.niche
    ) or candidates
    latest = latest_changes[-1]
    latest_value = _as_float(latest.new_value)
    if latest_value is None:
        latest_value = current_value
    next_version = _next_version(
        repo_obj, threshold_key, niche=niche or target.niche
    )
    current_time = ensure_utc(now) or utcnow()
    repo_obj.add_config_change(
        ConfigChangeLog(
            key=_change_key(threshold_key),
            old_value=latest_value,
            new_value=restored,
            changed_by=changed_by,
            reason=rb.reason,
            niche=niche or target.niche,
            version=next_version,
            changed_at=current_time,
        )
    )
    change_fraction = (
        abs(restored - latest_value) / abs(latest_value)
        if latest_value not in (None, 0)
        else 0.0
    )
    return ThresholdCalibrationProposal(
        key=threshold_key,
        niche=niche or target.niche,
        current_value=latest_value if latest_value is not None else 0.0,
        proposed_value=restored,
        rationale=rb.reason,
        direction=(
            "increase"
            if latest_value is not None and restored > latest_value
            else "decrease"
            if latest_value is not None and restored < latest_value
            else "hold"
        ),
        rating_count=0,
        change_fraction=round(change_fraction, 6),
        applied=True,
        applied_value=restored,
        requires_approval=False,
        code="rolled_back",
        reason=rb.reason,
        rollback_value=latest_value,
        rollback_token=f"threshold:{threshold_key}:{latest_value}->{restored}",
        version=next_version,
    )
