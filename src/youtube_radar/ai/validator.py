"""Strict validator for AI proposals.

The AI proposes; this validator applies (or rejects).  It enforces the
Section 9 rules of the handover spec:

* **Blocklist protection** -- proposals that touch or contain blocklist
  terms are rejected.  The AI can never change the blocklist.
* **Exploration-only keyword budget** -- new keywords are always
  ``origin="llm"`` and ``kind="explore"`` and only use the exploration
  budget (a small share of the keyword pool).
* **``auto_apply_thresholds`` defaults to ``False``** -- threshold changes
  are suggestions awaiting owner approval unless explicitly enabled.
* When auto-apply is enabled: **owner-set bounds**, **at most 20% per
  weekly change**, **at least 30 ratings first**, and **auto rollback**
  support.
* **Protected fields** -- the AI can never change rewards, feedback, the
  blocklist, or these limits.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from youtube_radar.ai.client import AIConfig

__all__ = [
    "AIProposalValidator",
    "DEFAULT_MAX_HOPS",
    "DEFAULT_MAX_WEEKLY_THRESHOLD_CHANGE_FRACTION",
    "DEFAULT_MIN_RATINGS_FOR_AUTO_APPLY",
    "KeywordProposal",
    "KeywordValidationResult",
    "PROTECTED_FIELDS",
    "RejectedProposal",
    "ThresholdDecision",
    "ThresholdProposal",
    "ThresholdRollback",
    "contains_blocked_term",
    "is_protected_field",
    "normalise_text",
]

DEFAULT_MAX_HOPS = 2
DEFAULT_MIN_RATINGS_FOR_AUTO_APPLY = 30
DEFAULT_MAX_WEEKLY_THRESHOLD_CHANGE_FRACTION = 0.2
_EPSILON = 1e-9

#: Field names the AI must never modify.  Compared in snake_case form.
PROTECTED_FIELDS = frozenset(
    {
        "reward",
        "rewards",
        "reward_weights",
        "reward_function",
        "feedback",
        "feedback_actions",
        "feedback_weights",
        "blocklist",
        "blocklist_terms",
        "blocked_terms",
        "limits",
        "threshold_bounds",
        "bounds",
        "auto_apply_thresholds",
        "max_weekly_changes",
        "max_weekly_change_fraction",
        "max_weekly_threshold_change_fraction",
        "exploration_share",
        "exploration_budget",
        "min_ratings_for_auto_apply",
        "wins",
        "losses",
        "decay",
    }
)

_NON_WORD = re.compile(r"[^a-z0-9]+")
_FIELD_NORM = re.compile(r"[^a-z0-9]+")


def normalise_text(value: Any) -> str:
    """Lower-case and collapse punctuation/whitespace to single spaces."""

    if value is None:
        return ""
    return _NON_WORD.sub(" ", str(value).lower()).strip()


def is_protected_field(name: Any) -> bool:
    """Whether ``name`` refers to a field the AI may never modify."""

    normalised = _FIELD_NORM.sub("_", str(name or "").lower()).strip("_")
    if not normalised:
        return False
    if normalised in PROTECTED_FIELDS:
        return True
    return any(
        normalised.startswith(f"{field}_") or normalised.endswith(f"_{field}")
        for field in PROTECTED_FIELDS
    )


def contains_blocked_term(
    term: Any, blocklist_terms: Iterable[Any]
) -> Optional[str]:
    """Return the matching blocklist term if ``term`` contains one."""

    haystack = normalise_text(term)
    if not haystack:
        return None
    for blocked in blocklist_terms or ():
        needle = normalise_text(blocked)
        if not needle:
            continue
        pattern = rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])"
        if re.search(pattern, haystack):
            return str(blocked)
    return None


def _keyword_term(keyword: Any) -> str:
    if isinstance(keyword, str):
        return keyword.strip()
    if isinstance(keyword, Mapping):
        return str(keyword.get("term") or keyword.get("keyword") or "").strip()
    return str(
        getattr(keyword, "term", None) or getattr(keyword, "keyword", "") or ""
    ).strip()


def _keyword_field(keyword: Any, name: str, default: Any = None) -> Any:
    if isinstance(keyword, Mapping):
        return keyword.get(name, default)
    return getattr(keyword, name, default)


class KeywordProposal(BaseModel):
    """One keyword proposed by the AI (or by the deterministic fallback)."""

    model_config = ConfigDict(extra="ignore")

    term: str = Field(min_length=1)
    rationale: Optional[str] = None
    parent_term: Optional[str] = None
    hop: int = Field(default=1, ge=0)
    origin: str = "llm"
    kind: str = "explore"
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    @field_validator("term")
    @classmethod
    def _clean_term(cls, value: str) -> str:
        cleaned = re.sub(r"\s+", " ", str(value)).strip()
        if not cleaned:
            raise ValueError("term must not be blank")
        if len(cleaned) > 200:
            raise ValueError("term is too long")
        return cleaned

    @field_validator("parent_term", "rationale", mode="before")
    @classmethod
    def _clean_optional_text(cls, value: Any) -> Any:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned or None

    @field_validator("origin", "kind", mode="before")
    @classmethod
    def _clean_token(cls, value: Any, info: Any) -> str:
        default = "llm" if info.field_name == "origin" else "explore"
        if value is None:
            return default
        cleaned = str(value).strip().lower()
        return cleaned or default


class RejectedProposal(BaseModel):
    """A proposal that the validator refused, with a machine-readable code."""

    model_config = ConfigDict(extra="ignore")

    term: str = ""
    code: str
    reason: str


class KeywordValidationResult(BaseModel):
    """Result of validating a batch of keyword proposals."""

    model_config = ConfigDict(extra="ignore")

    accepted: list[KeywordProposal] = Field(default_factory=list)
    rejected: list[RejectedProposal] = Field(default_factory=list)
    used_fallback: bool = False

    def __iter__(self):  # type: ignore[override]
        return iter(self.accepted)

    def __len__(self) -> int:
        return len(self.accepted)

    @property
    def accepted_terms(self) -> list[str]:
        return [proposal.term for proposal in self.accepted]

    @property
    def rejected_terms(self) -> list[str]:
        return [proposal.term for proposal in self.rejected]

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


class ThresholdProposal(BaseModel):
    """A proposed threshold change from the AI."""

    model_config = ConfigDict(extra="ignore")

    key: str = Field(min_length=1)
    value: float
    rationale: Optional[str] = None

    @field_validator("key", mode="before")
    @classmethod
    def _clean_key(cls, value: Any) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            raise ValueError("threshold key must not be blank")
        return cleaned


class ThresholdDecision(BaseModel):
    """Outcome of validating one threshold proposal.

    ``applied`` is only ``True`` when ``auto_apply_thresholds`` is enabled
    and every guard (bounds, ratings, 20% weekly cap) passed.  Otherwise
    :attr:`requires_approval` is ``True`` and ``applied_value`` is ``None``.
    """

    model_config = ConfigDict(extra="ignore")

    key: str
    current_value: Optional[float] = None
    proposed_value: float
    applied_value: Optional[float] = None
    applied: bool = False
    requires_approval: bool = False
    code: str = "ok"
    reason: str = ""
    rollback_value: Optional[float] = None
    rollback_token: Optional[str] = None
    rating_count: Optional[int] = None
    change_fraction: Optional[float] = None


class ThresholdRollback(BaseModel):
    """Result of a (possibly automatic) rollback of a threshold change."""

    model_config = ConfigDict(extra="ignore")

    key: str
    restored_value: Optional[float] = None
    rolled_back: bool = False
    reason: str = ""


class AIProposalValidator:
    """Apply Section 9 rules to AI proposals before anything is persisted."""

    def __init__(
        self,
        *,
        config: Optional[AIConfig] = None,
        blocklist_terms: Iterable[Any] = (),
        existing_keywords: Iterable[Any] = (),
        exploration_budget: Optional[int] = None,
        max_hops: int = DEFAULT_MAX_HOPS,
        bounds: Optional[Mapping[str, Any]] = None,
        auto_apply_thresholds: Optional[bool] = None,
        min_ratings_for_auto_apply: Optional[int] = None,
        max_weekly_threshold_change_fraction: Optional[float] = None,
    ) -> None:
        self.config = config or AIConfig()
        self.blocklist_terms: list[str] = [
            str(term).strip()
            for term in (blocklist_terms or ())
            if str(term).strip()
        ]
        # Owner-set bounds come from explicit argument then config.
        merged_bounds: dict[str, tuple[float, float]] = {}
        merged_bounds.update(dict(self.config.threshold_bounds))
        if bounds:
            for key, value in bounds.items():
                merged_bounds[str(key)] = self._normalise_bound(value)
        self.bounds: dict[str, tuple[float, float]] = merged_bounds

        self.auto_apply_thresholds = (
            bool(self.config.auto_apply_thresholds)
            if auto_apply_thresholds is None
            else bool(auto_apply_thresholds)
        )
        self.min_ratings_for_auto_apply = (
            int(self.config.min_ratings_for_auto_apply)
            if min_ratings_for_auto_apply is None
            else int(min_ratings_for_auto_apply)
        )
        self.max_weekly_threshold_change_fraction = (
            float(self.config.max_weekly_threshold_change_fraction)
            if max_weekly_threshold_change_fraction is None
            else float(max_weekly_threshold_change_fraction)
        )
        if self.max_weekly_threshold_change_fraction <= 0:
            raise ValueError(
                "max_weekly_threshold_change_fraction must be positive"
            )
        if max_hops < 0:
            raise ValueError("max_hops must be non-negative")
        self.max_hops = int(max_hops)
        self._exploration_budget = exploration_budget

        self.existing_terms: set[str] = set()
        self.existing_hops: dict[str, int] = {}
        self.existing_llm_count = 0
        self._load_existing(existing_keywords)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalise_bound(value: Any) -> tuple[float, float]:
        if isinstance(value, Mapping):
            low = value.get("min", value.get("min_value", value.get("lower")))
            high = value.get("max", value.get("max_value", value.get("upper")))
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            low, high = value
        else:
            raise ValueError(f"invalid threshold bounds: {value!r}")
        if low is None or high is None:
            raise ValueError(f"threshold bounds require min and max: {value!r}")
        low_f, high_f = float(low), float(high)
        if low_f > high_f:
            raise ValueError("threshold bounds min must be <= max")
        return (low_f, high_f)

    def _load_existing(self, existing_keywords: Iterable[Any]) -> None:
        for keyword in existing_keywords or ():
            term = _keyword_term(keyword)
            if not term:
                continue
            normalised = normalise_text(term)
            if not normalised:
                continue
            self.existing_terms.add(normalised)
            origin = str(_keyword_field(keyword, "origin", "") or "").lower()
            kind = str(_keyword_field(keyword, "kind", "") or "").lower()
            hop_raw = _keyword_field(keyword, "hop", None)
            if hop_raw is not None:
                try:
                    hop = int(hop_raw)
                except (TypeError, ValueError):
                    hop = 0
            else:
                hop = 0 if origin == "seed" else 1
            self.existing_hops[normalised] = hop
            if origin == "llm" or kind == "explore":
                self.existing_llm_count += 1

    def _resolve_exploration_budget(
        self, requested: Optional[int] = None
    ) -> int:
        if requested is not None:
            return max(0, int(requested))
        if self._exploration_budget is not None:
            return max(0, int(self._exploration_budget))
        # Exploration budget is a small share of the keyword pool.  Existing
        # exploratory/LLM keywords already consume part of it.
        share = float(self.config.exploration_share)
        pool_size = len(self.existing_terms)
        if pool_size == 0:
            return 1
        total_budget = max(1, int(round(pool_size * share)))
        return max(0, total_budget - self.existing_llm_count)

    def exploration_budget_remaining(
        self, *, requested_budget: Optional[int] = None
    ) -> int:
        """How many new ``origin="llm"`` keywords may be added right now."""

        return self._resolve_exploration_budget(requested_budget)

    # ------------------------------------------------------------------ #
    # Keyword proposals
    # ------------------------------------------------------------------ #
    def validate_keywords(
        self,
        proposals: Iterable[Any],
        *,
        existing_keywords: Optional[Iterable[Any]] = None,
        exploration_budget: Optional[int] = None,
        max_proposals: Optional[int] = None,
    ) -> KeywordValidationResult:
        """Validate proposed keywords against all exploration/blocklist rules."""

        if existing_keywords is not None:
            self._load_existing(existing_keywords)

        budget = self._resolve_exploration_budget(exploration_budget)
        budget_remaining = budget
        accepted: list[KeywordProposal] = []
        rejected: list[RejectedProposal] = []
        seen_new: set[str] = set()

        if isinstance(proposals, (str, Mapping, KeywordProposal)):
            proposals = [proposals]

        for raw in proposals or ():
            # Convert to a model without crashing the whole batch.
            term_label = ""
            if isinstance(raw, KeywordProposal):
                proposal = raw
                term_label = raw.term
                extra_mapping: Mapping[str, Any] = {}
            else:
                if isinstance(raw, str):
                    mapping: Any = {"term": raw}
                elif isinstance(raw, Mapping):
                    mapping = raw
                else:
                    mapping = {
                        "term": _keyword_term(raw),
                        "parent_term": _keyword_field(raw, "parent_term", None),
                        "hop": _keyword_field(raw, "hop", 1),
                        "origin": _keyword_field(raw, "origin", "llm"),
                        "kind": _keyword_field(raw, "kind", "explore"),
                        "rationale": _keyword_field(raw, "rationale", None),
                        "confidence": _keyword_field(raw, "confidence", None),
                    }
                term_label = str(
                    mapping.get("term", "") if isinstance(mapping, Mapping) else ""
                ).strip()
                extra_mapping = mapping if isinstance(mapping, Mapping) else {}
                try:
                    proposal = KeywordProposal.model_validate(mapping)
                except Exception as exc:  # noqa: BLE001 - reject, do not crash
                    rejected.append(
                        RejectedProposal(
                            term=term_label,
                            code="invalid_proposal",
                            reason=f"proposal failed schema validation: {exc}",
                        )
                    )
                    continue

            # 1. Protected fields must never be smuggled through a proposal.
            protected = sorted(
                str(key)
                for key in extra_mapping.keys()
                if is_protected_field(key)
            )
            if protected:
                rejected.append(
                    RejectedProposal(
                        term=proposal.term,
                        code="protected_field",
                        reason=(
                            "AI may never change protected field(s): "
                            + ", ".join(protected)
                        ),
                    )
                )
                continue

            # 2. New keywords only use the exploration budget and are llm-origin.
            if str(proposal.origin).lower() != "llm":
                rejected.append(
                    RejectedProposal(
                        term=proposal.term,
                        code="exploration_only",
                        reason=(
                            "new AI keywords must use origin='llm' and the "
                            "exploration budget"
                        ),
                    )
                )
                continue
            if str(proposal.kind).lower() != "explore":
                rejected.append(
                    RejectedProposal(
                        term=proposal.term,
                        code="exploration_only",
                        reason=(
                            "new AI keywords must use kind='explore' and the "
                            "exploration budget"
                        ),
                    )
                )
                continue

            # 3. Blocklist protection.
            blocked = contains_blocked_term(proposal.term, self.blocklist_terms)
            if blocked is not None:
                rejected.append(
                    RejectedProposal(
                        term=proposal.term,
                        code="blocklisted",
                        reason=f"keyword contains blocklisted term: {blocked!r}",
                    )
                )
                continue

            # 4. Dedupe against existing keywords and this batch.
            normalised = normalise_text(proposal.term)
            if normalised in self.existing_terms:
                rejected.append(
                    RejectedProposal(
                        term=proposal.term,
                        code="duplicate_existing",
                        reason="keyword already exists",
                    )
                )
                continue
            if normalised in seen_new:
                rejected.append(
                    RejectedProposal(
                        term=proposal.term,
                        code="duplicate_proposal",
                        reason="keyword was already proposed in this batch",
                    )
                )
                continue

            # 5. Hop limit from a seed (max 2 hops).
            effective_hop = int(proposal.hop)
            if proposal.parent_term:
                parent_normalised = normalise_text(proposal.parent_term)
                if parent_normalised in self.existing_hops:
                    parent_hop = self.existing_hops[parent_normalised]
                    effective_hop = max(effective_hop, parent_hop + 1)
                else:
                    rejected.append(
                        RejectedProposal(
                            term=proposal.term,
                            code="unknown_parent",
                            reason=(
                                f"parent keyword {proposal.parent_term!r} "
                                "does not exist"
                            ),
                        )
                    )
                    continue
            if effective_hop > self.max_hops:
                rejected.append(
                    RejectedProposal(
                        term=proposal.term,
                        code="hop_limit",
                        reason=(
                            f"keyword would be at hop {effective_hop}; "
                            f"maximum is {self.max_hops}"
                        ),
                    )
                )
                continue

            # 6. Exploration budget.
            if budget_remaining <= 0 or (
                max_proposals is not None and len(accepted) >= max_proposals
            ):
                rejected.append(
                    RejectedProposal(
                        term=proposal.term,
                        code="exploration_budget_exhausted",
                        reason=(
                            "exploration keyword budget exhausted "
                            f"(budget={budget})"
                        ),
                    )
                )
                continue

            accepted.append(
                KeywordProposal(
                    term=proposal.term,
                    rationale=proposal.rationale,
                    parent_term=proposal.parent_term,
                    hop=effective_hop,
                    origin="llm",
                    kind="explore",
                    confidence=proposal.confidence,
                )
            )
            seen_new.add(normalised)
            budget_remaining -= 1

        return KeywordValidationResult(accepted=accepted, rejected=rejected)

    # Alias with a singular-sounding name for callers validating one proposal.
    def validate_keyword(
        self, proposal: Any, **kwargs: Any
    ) -> KeywordValidationResult:
        return self.validate_keywords([proposal], **kwargs)

    # ------------------------------------------------------------------ #
    # Threshold proposals
    # ------------------------------------------------------------------ #
    def validate_threshold(
        self,
        proposal: Any = None,
        value: Optional[float] = None,
        *,
        key: Optional[str] = None,
        current_value: Optional[float] = None,
        rating_count: int = 0,
        bounds: Optional[Mapping[str, Any]] = None,
        weekly_used_fraction: float = 0.0,
        **extra: Any,
    ) -> ThresholdDecision:
        """Validate a proposed threshold change under the Section 9 rules.

        With ``auto_apply_thresholds=False`` (the default) a valid proposal
        is returned as a suggestion with ``applied=False`` and
        ``requires_approval=True``.  It is never applied automatically.
        """

        if proposal is None and key is not None and value is not None:
            proposal_obj = ThresholdProposal(key=key, value=float(value))
        elif isinstance(proposal, ThresholdProposal):
            proposal_obj = proposal
        elif isinstance(proposal, Mapping):
            merged = dict(proposal)
            if value is not None and "value" not in merged:
                merged["value"] = value
            try:
                proposal_obj = ThresholdProposal.model_validate(merged)
            except Exception as exc:  # noqa: BLE001
                return ThresholdDecision(
                    key=str(merged.get("key", "")),
                    current_value=current_value,
                    proposed_value=float("nan"),
                    applied=False,
                    requires_approval=True,
                    code="invalid_proposal",
                    reason=f"threshold proposal failed validation: {exc}",
                    rollback_value=current_value,
                )
        elif value is not None and key is None and isinstance(proposal, str):
            proposal_obj = ThresholdProposal(key=proposal, value=float(value))
        else:
            return ThresholdDecision(
                key="",
                current_value=current_value,
                proposed_value=float(value) if value is not None else float("nan"),
                applied=False,
                requires_approval=True,
                code="invalid_proposal",
                reason="threshold proposal requires key and numeric value",
                rollback_value=current_value,
            )

        # Extra keys on a raw mapping must not touch protected fields.
        if isinstance(proposal, Mapping):
            protected = sorted(
                str(k) for k in proposal.keys() if is_protected_field(k)
            )
            if protected:
                return ThresholdDecision(
                    key=proposal_obj.key,
                    current_value=current_value,
                    proposed_value=proposal_obj.value,
                    applied=False,
                    requires_approval=True,
                    code="protected_field",
                    reason=(
                        "AI may never change protected field(s): "
                        + ", ".join(protected)
                    ),
                    rollback_value=current_value,
                )

        threshold_key = proposal_obj.key
        proposed = float(proposal_obj.value)

        # 1. Protected fields (rewards, feedback, blocklist, limits...).
        if is_protected_field(threshold_key):
            return ThresholdDecision(
                key=threshold_key,
                current_value=current_value,
                proposed_value=proposed,
                applied=False,
                requires_approval=True,
                code="protected_field",
                reason=(
                    f"AI may never change protected field {threshold_key!r}"
                ),
                rollback_value=current_value,
                rating_count=int(rating_count),
            )

        # 2. Owner-set bounds.
        merged_bounds: dict[str, tuple[float, float]] = dict(self.bounds)
        if bounds:
            for bound_key, bound_value in bounds.items():
                merged_bounds[str(bound_key)] = self._normalise_bound(bound_value)
        bound = merged_bounds.get(threshold_key)

        if bound is None and self.auto_apply_thresholds:
            return ThresholdDecision(
                key=threshold_key,
                current_value=current_value,
                proposed_value=proposed,
                applied=False,
                requires_approval=True,
                code="missing_bounds",
                reason=(
                    f"no owner-set bounds configured for {threshold_key!r}; "
                    "auto-apply refused"
                ),
                rollback_value=current_value,
                rating_count=int(rating_count),
            )
        if bound is not None:
            low, high = bound
            if not (low - _EPSILON <= proposed <= high + _EPSILON):
                return ThresholdDecision(
                    key=threshold_key,
                    current_value=current_value,
                    proposed_value=proposed,
                    applied=False,
                    requires_approval=True,
                    code="out_of_bounds",
                    reason=(
                        f"proposed value {proposed} is outside owner-set "
                        f"bounds [{low}, {high}] for {threshold_key!r}"
                    ),
                    rollback_value=current_value,
                    rating_count=int(rating_count),
                )

        # 3. auto_apply_thresholds defaults to False -> suggest only.
        if not self.auto_apply_thresholds:
            return ThresholdDecision(
                key=threshold_key,
                current_value=current_value,
                proposed_value=proposed,
                applied=False,
                requires_approval=True,
                code="requires_approval",
                reason=(
                    "auto_apply_thresholds is disabled; proposal awaits "
                    "owner approval"
                ),
                rollback_value=current_value,
                rating_count=int(rating_count),
            )

        # 4. Minimum ratings gate (>= 30 by default).
        if int(rating_count) < self.min_ratings_for_auto_apply:
            return ThresholdDecision(
                key=threshold_key,
                current_value=current_value,
                proposed_value=proposed,
                applied=False,
                requires_approval=False,
                code="insufficient_ratings",
                reason=(
                    f"at least {self.min_ratings_for_auto_apply} ratings are "
                    f"required before auto-apply (got {int(rating_count)})"
                ),
                rollback_value=current_value,
                rating_count=int(rating_count),
            )

        # 5. Max 20% change per weekly update (and cumulative weekly cap).
        change_fraction: Optional[float] = None
        if current_value is not None:
            current = float(current_value)
            if current == 0:
                if proposed != 0:
                    return ThresholdDecision(
                        key=threshold_key,
                        current_value=current,
                        proposed_value=proposed,
                        applied=False,
                        requires_approval=False,
                        code="no_baseline",
                        reason=(
                            "cannot compute a relative change from a zero "
                            "baseline"
                        ),
                        rollback_value=current,
                        rating_count=int(rating_count),
                    )
                change_fraction = 0.0
            else:
                change_fraction = abs(proposed - current) / abs(current)

            if (
                change_fraction is not None
                and change_fraction
                > self.max_weekly_threshold_change_fraction + _EPSILON
            ):
                return ThresholdDecision(
                    key=threshold_key,
                    current_value=current,
                    proposed_value=proposed,
                    applied=False,
                    requires_approval=False,
                    code="weekly_change_cap",
                    reason=(
                        f"change of {change_fraction:.1%} exceeds the "
                        f"{self.max_weekly_threshold_change_fraction:.0%} "
                        "per-week cap"
                    ),
                    rollback_value=current,
                    rating_count=int(rating_count),
                    change_fraction=change_fraction,
                )

            used = max(0.0, float(weekly_used_fraction))
            if (
                change_fraction is not None
                and used + change_fraction
                > self.max_weekly_threshold_change_fraction + _EPSILON
            ):
                return ThresholdDecision(
                    key=threshold_key,
                    current_value=current,
                    proposed_value=proposed,
                    applied=False,
                    requires_approval=False,
                    code="weekly_change_cap",
                    reason=(
                        "cumulative weekly change "
                        f"{used + change_fraction:.1%} exceeds the "
                        f"{self.max_weekly_threshold_change_fraction:.0%} cap"
                    ),
                    rollback_value=current,
                    rating_count=int(rating_count),
                    change_fraction=change_fraction,
                )

        # 6. Apply within bounds/limits; record previous value for rollback.
        token = f"threshold:{threshold_key}:{current_value}->{proposed}"
        return ThresholdDecision(
            key=threshold_key,
            current_value=current_value,
            proposed_value=proposed,
            applied_value=proposed,
            applied=True,
            requires_approval=False,
            code="applied",
            reason="auto-applied within owner-set bounds and weekly cap",
            rollback_value=current_value,
            rollback_token=token,
            rating_count=int(rating_count),
            change_fraction=change_fraction,
        )

    # Common alias matching the keyword method name.
    def validate_threshold_proposal(
        self, proposal: Any, **kwargs: Any
    ) -> ThresholdDecision:
        return self.validate_threshold(proposal, **kwargs)

    # ------------------------------------------------------------------ #
    # Rollback
    # ------------------------------------------------------------------ #
    @staticmethod
    def _decision_to_parts(
        decision: Any,
    ) -> tuple[str, Optional[float], Optional[float]]:
        if isinstance(decision, ThresholdDecision):
            return (
                decision.key,
                decision.rollback_value,
                decision.applied_value,
            )
        if isinstance(decision, Mapping):
            return (
                str(decision.get("key", "")),
                decision.get("rollback_value", decision.get("previous_value")),
                decision.get("applied_value", decision.get("new_value")),
            )
        return ("", None, None)

    def auto_rollback(
        self,
        decision: Any,
        *,
        reason: str = "auto_rollback",
    ) -> ThresholdRollback:
        """Return the rollback action restoring the previous threshold value.

        Supports rolling back an applied :class:`ThresholdDecision` or a
        stored record/snapshot mapping with ``key``, ``previous_value`` or
        ``rollback_value``.  Non-applied decisions are a no-op.
        """

        key, previous_value, applied_value = self._decision_to_parts(decision)
        if isinstance(decision, ThresholdDecision) and not decision.applied:
            return ThresholdRollback(
                key=key,
                restored_value=previous_value,
                rolled_back=False,
                reason="threshold change was not applied; nothing to roll back",
            )
        if previous_value is None:
            return ThresholdRollback(
                key=key,
                restored_value=None,
                rolled_back=False,
                reason="no previous value recorded for rollback",
            )
        return ThresholdRollback(
            key=key,
            restored_value=float(previous_value),
            rolled_back=True,
            reason=reason,
        )

    def evaluate_auto_rollback(
        self,
        decision: Any,
        *,
        baseline_metric: Optional[float],
        current_metric: Optional[float],
        tolerance: float = 0.05,
    ) -> ThresholdRollback:
        """Roll back when the metric degraded beyond ``tolerance``."""

        key, previous_value, _ = self._decision_to_parts(decision)
        if isinstance(decision, ThresholdDecision) and not decision.applied:
            return ThresholdRollback(
                key=key,
                restored_value=previous_value,
                rolled_back=False,
                reason="threshold change was not applied; nothing to roll back",
            )
        if (
            baseline_metric is not None
            and current_metric is not None
            and float(baseline_metric) > 0
            and float(current_metric)
            < float(baseline_metric) * (1.0 - float(tolerance))
        ):
            return self.auto_rollback(
                decision,
                reason=(
                    "metric degraded beyond tolerance "
                    f"({current_metric} < {baseline_metric} * {1 - tolerance})"
                ),
            )
        return ThresholdRollback(
            key=key,
            restored_value=previous_value,
            rolled_back=False,
            reason="metric within tolerance; no rollback needed",
        )
