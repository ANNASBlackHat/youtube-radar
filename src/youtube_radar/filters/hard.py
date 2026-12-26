"""Phase 2 hard filters for YouTube Radar."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Sequence

from youtube_radar.config import FiltersConfig
from youtube_radar.filters.channel_rules import (
    DEFAULT_SHORTS_MAX_DURATION_SECONDS,
    ChannelTier,
    classify_channel_tier,
    evaluate_channel_rules,
    resolve_channel_age_days,
)

_SHORTS_HASHTAG_RE = re.compile(r"(?<!\w)#shorts?(?!\w)", re.IGNORECASE)


@dataclass(frozen=True)
class FilterDecision:
    """Result of running hard filters on a discovered video."""

    passed: bool
    reason: str
    channel_tier: ChannelTier | None = None


def _match_blocklist_term(
    text_parts: Sequence[str],
    blocklist_terms: Sequence[str],
) -> str | None:
    if not blocklist_terms or not text_parts:
        return None

    normalized_parts = [
        " ".join(part.split()) for part in text_parts if part and part.strip()
    ]
    if not normalized_parts:
        return None

    for raw_term in blocklist_terms:
        term = " ".join(str(raw_term).split()).strip()
        if not term:
            continue
        pattern = re.compile(
            rf"(?<!\w){re.escape(term)}(?!\w)",
            re.IGNORECASE,
        )
        for part in normalized_parts:
            if pattern.search(part):
                return term.lower()
    return None


def _is_short_form(
    video: Any,
    *,
    max_duration_seconds: int = DEFAULT_SHORTS_MAX_DURATION_SECONDS,
) -> str | None:
    """Return a rejection reason if ``video`` is a Short, otherwise ``None``."""
    duration = getattr(video, "duration_seconds", None)
    if duration is not None and duration <= max_duration_seconds:
        return "short_form_duration"

    title = getattr(video, "title", None) or ""
    if title and _SHORTS_HASHTAG_RE.search(title):
        return "short_form_tag"

    raw_tags = getattr(video, "tags", None) or []
    for tag in raw_tags:
        if not isinstance(tag, str):
            continue
        cleaned = tag.strip().lower()
        if cleaned in ("shorts", "#shorts", "short", "#short"):
            return "short_form_tag"
        if _SHORTS_HASHTAG_RE.search(cleaned):
            return "short_form_tag"

    return None


def _normalize_language(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    if not cleaned:
        return None
    return cleaned.split("-", 1)[0].split("_", 1)[0]


def apply_hard_filters(
    video: Any,
    channel: Any | None = None,
    *,
    config: FiltersConfig | None = None,
    blocklist_terms: Sequence[str] | None = None,
    recent_median_views: int | float | None = None,
    channel_age_days: float | None = None,
    require_long_form: bool = True,
    allowed_languages: Sequence[str] | None = ("en",),
    now: datetime | None = None,
) -> FilterDecision:
    """Apply Phase 2 hard filters to a video (and optional channel record).

    Missing values (``None``) are never treated as ``0``:
    - ``made_for_kids=None`` passes (only explicit ``True`` rejects).
    - ``duration_seconds=None`` passes the duration check.
    - ``language=None`` passes the language check.
    - ``subscriber_count=None`` is classified as ``"unknown"`` (passes).
    - Large channel with ``recent_median_views=None`` rejects because median
      cannot be confirmed below the configured ceiling.
    """
    cfg = config if config is not None else FiltersConfig()
    effective_blocklist = (
        blocklist_terms
        if blocklist_terms is not None
        else getattr(cfg, "blocklist_terms", ())
    )
    shorts_max_duration = getattr(
        cfg, "shorts_max_duration_seconds", DEFAULT_SHORTS_MAX_DURATION_SECONDS
    )

    resolved_age_days = resolve_channel_age_days(
        channel, channel_age_days=channel_age_days, now=now
    )
    subscriber_count = (
        getattr(channel, "subscriber_count", None) if channel is not None else None
    )
    video_count = (
        getattr(channel, "video_count", None) if channel is not None else None
    )
    effective_median = (
        recent_median_views
        if recent_median_views is not None
        else (
            getattr(channel, "recent_median_views", None)
            if channel is not None
            else None
        )
    )

    channel_tier: ChannelTier | None = (
        classify_channel_tier(
            subscriber_count,
            channel_age_days=resolved_age_days,
            video_count=video_count,
            config=cfg,
        )
        if channel is not None
        else None
    )

    # 1. Blocked channels
    if channel is not None and getattr(channel, "status", None) == "blocked":
        return FilterDecision(
            passed=False,
            reason="blocked_channel",
            channel_tier=channel_tier,
        )

    # 2. Made for kids (only explicit True rejects; None/False pass)
    if getattr(video, "made_for_kids", None) is True:
        return FilterDecision(
            passed=False,
            reason="made_for_kids",
            channel_tier=channel_tier,
        )

    # 3. Blocklisted terms across title, description, and tags
    title = getattr(video, "title", None) or ""
    description = getattr(video, "description", None) or ""
    tags = [t for t in (getattr(video, "tags", None) or []) if isinstance(t, str)]
    matched_term = _match_blocklist_term(
        [title, description, *tags],
        effective_blocklist,
    )
    if matched_term is not None:
        return FilterDecision(
            passed=False,
            reason=f"blocklisted_term:{matched_term}",
            channel_tier=channel_tier,
        )

    # 4. Long-form format enforcement (reject Shorts)
    if require_long_form:
        short_reason = _is_short_form(
            video, max_duration_seconds=shorts_max_duration
        )
        if short_reason is not None:
            return FilterDecision(
                passed=False,
                reason=short_reason,
                channel_tier=channel_tier,
            )

    # 5. Language check (missing language passes)
    if allowed_languages is not None:
        allowed = {
            norm
            for item in allowed_languages
            if (norm := _normalize_language(item)) is not None
        }
        video_lang = _normalize_language(getattr(video, "language", None))
        if allowed and video_lang is not None and video_lang not in allowed:
            return FilterDecision(
                passed=False,
                reason=f"unsupported_language:{video_lang}",
                channel_tier=channel_tier,
            )

    # 6. Channel size / median / new-channel breakout rules
    if channel is None:
        return FilterDecision(
            passed=True,
            reason="passed_no_channel_data",
            channel_tier="unknown",
        )

    rule_result = evaluate_channel_rules(
        subscriber_count=subscriber_count,
        recent_median_views=effective_median,
        channel_age_days=resolved_age_days,
        video_count=video_count,
        view_count=getattr(video, "view_count", None),
        config=cfg,
    )
    return FilterDecision(
        passed=rule_result.passed,
        reason=rule_result.reason,
        channel_tier=rule_result.channel_tier,
    )


__all__ = ["FilterDecision", "apply_hard_filters"]
