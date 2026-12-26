"""Channel tier classification and channel-size/median filtering rules."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import Field

from youtube_radar.config import FiltersConfig

ChannelTier = Literal["small", "medium", "large", "new_channel", "unknown"]

DEFAULT_NEW_CHANNEL_MAX_VIDEOS = 10
DEFAULT_NEW_CHANNEL_MIN_VIEWS = 10_000
DEFAULT_SHORTS_MAX_DURATION_SECONDS = 60


class FilterConfig(FiltersConfig):
    """Extended filter thresholds built on :class:`youtube_radar.config.FiltersConfig`.

    Callers may pass either a base :class:`FiltersConfig` loaded from YAML or
    this extended subclass when overriding new-channel, Shorts, or blocklist
    thresholds.
    """

    new_channel_max_videos: int = Field(default=DEFAULT_NEW_CHANNEL_MAX_VIDEOS, ge=0)
    new_channel_min_views: int = Field(default=DEFAULT_NEW_CHANNEL_MIN_VIEWS, gt=0)
    shorts_max_duration_seconds: int = Field(
        default=DEFAULT_SHORTS_MAX_DURATION_SECONDS, gt=0
    )
    blocklist_terms: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class ChannelRuleResult:
    """Outcome of evaluating channel-size, median, and new-channel rules."""

    passed: bool
    reason: str
    channel_tier: ChannelTier


def _ensure_utc(value: Any) -> datetime | None:
    """Parse a datetime or ISO-8601 string into timezone-aware UTC."""
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
        return _ensure_utc(parsed)
    return None


def _get_threshold(config: FiltersConfig | None, name: str, default: Any) -> Any:
    cfg = config if config is not None else FiltersConfig()
    return getattr(cfg, name, default)


def resolve_channel_age_days(
    channel: Any | None = None,
    *,
    channel_age_days: float | None = None,
    now: datetime | None = None,
) -> float | None:
    """Return channel age in days, or ``None`` if unavailable.

    Explicit ``channel_age_days`` takes precedence. Otherwise looks for
    ``published_at`` or ``channel_created_at`` on ``channel``. ``Channel.created_at``
    is intentionally ignored because it records database insertion time rather
    than when the YouTube channel was created.
    """
    if channel_age_days is not None:
        return float(channel_age_days)
    if channel is None:
        return None

    created_raw = getattr(channel, "published_at", None)
    if created_raw is None:
        created_raw = getattr(channel, "channel_created_at", None)
    created_dt = _ensure_utc(created_raw)
    if created_dt is None:
        return None

    ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
    delta_days = (ref_now - created_dt).total_seconds() / 86_400.0
    return max(0.0, delta_days)


def is_new_channel(
    *,
    channel_age_days: float | None = None,
    video_count: int | None = None,
    config: FiltersConfig | None = None,
) -> bool:
    """Return ``True`` when the channel is younger than the configured age window
    and has few uploaded videos.

    Missing values (``None``) are never treated as ``0`` and therefore do not
    satisfy the new-channel rule.
    """
    if channel_age_days is None or video_count is None:
        return False

    max_age_days = _get_threshold(config, "new_channel_max_age_days", 60)
    max_videos = _get_threshold(
        config, "new_channel_max_videos", DEFAULT_NEW_CHANNEL_MAX_VIDEOS
    )
    return channel_age_days < max_age_days and video_count <= max_videos


def classify_channel_tier(
    subscriber_count: int | None,
    *,
    channel_age_days: float | None = None,
    video_count: int | None = None,
    config: FiltersConfig | None = None,
) -> ChannelTier:
    """Classify a channel into ``small``, ``medium``, ``large``, ``new_channel``, or ``unknown``.

    Missing ``subscriber_count`` (``None``) is never treated as ``0`` and maps
    to ``"unknown"`` unless the channel qualifies as ``"new_channel"``.
    """
    cfg = config if config is not None else FiltersConfig()

    if is_new_channel(
        channel_age_days=channel_age_days,
        video_count=video_count,
        config=cfg,
    ):
        return "new_channel"

    if subscriber_count is None:
        return "unknown"

    if subscriber_count < cfg.small_channel_max_subs:
        return "small"
    if cfg.medium_channel_min_subs <= subscriber_count <= cfg.medium_channel_max_subs:
        return "medium"
    if subscriber_count > cfg.large_channel_min_subs:
        return "large"
    return "unknown"


def _classify_size_only(
    subscriber_count: int | None,
    config: FiltersConfig,
) -> ChannelTier:
    if subscriber_count is None:
        return "unknown"
    if subscriber_count < config.small_channel_max_subs:
        return "small"
    if config.medium_channel_min_subs <= subscriber_count <= config.medium_channel_max_subs:
        return "medium"
    if subscriber_count > config.large_channel_min_subs:
        return "large"
    return "unknown"


def evaluate_channel_rules(
    *,
    subscriber_count: int | None = None,
    recent_median_views: int | float | None = None,
    channel_age_days: float | None = None,
    video_count: int | None = None,
    view_count: int | None = None,
    config: FiltersConfig | None = None,
) -> ChannelRuleResult:
    """Evaluate channel-size, large-channel median, and new-channel breakout rules.

    Missing values (``None``) are never coerced to ``0``:
    - Unknown subscriber count passes as tier ``"unknown"`` (loose Step 1 filter).
    - Large channel with ``recent_median_views=None`` is rejected because we
      cannot confirm its median is below ``large_channel_max_median_views``.
    - New-channel breakout requires known age ``< new_channel_max_age_days``,
      known ``video_count <= new_channel_max_videos``, and known
      ``view_count >= new_channel_min_views``.
    """
    cfg = config if config is not None else FiltersConfig()
    min_breakout_views = _get_threshold(
        cfg, "new_channel_min_views", DEFAULT_NEW_CHANNEL_MIN_VIEWS
    )

    if (
        is_new_channel(
            channel_age_days=channel_age_days,
            video_count=video_count,
            config=cfg,
        )
        and view_count is not None
        and view_count >= min_breakout_views
    ):
        return ChannelRuleResult(
            passed=True,
            reason="new_channel_breakout",
            channel_tier="new_channel",
        )

    tier = _classify_size_only(subscriber_count, cfg)

    if tier == "unknown":
        return ChannelRuleResult(
            passed=True,
            reason="channel_size_unknown",
            channel_tier="unknown",
        )
    if tier == "small":
        return ChannelRuleResult(
            passed=True,
            reason="small_channel",
            channel_tier="small",
        )
    if tier == "medium":
        return ChannelRuleResult(
            passed=True,
            reason="medium_channel",
            channel_tier="medium",
        )

    # Large channel: keep ONLY if recent_median_views < threshold.
    if recent_median_views is None:
        return ChannelRuleResult(
            passed=False,
            reason="large_channel_median_unknown",
            channel_tier="large",
        )
    if recent_median_views < cfg.large_channel_max_median_views:
        return ChannelRuleResult(
            passed=True,
            reason="large_channel_low_median",
            channel_tier="large",
        )
    return ChannelRuleResult(
        passed=False,
        reason="large_channel_high_median",
        channel_tier="large",
    )


__all__ = [
    "ChannelRuleResult",
    "ChannelTier",
    "DEFAULT_NEW_CHANNEL_MAX_VIDEOS",
    "DEFAULT_NEW_CHANNEL_MIN_VIEWS",
    "DEFAULT_SHORTS_MAX_DURATION_SECONDS",
    "FilterConfig",
    "classify_channel_tier",
    "evaluate_channel_rules",
    "is_new_channel",
    "resolve_channel_age_days",
]
