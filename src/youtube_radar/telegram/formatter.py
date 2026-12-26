"""Telegram message formatting for YouTube Radar alerts.

Produces plain-text (Markdown-light-friendly) message bodies for:

- single video alerts (:func:`format_alert_message`),
- the daily digest (:func:`format_daily_digest`),
- silence warnings when a niche/provider goes quiet
  (:func:`format_silent_warning`), and
- the weekly near-miss sample (:func:`format_weekly_near_miss`).

Keep formatting pure: no I/O, no Telegram API calls.  Bot code calls
these and passes the result to :class:`youtube_radar.telegram.bot.TelegramClient`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

__all__ = [
    "AlertPayload",
    "NearMissItem",
    "format_alert_message",
    "format_daily_digest",
    "format_silent_warning",
    "format_weekly_near_miss",
]


def _optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _format_count(value: Any, *, unknown: str = "unknown") -> str:
    """Render a human-readable count, preserving None and 0 distinctly."""

    if value is None:
        return unknown
    return f"{int(value):,}"


def _human_age(now: datetime, published_at: Optional[datetime]) -> str:
    """Age of a video as human text (e.g. ``2d 4h old``)."""

    if published_at is None:
        return "age unknown"
    if published_at.tzinfo is None:
        published_at = published_at.replace(tzinfo=timezone.utc)
    delta = now - published_at
    total_seconds = max(0, int(delta.total_seconds()))
    days, rem = divmod(total_seconds, 86_400)
    hours, rem = divmod(rem, 3_600)
    minutes = rem // 60
    if days:
        return f"{days}d {hours}h old"
    if hours:
        return f"{hours}h {minutes}m old"
    return f"{minutes}m old"


@dataclass
class AlertPayload:
    """Everything the alert message needs; mirrors the spec's alert fields.

    All stat fields default to ``None`` so a missing value renders as
    ``unknown`` rather than ``0``.  ``channel_id``/``video_id`` are the
    raw ids (required); ``channel_subscribers`` and friends are optional.
    """

    video_id: str
    channel_id: Optional[str] = None
    title: Optional[str] = None
    niche: Optional[str] = None
    link: Optional[str] = None
    thumbnail_url: Optional[str] = None
    channel_subscribers: Optional[int] = None
    channel_age_days: Optional[int] = None
    view_count: Optional[int] = None
    reason: Optional[str] = None
    reupload_suspect: bool = False
    published_at: Optional[datetime] = None
    now: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def video_link(self) -> str:
        """Explicit link, or the canonical YouTube watch URL."""

        explicit = _optional_str(self.link)
        if explicit:
            return explicit
        return f"https://www.youtube.com/watch?v={self.video_id}"

    @property
    def thumbnail(self) -> Optional[str]:
        """Explicit thumbnail URL, or the canonical hqdefault one.

        Pass ``thumbnail_url=""`` to opt out of the photo path (returns
        ``None``); any other value, including a missing one, resolves to
        the ``hqdefault`` URL.
        """

        if self.thumbnail_url == "":
            return None
        explicit = _optional_str(self.thumbnail_url)
        if explicit:
            return explicit
        return f"https://i.ytimg.com/vi/{self.video_id}/hqdefault.jpg"


@dataclass
class NearMissItem:
    """A video that narrowly failed the filters/scoring, with the reason."""

    video_id: str
    channel_id: Optional[str] = None
    title: Optional[str] = None
    niche: Optional[str] = None
    reason: Optional[str] = None
    view_count: Optional[int] = None
    channel_subscribers: Optional[int] = None
    published_at: Optional[datetime] = None
    now: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def _alert_lines(payload: AlertPayload, *, now: Optional[datetime] = None) -> list[str]:
    """The shared line layout for one alert (digest reuses it)."""

    now = now or payload.now or datetime.now(timezone.utc)
    lines = [f"🎬 {_optional_str(payload.title) or payload.video_id}"]
    lines.append(f"🔗 {payload.video_link}")
    if payload.niche:
        lines.append(f"🏷 niche: {payload.niche}")

    lines.append(
        f"👥 channel: {_format_count(payload.channel_subscribers)} subs"
        + (
            f", {payload.channel_age_days} days old"
            if payload.channel_age_days is not None
            else ""
        )
    )
    lines.append(
        f"👁 views: {_format_count(payload.view_count)}"
        f"  ·  ⏳ {_human_age(now, payload.published_at)}"
    )

    reason = _optional_str(payload.reason) or "outlier (reason not recorded)"
    lines.append(f"🔥 fired because: {reason}")
    if payload.reupload_suspect:
        lines.append("⚠️  re-upload suspect (similar content seen before)")
    return lines


def format_alert_message(payload: AlertPayload) -> str:
    """Format one alert as a Telegram message body.

    Includes title, link, channel size/age, views, the reason the alert
    fired, and the re-upload-suspect note when flagged.
    """

    lines = [f"🚨 <b>New radar alert</b>"]
    lines.extend(_alert_lines(payload))
    return "\n".join(lines)


def format_daily_digest(alerts: list[AlertPayload]) -> str:
    """Digest for the day's alerts (``alerts`` may be empty)."""

    now = datetime.now(timezone.utc)
    date_str = now.strftime("%Y-%m-%d")
    lines = [f"📅 <b>Daily digest · {date_str}</b>"]
    if not alerts:
        lines.append("No new alerts today.")
        return "\n".join(lines)

    lines.append(f"{len(alerts)} new alert(s):")
    for index, payload in enumerate(alerts, start=1):
        header = f"#{index}"
        lines.append(f"\n{header}")
        for line in _alert_lines(payload, now=now):
            lines.append(line)
    return "\n".join(lines)


def format_silent_warning(niche: str, provider: str, details: Optional[dict[str, Any]] = None) -> str:
    """Warning for a niche or provider that went silent.

    ``details`` may carry e.g. ``last_seen_at``, ``expected_hours``,
    ``note``; anything extra is appended verbatim.
    """

    details = details or {}
    lines = [
        f"⚠️  <b>Silence warning</b>",
        f"niche: {niche}",
        f"provider: {provider}",
    ]
    last_seen = details.get("last_seen_at")
    if last_seen is not None:
        lines.append(f"last seen: {_optional_str(last_seen)}")
    expected = details.get("expected") or details.get("note")
    if expected:
        lines.append(f"expected: {expected}")
    for key, value in details.items():
        if key in {"last_seen_at", "expected", "note"}:
            continue
        lines.append(f"{key}: {_optional_str(value)}")
    lines.append("Check source health / API quotas.")
    return "\n".join(lines)


def format_weekly_near_miss(near_misses: list[NearMissItem]) -> str:
    """Weekly sample of videos that narrowly failed filters/scoring."""

    now = datetime.now(timezone.utc)
    week_str = now.strftime("%Y-W%V")
    lines = [f"🕓 <b>Weekly near misses · {week_str}</b>"]
    if not near_misses:
        lines.append("No near misses this week.")
        return "\n".join(lines)

    lines.append(f"{len(near_misses)} video(s) came close:")
    for item in near_misses:
        title = _optional_str(item.title) or item.video_id
        lines.append(f"\n• {title}")
        lines.append(
            f"  🔗 https://www.youtube.com/watch?v={item.video_id}"
        )
        if item.niche:
            lines.append(f"  🏷 niche: {item.niche}")
        lines.append(
            f"  👥 {_format_count(item.channel_subscribers)} subs"
            f"  ·  👁 {_format_count(item.view_count)} views"
            f"  ·  ⏳ {_human_age(now, item.published_at)}"
        )
        lines.append(f"  ❓ missed because: {_optional_str(item.reason) or 'not recorded'}")
    lines.append("\nIf these look useful, tighten the seed keywords or score threshold.")
    return "\n".join(lines)
