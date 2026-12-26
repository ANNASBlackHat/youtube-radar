"""Telegram message formatting for Phase 5 rising-topic alerts."""

from __future__ import annotations

import html
from datetime import timezone
from typing import Sequence

from youtube_radar.topics.detector import TopicAlert

_MAX_LISTED_IDS = 10


def _format_id_list(ids: Sequence[str], *, max_items: int = _MAX_LISTED_IDS) -> str:
    shown = [html.escape(item) for item in ids[:max_items]]
    remainder = len(ids) - len(shown)
    text = ", ".join(shown)
    if remainder > 0:
        return f"{text} (+{remainder} more)"
    return text


def format_topic_alert_message(alert: TopicAlert) -> str:
    """Format a :class:`TopicAlert` as a Telegram HTML message body."""
    detected_utc = alert.detected_at
    if detected_utc.tzinfo is None:
        detected_utc = detected_utc.replace(tzinfo=timezone.utc)
    else:
        detected_utc = detected_utc.astimezone(timezone.utc)
    detected_str = detected_utc.strftime("%Y-%m-%d %H:%M UTC")

    video_word = "video" if alert.video_count == 1 else "videos"
    lines = [
        "📈 <b>Rising topic alert</b>",
        f"🔥 topic: {html.escape(alert.topic)}",
        f"🏷 niche: {html.escape(alert.niche)}",
        f"👥 small channels: {alert.channel_count} ({alert.video_count} {video_word})",
        f"⏳ window: {alert.window_hours}h",
        f"🕒 detected: {detected_str}",
    ]
    if alert.channel_ids:
        lines.append(f"📺 channels: {_format_id_list(alert.channel_ids)}")
    if alert.video_ids:
        lines.append(f"🎬 videos: {_format_id_list(alert.video_ids)}")
    return "\n".join(lines)


__all__ = ["format_topic_alert_message"]
