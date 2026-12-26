"""Detect rising topics shared across distinct small channels (spec sections 5 & 11)."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Mapping, Optional, Sequence

from youtube_radar.db.models import Channel, Video, ensure_utc, utcnow

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_WHITESPACE_RE = re.compile(r"\s+")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "after",
        "all",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "before",
        "but",
        "by",
        "can",
        "did",
        "do",
        "does",
        "explained",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "my",
        "new",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "out",
        "over",
        "so",
        "that",
        "the",
        "their",
        "they",
        "this",
        "to",
        "up",
        "video",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)


@dataclass
class TopicAlert:
    """A rising topic detected across multiple distinct small channels."""

    topic: str
    niche: str
    channel_ids: list[str]
    video_ids: list[str]
    channel_count: int
    video_count: int
    window_hours: int
    detected_at: datetime


def _normalize_text(text: Optional[str]) -> str:
    if not isinstance(text, str):
        return ""
    cleaned = _NON_ALNUM_RE.sub(" ", text.lower())
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _extract_title_topic_candidates(title: Optional[str]) -> list[str]:
    """Return normalized topic candidates derived from a video title."""
    normalized = _normalize_text(title)
    if not normalized:
        return []

    tokens = [
        tok
        for tok in normalized.split()
        if len(tok) >= 2 and tok not in _STOPWORDS
    ]
    if not tokens:
        return []

    if len(tokens) == 1:
        return [tokens[0]]

    candidates: set[str] = {" ".join(tokens)}
    for index in range(len(tokens) - 1):
        candidates.add(f"{tokens[index]} {tokens[index + 1]}")
    return sorted(candidates)


def _extract_topics(video: Video) -> tuple[bool, list[str]]:
    """Return ``(from_keyword, topic_keys)`` for ``video``."""
    keyword_topic = _normalize_text(video.finding_keyword)
    if keyword_topic:
        return True, [keyword_topic]
    return False, _extract_title_topic_candidates(video.title)


def _is_small_channel(channel: Optional[Channel], small_max_subs: int) -> bool:
    if channel is None:
        return False
    subs = channel.subscriber_count
    return subs is not None and 0 <= subs < small_max_subs


def _video_timestamp(video: Video) -> Optional[datetime]:
    return ensure_utc(video.published_at) or ensure_utc(video.first_seen_at)


def detect_rising_topics(
    videos: Sequence[Video],
    channels_by_id: Mapping[str, Channel],
    *,
    niche: str = "space_science",
    window_hours: int = 48,
    min_small_channels: int = 3,
    small_max_subs: int = 10_000,
    now: Optional[datetime] = None,
) -> list[TopicAlert]:
    """Detect topics rising across ``min_small_channels`` distinct small channels.

    Videos must fall inside ``[now - window_hours, now]``, match ``niche`` (when
    ``video.niche`` is set), and belong to a known small channel where
    ``subscriber_count is not None and 0 <= subscriber_count < small_max_subs``.
    Multiple videos from the same channel count as a single channel.

    Topics are normalized from ``video.finding_keyword`` when present, or
    derived from normalized non-stopword title topic tokens otherwise.
    Redundant title-derived topic candidates covering only videos already
    captured by a stronger or longer topic alert are pruned.
    """
    if window_hours <= 0:
        raise ValueError("window_hours must be > 0")
    if min_small_channels < 1:
        raise ValueError("min_small_channels must be >= 1")
    if small_max_subs <= 0:
        raise ValueError("small_max_subs must be > 0")

    detected_at = ensure_utc(now) or utcnow()
    window_start = detected_at - timedelta(hours=window_hours)

    keyword_channels: dict[str, set[str]] = defaultdict(set)
    keyword_videos: dict[str, set[str]] = defaultdict(set)
    title_channels: dict[str, set[str]] = defaultdict(set)
    title_videos: dict[str, set[str]] = defaultdict(set)

    for video in videos:
        video_niche = video.niche.strip() if isinstance(video.niche, str) else None
        if video_niche and video_niche != niche:
            continue

        video_time = _video_timestamp(video)
        if video_time is None or video_time < window_start or video_time > detected_at:
            continue

        channel_id = (
            video.channel_id.strip() if isinstance(video.channel_id, str) else ""
        )
        if not channel_id:
            continue

        if not _is_small_channel(channels_by_id.get(channel_id), small_max_subs):
            continue

        from_keyword, topics = _extract_topics(video)
        if not topics:
            continue

        target_channels = keyword_channels if from_keyword else title_channels
        target_videos = keyword_videos if from_keyword else title_videos

        for topic in topics:
            target_channels[topic].add(channel_id)
            target_videos[topic].add(video.video_id)

    alerts: list[TopicAlert] = []
    covered_video_ids: set[str] = set()

    for topic in sorted(keyword_channels):
        channels = keyword_channels[topic]
        if len(channels) < min_small_channels:
            continue
        vids = sorted(keyword_videos[topic])
        ch_ids = sorted(channels)
        covered_video_ids.update(vids)
        alerts.append(
            TopicAlert(
                topic=topic,
                niche=niche,
                channel_ids=ch_ids,
                video_ids=vids,
                channel_count=len(ch_ids),
                video_count=len(vids),
                window_hours=window_hours,
                detected_at=detected_at,
            )
        )

    title_candidates = [
        topic
        for topic, channels in title_channels.items()
        if len(channels) >= min_small_channels
    ]
    title_candidates.sort(
        key=lambda t: (
            -len(title_channels[t]),
            -len(title_videos[t]),
            -len(t.split()),
            t,
        )
    )

    for topic in title_candidates:
        vid_set = title_videos[topic]
        if vid_set <= covered_video_ids:
            continue
        ch_ids = sorted(title_channels[topic])
        vids = sorted(vid_set)
        covered_video_ids.update(vid_set)
        alerts.append(
            TopicAlert(
                topic=topic,
                niche=niche,
                channel_ids=ch_ids,
                video_ids=vids,
                channel_count=len(ch_ids),
                video_count=len(vids),
                window_hours=window_hours,
                detected_at=detected_at,
            )
        )

    alerts.sort(key=lambda a: (-a.channel_count, -a.video_count, a.topic))
    return alerts


__all__ = [
    "TopicAlert",
    "detect_rising_topics",
]
