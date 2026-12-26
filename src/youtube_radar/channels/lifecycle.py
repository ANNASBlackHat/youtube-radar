"""Channel lifecycle transitions and poll scheduling.

Lifecycle rules (spec Sections 6 & 11):
- Channels start as ``candidate``.
- Once a ``candidate`` accumulates 2 useful videos it is automatically promoted
  to ``watched``.
- ``favorite`` channels are chosen by the owner, checked most often, and are
  never automatically demoted by ``record_useful_video``.
- ``blocked`` channels are never automatically unblocked and are always skipped
  when selecting channels to poll.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from youtube_radar.db.models import Channel, ChannelStatus, ensure_utc, utcnow
from youtube_radar.db.repositories import Repository

#: Number of useful videos required to auto-promote ``candidate -> watched``.
USEFUL_VIDEOS_TO_WATCH = 2

#: Default polling intervals in hours (favorites polled most frequently).
DEFAULT_FAVORITE_INTERVAL_HOURS = 2.0
DEFAULT_WATCHED_INTERVAL_HOURS = 6.0

_EPOCH = datetime.min.replace(tzinfo=timezone.utc)


def _normalize_channel_id(channel_id: str) -> str:
    if not isinstance(channel_id, str) or not channel_id.strip():
        raise ValueError("channel_id must be a non-empty string")
    return channel_id.strip()


def record_useful_video(
    repo: Repository,
    channel_id: str,
    *,
    title: Optional[str] = None,
    niche: Optional[str] = None,
    threshold: int = USEFUL_VIDEOS_TO_WATCH,
    now: Optional[datetime] = None,
) -> Channel:
    """Increment a channel's useful video count and auto-promote when eligible.

    A ``candidate`` channel is promoted to ``watched`` once its
    ``useful_video_count`` reaches ``threshold`` (default: 2).  Existing
    ``favorite`` channels are never demoted and ``blocked`` channels are never
    unblocked.
    """

    cid = _normalize_channel_id(channel_id)
    if threshold <= 0:
        raise ValueError("threshold must be a positive integer")

    current_time = ensure_utc(now) or utcnow()
    existing = repo.get_channel(cid)
    previous_count = int(existing.useful_video_count or 0) if existing else 0
    new_count = previous_count + 1

    if existing is None:
        new_status: ChannelStatus = (
            "watched" if new_count >= threshold else "candidate"
        )
    elif existing.status == "candidate" and new_count >= threshold:
        new_status = "watched"
    else:
        # Preserve watched, favorite, blocked, or sub-threshold candidate.
        new_status = existing.status

    payload = Channel(
        channel_id=cid,
        title=title,
        niche=niche,
        status=new_status,
        useful_video_count=new_count,
        first_seen_at=current_time,
        created_at=current_time,
    )
    return repo.upsert_channel(payload)


def set_channel_favorite(
    repo: Repository,
    channel_id: str,
    *,
    title: Optional[str] = None,
    niche: Optional[str] = None,
    notes: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Channel:
    """Mark a channel as ``favorite`` (owner action, upserts if missing)."""

    cid = _normalize_channel_id(channel_id)
    current_time = ensure_utc(now) or utcnow()
    payload = Channel(
        channel_id=cid,
        title=title,
        niche=niche,
        notes=notes,
        status="favorite",
        first_seen_at=current_time,
        created_at=current_time,
    )
    return repo.upsert_channel(payload)


def set_channel_blocked(
    repo: Repository,
    channel_id: str,
    *,
    title: Optional[str] = None,
    niche: Optional[str] = None,
    notes: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Channel:
    """Mark a channel as ``blocked`` (owner action, upserts if missing)."""

    cid = _normalize_channel_id(channel_id)
    current_time = ensure_utc(now) or utcnow()
    payload = Channel(
        channel_id=cid,
        title=title,
        niche=niche,
        notes=notes,
        status="blocked",
        first_seen_at=current_time,
        created_at=current_time,
    )
    return repo.upsert_channel(payload)


def mark_channel_checked(
    repo: Repository,
    channel_id: str,
    *,
    checked_at: Optional[datetime] = None,
    last_upload_at: Optional[datetime] = None,
) -> Optional[Channel]:
    """Record ``last_checked_at`` (and newer ``last_upload_at``) without altering status."""

    cid = _normalize_channel_id(channel_id)
    existing = repo.get_channel(cid)
    if existing is None:
        return None

    update_kwargs: dict[str, object] = {
        "channel_id": cid,
        "last_checked_at": ensure_utc(checked_at) or utcnow(),
    }
    if last_upload_at is not None:
        incoming_upload = ensure_utc(last_upload_at)
        existing_upload = ensure_utc(existing.last_upload_at)
        if incoming_upload is not None and (
            existing_upload is None or incoming_upload > existing_upload
        ):
            update_kwargs["last_upload_at"] = incoming_upload

    return repo.upsert_channel(Channel(**update_kwargs))


def _is_due(
    channel: Channel,
    now: datetime,
    interval_hours: float,
) -> bool:
    if channel.last_checked_at is None:
        return True
    last_checked = ensure_utc(channel.last_checked_at)
    return (now - last_checked) >= timedelta(hours=float(interval_hours))


def _sort_key(channel: Channel) -> tuple[int, datetime, datetime, str]:
    last_checked = ensure_utc(channel.last_checked_at)
    first_seen = ensure_utc(channel.first_seen_at) or _EPOCH
    return (
        0 if last_checked is None else 1,
        last_checked or _EPOCH,
        first_seen,
        channel.channel_id,
    )


def select_channels_for_poll(
    repo: Repository,
    *,
    now: Optional[datetime] = None,
    niche: Optional[str] = None,
    favorite_interval_hours: float = DEFAULT_FAVORITE_INTERVAL_HOURS,
    watched_interval_hours: float = DEFAULT_WATCHED_INTERVAL_HOURS,
    max_channels: Optional[int] = None,
    include_candidates: bool = False,
) -> list[Channel]:
    """Select due channels ordered by priority: ``favorite`` first, then ``watched``.

    ``blocked`` channels are never returned.  Within each status tier, channels
    that have never been checked come first, followed by the least recently
    checked channels.
    """

    if favorite_interval_hours < 0 or watched_interval_hours < 0:
        raise ValueError("polling intervals must be non-negative")
    if max_channels is not None and max_channels <= 0:
        return []

    current_time = ensure_utc(now) or utcnow()
    selected: list[Channel] = []

    tiers: list[tuple[ChannelStatus, float]] = [
        ("favorite", favorite_interval_hours),
        ("watched", watched_interval_hours),
    ]
    if include_candidates:
        tiers.append(("candidate", watched_interval_hours))

    for status, interval in tiers:
        candidates = [
            ch
            for ch in repo.list_channels(status=status, niche=niche)
            if _is_due(ch, current_time, interval)
        ]
        candidates.sort(key=_sort_key)
        selected.extend(candidates)

    if max_channels is not None:
        return selected[:max_channels]
    return selected


__all__ = [
    "DEFAULT_FAVORITE_INTERVAL_HOURS",
    "DEFAULT_WATCHED_INTERVAL_HOURS",
    "USEFUL_VIDEOS_TO_WATCH",
    "mark_channel_checked",
    "record_useful_video",
    "select_channels_for_poll",
    "set_channel_blocked",
    "set_channel_favorite",
]
