"""Async polling for favorite and watched YouTube channels.

Uses ``RSSAdapter`` (``UULF`` long-form feed with plain channel-feed fallback)
first, falling back to ``YouTubeAPIAdapter.watch_channel``
(``playlistItems.list``) only when RSS fails.  Discovered uploads are deduped
against ``repo`` and inserted with ``status="tracking"``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from youtube_radar.db.models import Channel, Video, ensure_utc, utcnow
from youtube_radar.db.repositories import Repository
from youtube_radar.sources.base import NormalizedVideo

from .lifecycle import (
    DEFAULT_FAVORITE_INTERVAL_HOURS,
    DEFAULT_WATCHED_INTERVAL_HOURS,
    mark_channel_checked,
    select_channels_for_poll,
)

log = logging.getLogger(__name__)

DEFAULT_PER_CHANNEL_LIMIT = 20


@dataclass
class ChannelPollResult:
    """Summary of one watched-channel polling pass."""

    channels_polled: int = 0
    channels_succeeded: int = 0
    channels_failed: int = 0
    rss_succeeded: int = 0
    api_fallbacks: int = 0
    videos_found: int = 0
    videos_new: int = 0
    videos_deduplicated: int = 0
    polled_channel_ids: list[str] = field(default_factory=list)
    fallback_channel_ids: list[str] = field(default_factory=list)
    new_video_ids: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "channels_polled": self.channels_polled,
            "channels_succeeded": self.channels_succeeded,
            "channels_failed": self.channels_failed,
            "rss_succeeded": self.rss_succeeded,
            "api_fallbacks": self.api_fallbacks,
            "videos_found": self.videos_found,
            "videos_new": self.videos_new,
            "videos_deduplicated": self.videos_deduplicated,
            "polled_channel_ids": list(self.polled_channel_ids),
            "fallback_channel_ids": list(self.fallback_channel_ids),
            "new_video_ids": list(self.new_video_ids),
            "errors": dict(self.errors),
        }


def _adapter_source_name(adapter: Any, default: str) -> str:
    caps = getattr(adapter, "capabilities", None)
    name = getattr(caps, "source_name", None)
    if isinstance(name, str) and name.strip():
        return name.strip()
    return default


def _to_video_model(
    item: NormalizedVideo,
    *,
    channel: Channel,
    niche: Optional[str],
    source: str,
    now: datetime,
) -> Video:
    video_id = item.video_id.strip()
    has_api_stats = any(
        val is not None
        for val in (item.view_count, item.like_count, item.comment_count)
    )
    return Video(
        video_id=video_id,
        title=item.title,
        description=item.description,
        channel_id=item.channel_id or channel.channel_id,
        channel_title=item.channel_title or channel.title,
        published_at=item.published_at,
        first_seen_at=now,
        status="tracking",
        niche=niche if niche is not None else channel.niche,
        source=source,
        url=f"https://www.youtube.com/watch?v={video_id}",
        thumbnail_url=item.thumbnail_url,
        duration_seconds=item.duration_seconds,
        view_count=item.view_count,
        like_count=item.like_count,
        comment_count=item.comment_count,
        api_stats_source=source if has_api_stats else None,
        api_stats_fetched_at=now if has_api_stats else None,
        tags=list(item.tags or []),
        made_for_kids=item.made_for_kids,
        language=item.language,
        created_at=now,
    )


async def poll_watched_channels(
    repo: Repository,
    rss_adapter: Any,
    api_adapter: Any = None,
    *,
    niche: Optional[str] = None,
    now: Optional[datetime] = None,
    per_channel_limit: int = DEFAULT_PER_CHANNEL_LIMIT,
    favorite_interval_hours: float = DEFAULT_FAVORITE_INTERVAL_HOURS,
    watched_interval_hours: float = DEFAULT_WATCHED_INTERVAL_HOURS,
    max_channels: Optional[int] = None,
    include_candidates: bool = False,
) -> ChannelPollResult:
    """Poll due ``favorite`` and ``watched`` channels and persist new uploads.

    1. Select due channels via :func:`select_channels_for_poll` (``favorite``
       first, ``watched`` second, ``blocked`` always skipped).
    2. For each channel, try ``rss_adapter.watch_channel`` first; if it fails
       and ``api_adapter`` is supplied, fall back to
       ``api_adapter.watch_channel``.
    3. Dedupe uploads within the run and against ``repo``, saving new videos
       with ``status="tracking"``.
    4. Update ``last_checked_at`` (and ``last_upload_at``) for channels whose
       poll succeeded.
    """

    current_time = ensure_utc(now) or utcnow()
    channels = select_channels_for_poll(
        repo,
        now=current_time,
        niche=niche,
        favorite_interval_hours=favorite_interval_hours,
        watched_interval_hours=watched_interval_hours,
        max_channels=max_channels,
        include_candidates=include_candidates,
    )

    rss_source = _adapter_source_name(rss_adapter, "rss")
    api_source = (
        _adapter_source_name(api_adapter, "youtube_api")
        if api_adapter is not None
        else "youtube_api"
    )

    result = ChannelPollResult()
    seen_in_run: set[str] = set()

    for channel in channels:
        result.channels_polled += 1
        result.polled_channel_ids.append(channel.channel_id)

        fetched: Optional[list[NormalizedVideo]] = None
        source = rss_source
        used_fallback = False

        try:
            fetched = await rss_adapter.watch_channel(
                channel.channel_id, limit=per_channel_limit
            )
            result.rss_succeeded += 1
        except Exception as rss_exc:
            log.warning(
                "RSS watch_channel(%s) failed: %s",
                channel.channel_id,
                rss_exc,
            )
            if api_adapter is None:
                result.channels_failed += 1
                result.errors[channel.channel_id] = f"rss: {rss_exc}"
                continue
            try:
                fetched = await api_adapter.watch_channel(
                    channel.channel_id, limit=per_channel_limit
                )
                source = api_source
                used_fallback = True
                result.api_fallbacks += 1
                result.fallback_channel_ids.append(channel.channel_id)
            except Exception as api_exc:
                log.warning(
                    "API watch_channel(%s) fallback failed: %s",
                    channel.channel_id,
                    api_exc,
                )
                result.channels_failed += 1
                result.errors[channel.channel_id] = (
                    f"rss: {rss_exc}; api: {api_exc}"
                )
                continue

        result.channels_succeeded += 1
        latest_upload_at: Optional[datetime] = None

        for item in fetched or []:
            vid = (item.video_id or "").strip()
            if not vid:
                continue
            result.videos_found += 1

            pub_at = ensure_utc(item.published_at)
            if pub_at is not None and (
                latest_upload_at is None or pub_at > latest_upload_at
            ):
                latest_upload_at = pub_at

            if vid in seen_in_run:
                result.videos_deduplicated += 1
                continue
            seen_in_run.add(vid)

            video_model = _to_video_model(
                item,
                channel=channel,
                niche=niche,
                source=source,
                now=current_time,
            )
            stored, created = repo.upsert_video_if_new(video_model)
            if created:
                result.videos_new += 1
                result.new_video_ids.append(stored.video_id)
            else:
                result.videos_deduplicated += 1

        mark_channel_checked(
            repo,
            channel.channel_id,
            checked_at=current_time,
            last_upload_at=latest_upload_at,
        )
        if used_fallback:
            log.info(
                "Polled channel %s via %s fallback",
                channel.channel_id,
                source,
            )

    return result


__all__ = [
    "ChannelPollResult",
    "DEFAULT_PER_CHANNEL_LIMIT",
    "poll_watched_channels",
]
