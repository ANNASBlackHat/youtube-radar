"""Quota-smart channel metadata sync (batched channels.list + lazy >100k median views)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import logging
import statistics
from typing import Any

from youtube_radar.db.models import API_DATA_TTL_DAYS, Channel
from youtube_radar.db.repositories import Repository

log = logging.getLogger(__name__)


@dataclass
class ChannelSyncResult:
    """Summary of one channel-sync pass."""

    niche: str
    unique_channels: int = 0
    needed_sync: int = 0
    synced: int = 0
    large_medians_computed: int = 0
    monid_fallbacks: int = 0
    skipped_quota: bool = False
    synced_channel_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "niche": self.niche,
            "unique_channels": self.unique_channels,
            "needed_sync": self.needed_sync,
            "synced": self.synced,
            "large_medians_computed": self.large_medians_computed,
            "monid_fallbacks": self.monid_fallbacks,
            "skipped_quota": self.skipped_quota,
        }


def _is_stale(existing: Channel | None, *, now: datetime, stale_days: int) -> bool:
    if existing is None:
        return True
    if existing.api_stats_fetched_at is None:
        return True
    if existing.api_stats_expires_at is not None and existing.api_stats_expires_at <= now:
        return True
    return (now - existing.api_stats_fetched_at) >= timedelta(days=stale_days)


async def _compute_recent_median_views(
    channel_id: str,
    *,
    rss_adapter: Any | None,
    api_adapter: Any,
    quota_ledger: Any | None = None,
    sample_limit: int = 15,
) -> int | None:
    """Fetch recent long-form video IDs via RSS (0 API units) and compute median views."""
    if rss_adapter is None or not hasattr(rss_adapter, "watch_channel"):
        return None
    try:
        recent_videos = await rss_adapter.watch_channel(channel_id, limit=sample_limit)
    except Exception as exc:
        log.debug("RSS watch_channel failed for %s: %s", channel_id, exc)
        return None
    video_ids = [v.video_id for v in recent_videos if getattr(v, "video_id", None)]
    if not video_ids:
        return None
    if quota_ledger is not None and not quota_ledger.can_consume("youtube_batch_stats", cost=1):
        return None
    try:
        stats_map = await api_adapter.batch_get_stats(video_ids[:50])
        if quota_ledger is not None:
            quota_ledger.consume("youtube_batch_stats", cost=1)
    except Exception as exc:
        log.debug("batch_get_stats failed for %s: %s", channel_id, exc)
        return None
    views = [
        snap.view_count
        for snap in stats_map.values()
        if getattr(snap, "view_count", None) is not None
    ]
    if not views:
        return None
    return int(statistics.median(views))


async def sync_channels_for_videos(
    repo: Repository,
    *,
    niche: str,
    api_adapter: Any,
    rss_adapter: Any | None = None,
    quota_ledger: Any | None = None,
    breaker: Any | None = None,
    monid_adapter: Any | None = None,
    stale_days: int = 7,
    large_subs_threshold: int = 100_000,
    now: datetime | None = None,
) -> ChannelSyncResult:
    """Backfill/refresh ``channels`` for videos in ``niche`` using batched ``channels.list``."""
    now = now or datetime.now(timezone.utc)
    videos = repo.list_videos(niche=niche, limit=10_000)

    # Backfill missing video.channel_id (and metadata) in batches of 50 if needed.
    missing_cid_videos = [v for v in videos if not v.channel_id and v.video_id]
    if missing_cid_videos and api_adapter is not None and hasattr(api_adapter, "batch_fetch_videos"):
        missing_vids = [v.video_id for v in missing_cid_videos]
        if quota_ledger is None or quota_ledger.can_consume("youtube_other", cost=max(1, (len(missing_vids) + 49) // 50)):
            try:
                fetched_videos = await api_adapter.batch_fetch_videos(missing_vids)
                if quota_ledger is not None:
                    quota_ledger.consume("youtube_other", cost=max(1, (len(missing_vids) + 49) // 50))
                for v in missing_cid_videos:
                    norm_v = fetched_videos.get(v.video_id)
                    if norm_v and norm_v.channel_id:
                        v.channel_id = norm_v.channel_id
                        repo._db.videos.update_one(
                            {"video_id": v.video_id},
                            {
                                "$set": {
                                    "channel_id": norm_v.channel_id,
                                    "channel_title": norm_v.channel_title,
                                    "duration_seconds": norm_v.duration_seconds,
                                    "made_for_kids": norm_v.made_for_kids,
                                    "updated_at": now,
                                }
                            },
                        )
            except Exception as exc:
                log.warning("batch_fetch_videos backfill failed: %s", exc)

    unique_cids = sorted({v.channel_id for v in videos if v.channel_id})
    result = ChannelSyncResult(niche=niche, unique_channels=len(unique_cids))

    to_fetch: list[str] = []
    existing_by_id: dict[str, Channel] = {}
    for cid in unique_cids:
        existing = repo.get_channel(cid)
        if existing is not None:
            existing_by_id[cid] = existing
        if _is_stale(existing, now=now, stale_days=stale_days):
            to_fetch.append(cid)

    result.needed_sync = len(to_fetch)
    if not to_fetch:
        return result

    fetched_map: dict[str, Any] = {}
    api_allowed = breaker is None or breaker.allow_request("youtube_api", endpoint="channels")

    for i in range(0, len(to_fetch), 50):
        chunk = to_fetch[i : i + 50]
        if not api_allowed:
            break
        if quota_ledger is not None and not quota_ledger.can_consume("youtube_other", cost=1):
            result.skipped_quota = True
            break
        try:
            batch = await api_adapter.batch_get_channels(chunk)
            if quota_ledger is not None:
                quota_ledger.consume("youtube_other", cost=1)
            if breaker is not None:
                breaker.record_success("youtube_api", endpoint="channels")
            fetched_map.update(batch)
        except Exception as exc:
            if breaker is not None:
                breaker.record_failure("youtube_api", endpoint="channels")
            log.warning("batch_get_channels failed: %s", exc)
            api_allowed = False
            break

    # Optional Monid fallback for any channels not fetched by YouTube API
    if monid_adapter is not None:
        for cid in to_fetch:
            if cid in fetched_map:
                continue
            try:
                ch = await monid_adapter.fetch_channel(cid)
                if ch is not None:
                    fetched_map[cid] = ch
                    result.monid_fallbacks += 1
            except Exception as exc:
                log.debug("Monid fallback fetch_channel failed for %s: %s", cid, exc)

    expires_at = now + timedelta(days=API_DATA_TTL_DAYS)
    for cid, norm in fetched_map.items():
        existing = existing_by_id.get(cid)
        subs = getattr(norm, "subscriber_count", None)
        recent_median = existing.recent_median_views if existing is not None else None

        if (
            subs is not None
            and subs > large_subs_threshold
            and recent_median is None
            and api_adapter is not None
            and hasattr(api_adapter, "batch_get_stats")
        ):
            recent_median = await _compute_recent_median_views(
                cid,
                rss_adapter=rss_adapter,
                api_adapter=api_adapter,
                quota_ledger=quota_ledger,
            )
            if recent_median is not None:
                result.large_medians_computed += 1

        doc = Channel(
            channel_id=cid,
            title=getattr(norm, "title", None) or (existing.title if existing else None),
            description=getattr(norm, "description", None),
            handle=getattr(norm, "handle", None),
            niche=niche,
            source=getattr(norm, "source", "youtube_api"),
            status=existing.status if existing is not None else "candidate",
            subscriber_count=subs,
            video_count=getattr(norm, "video_count", None),
            recent_median_views=recent_median,
            channel_created_at=getattr(norm, "published_at", None),
            api_stats_source=getattr(norm, "source", "youtube_api"),
            api_stats_fetched_at=now,
            api_stats_expires_at=expires_at,
        )
        repo.upsert_channel(doc)
        result.synced += 1
        result.synced_channel_ids.append(cid)

    return result


__all__ = ["ChannelSyncResult", "sync_channels_for_videos"]
