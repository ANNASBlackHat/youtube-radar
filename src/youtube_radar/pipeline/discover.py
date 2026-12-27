"""Discovery pipeline.

Runs keyword search (or falls back to watched channels when the search
quota / circuit breaker trips), dedupes by ``video_id``, enriches with
full details, and saves new videos as ``status="tracking"`` with their
``finding_keyword`` and ``source`` recorded.
"""

from __future__ import annotations

import datetime as _dt
import logging
from dataclasses import dataclass, field
from typing import Any, Sequence

from youtube_radar.pipeline.protocols import (
    CircuitBreaker,
    NicheConfig,
    QuotaLedger,
    VideoStore,
)
from youtube_radar.sources.base import (
    DiscoveryError,
    NormalizedVideo,
    SearchQuery,
    SourceAdapter,
)

log = logging.getLogger(__name__)


class QuotaExhaustedError(Exception):
    """Raised when the quota ledger says a search cannot be paid for."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


@dataclass
class DiscoverResult:
    """Outcome of a discovery run."""

    source: str
    found: int = 0
    new: int = 0
    deduplicated: int = 0
    videos: list[NormalizedVideo] = field(default_factory=list)
    fallback_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "found": self.found,
            "new": self.new,
            "deduplicated": self.deduplicated,
            "fallback_used": self.fallback_used,
        }


def _is_search_failure(exc: DiscoveryError) -> bool:
    """Whether a :class:`DiscoveryError` means search should be skipped.

    Quota (403 with QUOTA_EXCEEDED / rateLimitExceeded), auth, and
    network-class failures all trip the fallback.
    """
    if exc.reason in (
        "quotaExceeded",
        "rateLimitExceeded",
        "accessNotConfigured",
        "authError",
        "missing_credentials",
        "network",
    ):
        return True
    if exc.status in (401, 403, 429, 503):
        return True
    return False


async def _search_one_keyword(
    adapter: SourceAdapter,
    query: SearchQuery,
    quota: QuotaLedger,
    breaker: CircuitBreaker,
) -> list[NormalizedVideo]:
    """Run one keyword search, recording quota and breaker state.

    Raises :class:`QuotaExhaustedError` when the breaker is open or the
    ledger has no quota left; raises :class:`DiscoveryError` when the
    adapter itself failed.
    """
    if breaker.open:
        raise QuotaExhaustedError("circuit breaker is open")
    if not quota.check_available(cost=query.max_results):
        raise QuotaExhaustedError("quota ledger has no capacity")
    try:
        videos = await adapter.search(query)
    except DiscoveryError as exc:
        breaker.record_failure()
        if _is_search_failure(exc):
            raise QuotaExhaustedError(str(exc)) from exc
        # Non-quota discovery errors (e.g. not_found for a single video)
        # do not trip the fallback for the whole keyword batch.
        raise
    quota.record(cost=query.max_results)
    breaker.record_success()
    return videos


async def _watch_channels(
    adapter: SourceAdapter,
    channel_ids: Sequence[str],
) -> list[NormalizedVideo]:
    """Fetch recent videos from every watched channel."""
    videos: list[NormalizedVideo] = []
    for channel_id in channel_ids:
        try:
            videos.extend(await adapter.watch_channel(channel_id, limit=20))
        except DiscoveryError as exc:
            log.warning("watch_channel(%s) failed: %s", channel_id, exc)
    return videos


def _dedupe(
    store: VideoStore, videos: list[NormalizedVideo]
) -> tuple[list[NormalizedVideo], int]:
    """Dedupe by ``video_id`` (in-run and against the store).

    Returns ``(new_videos, dedup_count)``.
    """
    known = store.known_video_ids()
    new_videos: list[NormalizedVideo] = []
    deduped = 0
    seen_this_run: set[str] = set()
    for video in videos:
        if video.key in seen_this_run or video.key in known:
            deduped += 1
            continue
        seen_this_run.add(video.key)
        new_videos.append(video)
    return new_videos, deduped


async def run_discovery(
    *,
    adapter: SourceAdapter,
    config: NicheConfig,
    store: VideoStore,
    quota: QuotaLedger,
    breaker: CircuitBreaker,
    now: _dt.datetime | None = None,
) -> DiscoverResult:
    """Run keyword discovery with a watched-channels fallback.

    1. For each keyword, run :func:`_search_one_keyword`; on quota or
       breaker failure, fall back to watched channels and stop further
       keyword searches.
    2. Dedupe by ``video_id`` (across all sources and within the run).
    3. Save new videos with ``status="tracking"``, ``finding_keyword``
       and ``source`` tagged.
    """
    now = now or _dt.datetime.now(_dt.timezone.utc)
    window = _dt.timedelta(hours=config.search_window_hours)
    published_after = now - window

    result = DiscoverResult(source=adapter.capabilities.source_name)
    all_videos: list[NormalizedVideo] = []

    fallback_used = False
    orders = list(config.search_orders) if config.search_orders else [config.search_order]
    for keyword in config.keywords:
        if fallback_used:
            break
        for order in orders:
            query = SearchQuery(
                keyword=keyword,
                order=order,
                published_after=published_after,
                language="en",
                max_results=50,
            )
            try:
                found = await _search_one_keyword(adapter, query, quota, breaker)
            except (QuotaExhaustedError, DiscoveryError):
                log.warning(
                    "keyword %r (order=%s) failed; falling back to watched channels",
                    keyword,
                    order,
                )
                fallback_used = True
                all_videos.extend(
                    await _watch_channels(adapter, config.watched_channels)
                )
                break
            for v in found:
                # Record which keyword found this video, preserving any
                # previously-tagged provenance keywords.
                v.keywords = list(dict.fromkeys([keyword, *list(v.keywords or [])]))
                all_videos.append(v)
            result.found += len(found)

    new_videos, deduped = _dedupe(store, all_videos)
    result.deduplicated = deduped
    for video in new_videos:
        # Save with status="tracking": the store layer owns status; the
        # pipeline records provenance (finding keyword, source) on the
        # video so the store can persist exactly that.
        video.keywords = video.keywords or []
        store.save_video(video)
    result.new = len(new_videos)
    result.videos = new_videos
    result.fallback_used = fallback_used
    return result


__all__ = ["DiscoverResult", "QuotaExhaustedError", "run_discovery"]
