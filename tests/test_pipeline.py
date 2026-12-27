"""Unit tests for the discovery & snapshot pipeline.

Covers:
- Batching of up to 50 ids per snapshot call.
- Snapshot source tagging (a source is never mixed when comparing).
- Deduplication (in-run + against store).
- Quota / circuit-breaker fallback to watched channels.
- None vs 0 in saved snapshots.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
from typing import Any
from unittest.mock import patch

import pytest

from youtube_radar.pipeline.discover import (
    DiscoverResult,
    QuotaExhaustedError,
    run_discovery,
)
from youtube_radar.pipeline.protocols import NicheConfig
from youtube_radar.pipeline.runner import (
    InMemoryCircuitBreaker,
    InMemoryQuotaLedger,
    InMemoryVideoStore,
    Runner,
    load_niche,
)
from youtube_radar.pipeline.snapshot import SnapshotResult, run_snapshot
from youtube_radar.sources.base import (
    AdapterCapabilities,
    NormalizedSnapshot,
    NormalizedVideo,
    SearchQuery,
)
from youtube_radar.sources.rss import RSSAdapter
from youtube_radar.sources.youtube_api import YouTubeAPIAdapter

UTC = _dt.timezone.utc
NOW = _dt.datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC)


def _run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# --------------------------------------------------------------------- #
# fakes
# --------------------------------------------------------------------- #


class _Store:
    """In-test VideoStore with an optional known-id set."""

    def __init__(self, known: set[str] | None = None, tracked: list[NormalizedVideo] | None = None):
        self.known = set(known or ())
        self._tracked = list(tracked or [])
        self.saved: list[NormalizedVideo] = []
        self.snapshots: list[NormalizedSnapshot] = []

    def load_tracked_videos(self, max_age: _dt.timedelta) -> list[NormalizedVideo]:
        cutoff = NOW - max_age
        return [
            v for v in self._tracked
            if v.published_at is not None and v.published_at >= cutoff
        ]

    def save_video(self, video: NormalizedVideo) -> None:
        self.saved.append(video)
        self.known.add(video.video_id)

    def save_snapshot(self, snap: NormalizedSnapshot) -> None:
        self.snapshots.append(snap)

    def known_video_ids(self) -> set[str]:
        return self.known


class _Quota:
    def __init__(self, available: bool = True):
        self.available = available
        self.records: list[int] = []

    def check_available(self, cost: int = 1) -> bool:
        return self.available

    def record(self, cost: int) -> None:
        self.records.append(cost)


class _Breaker:
    def __init__(self, trip_at: int = 999):
        self.fails = 0
        self.trip_at = trip_at

    def record_success(self) -> None:
        self.fails = 0

    def record_failure(self) -> None:
        self.fails += 1

    @property
    def open(self) -> bool:
        return self.fails >= self.trip_at


class _Stub:
    """Adapter stub that records which methods were called."""

    def __init__(
        self,
        *,
        source: str = "stub",
        search_result: list[NormalizedVideo] | None = None,
        channel_videos: list[NormalizedVideo] | None = None,
        stats: dict[str, NormalizedSnapshot] | None = None,
    ):
        self.capabilities = AdapterCapabilities(
            source_name=source,
            supports_time_window=False,
            supports_recency_sort=False,
            supports_channel_feed=True,
        )
        self.search_result = list(search_result or [])
        self.channel_videos = list(channel_videos or [])
        self.stats = stats or {}
        self.search_calls: list[SearchQuery] = []
        self.watch_calls: list[str] = []
        self.stats_batches: list[list[str]] = []

    async def search(self, query: SearchQuery):
        self.search_calls.append(query)
        return self.search_result

    async def fetch_video(self, vid: str):
        raise NotImplementedError

    async def batch_get_stats(self, ids: list[str]):
        self.stats_batches.append(list(ids))
        return {vid: self.stats[vid] for vid in ids if vid in self.stats}

    async def watch_channel(self, channel_id: str, limit: int = 20):
        self.watch_calls.append(channel_id)
        return self.channel_videos


def _video(vid: str, published_hours_ago: int = 12) -> NormalizedVideo:
    return NormalizedVideo(
        video_id=vid,
        title=vid,
        published_at=NOW - _dt.timedelta(hours=published_hours_ago),
    )


# --------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------- #


def test_discovery_saves_new_videos_with_keywords():
    adapter = _Stub(search_result=[_video("v1"), _video("v2")])
    config = NicheConfig(niche="n", keywords=["space"], watched_channels=[])
    store = _Store()
    result = _run(run_discovery(adapter=adapter, config=config, store=store, quota=_Quota(), breaker=_Breaker()))
    assert [v.video_id for v in store.saved] == ["v1", "v2"]
    # keyword provenance tagged on every saved video.
    for v in store.saved:
        assert "space" in v.keywords
    assert result.new == 2
    assert result.found == 2
    assert result.fallback_used is False


def test_discovery_dedupes_in_run():
    """Same video id returned by two searches -> saved once."""
    v1 = _video("v1")
    v1_dup = _video("v1")  # duplicate instance, same key
    adapter = _Stub(search_result=[v1, v1_dup])
    config = NicheConfig(niche="n", keywords=["k1"], watched_channels=[])
    store = _Store()
    result = _run(run_discovery(adapter=adapter, config=config, store=store, quota=_Quota(), breaker=_Breaker()))
    assert [v.video_id for v in store.saved] == ["v1"]
    assert result.new == 1
    assert result.deduplicated == 1


def test_discovery_skips_store_known_videos():
    v1 = _video("v1")
    v2 = _video("v2")
    adapter = _Stub(search_result=[v1, v2])
    config = NicheConfig(niche="n", keywords=["k"], watched_channels=[])
    store = _Store(known={"v2"})
    result = _run(run_discovery(adapter=adapter, config=config, store=store, quota=_Quota(), breaker=_Breaker()))
    assert [v.video_id for v in store.saved] == ["v1"]
    assert result.new == 1


def test_discovery_fallback_on_quota_exhausted():
    from youtube_radar.sources.base import DiscoveryError

    channel_v = _video("cv")
    adapter = _Stub(channel_videos=[channel_v])

    async def _raise(query: SearchQuery):
        raise DiscoveryError("quota exceeded", status=403, reason="quotaExceeded")

    adapter.search = _raise  # type: ignore[assignment]
    config = NicheConfig(niche="n", keywords=["k"], watched_channels=["UCw"])
    store = _Store()
    result = _run(run_discovery(adapter=adapter, config=config, store=store, quota=_Quota(), breaker=_Breaker()))
    assert result.fallback_used is True
    assert adapter.watch_calls == ["UCw"]
    assert [v.video_id for v in store.saved] == ["cv"]


def test_discovery_breaker_open_short_circuits():
    adapter = _Stub(search_result=[_video("v1")])
    config = NicheConfig(niche="n", keywords=["k"], watched_channels=[])
    store = _Store()
    breaker = _Breaker(trip_at=0)  # always open
    result = _run(run_discovery(adapter=adapter, config=config, store=store, quota=_Quota(), breaker=breaker))
    assert result.found == 0
    assert result.new == 0
    # No channels were configured, so the fallback yields nothing.
    assert result.fallback_used is True


def test_discovery_records_quota_per_keyword():
    adapter = _Stub(search_result=[_video("v1")])
    config = NicheConfig(niche="n", keywords=["a", "b"], watched_channels=[])
    quota = _Quota()
    _run(run_discovery(adapter=adapter, config=config, store=_Store(), quota=quota, breaker=_Breaker()))
    # One quota.record per successful keyword search, cost = max_results.
    assert quota.records == [50, 50]


# --------------------------------------------------------------------- #
# snapshot
# --------------------------------------------------------------------- #


def test_snapshot_batches_50_ids():
    ids = [f"v{i:02d}" for i in range(120)]
    tracked = [_video(i) for i in ids]
    adapter = _Stub(source="yt")
    store = _Store(tracked=tracked)
    result = _run(run_snapshot(adapter=adapter, config=NicheConfig(niche="n", keywords=[]), store=store, now=NOW))
    # 120 ids -> 50 + 50 + 20.
    assert [len(b) for b in adapter.stats_batches] == [50, 50, 20]
    assert result.total == 120
    assert result.snapshotted == 120


def test_snapshot_tags_every_snapshot_with_source():
    """Snapshots from one run are all tagged with a single source."""
    ids = ["v1", "v2"]
    adapter = _Stub(source="youtube_api")
    store = _Store(tracked=[_video(i) for i in ids])
    result = _run(run_snapshot(adapter=adapter, config=NicheConfig(niche="n", keywords=[]), store=store, now=NOW))
    assert {s.source for s in store.snapshots} == {"youtube_api"}
    for s in store.snapshots:
        assert s.source == "youtube_api"


def test_snapshot_missing_stats_stay_none():
    """An id the adapter does not return -> snapshot with None stats."""
    ids = ["v1"]  # v1 is not in adapter.stats -> missing.
    adapter = _Stub(source="yt")
    store = _Store(tracked=[_video("v1")])
    _run(run_snapshot(adapter=adapter, config=NicheConfig(niche="n", keywords=[]), store=store, now=NOW))
    assert len(store.snapshots) == 1
    snap = store.snapshots[0]
    assert snap.view_count is None
    assert snap.like_count is None
    assert snap.comment_count is None
    assert snap.source == "yt"


def test_snapshot_excludes_videos_older_than_window():
    fresh = _video("fresh", published_hours_ago=6)
    old = _video("old", published_hours_ago=100)  # > 72h
    adapter = _Stub(source="yt")
    store = _Store(tracked=[fresh, old])
    result = _run(run_snapshot(adapter=adapter, config=NicheConfig(niche="n", keywords=[]), store=store, now=NOW))
    assert result.total == 1  # only the fresh one is within 72h.
    assert [s.video_id for s in store.snapshots] == ["fresh"]


# --------------------------------------------------------------------- #
# runner
# --------------------------------------------------------------------- #


def test_runner_load_niche_defaults():
    config = load_niche("space_science")
    assert config.niche == "space_science"
    assert config.keywords
    # unknown niche falls back to a config named after the niche.
    unknown = load_niche("some_niche")
    assert unknown.niche == "some_niche"
    assert unknown.keywords == ["some niche"]


def test_runner_discover_mode():
    adapter = _Stub(search_result=[_video("v1")])
    runner = Runner(
        adapter=adapter,
        store=_Store(),
        quota=_Quota(),
        breaker=_Breaker(),
    )
    out = _run(runner.run("discover", NicheConfig(niche="n", keywords=["k"], watched_channels=[])))
    assert out["mode"] == "discover"
    assert out["result"]["new"] == 1


def test_runner_all_mode_runs_both():
    adapter = _Stub(search_result=[_video("v1")])
    runner = Runner(adapter=adapter, store=_Store(), quota=_Quota(), breaker=_Breaker())
    out = _run(runner.run("all", NicheConfig(niche="n", keywords=["k"], watched_channels=[])))
    assert "discover" in out
    assert "snapshot" in out


def test_runner_unknown_mode_raises():
    adapter = _Stub()
    runner = Runner(adapter=adapter, store=_Store(), quota=_Quota(), breaker=_Breaker())
    with pytest.raises(ValueError):
        _run(runner.run("bogus", NicheConfig(niche="n", keywords=[])))


def test_in_memory_video_store_tracks_status_and_window():
    store = InMemoryVideoStore()
    fresh = _video("fresh", published_hours_ago=6)
    old = _video("old", published_hours_ago=100)
    store.save_video(fresh)
    store.save_video(old)
    tracked = store.load_tracked_videos(_dt.timedelta(hours=72), now=NOW)
    assert [v.video_id for v in tracked] == ["fresh"]


def test_in_memory_quota_and_breaker():
    quota = InMemoryQuotaLedger(period_quota=50)
    assert quota.check_available(cost=50) is True
    quota.record(50)
    assert quota.check_available(cost=1) is False


def test_discovery_runs_multiple_search_orders_and_dedupes():
    seen_orders: list[str] = []

    class _MultiOrderAdapter:
        capabilities = AdapterCapabilities(
            source_name="youtube_api",
            supports_time_window=True,
            supports_recency_sort=True,
            supports_keyword_search=True,
        )

        async def search(self, query: SearchQuery) -> list[NormalizedVideo]:
            seen_orders.append(query.order)
            assert query.published_after is not None
            if query.order == "date":
                return [NormalizedVideo(video_id="v_shared"), NormalizedVideo(video_id="v_date")]
            return [NormalizedVideo(video_id="v_shared"), NormalizedVideo(video_id="v_views")]

        async def fetch_video(self, video_id: str) -> NormalizedVideo:
            return NormalizedVideo(video_id=video_id, title=video_id)

    store = _Store()
    quota = _Quota()
    cfg = NicheConfig(
        niche="space_science",
        keywords=["black hole"],
        search_orders=["date", "viewCount"],
    )
    res = _run(
        run_discovery(
            adapter=_MultiOrderAdapter(),
            config=cfg,
            store=store,
            quota=quota,
            breaker=_Breaker(),
        )
    )
    assert seen_orders == ["date", "viewCount"]
    assert res.new == 3
    assert res.deduplicated == 1
    assert quota.records == [50, 50]

    breaker = InMemoryCircuitBreaker(fail_threshold=2)
    assert breaker.open is False
    breaker.record_failure()
    assert breaker.open is False
    breaker.record_failure()
    assert breaker.open is True
