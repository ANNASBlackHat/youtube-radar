"""Tests for YouTubeAPIAdapter.batch_get_channels and sync_channels_for_videos."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import httpx
import mongomock

from youtube_radar.db.circuit_breaker import CircuitBreaker
from youtube_radar.db.client import ensure_indexes
from youtube_radar.db.models import Channel, Video
from youtube_radar.db.quota import QuotaLedger
from youtube_radar.db.repositories import Repository
from youtube_radar.pipeline.channels_sync import sync_channels_for_videos
from youtube_radar.sources.base import NormalizedSnapshot, NormalizedVideo
from youtube_radar.sources.youtube_api import YouTubeAPIAdapter


def test_batch_get_channels_batches_50_ids_and_handles_hidden_subs() -> None:
    calls: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        ids = request.url.params["id"].split(",")
        calls.append(ids)
        items = []
        for cid in ids:
            items.append(
                {
                    "id": cid,
                    "snippet": {
                        "title": f"Channel {cid}",
                        "publishedAt": "2024-01-01T00:00:00Z",
                    },
                    "statistics": {
                        "subscriberCount": "0" if cid == "UC_hidden" else "4500",
                        "hiddenSubscriberCount": cid == "UC_hidden",
                        "videoCount": "12",
                        "viewCount": "50000",
                    },
                }
            )
        return httpx.Response(200, json={"items": items})

    async def _run() -> dict:
        adapter = YouTubeAPIAdapter("test-key", transport=httpx.MockTransport(handler))
        try:
            ids = [f"UC_{i}" for i in range(55)] + ["UC_hidden"]
            return await adapter.batch_get_channels(ids)
        finally:
            await adapter.aclose()

    res = asyncio.run(_run())
    assert len(calls) == 2
    assert len(calls[0]) == 50
    assert len(calls[1]) == 6
    assert res["UC_0"].subscriber_count == 4500
    assert res["UC_hidden"].subscriber_count is None


def test_sync_channels_populates_channels_and_lazy_large_medians() -> None:
    now = datetime(2026, 12, 27, 0, 0, tzinfo=timezone.utc)
    client = mongomock.MongoClient()
    db = client["youtube_radar_ch_sync"]
    ensure_indexes(db)
    repo = Repository(db)
    ledger = QuotaLedger(db)
    breaker = CircuitBreaker()

    repo.upsert_video_if_new(
        Video(
            video_id="v1",
            niche="space_science",
            title="Black hole mystery",
            channel_id="UC_small",
            published_at=now - timedelta(hours=4),
        )
    )
    repo.upsert_video_if_new(
        Video(
            video_id="v2",
            niche="space_science",
            title="Webb discovery",
            channel_id="UC_large",
            published_at=now - timedelta(hours=5),
        )
    )

    rss_calls: list[str] = []

    class _FakeRSS:
        async def watch_channel(self, channel_id: str, *, limit: int = 15) -> list[NormalizedVideo]:
            rss_calls.append(channel_id)
            return [
                NormalizedVideo(video_id="rv1"),
                NormalizedVideo(video_id="rv2"),
                NormalizedVideo(video_id="rv3"),
            ]

    class _FakeAPI:
        async def batch_get_channels(self, channel_ids: list[str]) -> dict:
            from youtube_radar.sources.base import NormalizedChannel

            return {
                "UC_small": NormalizedChannel(
                    channel_id="UC_small",
                    title="Small Space",
                    subscriber_count=3200,
                    video_count=8,
                    published_at=now - timedelta(days=40),
                ),
                "UC_large": NormalizedChannel(
                    channel_id="UC_large",
                    title="Big Space",
                    subscriber_count=250_000,
                    video_count=400,
                    published_at=now - timedelta(days=1200),
                ),
            }

        async def batch_get_stats(self, video_ids: list[str]) -> dict[str, NormalizedSnapshot]:
            views = {"rv1": 5000, "rv2": 10_000, "rv3": 12_000}
            return {
                vid: NormalizedSnapshot(
                    video_id=vid,
                    source="youtube_api",
                    captured_at=now,
                    view_count=views[vid],
                )
                for vid in video_ids
            }

    res = asyncio.run(
        sync_channels_for_videos(
            repo,
            niche="space_science",
            api_adapter=_FakeAPI(),
            rss_adapter=_FakeRSS(),
            quota_ledger=ledger,
            breaker=breaker,
            now=now,
        )
    )

    assert res.unique_channels == 2
    assert res.synced == 2
    assert res.large_medians_computed == 1
    assert rss_calls == ["UC_large"]  # never called for UC_small!

    small = repo.get_channel("UC_small")
    large = repo.get_channel("UC_large")
    assert small is not None and small.subscriber_count == 3200
    assert small.recent_median_views is None
    assert large is not None and large.subscriber_count == 250_000
    assert large.recent_median_views == 10_000
    assert large.api_stats_expires_at is not None

    # Second run skips fresh channels (0 API calls)
    res2 = asyncio.run(
        sync_channels_for_videos(
            repo,
            niche="space_science",
            api_adapter=_FakeAPI(),
            rss_adapter=_FakeRSS(),
            quota_ledger=ledger,
            breaker=breaker,
            now=now + timedelta(hours=1),
        )
    )
    assert res2.needed_sync == 0
    assert res2.synced == 0
