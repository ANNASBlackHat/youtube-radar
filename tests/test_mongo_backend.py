"""Integration tests wiring Runner + MongoVideoStore + QuotaLedger + CircuitBreaker."""

from __future__ import annotations

import datetime as _dt
import mongomock

from youtube_radar.db.circuit_breaker import CircuitBreaker as DBCircuitBreaker
from youtube_radar.db.client import ensure_indexes
from youtube_radar.db.quota import QuotaLedger as DBQuotaLedger
from youtube_radar.db.repositories import Repository
from youtube_radar.pipeline.mongo_backend import (
    MongoVideoStore,
    ProviderBreakerAdapter,
    ProviderQuotaAdapter,
)
from youtube_radar.pipeline.runner import Runner, load_niche
from youtube_radar.sources.base import (
    AdapterCapabilities,
    NormalizedSnapshot,
    NormalizedVideo,
    SearchQuery,
)


class _StubAdapter:
    capabilities = AdapterCapabilities(
        source_name="youtube_api",
        supports_time_window=True,
        supports_recency_sort=True,
        supports_keyword_search=True,
        supports_views_stats=True,
    )

    def __init__(self) -> None:
        self._now = _dt.datetime.now(_dt.timezone.utc)

    async def search(self, query: SearchQuery) -> list[NormalizedVideo]:
        return [
            NormalizedVideo(
                video_id="vid_mongo_1",
                title="What happens inside a black hole?",
                channel_id="UC123",
                channel_title="Space Lab",
                published_at=self._now - _dt.timedelta(hours=2),
                duration_seconds=640,
                keywords=[query.keyword],
            )
        ]

    async def fetch_video(self, video_id: str) -> NormalizedVideo | None:
        return NormalizedVideo(
            video_id=video_id,
            title="What happens inside a black hole?",
            channel_id="UC123",
            channel_title="Space Lab",
            published_at=self._now - _dt.timedelta(hours=2),
            duration_seconds=640,
            view_count=1250,
            like_count=None,
            comment_count=None,
        )

    async def batch_get_stats(self, video_ids: list[str]) -> dict[str, NormalizedSnapshot]:
        return {
            vid: NormalizedSnapshot(
                video_id=vid,
                source="youtube_api",
                captured_at=self._now,
                view_count=1500,
                like_count=None,
                comment_count=None,
            )
            for vid in video_ids
        }


def test_load_niche_reads_config_yaml() -> None:
    niche = load_niche("space_science")
    assert niche.niche == "space_science"
    assert "falling into a black hole" in niche.keywords
    assert niche.snapshot_window_hours == 72


def test_runner_with_mongo_backend_end_to_end() -> None:
    import asyncio

    client = mongomock.MongoClient()
    db = client["youtube_radar_test"]
    ensure_indexes(db)
    repo = Repository(db)
    ledger = DBQuotaLedger(db)
    breaker = DBCircuitBreaker()

    store = MongoVideoStore(repo, niche="space_science", source="youtube_api")
    quota = ProviderQuotaAdapter(ledger, provider="youtube_search", cost_override=1)
    breaker_adapter = ProviderBreakerAdapter(breaker, provider="youtube_api", endpoint="search")

    runner = Runner(
        adapter=_StubAdapter(),
        store=store,
        quota=quota,
        breaker=breaker_adapter,
    )
    niche = load_niche("space_science")
    # Use a single keyword to keep the test minimal
    niche.keywords = ["falling into a black hole"]

    out = asyncio.run(runner.run("all", niche))
    assert out["discover"]["new"] == 1
    assert out["snapshot"]["snapshotted"] == 1

    saved_video = repo.get_video("vid_mongo_1")
    assert saved_video is not None
    assert saved_video.status == "tracking"
    assert saved_video.finding_keyword == "falling into a black hole"
    assert saved_video.like_count is None

    snaps = repo.list_snapshots("vid_mongo_1", source="youtube_api")
    assert len(snaps) == 1
    assert snaps[0].view_count == 1500
    assert snaps[0].like_count is None
    assert ledger.remaining("youtube_search") == 99
