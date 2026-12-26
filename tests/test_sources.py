"""Unit tests for the swappable source adapters (YouTube API + RSS).

HTTP is mocked with ``httpx.MockTransport`` (no real network). The suite
covers:
- ``None`` vs ``0`` normalization (missing stats stay ``None``).
- The UULF -> ``channel_id`` feed fallback in the RSS adapter.
- 50-ID batching in the YouTube API adapter.
- Discovery / dedup behavior through the pipeline's quota + breaker.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from youtube_radar.pipeline.discover import (
    DiscoverResult,
    QuotaExhaustedError,
    run_discovery,
)
from youtube_radar.pipeline.protocols import NicheConfig
from youtube_radar.sources.base import (
    AdapterCapabilities,
    DiscoveryError,
    NormalizedVideo,
    SearchQuery,
)
from youtube_radar.sources.rss import (
    RSSAdapter,
    _parse_atom_entries,
    _to_uulf_playlist_id,
)
from youtube_radar.sources.youtube_api import YouTubeAPIAdapter

# --------------------------------------------------------------------- #
# fakes
# --------------------------------------------------------------------- #


def _run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _make_adapter(handler: "httpx.MockTransport | callable") -> YouTubeAPIAdapter:
    transport = httpx.MockTransport(handler)
    return YouTubeAPIAdapter(api_key="test-key", transport=transport)


# --------------------------------------------------------------------- #
# NormalizedVideo
# --------------------------------------------------------------------- #


def test_normalized_video_defaults_are_none_not_zero():
    v = NormalizedVideo(video_id="abc123")
    assert v.view_count is None
    assert v.like_count is None
    assert v.comment_count is None
    assert v.duration_seconds is None
    assert v.made_for_kids is None
    assert v.published_at is None


def test_normalized_video_roundtrip_dict():
    now = _dt.datetime(2026, 12, 26, 12, 0, 0, tzinfo=_dt.timezone.utc)
    v = NormalizedVideo(
        video_id="abc",
        title="T",
        published_at=now,
        view_count=42,
        keywords=["space"],
    )
    d = v.to_dict()
    assert d["published_at"] == now.isoformat()
    back = NormalizedVideo.from_dict(d)
    assert back.published_at == now
    assert back.view_count == 42
    assert back.keywords == ["space"]


def test_capabilities_fields():
    caps = AdapterCapabilities(
        source_name="x",
        supports_time_window=True,
        supports_recency_sort=False,
    )
    assert caps.supports_keyword_search is False
    assert caps.supports_views_stats is False


# --------------------------------------------------------------------- #
# YouTube API adapter
# --------------------------------------------------------------------- #


def _search_response(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {"items": items}


def test_yt_search_normalizes_items_keeps_stats_none():
    items = [
        {
            "id": {"videoId": "v1"},
            "snippet": {
                "title": "A",
                "channelTitle": "C",
                "publishedAt": "2026-12-25T00:00:00Z",
                "thumbnails": {"medium": {"url": "u1"}},
            },
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        q = dict(request.url.params)
        assert q.get("q") == "space"
        assert q.get("order") == "date"
        assert q.get("type") == "video"
        assert q.get("relevanceLanguage") == "en"
        assert q.get("videoDuration") == "medium"
        assert "publishedAfter" in q
        return httpx.Response(200, json=_search_response(items))

    adapter = _make_adapter(handler)

    async def main():
        q = SearchQuery(
            keyword="space",
            order="date",
            published_after=_dt.datetime(2026, 12, 24, 0, 0, 0, tzinfo=_dt.timezone.utc),
            language="en",
            max_results=50,
        )
        return await adapter.search(q)

    videos = _run(main())
    assert len(videos) == 1
    assert videos[0].video_id == "v1"
    # search.list does not return stats -> must be None, not 0.
    assert videos[0].view_count is None
    assert videos[0].like_count is None
    assert videos[0].published_at is not None


def test_yt_search_omits_published_after_when_absent():
    def handler(request: httpx.Request) -> httpx.Response:
        q = dict(request.url.params)
        assert "publishedAfter" not in q
        return httpx.Response(200, json={"items": []})

    adapter = _make_adapter(handler)

    async def main():
        q = SearchQuery(keyword="x", published_after=None)
        return await adapter.search(q)

    assert _run(main()) == []


def test_yt_fetch_video_maps_all_fields():
    item = {
        "id": "v9",
        "snippet": {
            "title": "Big",
            "channelTitle": "C",
            "ownerId": "UCaaa",
            "publishedAt": "2026-12-01T00:00:00Z",
            "tags": ["a"],
            "defaultLanguage": "en",
            "thumbnails": {"medium": {"url": "u"}},
        },
        "contentDetails": {"duration": "PT1H", "durationIso8601": "PT1H"},
        "statistics": {"viewCount": "100", "likeCount": "5", "commentCount": "2"},
        "status": {"madeForKids": True},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params.get("part") == "snippet,contentDetails,statistics,status"
        assert request.url.params.get("id") == "v9"
        return httpx.Response(200, json={"items": [item]})

    adapter = _make_adapter(handler)

    async def main():
        return await adapter.fetch_video("v9")

    v = _run(main())
    assert v.video_id == "v9"
    assert v.duration_seconds == 3600
    assert v.view_count == 100
    assert v.like_count == 5
    assert v.comment_count == 2
    assert v.made_for_kids is True
    assert v.channel_id == "UCaaa"
    assert v.language == "en"
    assert v.tags == ["a"]


def test_yt_fetch_video_missing_stats_stay_none():
    """No statistics block -> None, not 0."""
    item = {"id": "vX", "snippet": {"title": "T", "channelTitle": "C"}}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"items": [item]})

    adapter = _make_adapter(handler)

    async def main():
        return await adapter.fetch_video("vX")

    v = _run(main())
    assert v.view_count is None
    assert v.like_count is None
    assert v.comment_count is None
    assert v.made_for_kids is None
    assert v.duration_seconds is None


def test_yt_fetch_video_not_found():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"items": []})

    adapter = _make_adapter(handler)

    async def main():
        return await adapter.fetch_video("missing")

    with pytest.raises(DiscoveryError) as exc:
        _run(main())
    assert exc.value.reason == "not_found"


def test_yt_search_quota_error_raises_discovery_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            json={
                "error": {
                    "code": 403,
                    "message": "quota exceeded",
                    "errors": [{"reason": "quotaExceeded"}],
                }
            },
        )

    adapter = _make_adapter(handler)

    async def main():
        return await adapter.search(SearchQuery(keyword="k"))

    with pytest.raises(DiscoveryError) as exc:
        _run(main())
    assert exc.value.status == 403
    assert exc.value.reason == "quotaExceeded"


def test_yt_batch_get_stats_batches_50_ids():
    """150 ids -> 3 calls of 50/50/50. Missing stats stay None."""
    calls: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        ids = request.url.params.get("id", "").split(",")
        calls.append(ids)
        items = []
        for i in ids:
            # Every 3rd id (v03, v06, ...) has no statistics block -> None.
            if int(i[1:]) % 3 == 0:
                items.append({"id": i})
            else:
                items.append({"id": i, "statistics": {"viewCount": "7"}})
        return httpx.Response(200, json={"items": items})

    adapter = _make_adapter(handler)
    ids = [f"v{i:02d}" for i in range(150)]

    async def main():
        return await adapter.batch_get_stats(ids)

    snaps = _run(main())
    # 3 batches of 50.
    assert [len(c) for c in calls] == [50, 50, 50]
    assert len(snaps) == 150
    # Missing stats are None.
    assert snaps["v03"].view_count is None
    assert snaps["v01"].view_count == 7
    # Every snapshot is tagged with the adapter source.
    for s in snaps.values():
        assert s.source == "youtube_api"


def test_yt_batch_get_stats_empty():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"items": []})

    adapter = _make_adapter(handler)

    async def main():
        return await adapter.batch_get_stats([])

    assert _run(main()) == {}


def test_yt_watch_channel_uses_uulf_playlist():
    """UULF playlist items -> full video details via batched videos.list."""
    playlist_items = [
        {"id": "v1", "snippet": {"videoId": "v1", "title": "A", "channelTitle": "C"}},
    ]
    video_items = [
        {
            "id": "v1",
            "snippet": {
                "title": "A",
                "channelTitle": "C",
                "publishedAt": "2026-12-25T00:00:00Z",
            },
            "statistics": {"viewCount": "10"},
        }
    ]

    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/playlistItems"):
            seen.append(request.url.params.get("playlistId", ""))
            return httpx.Response(200, json={"items": playlist_items})
        if path.endswith("/videos"):
            return httpx.Response(200, json={"items": video_items})
        if path.endswith("/channels"):
            # Only reached if both UULF and UU playlist calls returned empty;
            # the test does not expect this.
            raise AssertionError(f"unexpected path {path} (seen={seen})")
        raise AssertionError(f"unexpected path {path}")

    adapter = _make_adapter(handler)

    async def main():
        return await adapter.watch_channel("UCXyz", limit=5)

    vids = _run(main())
    assert [v.video_id for v in vids] == ["v1"]
    assert vids[0].view_count == 10
    # The adapter preferred the UULF long-form playlist id.
    assert "UULFXyz" in seen


# --------------------------------------------------------------------- #
# RSS adapter
# --------------------------------------------------------------------- #


def test_to_uulf_playlist_id():
    assert _to_uulf_playlist_id("UCabc") == "UULFabc"
    assert _to_uulf_playlist_id("UC") == "UULF"
    assert _to_uulf_playlist_id("notchan") is None


def _make_rss(handler) -> RSSAdapter:
    transport = httpx.MockTransport(handler)
    return RSSAdapter(transport=transport)


FEED_LONG = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:yt="http://search.yahoo.com/mrss/" xmlns:media="http://search.yahoo.com/mrss/">
  <title>Chan</title>
  <entry>
    <id>yt:video:long1</id>
    <title>Long video</title>
    <link rel="alternate" href="https://www.youtube.com/watch?v=long1"/>
    <updated>2026-12-25T10:00:00Z</updated>
    <author><name>Chan</name></author>
    <media:group>
      <media:title>Long video</media:title>
      <yt:duration>PT30M</yt:duration>
      <media:thumbnail url="u1"/>
    </media:group>
  </entry>
  <entry>
    <id>yt:video:long2</id>
    <title>Longer video</title>
    <link rel="alternate" href="https://www.youtube.com/watch?v=long2"/>
    <updated>2026-12-24T10:00:00Z</updated>
    <media:group>
      <yt:duration>PT45M0S</yt:duration>
    </media:group>
  </entry>
</feed>"""

FEED_MIXED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:yt="http://search.yahoo.com/mrss/" xmlns:media="http://search.yahoo.com/mrss/">
  <entry>
    <id>yt:video:long</id>
    <title>Long</title>
    <link rel="alternate" href="https://www.youtube.com/watch?v=long"/>
    <updated>2026-12-25T10:00:00Z</updated>
    <media:group><yt:duration>PT30M</yt:duration></media:group>
  </entry>
  <entry>
    <id>yt:video:short</id>
    <title>Short</title>
    <link rel="alternate" href="https://www.youtube.com/watch?v=short"/>
    <updated>2026-12-25T11:00:00Z</updated>
    <media:group><yt:duration>PT45S</yt:duration></media:group>
  </entry>
</feed>"""


def test_rss_watch_channel_prefers_uulf_and_filters_shorts():
    """UULF feed returns long-only -> no fallback; shorts filtered."""
    requests_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        param = "playlist_id" if "playlist_id" in request.url.params else "channel_id"
        requests_seen.append(f"{param}={request.url.params.get(param)}")
        # First call: the UULF playlist feed -> long-only feed.
        if request.url.params.get("playlist_id") == "UULFabc":
            return httpx.Response(200, text=FEED_LONG, headers={"content-type": "application/atom+xml"})
        # Fallback channel feed -> mixed feed.
        if request.url.params.get("channel_id") == "UCabc":
            return httpx.Response(200, text=FEED_MIXED, headers={"content-type": "application/atom+xml"})
        raise AssertionError("unexpected feed request")

    adapter = _make_rss(handler)

    async def main():
        return await adapter.watch_channel("UCabc", limit=50)

    vids = _run(main())
    # UULF returned the long-only feed, so no fallback request happened.
    assert requests_seen == ["playlist_id=UULFabc"]
    # Both long videos kept, shorts never present in the UULF feed.
    assert [v.video_id for v in vids] == ["long1", "long2"]
    # RSS has no stats -> all None, never 0.
    for v in vids:
        assert v.view_count is None
        assert v.like_count is None


def test_rss_watch_channel_falls_back_to_channel_id_on_404():
    """UULF 404 -> fall back to channel_id feed; shorts filtered client-side."""
    requests_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("playlist_id") == "UULFabc":
            requests_seen.append("playlist_id=UULFabc")
            return httpx.Response(404, text="not found")
        if request.url.params.get("channel_id") == "UCabc":
            requests_seen.append("channel_id=UCabc")
            return httpx.Response(200, text=FEED_MIXED, headers={"content-type": "application/atom+xml"})
        raise AssertionError("unexpected feed request")

    adapter = _make_rss(handler)

    async def main():
        return await adapter.watch_channel("UCabc", limit=50)

    vids = _run(main())
    assert requests_seen == ["playlist_id=UULFabc", "channel_id=UCabc"]
    # The mixed feed includes a short (< 180s) that is filtered out.
    assert [v.video_id for v in vids] == ["long"]
    assert vids[0].duration_seconds == 1800


def test_rss_watch_channel_falls_back_on_empty_uulf():
    requests_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("playlist_id") == "UULFabc":
            requests_seen.append("uulf")
            return httpx.Response(200, text="")
        if request.url.params.get("channel_id") == "UCabc":
            requests_seen.append("channel")
            return httpx.Response(200, text=FEED_LONG, headers={"content-type": "application/atom+xml"})
        raise AssertionError("unexpected")

    adapter = _make_rss(handler)

    async def main():
        return await adapter.watch_channel("UCabc", limit=50)

    vids = _run(main())
    assert requests_seen == ["uulf", "channel"]
    assert [v.video_id for v in vids] == ["long1", "long2"]


def test_rss_search_unsupported():
    adapter = _make_rss(lambda r: httpx.Response(200, text=""))

    async def main():
        return await adapter.search(SearchQuery(keyword="x"))

    with pytest.raises(DiscoveryError) as exc:
        _run(main())
    assert exc.value.reason == "unsupported"


def test_rss_batch_get_stats_unsupported():
    adapter = _make_rss(lambda r: httpx.Response(200, text=""))

    async def main():
        return await adapter.batch_get_stats(["v1"])

    with pytest.raises(DiscoveryError) as exc:
        _run(main())
    assert exc.value.reason == "unsupported"


def test_rss_parse_duration_none_not_zero():
    entries = _parse_atom_entries(FEED_LONG)
    durs = [e["duration_seconds"] for e in entries]
    assert 1800 in durs  # 30 min
    assert 2700 in durs  # 45 min
    assert None not in durs


def test_rss_parse_missing_duration_is_none():
    xml = """<?xml version="1.0"?>
    <feed xmlns:atom="http://www.w3.org/2005/Atom" xmlns:yt="http://search.yahoo.com/mrss/">
      <entry>
        <id>yt:video:nodur</id>
        <title>NoDur</title>
        <link rel="alternate" href="https://www.youtube.com/watch?v=nodur"/>
        <updated>2026-12-01T00:00:00Z</updated>
      </entry>
    </feed>"""
    entries = _parse_atom_entries(xml)
    assert entries[0]["duration_seconds"] is None


# --------------------------------------------------------------------- #
# Pipeline: discovery dedup + quota/breaker fallback
# --------------------------------------------------------------------- #


class _FakeStore:
    def __init__(self, known: set[str] | None = None):
        self.known = set(known or ())
        self.saved: list[NormalizedVideo] = []
        self.snapshots: list[Any] = []

    def load_tracked_videos(self, max_age):
        return []

    def save_video(self, video: NormalizedVideo):
        self.saved.append(video)
        self.known.add(video.video_id)

    def save_snapshot(self, snap):
        self.snapshots.append(snap)

    def known_video_ids(self):
        return self.known


class _FakeQuota:
    def __init__(self, available: bool = True):
        self.available = available
        self.recs: list[int] = []

    def check_available(self, cost=1):
        return self.available

    def record(self, cost):
        self.recs.append(cost)


class _FakeBreaker:
    def __init__(self, trip_at: int = 999):
        self.fails = 0
        self.trip_at = trip_at

    def record_success(self):
        self.fails = 0

    def record_failure(self):
        self.fails += 1

    @property
    def open(self):
        return self.fails >= self.trip_at


class _StubAdapter:
    """Minimal SourceAdapter stub for pipeline tests."""

    def __init__(self, *, search_result=None, search_exc=None, channel_videos=None):
        self.capabilities = AdapterCapabilities(
            source_name="stub",
            supports_time_window=False,
            supports_recency_sort=False,
            supports_channel_feed=True,
        )
        self._search_result = search_result
        self._search_exc = search_exc
        self._channel_videos = channel_videos or []
        self.search_calls = 0
        self.watch_calls = 0

    async def search(self, query):
        self.search_calls += 1
        if self._search_exc is not None:
            raise self._search_exc
        return self._search_result or []

    async def fetch_video(self, vid):
        raise DiscoveryError("nope", reason="unsupported")

    async def batch_get_stats(self, ids):
        return {}

    async def watch_channel(self, channel_id, limit=20):
        self.watch_calls += 1
        return list(self._channel_videos)


def test_discovery_dedupes_within_run_and_against_store():
    """Same video found by two keywords -> saved once; known -> not saved."""
    v1 = NormalizedVideo(video_id="v1", title="A")
    v2 = NormalizedVideo(video_id="v2", title="B")
    adapter = _StubAdapter(search_result=[v1, v2])
    config = NicheConfig(niche="n", keywords=["k1", "k2"], watched_channels=[])
    store = _FakeStore(known={"v2"})
    quota = _FakeQuota()
    breaker = _FakeBreaker()

    result = _run(run_discovery(adapter=adapter, config=config, store=store, quota=quota, breaker=breaker))
    # v2 is already known -> only v1 is saved.
    assert [v.video_id for v in store.saved] == ["v1"]
    assert result.new == 1
    assert result.deduplicated >= 1


def test_discovery_quota_failure_falls_back_to_channels():
    """Search raises quotaExceeded -> fallback watches channels instead."""
    channel_v = NormalizedVideo(video_id="cv1", title="C")
    adapter = _StubAdapter(
        search_exc=DiscoveryError("quota", status=403, reason="quotaExceeded"),
        channel_videos=[channel_v],
    )
    config = NicheConfig(niche="n", keywords=["k"], watched_channels=["UCw"])
    store = _FakeStore()
    result = _run(run_discovery(adapter=adapter, config=config, store=store, quota=_FakeQuota(), breaker=_FakeBreaker()))
    assert result.fallback_used is True
    assert result.videos and result.videos[0].video_id == "cv1"
    assert adapter.search_calls >= 1
    assert adapter.watch_calls >= 1


def test_discovery_breaker_open_short_circuits():
    adapter = _StubAdapter(search_result=[NormalizedVideo(video_id="v")])
    config = NicheConfig(niche="n", keywords=["k"], watched_channels=[])
    breaker = _FakeBreaker(trip_at=0)  # immediately open
    store = _FakeStore()
    result = _run(run_discovery(adapter=adapter, config=config, store=store, quota=_FakeQuota(), breaker=breaker))
    # Breaker open -> no search, no videos.
    assert result.found == 0
    assert result.new == 0


def test_discovery_records_quota_usage():
    adapter = _StubAdapter(search_result=[])
    config = NicheConfig(niche="n", keywords=["k"], watched_channels=[])
    quota = _FakeQuota()
    result = _run(run_discovery(adapter=adapter, config=config, store=_FakeStore(), quota=quota, breaker=_FakeBreaker()))
    # One successful keyword search -> one quota record of 50.
    assert 50 in quota.recs
