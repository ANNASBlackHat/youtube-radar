"""Unit tests for Phase 4 Monid adapter, yt-dlp fallback, and EnrichmentService.

All HTTP and yt-dlp calls are mocked offline with ``httpx.MockTransport`` and
injected extractors/runners.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
from typing import Any

import httpx
import mongomock
import pytest

from youtube_radar.db.circuit_breaker import CircuitBreaker
from youtube_radar.db.quota import QuotaLedger
from youtube_radar.sources.base import DiscoveryError, SearchQuery, SourceAdapter
from youtube_radar.sources.enrichment import EnrichmentService
from youtube_radar.sources.monid import (
    ChannelLookupResult,
    CommentItem,
    MonidAdapter,
    TranscriptResult,
)
from youtube_radar.sources.ytdlp import YtDlpAdapter

T0 = _dt.datetime(2026, 12, 26, 10, 0, 0, tzinfo=_dt.timezone.utc)


def _run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


class FakeClock:
    def __init__(self, now: _dt.datetime = T0):
        self.now = now

    def __call__(self) -> _dt.datetime:
        return self.now

    def advance(self, **kwargs: Any) -> _dt.datetime:
        self.now = self.now + _dt.timedelta(**kwargs)
        return self.now


@pytest.fixture()
def ledger():
    client = mongomock.MongoClient()
    db = client["youtube_radar_monid_test"]
    return QuotaLedger(db, clock=FakeClock())


@pytest.fixture()
def breaker():
    return CircuitBreaker(
        failure_threshold=2,
        cooldown_seconds=300,
        clock=FakeClock(),
    )


# --------------------------------------------------------------------- #
# Dataclass defaults (missing -> None, never 0)
# --------------------------------------------------------------------- #


def test_enrichment_dataclasses_default_to_none_not_zero():
    t = TranscriptResult(video_id="vid1")
    assert t.video_id == "vid1"
    assert t.source is None
    assert t.text is None
    assert t.language is None
    assert t.is_auto_generated is None
    assert t.segments is None

    c = CommentItem()
    assert c.comment_id is None
    assert c.video_id is None
    assert c.author is None
    assert c.author_channel_id is None
    assert c.text is None
    assert c.like_count is None
    assert c.reply_count is None
    assert c.published_at is None
    assert c.is_pinned is None
    assert c.source is None

    ch = ChannelLookupResult()
    assert ch.channel_id is None
    assert ch.title is None
    assert ch.handle is None
    assert ch.description is None
    assert ch.subscriber_count is None
    assert ch.video_count is None
    assert ch.view_count is None
    assert ch.created_at is None
    assert ch.thumbnail_url is None
    assert ch.country is None
    assert ch.source is None


def test_enrichment_dataclasses_to_dict():
    c = CommentItem(
        comment_id="c1",
        like_count=0,
        published_at=T0,
        source="monid",
    )
    d = c.to_dict()
    assert d["like_count"] == 0  # explicit 0 is preserved
    assert d["reply_count"] is None  # missing stays None
    assert d["published_at"] == T0.isoformat()


# --------------------------------------------------------------------- #
# Capability flags & protocol conformance
# --------------------------------------------------------------------- #


def test_monid_capabilities_disable_discovery_and_date_sort():
    adapter = MonidAdapter(
        api_key="k",
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})),
    )
    caps = adapter.capabilities
    assert caps.source_name == "monid"
    assert caps.supports_recency_sort is False
    assert caps.supports_time_window is False
    assert caps.supports_keyword_search is False
    assert caps.supports_channel_feed is False
    assert caps.supports_views_stats is False
    assert isinstance(adapter, SourceAdapter)


def test_ytdlp_capabilities():
    adapter = YtDlpAdapter(extractor=lambda url, opts: {})
    caps = adapter.capabilities
    assert caps.source_name == "yt_dlp"
    assert caps.supports_recency_sort is False
    assert caps.supports_time_window is False
    assert caps.supports_keyword_search is False
    assert caps.supports_views_stats is True
    assert isinstance(adapter, SourceAdapter)


def test_monid_search_and_discovery_methods_rejected():
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    async def main():
        adapter = MonidAdapter(
            api_key="secret", transport=httpx.MockTransport(handler)
        )
        async with adapter:
            with pytest.raises(DiscoveryError) as exc:
                await adapter.search(SearchQuery(keyword="python", order="date"))
            assert exc.value.reason == "unsupported"

            with pytest.raises(DiscoveryError) as exc:
                await adapter.fetch_video("vid1")
            assert exc.value.reason == "unsupported"

            with pytest.raises(DiscoveryError) as exc:
                await adapter.batch_get_stats(["vid1"])
            assert exc.value.reason == "unsupported"

            with pytest.raises(DiscoveryError) as exc:
                await adapter.watch_channel("UC123")
            assert exc.value.reason == "unsupported"

    _run(main())
    assert called is False


# --------------------------------------------------------------------- #
# MonidAdapter endpoint parsing & missing/zero handling
# --------------------------------------------------------------------- #


def test_monid_fetch_transcript_full_and_missing(ledger, breaker):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer monid-key"
        if "vid_full" in request.url.path:
            assert request.url.params.get("language") == "en"
            return httpx.Response(
                200,
                json={
                    "video_id": "vid_full",
                    "language": "en",
                    "is_auto_generated": False,
                    "segments": [
                        {"text": "Hello", "start": 0.0, "duration": 1.2},
                        {"text": "world", "start": 1.2, "duration": 1.0},
                    ],
                },
            )
        return httpx.Response(200, json={})

    async def main():
        adapter = MonidAdapter(
            api_key="monid-key",
            quota=ledger,
            breaker=breaker,
            transport=httpx.MockTransport(handler),
        )
        async with adapter:
            full = await adapter.fetch_transcript("vid_full", language="en")
            empty = await adapter.fetch_transcript("vid_empty")
        return full, empty

    full, empty = _run(main())
    assert full.video_id == "vid_full"
    assert full.source == "monid"
    assert full.text == "Hello world"
    assert full.language == "en"
    assert full.is_auto_generated is False
    assert len(full.segments or []) == 2

    assert empty.video_id == "vid_empty"
    assert empty.source == "monid"
    assert empty.text is None
    assert empty.language is None
    assert empty.is_auto_generated is None
    assert empty.segments is None
    assert ledger.remaining("monid") == 48


def test_monid_fetch_comments_preserves_zero_and_none(ledger, breaker):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params.get("limit") == "2"
        return httpx.Response(
            200,
            json={
                "comments": [
                    {
                        "id": "c1",
                        "author": "Alice",
                        "authorChannelId": "UCa",
                        "text": "Great video!",
                        "likeCount": 0,
                        "publishedAt": "2026-12-25T12:00:00Z",
                        "isPinned": True,
                    },
                    {
                        "id": "c2",
                        "content": "Second",
                        "reply_count": 3,
                    },
                    {
                        "id": "c3",
                        "text": "Should be sliced off by limit=2",
                    },
                ]
            },
        )

    async def main():
        adapter = MonidAdapter(
            api_key="monid-key",
            quota=ledger,
            breaker=breaker,
            transport=httpx.MockTransport(handler),
        )
        async with adapter:
            return await adapter.fetch_comments("vid1", limit=2)

    comments = _run(main())
    assert len(comments) == 2
    assert comments[0].comment_id == "c1"
    assert comments[0].author == "Alice"
    assert comments[0].author_channel_id == "UCa"
    assert comments[0].like_count == 0
    assert comments[0].reply_count is None
    assert comments[0].is_pinned is True
    assert comments[0].published_at == _dt.datetime(
        2026, 12, 25, 12, 0, 0, tzinfo=_dt.timezone.utc
    )
    assert comments[0].source == "monid"

    assert comments[1].comment_id == "c2"
    assert comments[1].text == "Second"
    assert comments[1].like_count is None
    assert comments[1].reply_count == 3
    assert comments[1].is_pinned is None


def test_monid_fetch_channel_maps_fields_and_missing(ledger, breaker):
    def handler(request: httpx.Request) -> httpx.Response:
        if "@myhandle" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "channel_id": "UC999",
                    "title": "My Channel",
                    "handle": "@myhandle",
                    "subscriberCount": 0,
                    "videoCount": 12,
                    "viewCount": 5000,
                    "created_at": "2024-01-02T00:00:00Z",
                    "country": "US",
                },
            )
        return httpx.Response(200, json={"id": "UCsparse"})

    async def main():
        adapter = MonidAdapter(
            api_key="monid-key",
            quota=ledger,
            breaker=breaker,
            transport=httpx.MockTransport(handler),
        )
        async with adapter:
            ch = await adapter.fetch_channel("@myhandle")
            sparse = await adapter.fetch_channel("UCsparse")
        return ch, sparse

    ch, sparse = _run(main())
    assert ch.channel_id == "UC999"
    assert ch.title == "My Channel"
    assert ch.handle == "@myhandle"
    assert ch.subscriber_count == 0
    assert ch.video_count == 12
    assert ch.view_count == 5000
    assert ch.country == "US"
    assert ch.description is None
    assert ch.thumbnail_url is None
    assert ch.source == "monid"

    assert sparse.channel_id == "UCsparse"
    assert sparse.subscriber_count is None
    assert sparse.video_count is None
    assert sparse.view_count is None
    assert sparse.title is None


def test_monid_missing_api_key_raises_without_consuming_quota(ledger, breaker):
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    adapter = MonidAdapter(
        api_key="",
        quota=ledger,
        breaker=breaker,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(DiscoveryError) as exc:
        _run(adapter.fetch_transcript("vid1"))
    assert exc.value.reason == "missing_credentials"
    assert called is False
    assert ledger.remaining("monid") == 50


# --------------------------------------------------------------------- #
# Monid quota & circuit breaker enforcement
# --------------------------------------------------------------------- #


def test_monid_enforces_hourly_quota_and_blocks_http(ledger, breaker):
    ledger.consume("monid", cost=50)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"text": "should not happen"})

    adapter = MonidAdapter(
        api_key="monid-key",
        quota=ledger,
        breaker=breaker,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(DiscoveryError) as exc:
        _run(adapter.fetch_transcript("vid1"))
    assert exc.value.reason == "quota_exceeded"
    assert calls == 0
    assert breaker.consecutive_failures("monid") == 0


def test_monid_circuit_breaker_opens_on_failures_and_skips_quota(ledger, breaker):
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, text="service unavailable")

    async def main():
        adapter = MonidAdapter(
            api_key="monid-key",
            quota=ledger,
            breaker=breaker,
            transport=httpx.MockTransport(handler),
        )
        async with adapter:
            # Two consecutive 503 failures trip failure_threshold=2.
            with pytest.raises(DiscoveryError) as exc1:
                await adapter.fetch_transcript("vid1")
            assert exc1.value.reason == "upstream_error"
            assert exc1.value.status == 503

            with pytest.raises(DiscoveryError) as exc2:
                await adapter.fetch_comments("vid1")
            assert exc2.value.reason == "upstream_error"
            assert breaker.is_open("monid") is True
            assert calls == 2
            assert ledger.remaining("monid") == 48

            # While open, request is blocked without hitting HTTP or consuming quota.
            with pytest.raises(DiscoveryError) as exc3:
                await adapter.fetch_channel("UC123")
            assert exc3.value.reason == "circuit_open"
            assert calls == 2
            assert ledger.remaining("monid") == 48

    _run(main())


def test_monid_network_error_and_429_trip_breaker(ledger, breaker):
    def handler(request: httpx.Request) -> httpx.Response:
        if "net" in request.url.path:
            raise httpx.ConnectError("boom", request=request)
        return httpx.Response(429, text="too many requests")

    async def main():
        adapter = MonidAdapter(
            api_key="monid-key",
            quota=ledger,
            breaker=breaker,
            transport=httpx.MockTransport(handler),
        )
        async with adapter:
            with pytest.raises(DiscoveryError) as exc1:
                await adapter.fetch_transcript("net_vid")
            assert exc1.value.reason == "network"

            with pytest.raises(DiscoveryError) as exc2:
                await adapter.fetch_transcript("rate_vid")
            assert exc2.value.reason == "rate_limited"
            assert exc2.value.status == 429
            assert breaker.is_open("monid") is True

    _run(main())


def test_monid_404_does_not_trip_breaker(ledger, breaker):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="not found")

    async def main():
        adapter = MonidAdapter(
            api_key="monid-key",
            quota=ledger,
            breaker=breaker,
            transport=httpx.MockTransport(handler),
        )
        async with adapter:
            for _ in range(3):
                with pytest.raises(DiscoveryError) as exc:
                    await adapter.fetch_transcript("missing")
                assert exc.value.reason == "not_found"
                assert exc.value.status == 404

    _run(main())
    assert breaker.is_open("monid") is False
    assert breaker.consecutive_failures("monid") == 0


# --------------------------------------------------------------------- #
# YtDlpAdapter unit tests (extractor + CLI runner + subtitle parsing)
# --------------------------------------------------------------------- #


def test_ytdlp_fetch_video_and_missing_fields():
    def extractor(url: str, opts: dict[str, Any]) -> dict[str, Any]:
        if "full" in url:
            return {
                "id": "vid_full",
                "title": "Deep Dive",
                "channel_id": "UC1",
                "channel": "Tech Channel",
                "upload_date": "20261220",
                "duration": 905,
                "view_count": 0,
                "like_count": 120,
                "tags": ["ai", "python"],
                "language": "en",
            }
        return {"id": "vid_sparse", "title": "Sparse"}

    adapter = YtDlpAdapter(extractor=extractor)
    full = _run(adapter.fetch_video("vid_full"))
    assert full.video_id == "vid_full"
    assert full.title == "Deep Dive"
    assert full.channel_id == "UC1"
    assert full.channel_title == "Tech Channel"
    assert full.published_at == _dt.datetime(2026, 12, 20, tzinfo=_dt.timezone.utc)
    assert full.duration_seconds == 905
    assert full.view_count == 0
    assert full.like_count == 120
    assert full.comment_count is None
    assert full.made_for_kids is None
    assert full.tags == ["ai", "python"]

    sparse = _run(adapter.fetch_video("vid_sparse"))
    assert sparse.view_count is None
    assert sparse.like_count is None
    assert sparse.comment_count is None
    assert sparse.duration_seconds is None
    assert sparse.published_at is None


def test_ytdlp_fetch_transcript_json3_vtt_and_missing():
    json3_payload = json.dumps(
        {
            "events": [
                {"tStartMs": 0, "dDurationMs": 1500, "segs": [{"utf8": "First line"}]},
                {"tStartMs": 1500, "dDurationMs": 2000, "segs": [{"utf8": "Second line"}]},
            ]
        }
    )
    vtt_payload = (
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:02.500\n"
        "Auto <c>caption</c>\n\n"
        "00:00:02.500 --> 00:00:05.000\n"
        "line two\n"
    )

    def extractor(url: str, opts: dict[str, Any]) -> dict[str, Any]:
        if "manual" in url:
            return {
                "id": "manual",
                "subtitles": {
                    "en": [{"ext": "json3", "url": "https://subs.test/manual.json3"}]
                },
            }
        if "auto" in url:
            return {
                "id": "auto",
                "automatic_captions": {
                    "en-US": [{"ext": "vtt", "data": vtt_payload}]
                },
            }
        return {"id": "none"}

    adapter = YtDlpAdapter(
        extractor=extractor,
        subtitle_fetcher=lambda u: json3_payload,
    )
    manual = _run(adapter.fetch_transcript("manual", language="en"))
    assert manual.source == "yt_dlp"
    assert manual.language == "en"
    assert manual.is_auto_generated is False
    assert manual.text == "First line Second line"
    assert manual.segments is not None and len(manual.segments) == 2
    assert manual.segments[1]["start"] == 1.5

    auto = _run(adapter.fetch_transcript("auto", language="en"))
    assert auto.source == "yt_dlp"
    assert auto.language == "en-US"
    assert auto.is_auto_generated is True
    assert auto.text == "Auto caption line two"
    assert auto.segments is not None and auto.segments[0]["duration"] == 2.5

    missing = _run(adapter.fetch_transcript("none"))
    assert missing.text is None
    assert missing.language is None
    assert missing.is_auto_generated is None
    assert missing.segments is None


def test_ytdlp_fetch_comments_and_channel_and_cli_runner():
    seen_argv: list[list[str]] = []

    def command_runner(argv: list[str]) -> str:
        seen_argv.append(argv)
        url = argv[-1]
        if "/watch" in url:
            return json.dumps(
                {
                    "id": "v1",
                    "comments": [
                        {
                            "id": "cm1",
                            "author": "Bob",
                            "author_id": "UCbob",
                            "text": "Nice!",
                            "like_count": 0,
                            "timestamp": 1766700000,
                            "is_pinned": False,
                        },
                        {"id": "cm2", "text": "Second"},
                        {"id": "cm3", "text": "Third"},
                    ],
                }
            )
        return json.dumps(
            {
                "channel_id": "UCchan",
                "channel": "Demo Chan",
                "uploader_id": "@demo",
                "channel_follower_count": 1234,
                "playlist_count": 42,
                "thumbnails": [{"url": "https://img.test/avatar.jpg"}],
            }
        )

    adapter = YtDlpAdapter(command_runner=command_runner)
    comments = _run(adapter.fetch_comments("v1", limit=2))
    assert len(comments) == 2
    assert "--write-comments" in seen_argv[0]
    assert comments[0].comment_id == "cm1"
    assert comments[0].like_count == 0
    assert comments[0].reply_count is None
    assert comments[0].is_pinned is False
    assert comments[0].source == "yt_dlp"
    assert comments[1].author is None

    channel = _run(adapter.fetch_channel("@demo"))
    assert "--flat-playlist" in seen_argv[1]
    assert channel.channel_id == "UCchan"
    assert channel.title == "Demo Chan"
    assert channel.handle == "@demo"
    assert channel.subscriber_count == 1234
    assert channel.video_count == 42
    assert channel.view_count is None
    assert channel.thumbnail_url == "https://img.test/avatar.jpg"
    assert channel.source == "yt_dlp"


def test_ytdlp_batch_get_stats_and_error_wrapping():
    def extractor(url: str, opts: dict[str, Any]) -> dict[str, Any]:
        if "missing" in url:
            return {}
        if "boom" in url:
            raise RuntimeError("HTTP 429 blocked")
        return {"id": "v1", "view_count": 77, "like_count": None}

    adapter = YtDlpAdapter(extractor=extractor)
    snaps = _run(adapter.batch_get_stats(["v1", "missing"]))
    assert list(snaps.keys()) == ["v1"]
    assert snaps["v1"].source == "yt_dlp"
    assert snaps["v1"].view_count == 77
    assert snaps["v1"].like_count is None

    with pytest.raises(DiscoveryError) as exc:
        _run(adapter.fetch_video("boom"))
    assert exc.value.reason == "ytdlp_error"


# --------------------------------------------------------------------- #
# EnrichmentService: Monid primary -> yt-dlp fallback
# --------------------------------------------------------------------- #


def test_enrichment_prefers_monid_when_healthy(ledger, breaker):
    ytdlp_called = False

    def monid_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/transcript"):
            return httpx.Response(200, json={"text": "from monid", "language": "en"})
        if request.url.path.endswith("/comments"):
            return httpx.Response(200, json={"comments": [{"id": "c1", "text": "hi"}]})
        return httpx.Response(200, json={"channel_id": "UC1", "title": "Chan"})

    def ytdlp_extractor(url: str, opts: dict[str, Any]) -> dict[str, Any]:
        nonlocal ytdlp_called
        ytdlp_called = True
        return {}

    async def main():
        service = EnrichmentService(
            monid=MonidAdapter(
                api_key="k",
                quota=ledger,
                breaker=breaker,
                transport=httpx.MockTransport(monid_handler),
            ),
            ytdlp=YtDlpAdapter(extractor=ytdlp_extractor),
        )
        tr = await service.fetch_transcript("v1")
        cm = await service.fetch_comments("v1")
        ch = await service.fetch_channel("UC1")
        return service, tr, cm, ch

    service, tr, cm, ch = _run(main())
    assert tr.source == "monid" and tr.text == "from monid"
    assert cm[0].source == "monid" and cm[0].text == "hi"
    assert ch.source == "monid" and ch.channel_id == "UC1"
    assert ytdlp_called is False
    assert service.fallback_count == 0


def test_enrichment_falls_back_on_quota_exhaustion(ledger, breaker):
    ledger.consume("monid", cost=50)
    monid_called = False

    def monid_handler(request: httpx.Request) -> httpx.Response:
        nonlocal monid_called
        monid_called = True
        return httpx.Response(200, json={})

    def ytdlp_extractor(url: str, opts: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": "v1",
            "subtitles": {
                "en": [
                    {
                        "ext": "vtt",
                        "data": "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nfrom ytdlp\n",
                    }
                ]
            },
        }

    service = EnrichmentService(
        monid=MonidAdapter(
            api_key="k",
            quota=ledger,
            breaker=breaker,
            transport=httpx.MockTransport(monid_handler),
        ),
        ytdlp=YtDlpAdapter(extractor=ytdlp_extractor),
    )

    tr = _run(service.fetch_transcript("v1"))
    assert monid_called is False
    assert tr.source == "yt_dlp"
    assert tr.text == "from ytdlp"
    assert service.fallback_count == 1
    assert service.last_fallback_reason == "quota_exceeded"


def test_enrichment_falls_back_on_open_breaker(ledger, breaker):
    breaker.record_failure("monid")
    breaker.record_failure("monid")
    assert breaker.is_open("monid") is True

    monid_called = False

    def monid_handler(request: httpx.Request) -> httpx.Response:
        nonlocal monid_called
        monid_called = True
        return httpx.Response(200, json={})

    def ytdlp_extractor(url: str, opts: dict[str, Any]) -> dict[str, Any]:
        return {"channel_id": "UCfb", "channel": "Fallback Channel"}

    service = EnrichmentService(
        monid=MonidAdapter(
            api_key="k",
            quota=ledger,
            breaker=breaker,
            transport=httpx.MockTransport(monid_handler),
        ),
        ytdlp=YtDlpAdapter(extractor=ytdlp_extractor),
    )

    ch = _run(service.fetch_channel("UCfb"))
    assert monid_called is False
    assert ch.source == "yt_dlp"
    assert ch.channel_id == "UCfb"
    assert ledger.remaining("monid") == 50
    assert service.fallback_count == 1
    assert service.last_fallback_reason == "circuit_open"


def test_enrichment_falls_back_on_monid_upstream_failure(ledger, breaker):
    def monid_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal server error")

    def ytdlp_extractor(url: str, opts: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": "v1",
            "comments": [{"id": "fb1", "author": "Fallback", "text": "Saved!"}],
        }

    service = EnrichmentService(
        monid=MonidAdapter(
            api_key="k",
            quota=ledger,
            breaker=breaker,
            transport=httpx.MockTransport(monid_handler),
        ),
        ytdlp=YtDlpAdapter(extractor=ytdlp_extractor),
    )

    comments = _run(service.fetch_comments("v1", limit=10))
    assert len(comments) == 1
    assert comments[0].source == "yt_dlp"
    assert comments[0].comment_id == "fb1"
    assert service.fallback_count == 1
    assert service.last_fallback_reason == "upstream_error"


def test_enrichment_fetch_video_uses_ytdlp_directly(ledger, breaker):
    monid_called = False

    def monid_handler(request: httpx.Request) -> httpx.Response:
        nonlocal monid_called
        monid_called = True
        return httpx.Response(200, json={})

    service = EnrichmentService(
        monid=MonidAdapter(
            api_key="k",
            quota=ledger,
            breaker=breaker,
            transport=httpx.MockTransport(monid_handler),
        ),
        ytdlp=YtDlpAdapter(
            extractor=lambda url, opts: {"id": "v9", "title": "Direct", "view_count": 42}
        ),
    )

    video = _run(service.fetch_video("v9"))
    assert video.video_id == "v9"
    assert video.view_count == 42
    assert monid_called is False
    assert ledger.remaining("monid") == 50
