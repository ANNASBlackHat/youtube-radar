"""Unit tests for Phase 3 channel lifecycle management and polling."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import httpx
import mongomock
import pytest

from youtube_radar.channels import (
    ChannelPollResult,
    mark_channel_checked,
    poll_watched_channels,
    record_useful_video,
    select_channels_for_poll,
    set_channel_blocked,
    set_channel_favorite,
)
from youtube_radar.db import Channel, Repository, Video, ensure_indexes
from youtube_radar.sources.base import (
    AdapterCapabilities,
    DiscoveryError,
    NormalizedVideo,
)
from youtube_radar.sources.rss import RSSAdapter
from youtube_radar.sources.youtube_api import YouTubeAPIAdapter

NOW = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)


def _run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


@pytest.fixture()
def repo() -> Repository:
    client = mongomock.MongoClient()
    db = client["youtube_radar_channels_test"]
    ensure_indexes(db)
    return Repository(db)


def _make_mock_adapter(source_name: str, *, videos=None, error=None):
    adapter = AsyncMock()
    adapter.capabilities = AdapterCapabilities(
        source_name=source_name,
        supports_time_window=False,
        supports_recency_sort=True,
        supports_channel_feed=True,
    )
    if error is not None:
        adapter.watch_channel.side_effect = error
    else:
        adapter.watch_channel.return_value = list(videos or [])
    return adapter


def _norm_video(
    video_id: str,
    channel_id: str = "UC_CHAN_1",
    *,
    title: str = "Sample Video",
    published_at: datetime | None = NOW,
    view_count: int | None = None,
    duration_seconds: int | None = 900,
) -> NormalizedVideo:
    return NormalizedVideo(
        video_id=video_id,
        title=title,
        channel_id=channel_id,
        channel_title="Channel One",
        published_at=published_at,
        duration_seconds=duration_seconds,
        view_count=view_count,
    )


# ---------------------------------------------------------------------------
# Lifecycle transitions & invariants
# ---------------------------------------------------------------------------


def test_record_useful_video_promotes_candidate_at_two(repo: Repository):
    ch1 = record_useful_video(
        repo, "UC_NEW", title="New Creator", niche="space", now=NOW
    )
    assert ch1.status == "candidate"
    assert ch1.useful_video_count == 1
    assert ch1.title == "New Creator"
    assert ch1.niche == "space"

    ch2 = record_useful_video(repo, "UC_NEW", now=NOW + timedelta(hours=1))
    assert ch2.status == "watched"
    assert ch2.useful_video_count == 2
    assert ch2.title == "New Creator"
    assert ch2.niche == "space"

    ch3 = record_useful_video(repo, "UC_NEW", now=NOW + timedelta(hours=2))
    assert ch3.status == "watched"
    assert ch3.useful_video_count == 3


def test_record_useful_video_promotes_existing_candidate_with_none_count(
    repo: Repository,
):
    repo.upsert_channel(Channel(channel_id="UC_EXIST", status="candidate"))
    first = record_useful_video(repo, "UC_EXIST", now=NOW)
    assert first.status == "candidate"
    assert first.useful_video_count == 1

    second = record_useful_video(repo, "UC_EXIST", now=NOW)
    assert second.status == "watched"
    assert second.useful_video_count == 2


def test_record_useful_video_never_demotes_favorite(repo: Repository):
    fav = set_channel_favorite(
        repo, "UC_FAV", title="Fav Channel", niche="space", now=NOW
    )
    assert fav.status == "favorite"

    for _ in range(4):
        updated = record_useful_video(repo, "UC_FAV", now=NOW)
        assert updated.status == "favorite"
    assert updated.useful_video_count == 4


def test_record_useful_video_never_unblocks_blocked(repo: Repository):
    blk = set_channel_blocked(
        repo, "UC_BLK", title="Blocked Channel", notes="spam", now=NOW
    )
    assert blk.status == "blocked"
    assert blk.notes == "spam"

    for _ in range(4):
        updated = record_useful_video(repo, "UC_BLK", now=NOW)
        assert updated.status == "blocked"
    assert updated.useful_video_count == 4


def test_set_favorite_and_blocked_upsert_and_override(repo: Repository):
    ch = set_channel_blocked(repo, "UC_TOGGLE", notes="initial", now=NOW)
    assert ch.status == "blocked"

    promoted = set_channel_favorite(
        repo, "UC_TOGGLE", notes="owner unblocked", now=NOW
    )
    assert promoted.status == "favorite"
    assert promoted.notes == "owner unblocked"


def test_lifecycle_validation_errors(repo: Repository):
    with pytest.raises(ValueError):
        record_useful_video(repo, "   ")
    with pytest.raises(ValueError):
        record_useful_video(repo, "UC_BAD", threshold=0)
    with pytest.raises(ValueError):
        set_channel_favorite(repo, "")
    with pytest.raises(ValueError):
        set_channel_blocked(repo, "")
    with pytest.raises(ValueError):
        select_channels_for_poll(repo, favorite_interval_hours=-1)
    with pytest.raises(ValueError):
        select_channels_for_poll(repo, watched_interval_hours=-1)


def test_mark_channel_checked_updates_timestamps_without_status_change(
    repo: Repository,
):
    assert mark_channel_checked(repo, "UC_MISSING", checked_at=NOW) is None

    set_channel_favorite(repo, "UC_TS", now=NOW - timedelta(days=2))
    older_upload = NOW - timedelta(hours=10)
    newer_upload = NOW - timedelta(hours=2)

    ch = mark_channel_checked(
        repo, "UC_TS", checked_at=NOW, last_upload_at=newer_upload
    )
    assert ch.status == "favorite"
    assert ch.last_checked_at == NOW
    assert ch.last_upload_at == newer_upload

    # Older upload timestamp must not overwrite a newer last_upload_at.
    ch2 = mark_channel_checked(
        repo,
        "UC_TS",
        checked_at=NOW + timedelta(hours=1),
        last_upload_at=older_upload,
    )
    assert ch2.last_checked_at == NOW + timedelta(hours=1)
    assert ch2.last_upload_at == newer_upload


# ---------------------------------------------------------------------------
# Polling priority and scheduling
# ---------------------------------------------------------------------------


def test_select_channels_for_poll_priority_intervals_and_blocked_skip(
    repo: Repository,
):
    repo.upsert_channel(
        Channel(
            channel_id="UC_FAV_NEVER",
            status="favorite",
            niche="space",
            last_checked_at=None,
        )
    )
    repo.upsert_channel(
        Channel(
            channel_id="UC_FAV_DUE",
            status="favorite",
            niche="space",
            last_checked_at=NOW - timedelta(hours=3),
        )
    )
    repo.upsert_channel(
        Channel(
            channel_id="UC_FAV_FRESH",
            status="favorite",
            niche="space",
            last_checked_at=NOW - timedelta(minutes=30),
        )
    )
    repo.upsert_channel(
        Channel(
            channel_id="UC_WATCH_DUE",
            status="watched",
            niche="space",
            last_checked_at=NOW - timedelta(hours=7),
        )
    )
    # Checked 3h ago: due under favorite interval (2h), NOT due under watched (6h).
    repo.upsert_channel(
        Channel(
            channel_id="UC_WATCH_NOT_DUE",
            status="watched",
            niche="space",
            last_checked_at=NOW - timedelta(hours=3),
        )
    )
    repo.upsert_channel(
        Channel(
            channel_id="UC_WATCH_NEVER",
            status="watched",
            niche="space",
            last_checked_at=None,
        )
    )
    repo.upsert_channel(
        Channel(
            channel_id="UC_BLOCKED",
            status="blocked",
            niche="space",
            last_checked_at=None,
        )
    )
    repo.upsert_channel(
        Channel(
            channel_id="UC_CANDIDATE",
            status="candidate",
            niche="space",
            last_checked_at=None,
        )
    )
    repo.upsert_channel(
        Channel(
            channel_id="UC_OTHER_NICHE",
            status="favorite",
            niche="history",
            last_checked_at=None,
        )
    )

    selected = select_channels_for_poll(
        repo,
        now=NOW,
        niche="space",
        favorite_interval_hours=2.0,
        watched_interval_hours=6.0,
    )
    assert [c.channel_id for c in selected] == [
        "UC_FAV_NEVER",
        "UC_FAV_DUE",
        "UC_WATCH_NEVER",
        "UC_WATCH_DUE",
    ]

    limited = select_channels_for_poll(
        repo,
        now=NOW,
        niche="space",
        max_channels=2,
    )
    assert [c.channel_id for c in limited] == ["UC_FAV_NEVER", "UC_FAV_DUE"]
    assert select_channels_for_poll(repo, now=NOW, max_channels=0) == []


# ---------------------------------------------------------------------------
# Watched-channel polling, fallback, and deduplication
# ---------------------------------------------------------------------------


def test_poll_watched_channels_rss_primary_and_dedupe(repo: Repository):
    set_channel_favorite(repo, "UC_FAV", title="Fav", niche="space", now=NOW)
    repo.upsert_channel(Channel(channel_id="UC_WATCH", status="watched", niche="space"))
    set_channel_blocked(repo, "UC_BLK", title="Blocked", niche="space", now=NOW)

    # Pre-existing alerted video must not be overwritten or re-counted as new.
    repo.upsert_video_if_new(
        Video(
            video_id="vid_existing",
            channel_id="UC_FAV",
            status="alerted",
            reason="already sent",
            niche="space",
        )
    )

    async def rss_watch(channel_id: str, *, limit: int = 20):
        if channel_id == "UC_FAV":
            return [
                _norm_video("vid_existing", "UC_FAV", published_at=NOW - timedelta(hours=5)),
                _norm_video("vid_new_1", "UC_FAV", published_at=NOW - timedelta(hours=1)),
                _norm_video("vid_new_1", "UC_FAV", published_at=NOW - timedelta(hours=1)),
            ]
        if channel_id == "UC_WATCH":
            return [
                _norm_video("vid_new_2", "UC_WATCH", published_at=NOW - timedelta(minutes=30)),
            ]
        raise AssertionError(f"unexpected channel {channel_id}")

    rss_adapter = _make_mock_adapter("rss")
    rss_adapter.watch_channel.side_effect = rss_watch
    api_adapter = _make_mock_adapter("youtube_api")

    result = _run(
        poll_watched_channels(
            repo,
            rss_adapter,
            api_adapter=api_adapter,
            niche="space",
            now=NOW,
        )
    )

    assert isinstance(result, ChannelPollResult)
    assert result.channels_polled == 2
    assert result.channels_succeeded == 2
    assert result.channels_failed == 0
    assert result.rss_succeeded == 2
    assert result.api_fallbacks == 0
    assert result.polled_channel_ids == ["UC_FAV", "UC_WATCH"]
    assert result.videos_found == 4
    assert result.videos_new == 2
    assert result.videos_deduplicated == 2
    assert result.new_video_ids == ["vid_new_1", "vid_new_2"]
    api_adapter.watch_channel.assert_not_called()

    # Saved videos have status="tracking", source="rss", and missing stats as None.
    v1 = repo.get_video("vid_new_1")
    assert v1 is not None
    assert v1.status == "tracking"
    assert v1.source == "rss"
    assert v1.niche == "space"
    assert v1.view_count is None
    assert v1.api_stats_source is None
    assert v1.url == "https://www.youtube.com/watch?v=vid_new_1"

    # Existing alerted video stayed untouched.
    existing = repo.get_video("vid_existing")
    assert existing.status == "alerted"
    assert existing.reason == "already sent"

    # last_checked_at and last_upload_at updated.
    fav = repo.get_channel("UC_FAV")
    assert fav.last_checked_at == NOW
    assert fav.last_upload_at == NOW - timedelta(hours=1)
    assert repo.get_channel("UC_BLK").last_checked_at is None


def test_poll_watched_channels_falls_back_to_api_on_rss_failure(
    repo: Repository,
):
    repo.upsert_channel(Channel(channel_id="UC_FALLBACK", status="watched", niche="space"))

    rss_adapter = _make_mock_adapter(
        "rss", error=DiscoveryError("feed 404", status=404, reason="not_found")
    )
    api_adapter = _make_mock_adapter(
        "youtube_api",
        videos=[
            _norm_video(
                "vid_api_1",
                "UC_FALLBACK",
                published_at=NOW - timedelta(hours=2),
                view_count=4200,
            )
        ],
    )

    result = _run(
        poll_watched_channels(
            repo,
            rss_adapter,
            api_adapter=api_adapter,
            niche="space",
            now=NOW,
        )
    )

    assert result.channels_polled == 1
    assert result.channels_succeeded == 1
    assert result.channels_failed == 0
    assert result.rss_succeeded == 0
    assert result.api_fallbacks == 1
    assert result.fallback_channel_ids == ["UC_FALLBACK"]
    assert result.videos_new == 1
    assert result.new_video_ids == ["vid_api_1"]

    saved = repo.get_video("vid_api_1")
    assert saved is not None
    assert saved.status == "tracking"
    assert saved.source == "youtube_api"
    assert saved.view_count == 4200
    assert saved.api_stats_source == "youtube_api"
    assert saved.api_stats_fetched_at == NOW
    assert saved.api_stats_expires_at is not None


def test_poll_watched_channels_records_failure_without_advancing_checked_at(
    repo: Repository,
):
    repo.upsert_channel(Channel(channel_id="UC_FAIL_1", status="watched", niche="space"))
    repo.upsert_channel(Channel(channel_id="UC_FAIL_2", status="watched", niche="space"))

    rss_adapter = _make_mock_adapter(
        "rss", error=DiscoveryError("network down", reason="network")
    )
    # First without api_adapter
    res_no_api = _run(
        poll_watched_channels(
            repo, rss_adapter, api_adapter=None, niche="space", now=NOW
        )
    )
    assert res_no_api.channels_polled == 2
    assert res_no_api.channels_succeeded == 0
    assert res_no_api.channels_failed == 2
    assert "UC_FAIL_1" in res_no_api.errors
    assert "UC_FAIL_2" in res_no_api.errors
    assert repo.get_channel("UC_FAIL_1").last_checked_at is None

    # Then with failing api_adapter
    api_adapter = _make_mock_adapter(
        "youtube_api",
        error=DiscoveryError("quotaExceeded", status=403, reason="quotaExceeded"),
    )
    res_both_fail = _run(
        poll_watched_channels(
            repo, rss_adapter, api_adapter=api_adapter, niche="space", now=NOW
        )
    )
    assert res_both_fail.channels_failed == 2
    assert "api:" in res_both_fail.errors["UC_FAIL_1"]
    assert repo.get_channel("UC_FAIL_1").last_checked_at is None


def test_poll_watched_channels_real_rss_and_api_adapters_with_mock_transport(
    repo: Repository,
):
    """Integration check: RSSAdapter (UULF -> channel 404) falls back to YouTubeAPIAdapter."""
    channel_id = "UC1234567890123456789012"
    repo.upsert_channel(Channel(channel_id=channel_id, status="watched", niche="space"))

    seen_rss_urls: list[str] = []
    seen_api_requests: list[str] = []

    def rss_handler(request: httpx.Request) -> httpx.Response:
        seen_rss_urls.append(str(request.url))
        return httpx.Response(404, text="not found")

    def api_handler(request: httpx.Request) -> httpx.Response:
        seen_api_requests.append(str(request.url))
        if request.url.path.endswith("/playlistItems"):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"snippet": {"videoId": "vid_real_api"}},
                    ]
                },
            )
        if request.url.path.endswith("/videos"):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "vid_real_api",
                            "snippet": {
                                "title": "Deep Space Telescope",
                                "channelTitle": "Space Lab",
                                "publishedAt": "2026-12-26T10:00:00Z",
                                "owner": {"channelId": channel_id},
                            },
                            "contentDetails": {"duration": "PT18M"},
                            "statistics": {"viewCount": "1500"},
                            "status": {"madeForKids": False},
                        }
                    ]
                },
            )
        return httpx.Response(404, json={})

    async def _execute():
        async with (
            RSSAdapter(transport=httpx.MockTransport(rss_handler)) as rss_adapter,
            YouTubeAPIAdapter(
                api_key="test-key", transport=httpx.MockTransport(api_handler)
            ) as api_adapter,
        ):
            return await poll_watched_channels(
                repo,
                rss_adapter,
                api_adapter=api_adapter,
                niche="space",
                now=NOW,
            )

    result = _run(_execute())

    assert any("playlist_id=UULF" in u for u in seen_rss_urls)
    assert any(f"channel_id={channel_id}" in u for u in seen_rss_urls)
    assert any("/playlistItems" in u for u in seen_api_requests)
    assert result.api_fallbacks == 1
    assert result.videos_new == 1
    saved = repo.get_video("vid_real_api")
    assert saved is not None
    assert saved.status == "tracking"
    assert saved.source == "youtube_api"
    assert saved.view_count == 1500
    assert saved.duration_seconds == 1080
