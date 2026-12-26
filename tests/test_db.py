"""Unit tests for the MongoDB storage layer (models, indexes, repositories)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import mongomock
import pytest
from pydantic import ValidationError
from pymongo.errors import DuplicateKeyError

from youtube_radar.db import (
    API_DATA_TTL_SECONDS,
    Channel,
    ConfigChangeLog,
    Keyword,
    QuotaEntry,
    Repository,
    Snapshot,
    Video,
    add_config_change,
    ensure_indexes,
    get_channel,
    get_database,
    get_keyword,
    get_latest_snapshot,
    get_video,
    list_channels,
    list_config_changes,
    list_keywords,
    list_snapshots,
    list_tracking_videos,
    list_videos,
    purge_expired_api_data,
    record_keyword_result,
    save_snapshot,
    set_channel_status,
    update_video_status,
    upsert_channel,
    upsert_keyword,
    upsert_video_if_new,
)

NOW = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture()
def db():
    client = mongomock.MongoClient()
    database = client["youtube_radar_test"]
    ensure_indexes(database)
    return database


# ---------------------------------------------------------------------------
# Client and indexes
# ---------------------------------------------------------------------------


def test_get_database_uses_injected_client():
    client = mongomock.MongoClient()
    database = get_database(
        "mongodb://localhost:27017", "radar_db", client=client
    )
    assert database.name == "radar_db"
    assert database is client["radar_db"]


def test_get_database_validates_arguments():
    with pytest.raises(ValueError):
        get_database("", "radar_db", client=mongomock.MongoClient())
    with pytest.raises(ValueError):
        get_database("mongodb://localhost", "", client=mongomock.MongoClient())


def test_ensure_indexes_creates_unique_compound_and_ttl_indexes(db):
    video_indexes = db.videos.index_information()
    assert any(
        info.get("key") == [("video_id", 1)] and info.get("unique")
        for info in video_indexes.values()
    )

    channel_indexes = db.channels.index_information()
    assert any(
        info.get("key") == [("channel_id", 1)] and info.get("unique")
        for info in channel_indexes.values()
    )

    keyword_indexes = db.keywords.index_information()
    assert any(
        info.get("key") == [("niche", 1), ("term", 1)]
        and info.get("unique")
        for info in keyword_indexes.values()
    )

    snapshot_indexes = db.snapshots.index_information()
    assert any(
        info.get("key")
        == [("video_id", 1), ("source", 1), ("fetched_at", 1)]
        for info in snapshot_indexes.values()
    )
    ttl_indexes = [
        info
        for info in snapshot_indexes.values()
        if "expireAfterSeconds" in info
    ]
    assert len(ttl_indexes) == 1
    assert ttl_indexes[0]["key"] == [("fetched_at", 1)]
    assert ttl_indexes[0]["expireAfterSeconds"] == API_DATA_TTL_SECONDS
    assert ttl_indexes[0]["expireAfterSeconds"] == 30 * 86400

    quota_indexes = db.quota_ledger.index_information()
    assert any(
        info.get("key")
        == [("provider", 1), ("window", 1), ("window_start", 1)]
        and info.get("unique")
        for info in quota_indexes.values()
    )


def test_unique_indexes_are_enforced(db):
    db.videos.insert_one({"video_id": "dup"})
    with pytest.raises(DuplicateKeyError):
        db.videos.insert_one({"video_id": "dup"})

    db.channels.insert_one({"channel_id": "UCdup"})
    with pytest.raises(DuplicateKeyError):
        db.channels.insert_one({"channel_id": "UCdup"})

    db.keywords.insert_one({"niche": "space", "term": "europa"})
    with pytest.raises(DuplicateKeyError):
        db.keywords.insert_one({"niche": "space", "term": "europa"})
    # Same term in a different niche is allowed.
    db.keywords.insert_one({"niche": "ocean", "term": "europa"})


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def test_video_missing_values_are_none_never_zero():
    video = Video(video_id="abc123")
    assert video.status == "tracking"
    assert video.title is None
    assert video.channel_id is None
    assert video.published_at is None
    assert video.reason is None
    assert video.finding_keyword is None
    assert video.source is None
    assert video.view_count is None
    assert video.like_count is None
    assert video.comment_count is None
    assert video.duration_seconds is None
    assert video.views is None
    assert video.first_seen_at.tzinfo is not None


def test_video_status_validation_and_aliases():
    video = Video(video_id="v1", views=1200, likes=50, comments=3)
    assert video.view_count == 1200
    assert video.like_count == 50
    assert video.comment_count == 3
    assert video.to_mongo()["view_count"] == 1200
    assert "_id" not in video.to_mongo()

    for status in ("tracking", "rejected", "alerted"):
        assert Video(video_id="v", status=status).status == status
    with pytest.raises(ValidationError):
        Video(video_id="v", status="unknown")
    with pytest.raises(ValidationError):
        Video(video_id="   ")


def test_video_api_stats_expiry_computed():
    fetched = datetime(2026, 12, 1, 10, 0, 0)  # naive -> normalised to UTC
    video = Video(
        video_id="v1",
        view_count=100,
        api_stats_fetched_at=fetched,
        api_stats_expires_at=None,
    )
    assert video.api_stats_fetched_at.tzinfo == timezone.utc
    assert video.api_stats_expires_at == datetime(
        2026, 12, 31, 10, 0, 0, tzinfo=timezone.utc
    )


def test_snapshot_requires_source_and_sets_expiry():
    with pytest.raises(ValidationError):
        Snapshot(video_id="v1", source="")
    with pytest.raises(ValidationError):
        Snapshot(video_id="v1")  # type: ignore[call-arg]

    fetched = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)
    snapshot = Snapshot(
        video_id="v1", source="youtube_api", fetched_at=fetched
    )
    assert snapshot.view_count is None
    assert snapshot.like_count is None
    assert snapshot.comment_count is None
    assert snapshot.expires_at == fetched + timedelta(days=30)


def test_channel_model_defaults_and_statuses():
    channel = Channel(channel_id="UC1")
    assert channel.status == "candidate"
    assert channel.subscriber_count is None
    assert channel.video_count is None
    assert channel.useful_video_count is None
    assert channel.subscribers is None

    for status in ("candidate", "watched", "favorite", "blocked"):
        assert Channel(channel_id="UC1", status=status).status == status
    with pytest.raises(ValidationError):
        Channel(channel_id="UC1", status="ignored")
    with pytest.raises(ValidationError):
        Channel(channel_id="")


def test_keyword_model_origins_and_none_counters():
    keyword = Keyword(niche="space", term="rogue planet")
    assert keyword.origin == "seed"
    assert keyword.wins is None
    assert keyword.losses is None
    assert keyword.active is True

    for origin in ("seed", "algorithm", "llm"):
        assert Keyword(niche="space", term="t", origin=origin).origin == origin
    with pytest.raises(ValidationError):
        Keyword(niche="space", term="t", origin="manual")
    with pytest.raises(ValidationError):
        Keyword(niche="", term="t")
    with pytest.raises(ValidationError):
        Keyword(niche="space", term=" ")


def test_quota_entry_and_config_change_log_models():
    entry = QuotaEntry(
        provider="youtube_search",
        window="day",
        window_start=NOW,
        used=3,
        limit=100,
    )
    assert entry.bucket == "day"
    assert entry.remaining == 97
    assert QuotaEntry(
        provider="youtube_search", window_start=NOW
    ).remaining is None
    with pytest.raises(ValidationError):
        QuotaEntry(provider="youtube_search", window_start=NOW, used=-1)

    change = ConfigChangeLog(key="scoring.min_views")
    assert change.old_value is None
    assert change.new_value is None
    assert change.changed_by is None
    assert change.changed_at.tzinfo == timezone.utc


def test_from_mongo_strips_id_and_normalises_datetimes():
    doc = {
        "_id": "object-id",
        "video_id": "v1",
        "published_at": datetime(2026, 12, 25, 8, 30, 0),
        "view_count": 42,
    }
    video = Video.from_mongo(doc)
    assert video.video_id == "v1"
    assert video.view_count == 42
    assert video.published_at == datetime(
        2026, 12, 25, 8, 30, 0, tzinfo=timezone.utc
    )
    assert Video.from_mongo(None) is None


# ---------------------------------------------------------------------------
# Video repository
# ---------------------------------------------------------------------------


def test_upsert_video_if_new_dedupes_and_preserves_existing(db):
    video, created = upsert_video_if_new(
        db,
        Video(
            video_id="v1",
            title="Original title",
            channel_id="UC1",
            finding_keyword="black hole",
            first_seen_at=NOW,
        ),
    )
    assert created is True
    assert video.video_id == "v1"
    assert video.status == "tracking"

    duplicate, created_again = upsert_video_if_new(
        db,
        {
            "video_id": "v1",
            "title": "Changed title",
            "status": "rejected",
            "reason": "duplicate should not overwrite",
        },
    )
    assert created_again is False
    assert duplicate.title == "Original title"
    assert duplicate.status == "tracking"
    assert duplicate.reason is None
    assert db.videos.count_documents({"video_id": "v1"}) == 1


def test_update_video_status_records_reason_and_keyword(db):
    upsert_video_if_new(db, Video(video_id="v1", title="T"))

    rejected = update_video_status(
        db,
        "v1",
        "rejected",
        reason="kids content",
        finding_keyword="space for kids",
        now=NOW,
    )
    assert rejected is not None
    assert rejected.status == "rejected"
    assert rejected.reason == "kids content"
    assert rejected.finding_keyword == "space for kids"
    assert rejected.updated_at == NOW

    alerted = update_video_status(db, "v1", "alerted")
    assert alerted is not None
    assert alerted.status == "alerted"
    # Existing reason/finding keyword survive a plain status update.
    assert alerted.reason == "kids content"

    with pytest.raises(ValidationError):
        update_video_status(db, "v1", "bogus")  # type: ignore[arg-type]
    assert update_video_status(db, "missing", "alerted") is None


def test_list_tracking_videos_filters_by_age_status_and_niche(db):
    upsert_video_if_new(
        db,
        Video(
            video_id="fresh",
            status="tracking",
            niche="space",
            published_at=NOW - timedelta(hours=10),
            first_seen_at=NOW - timedelta(hours=9),
        ),
    )
    upsert_video_if_new(
        db,
        Video(
            video_id="old",
            status="tracking",
            niche="space",
            published_at=NOW - timedelta(hours=100),
            first_seen_at=NOW - timedelta(hours=100),
        ),
    )
    upsert_video_if_new(
        db,
        Video(
            video_id="rejected_fresh",
            status="rejected",
            niche="space",
            published_at=NOW - timedelta(hours=2),
            first_seen_at=NOW - timedelta(hours=2),
        ),
    )
    upsert_video_if_new(
        db,
        Video(
            video_id="fallback_fresh",
            status="tracking",
            niche="space",
            published_at=None,
            first_seen_at=NOW - timedelta(hours=1),
        ),
    )
    upsert_video_if_new(
        db,
        Video(
            video_id="fallback_old",
            status="tracking",
            niche="space",
            published_at=None,
            first_seen_at=NOW - timedelta(hours=100),
        ),
    )
    upsert_video_if_new(
        db,
        Video(
            video_id="other_niche",
            status="tracking",
            niche="ocean",
            published_at=NOW - timedelta(hours=1),
            first_seen_at=NOW - timedelta(hours=1),
        ),
    )

    tracking = list_tracking_videos(db, max_age_hours=72, now=NOW)
    ids = {video.video_id for video in tracking}
    assert ids == {"fresh", "fallback_fresh", "other_niche"}

    space_only = list_tracking_videos(
        db, max_age_hours=72, niche="space", now=NOW
    )
    assert {video.video_id for video in space_only} == {
        "fresh",
        "fallback_fresh",
    }

    tight = list_tracking_videos(db, max_age_hours=1, now=NOW)
    assert {video.video_id for video in tight} == {
        "fallback_fresh",
        "other_niche",
    }


def test_list_videos_and_get_video(db):
    upsert_video_if_new(db, Video(video_id="v1", status="tracking"))
    upsert_video_if_new(
        db, Video(video_id="v2", status="rejected", reason="blocked")
    )
    assert get_video(db, "v1").video_id == "v1"
    assert get_video(db, "missing") is None
    assert [v.video_id for v in list_videos(db, status="rejected")] == ["v2"]
    assert len(list_videos(db, limit=1)) == 1


# ---------------------------------------------------------------------------
# Snapshots and 30-day purge
# ---------------------------------------------------------------------------


def test_save_and_list_snapshots_keeps_sources_separate(db):
    with pytest.raises(ValidationError):
        save_snapshot(db, {"video_id": "v1"})  # missing source

    older = save_snapshot(
        db,
        Snapshot(
            video_id="v1",
            source="youtube_api",
            fetched_at=NOW - timedelta(hours=2),
            view_count=100,
        ),
    )
    newer = save_snapshot(
        db,
        Snapshot(
            video_id="v1",
            source="youtube_api",
            fetched_at=NOW - timedelta(hours=1),
            view_count=150,
        ),
    )
    save_snapshot(
        db,
        Snapshot(
            video_id="v1",
            source="yt_dlp",
            fetched_at=NOW,
            view_count=999,
        ),
    )
    assert older.view_count == 100
    assert newer.expires_at == newer.fetched_at + timedelta(days=30)

    api_snapshots = list_snapshots(db, "v1", source="youtube_api")
    assert [s.view_count for s in api_snapshots] == [100, 150]

    all_snapshots = list_snapshots(db, "v1")
    assert [s.source for s in all_snapshots] == [
        "youtube_api",
        "youtube_api",
        "yt_dlp",
    ]

    latest_api = get_latest_snapshot(db, "v1", source="youtube_api")
    assert latest_api is not None
    assert latest_api.view_count == 150
    assert get_latest_snapshot(db, "missing") is None


def test_purge_expired_api_data_removes_old_stats_and_snapshots(db):
    # mongomock eagerly enforces TTL indexes on insert; drop the snapshot TTL
    # index here so the explicit purge helper is exercised on stale data.
    db.snapshots.drop_index("ttl_snapshots_fetched_at")
    old_fetched = NOW - timedelta(days=31)
    recent_fetched = NOW - timedelta(days=1)

    # Snapshots: one expired, one recent.
    db.snapshots.insert_one(
        Snapshot(
            video_id="v_old",
            source="youtube_api",
            fetched_at=old_fetched,
            view_count=10,
        ).to_mongo()
    )
    db.snapshots.insert_one(
        Snapshot(
            video_id="v_new",
            source="youtube_api",
            fetched_at=recent_fetched,
            view_count=20,
        ).to_mongo()
    )

    # Videos: one with expired API stats, one with recent stats, one no stats.
    upsert_video_if_new(
        db,
        Video(
            video_id="v_old",
            title="Old but still tracked",
            status="rejected",
            reason="blocklist",
            view_count=10,
            like_count=1,
            comment_count=0,
            api_stats_source="youtube_api",
            api_stats_fetched_at=old_fetched,
        ),
    )
    upsert_video_if_new(
        db,
        Video(
            video_id="v_new",
            title="Fresh",
            status="tracking",
            view_count=20,
            like_count=2,
            comment_count=1,
            api_stats_source="youtube_api",
            api_stats_fetched_at=recent_fetched,
        ),
    )
    upsert_video_if_new(
        db,
        Video(video_id="v_plain", title="No stats", status="tracking"),
    )

    # Channels: one expired stats, one recent.
    upsert_channel(
        db,
        Channel(
            channel_id="UC_old",
            title="Old channel",
            subscriber_count=500,
            video_count=12,
            api_stats_fetched_at=old_fetched,
        ),
    )
    upsert_channel(
        db,
        Channel(
            channel_id="UC_new",
            title="New channel",
            subscriber_count=900,
            video_count=20,
            api_stats_fetched_at=recent_fetched,
        ),
    )

    result = purge_expired_api_data(db, now=NOW)
    assert result == {
        "snapshots_deleted": 1,
        "videos_purged": 1,
        "channels_purged": 1,
    }

    assert db.snapshots.count_documents({}) == 1
    assert db.snapshots.find_one()["video_id"] == "v_new"

    old_doc = db.videos.find_one({"video_id": "v_old"})
    assert old_doc is not None
    assert old_doc["title"] == "Old but still tracked"
    assert old_doc["status"] == "rejected"
    assert old_doc["reason"] == "blocklist"
    for field in (
        "view_count",
        "like_count",
        "comment_count",
        "api_stats_source",
        "api_stats_fetched_at",
        "api_stats_expires_at",
    ):
        assert field not in old_doc

    new_video = get_video(db, "v_new")
    assert new_video is not None
    assert new_video.view_count == 20
    assert new_video.api_stats_fetched_at == recent_fetched

    old_channel = db.channels.find_one({"channel_id": "UC_old"})
    assert old_channel is not None
    assert old_channel["title"] == "Old channel"
    assert "subscriber_count" not in old_channel
    assert "video_count" not in old_channel
    assert "api_stats_expires_at" not in old_channel

    new_channel = get_channel(db, "UC_new")
    assert new_channel is not None
    assert new_channel.subscriber_count == 900

    # A second purge is a no-op.
    assert purge_expired_api_data(db, now=NOW) == {
        "snapshots_deleted": 0,
        "videos_purged": 0,
        "channels_purged": 0,
    }


# ---------------------------------------------------------------------------
# Channel repository
# ---------------------------------------------------------------------------


def test_upsert_channel_preserves_status_and_dedupes(db):
    channel = upsert_channel(
        db,
        {"channel_id": "UC1", "title": "Space Lab", "niche": "space"},
    )
    assert channel.status == "candidate"
    assert channel.title == "Space Lab"

    set_channel_status(db, "UC1", "watched")
    assert get_channel(db, "UC1").status == "watched"

    updated = upsert_channel(
        db, Channel(channel_id="UC1", title="Space Lab Renamed")
    )
    assert updated.title == "Space Lab Renamed"
    # Status was not explicitly supplied, so "watched" is preserved.
    assert updated.status == "watched"
    assert db.channels.count_documents({"channel_id": "UC1"}) == 1

    explicit = upsert_channel(
        db, {"channel_id": "UC1", "title": "X", "status": "favorite"}
    )
    assert explicit.status == "favorite"

    blocked = set_channel_status(db, "UC1", "blocked")
    assert blocked.status == "blocked"
    with pytest.raises(ValidationError):
        set_channel_status(db, "UC1", "ignored")  # type: ignore[arg-type]
    assert set_channel_status(db, "missing", "watched") is None


def test_list_channels_filters(db):
    upsert_channel(
        db, Channel(channel_id="UC1", status="candidate", niche="space")
    )
    upsert_channel(
        db, Channel(channel_id="UC2", status="favorite", niche="space")
    )
    upsert_channel(
        db, Channel(channel_id="UC3", status="favorite", niche="ocean")
    )
    assert {c.channel_id for c in list_channels(db, status="favorite")} == {
        "UC2",
        "UC3",
    }
    assert {
        c.channel_id for c in list_channels(db, niche="space")
    } == {"UC1", "UC2"}
    assert len(list_channels(db, limit=2)) == 2


# ---------------------------------------------------------------------------
# Keywords and config changelog
# ---------------------------------------------------------------------------


def test_upsert_keyword_and_list_filters(db):
    keyword = upsert_keyword(
        db, Keyword(niche="space", term="rogue planet", origin="seed")
    )
    assert keyword.origin == "seed"
    assert keyword.wins is None
    assert keyword.losses is None

    updated = upsert_keyword(
        db,
        {"niche": "space", "term": "rogue planet", "origin": "algorithm"},
    )
    assert updated.origin == "algorithm"
    assert db.keywords.count_documents({}) == 1

    upsert_keyword(
        db, Keyword(niche="space", term="europa", origin="llm")
    )
    upsert_keyword(
        db, Keyword(niche="ocean", term="trench", origin="seed")
    )

    assert len(list_keywords(db)) == 3
    assert {
        k.term for k in list_keywords(db, niche="space")
    } == {"rogue planet", "europa"}
    assert {
        k.term for k in list_keywords(db, origin="seed")
    } == {"trench"}
    assert len(list_keywords(db, limit=2)) == 2
    assert get_keyword(db, "space", "rogue planet").origin == "algorithm"
    assert get_keyword(db, "space", "missing") is None


def test_record_keyword_result_applies_bandit_decay(db):
    upsert_keyword(
        db,
        Keyword(niche="space", term="europa", origin="seed"),
    )
    # First result: wins = 0*0.98 + 1 = 1, losses = 0*0.98 + 0 = 0
    first = record_keyword_result(db, "space", "europa", reward=1.0)
    assert first.wins == pytest.approx(1.0)
    assert first.losses == pytest.approx(0.0)

    # Second result reward 0: wins = 1*0.98 + 0 = 0.98, losses = 0*0.98 + 1 = 1
    second = record_keyword_result(db, "space", "europa", reward=0.0)
    assert second.wins == pytest.approx(0.98)
    assert second.losses == pytest.approx(1.0)

    # Partial reward 0.3 with custom decay 0.5
    third = record_keyword_result(
        db, "space", "europa", reward=0.3, decay=0.5
    )
    assert third.wins == pytest.approx(0.98 * 0.5 + 0.3)
    assert third.losses == pytest.approx(1.0 * 0.5 + 0.7)

    assert record_keyword_result(db, "space", "missing", reward=1.0) is None
    with pytest.raises(ValueError):
        record_keyword_result(db, "space", "europa", reward=1.5)
    with pytest.raises(ValueError):
        record_keyword_result(db, "space", "europa", reward=-0.1)


def test_config_changelog_append_and_list(db):
    first = add_config_change(
        db,
        ConfigChangeLog(
            key="scoring.min_views",
            old_value=1000,
            new_value=1500,
            changed_by="owner",
            reason="calibration",
            niche="space",
            version=1,
            changed_at=NOW - timedelta(hours=2),
        ),
    )
    second = add_config_change(
        db,
        {
            "key": "scoring.min_views",
            "old_value": 1500,
            "new_value": 2000,
            "version": 2,
            "changed_at": NOW - timedelta(hours=1),
        },
    )
    add_config_change(
        db,
        ConfigChangeLog(
            key="ai.enabled",
            new_value=True,
            changed_at=NOW,
        ),
    )
    assert first.key == "scoring.min_views"
    assert second.new_value == 2000

    all_changes = list_config_changes(db)
    assert [c.key for c in all_changes] == [
        "ai.enabled",
        "scoring.min_views",
        "scoring.min_views",
    ]
    key_changes = list_config_changes(db, key="scoring.min_views")
    assert [c.version for c in key_changes] == [2, 1]
    assert len(list_config_changes(db, limit=1)) == 1
    assert len(list_config_changes(db, niche="space")) == 1


# ---------------------------------------------------------------------------
# Repository facade
# ---------------------------------------------------------------------------


def test_repository_facade_delegates(db):
    repo = Repository(db)
    video, created = repo.upsert_video_if_new(
        Video(video_id="v1", title="T", published_at=NOW)
    )
    assert created is True
    assert repo.get_video("v1").title == "T"
    assert [v.video_id for v in repo.list_tracking_videos(now=NOW)] == ["v1"]

    snap = repo.save_snapshot(
        Snapshot(video_id="v1", source="youtube_api", view_count=5)
    )
    assert repo.get_latest_snapshot("v1", source="youtube_api").view_count == 5
    assert repo.list_snapshots("v1")[0].source == snap.source

    channel = repo.upsert_channel(Channel(channel_id="UC1", title="C"))
    assert repo.get_channel("UC1").title == "C"
    assert repo.set_channel_status("UC1", "watched").status == "watched"
    assert [c.channel_id for c in repo.list_channels(status="watched")] == [
        "UC1"
    ]
    assert channel.channel_id == "UC1"

    repo.upsert_keyword(Keyword(niche="space", term="europa"))
    assert repo.get_keyword("space", "europa").term == "europa"
    assert len(repo.list_keywords(niche="space")) == 1
    assert repo.record_keyword_result("space", "europa", 1.0).wins == 1.0

    repo.add_config_change(ConfigChangeLog(key="k", new_value=1))
    assert len(repo.list_config_changes(key="k")) == 1
