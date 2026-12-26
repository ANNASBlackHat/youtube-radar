"""MongoDB client wrapper, index management and API-data expiry purge."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Optional

from pymongo import MongoClient
from pymongo.database import Database

from .models import API_DATA_TTL_DAYS, API_DATA_TTL_SECONDS, ensure_utc, utcnow

DEFAULT_DB_NAME = "youtube_radar"


def get_database(
    uri: str,
    db_name: str = DEFAULT_DB_NAME,
    *,
    client: Optional[MongoClient] = None,
    **client_kwargs: Any,
) -> Database:
    """Return a MongoDB database handle for ``uri`` / ``db_name``.

    ``client`` can be supplied to reuse an existing client (or a test double
    such as ``mongomock.MongoClient``).  Otherwise a new client is created with
    timezone-aware datetimes enabled.
    """

    if not db_name:
        raise ValueError("db_name must be a non-empty string")
    if not uri:
        raise ValueError("uri must be a non-empty string")
    if client is None:
        client_kwargs.setdefault("tz_aware", True)
        if "tlsCAFile" not in client_kwargs and (
            uri.startswith("mongodb+srv://") or client_kwargs.get("tls")
        ):
            try:
                import certifi

                client_kwargs["tlsCAFile"] = certifi.where()
            except ImportError:
                pass
        client = MongoClient(uri, **client_kwargs)
    return client[db_name]


def ensure_indexes(db: Database) -> dict[str, list[str]]:
    """Create all required indexes and return their names per collection."""

    created: dict[str, list[str]] = {}

    created["videos"] = [
        db.videos.create_index("video_id", unique=True, name="uniq_video_id"),
        db.videos.create_index(
            [("status", 1), ("published_at", -1)], name="status_published_at"
        ),
        db.videos.create_index(
            [("status", 1), ("first_seen_at", -1)], name="status_first_seen_at"
        ),
        db.videos.create_index("niche", name="video_niche"),
        db.videos.create_index(
            "api_stats_expires_at", name="api_stats_expires_at"
        ),
    ]

    created["channels"] = [
        db.channels.create_index("channel_id", unique=True, name="uniq_channel_id"),
        db.channels.create_index("status", name="channel_status"),
        db.channels.create_index(
            "api_stats_expires_at", name="channel_api_stats_expires_at"
        ),
    ]

    created["snapshots"] = [
        db.snapshots.create_index(
            [("video_id", 1), ("source", 1), ("fetched_at", 1)],
            name="video_source_fetched_at",
        ),
        # Policy: YouTube API-fetched snapshots expire after 30 days.
        db.snapshots.create_index(
            [("fetched_at", 1)],
            name="ttl_snapshots_fetched_at",
            expireAfterSeconds=API_DATA_TTL_SECONDS,
        ),
    ]

    created["keywords"] = [
        db.keywords.create_index(
            [("niche", 1), ("term", 1)], unique=True, name="uniq_niche_term"
        ),
        db.keywords.create_index(
            [("niche", 1), ("origin", 1)], name="niche_origin"
        ),
    ]

    created["quota_ledger"] = [
        db.quota_ledger.create_index(
            [("provider", 1), ("window", 1), ("window_start", 1)],
            unique=True,
            name="uniq_provider_window_start",
        ),
        db.quota_ledger.create_index(
            [("window_start", 1)], name="quota_window_start"
        ),
    ]

    created["config_changelog"] = [
        db.config_changelog.create_index(
            [("key", 1), ("changed_at", -1)], name="config_key_changed_at"
        ),
        db.config_changelog.create_index(
            [("changed_at", -1)], name="config_changed_at"
        ),
    ]

    return created


#: API-fetched statistic fields on ``videos`` that are removed after expiry.
VIDEO_API_STAT_FIELDS = (
    "view_count",
    "like_count",
    "comment_count",
    "api_stats_source",
    "api_stats_fetched_at",
    "api_stats_expires_at",
)

#: API-fetched statistic fields on ``channels`` that are removed after expiry.
CHANNEL_API_STAT_FIELDS = (
    "subscriber_count",
    "video_count",
    "api_stats_source",
    "api_stats_fetched_at",
    "api_stats_expires_at",
)


def purge_expired_api_data(
    db: Database, *, now: Optional[datetime] = None
) -> dict[str, int]:
    """Explicitly remove YouTube API data older than 30 days.

    MongoDB's TTL monitor deletes expired ``snapshots`` asynchronously; this
    helper performs the same cleanup immediately and also strips expired API
    statistics from ``videos`` and ``channels`` while keeping the documents
    themselves (and their non-stat fields) intact.

    Returns counts of affected documents.
    """

    current = ensure_utc(now) or utcnow()
    cutoff = current - timedelta(days=API_DATA_TTL_DAYS)

    snapshot_filter = {
        "$or": [
            {"fetched_at": {"$lt": cutoff}},
            {"expires_at": {"$lte": current}},
        ]
    }
    snapshots_result = db.snapshots.delete_many(snapshot_filter)

    video_filter = {
        "$or": [
            {"api_stats_expires_at": {"$lte": current}},
            {"api_stats_fetched_at": {"$lt": cutoff}},
        ]
    }
    video_unset = {field: "" for field in VIDEO_API_STAT_FIELDS}
    videos_result = db.videos.update_many(video_filter, {"$unset": video_unset})

    channel_filter = {
        "$or": [
            {"api_stats_expires_at": {"$lte": current}},
            {"api_stats_fetched_at": {"$lt": cutoff}},
        ]
    }
    channel_unset = {field: "" for field in CHANNEL_API_STAT_FIELDS}
    channels_result = db.channels.update_many(
        channel_filter, {"$unset": channel_unset}
    )

    return {
        "snapshots_deleted": int(snapshots_result.deleted_count),
        "videos_purged": int(videos_result.modified_count),
        "channels_purged": int(channels_result.modified_count),
    }


__all__ = [
    "DEFAULT_DB_NAME",
    "CHANNEL_API_STAT_FIELDS",
    "VIDEO_API_STAT_FIELDS",
    "ensure_indexes",
    "get_database",
    "purge_expired_api_data",
]
