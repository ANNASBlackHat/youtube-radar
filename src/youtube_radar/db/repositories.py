"""CRUD and dedupe helpers for the YouTube Radar MongoDB collections."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Optional, Union

from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

from .models import (
    Channel,
    ChannelStatus,
    ConfigChangeLog,
    Keyword,
    KeywordOrigin,
    Snapshot,
    Video,
    VideoStatus,
    ensure_utc,
    utcnow,
)

ModelOrDict = Union[Video, dict]
ChannelOrDict = Union[Channel, dict]
SnapshotOrDict = Union[Snapshot, dict]
KeywordOrDict = Union[Keyword, dict]
ConfigChangeOrDict = Union[ConfigChangeLog, dict]


# ---------------------------------------------------------------------------
# Videos
# ---------------------------------------------------------------------------


def upsert_video_if_new(
    db: Database, video: ModelOrDict
) -> tuple[Video, bool]:
    """Insert a video only if its ``video_id`` is not already stored.

    Returns ``(video, created)`` where ``created`` is ``True`` for a newly
    inserted document.  Existing documents are never overwritten, which keeps
    the original status/reason/finding keyword intact on duplicate discovery.
    """

    model = video if isinstance(video, Video) else Video.model_validate(video)
    doc = model.to_mongo()
    try:
        result = db.videos.update_one(
            {"video_id": model.video_id},
            {"$setOnInsert": doc},
            upsert=True,
        )
        created = result.upserted_id is not None
    except DuplicateKeyError:
        # Another worker inserted the same video concurrently.
        created = False

    stored = db.videos.find_one({"video_id": model.video_id})
    return Video.from_mongo(stored), created


def get_video(db: Database, video_id: str) -> Optional[Video]:
    doc = db.videos.find_one({"video_id": video_id})
    return Video.from_mongo(doc)


def update_video_status(
    db: Database,
    video_id: str,
    status: VideoStatus,
    *,
    reason: Optional[str] = None,
    finding_keyword: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Optional[Video]:
    """Update a video's status and optional rejection/alert metadata."""

    # Validate the status literal through the model before touching Mongo.
    Video.model_validate(
        {"video_id": video_id, "status": status}
    )
    updates: dict[str, Any] = {
        "status": status,
        "updated_at": ensure_utc(now) or utcnow(),
    }
    if reason is not None:
        updates["reason"] = reason
    if finding_keyword is not None:
        updates["finding_keyword"] = finding_keyword

    db.videos.update_one({"video_id": video_id}, {"$set": updates})
    return get_video(db, video_id)


def list_videos(
    db: Database,
    *,
    status: Optional[VideoStatus] = None,
    niche: Optional[str] = None,
    channel_id: Optional[str] = None,
    limit: Optional[int] = None,
) -> list[Video]:
    query: dict[str, Any] = {}
    if status is not None:
        query["status"] = status
    if niche is not None:
        query["niche"] = niche
    if channel_id is not None:
        query["channel_id"] = channel_id

    cursor = db.videos.find(query).sort(
        [("published_at", -1), ("first_seen_at", -1)]
    )
    if limit is not None:
        cursor = cursor.limit(int(limit))
    return [Video.from_mongo(doc) for doc in cursor]


def list_tracking_videos(
    db: Database,
    max_age_hours: float = 72,
    *,
    niche: Optional[str] = None,
    now: Optional[datetime] = None,
) -> list[Video]:
    """Return ``tracking`` videos no older than ``max_age_hours``.

    Age is measured from ``published_at``; if a video has no publication time
    the age falls back to ``first_seen_at``.
    """

    current = ensure_utc(now) or utcnow()
    cutoff = current - timedelta(hours=float(max_age_hours))

    query: dict[str, Any] = {
        "status": "tracking",
        "$or": [
            {"published_at": {"$gte": cutoff}},
            {
                "published_at": None,
                "first_seen_at": {"$gte": cutoff},
            },
        ],
    }
    if niche is not None:
        query["niche"] = niche

    cursor = db.videos.find(query).sort(
        [("published_at", -1), ("first_seen_at", -1)]
    )
    return [Video.from_mongo(doc) for doc in cursor]


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------


def save_snapshot(db: Database, snapshot: SnapshotOrDict) -> Snapshot:
    """Persist a snapshot (always tagged with its source)."""

    model = (
        snapshot
        if isinstance(snapshot, Snapshot)
        else Snapshot.model_validate(snapshot)
    )
    doc = model.to_mongo()
    doc.pop("_id", None)
    db.snapshots.insert_one(doc)
    return Snapshot.from_mongo(doc)


def list_snapshots(
    db: Database,
    video_id: str,
    *,
    source: Optional[str] = None,
    limit: Optional[int] = None,
) -> list[Snapshot]:
    """List snapshots for a video in chronological order.

    Pass ``source`` to compare snapshots from the same source only.
    """

    query: dict[str, Any] = {"video_id": video_id}
    if source is not None:
        query["source"] = source
    cursor = db.snapshots.find(query).sort([("fetched_at", 1)])
    if limit is not None:
        cursor = cursor.limit(int(limit))
    return [Snapshot.from_mongo(doc) for doc in cursor]


def get_latest_snapshot(
    db: Database, video_id: str, *, source: Optional[str] = None
) -> Optional[Snapshot]:
    query: dict[str, Any] = {"video_id": video_id}
    if source is not None:
        query["source"] = source
    doc = db.snapshots.find_one(query, sort=[("fetched_at", -1)])
    return Snapshot.from_mongo(doc)


# ---------------------------------------------------------------------------
# Channels
# ---------------------------------------------------------------------------


def upsert_channel(db: Database, channel: ChannelOrDict) -> Channel:
    """Insert or update a channel keyed by ``channel_id``.

    Existing status is preserved unless the incoming payload explicitly sets
    ``status``; ``first_seen_at`` and ``created_at`` are set only on insert.
    """

    if isinstance(channel, Channel):
        model = channel
        provided = set(channel.model_fields_set)
    else:
        provided = set(channel.keys())
        model = Channel.model_validate(channel)

    now = utcnow()
    doc = model.to_mongo()
    doc["updated_at"] = now

    update_fields: dict[str, Any] = {}
    for key, value in doc.items():
        if key in {"channel_id", "created_at", "first_seen_at", "updated_at"}:
            continue
        if key == "status" and "status" not in provided:
            continue
        if value is None:
            continue
        update_fields[key] = value
    update_fields["updated_at"] = now

    insert_doc = dict(doc)
    insert_doc["status"] = model.status
    insert_doc.setdefault("first_seen_at", now)
    insert_doc.setdefault("created_at", now)
    for key in update_fields:
        insert_doc.pop(key, None)

    db.channels.update_one(
        {"channel_id": model.channel_id},
        {"$setOnInsert": insert_doc, "$set": update_fields},
        upsert=True,
    )
    stored = db.channels.find_one({"channel_id": model.channel_id})
    return Channel.from_mongo(stored)


def get_channel(db: Database, channel_id: str) -> Optional[Channel]:
    doc = db.channels.find_one({"channel_id": channel_id})
    return Channel.from_mongo(doc)


def set_channel_status(
    db: Database, channel_id: str, status: ChannelStatus
) -> Optional[Channel]:
    Channel.model_validate({"channel_id": channel_id, "status": status})
    db.channels.update_one(
        {"channel_id": channel_id},
        {"$set": {"status": status, "updated_at": utcnow()}},
    )
    return get_channel(db, channel_id)


def list_channels(
    db: Database,
    *,
    status: Optional[ChannelStatus] = None,
    niche: Optional[str] = None,
    limit: Optional[int] = None,
) -> list[Channel]:
    query: dict[str, Any] = {}
    if status is not None:
        query["status"] = status
    if niche is not None:
        query["niche"] = niche
    cursor = db.channels.find(query).sort([("first_seen_at", 1)])
    if limit is not None:
        cursor = cursor.limit(int(limit))
    return [Channel.from_mongo(doc) for doc in cursor]


# ---------------------------------------------------------------------------
# Keywords
# ---------------------------------------------------------------------------


def upsert_keyword(db: Database, keyword: KeywordOrDict) -> Keyword:
    """Insert or update a keyword keyed by ``(niche, term)``.

    Bandit counters (``wins``/``losses``) and ``created_at`` are only written
    on insert unless explicitly provided in the incoming payload.
    """

    if isinstance(keyword, Keyword):
        model = keyword
        provided = set(keyword.model_fields_set)
    else:
        provided = set(keyword.keys())
        model = Keyword.model_validate(keyword)

    now = utcnow()
    doc = model.to_mongo()
    doc["updated_at"] = now

    update_fields: dict[str, Any] = {}
    for key, value in doc.items():
        if key in {"niche", "term", "created_at", "updated_at"}:
            continue
        if key in {"wins", "losses"} and key not in provided:
            continue
        if value is None:
            continue
        update_fields[key] = value
    update_fields["updated_at"] = now

    insert_doc = dict(doc)
    insert_doc["niche"] = model.niche
    insert_doc["term"] = model.term
    insert_doc.setdefault("origin", model.origin)
    insert_doc.setdefault("created_at", now)
    for key in update_fields:
        insert_doc.pop(key, None)

    db.keywords.update_one(
        {"niche": model.niche, "term": model.term},
        {"$setOnInsert": insert_doc, "$set": update_fields},
        upsert=True,
    )
    stored = db.keywords.find_one(
        {"niche": model.niche, "term": model.term}
    )
    return Keyword.from_mongo(stored)


def get_keyword(
    db: Database, niche: str, term: str
) -> Optional[Keyword]:
    doc = db.keywords.find_one({"niche": niche, "term": term})
    return Keyword.from_mongo(doc)


def list_keywords(
    db: Database,
    *,
    niche: Optional[str] = None,
    origin: Optional[KeywordOrigin] = None,
    active_only: bool = False,
    limit: Optional[int] = None,
) -> list[Keyword]:
    query: dict[str, Any] = {}
    if niche is not None:
        query["niche"] = niche
    if origin is not None:
        query["origin"] = origin
    if active_only:
        query["active"] = True
    cursor = db.keywords.find(query).sort([("niche", 1), ("term", 1)])
    if limit is not None:
        cursor = cursor.limit(int(limit))
    return [Keyword.from_mongo(doc) for doc in cursor]


def record_keyword_result(
    db: Database,
    niche: str,
    term: str,
    reward: float,
    *,
    decay: float = 0.98,
) -> Optional[Keyword]:
    """Apply the bandit update from the spec to a keyword.

    ``wins = wins * decay + reward`` and
    ``losses = losses * decay + (1 - reward)``.  Missing counters are treated
    as zero for the arithmetic, then stored as numbers.
    """

    if not 0.0 <= float(reward) <= 1.0:
        raise ValueError("reward must be between 0 and 1")

    keyword = get_keyword(db, niche, term)
    if keyword is None:
        return None

    wins = float(keyword.wins or 0.0) * decay + float(reward)
    losses = float(keyword.losses or 0.0) * decay + (1.0 - float(reward))
    now = utcnow()
    db.keywords.update_one(
        {"niche": niche, "term": term},
        {
            "$set": {
                "wins": wins,
                "losses": losses,
                "updated_at": now,
            }
        },
    )
    return get_keyword(db, niche, term)


# ---------------------------------------------------------------------------
# Config change log
# ---------------------------------------------------------------------------


def add_config_change(
    db: Database, change: ConfigChangeOrDict
) -> ConfigChangeLog:
    model = (
        change
        if isinstance(change, ConfigChangeLog)
        else ConfigChangeLog.model_validate(change)
    )
    doc = model.to_mongo()
    doc.pop("_id", None)
    db.config_changelog.insert_one(doc)
    return ConfigChangeLog.from_mongo(doc)


def list_config_changes(
    db: Database,
    *,
    key: Optional[str] = None,
    niche: Optional[str] = None,
    limit: Optional[int] = None,
) -> list[ConfigChangeLog]:
    query: dict[str, Any] = {}
    if key is not None:
        query["key"] = key
    if niche is not None:
        query["niche"] = niche
    cursor = db.config_changelog.find(query).sort([("changed_at", -1)])
    if limit is not None:
        cursor = cursor.limit(int(limit))
    return [ConfigChangeLog.from_mongo(doc) for doc in cursor]


# ---------------------------------------------------------------------------
# Convenience facade
# ---------------------------------------------------------------------------


class Repository:
    """Object-oriented facade over the module-level repository functions."""

    def __init__(self, db: Database):
        self.db = db

    # Videos
    def upsert_video_if_new(self, video: ModelOrDict) -> tuple[Video, bool]:
        return upsert_video_if_new(self.db, video)

    def get_video(self, video_id: str) -> Optional[Video]:
        return get_video(self.db, video_id)

    def update_video_status(
        self,
        video_id: str,
        status: VideoStatus,
        *,
        reason: Optional[str] = None,
        finding_keyword: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Optional[Video]:
        return update_video_status(
            self.db,
            video_id,
            status,
            reason=reason,
            finding_keyword=finding_keyword,
            now=now,
        )

    def list_videos(self, **kwargs: Any) -> list[Video]:
        return list_videos(self.db, **kwargs)

    def list_tracking_videos(
        self, max_age_hours: float = 72, **kwargs: Any
    ) -> list[Video]:
        return list_tracking_videos(
            self.db, max_age_hours=max_age_hours, **kwargs
        )

    # Snapshots
    def save_snapshot(self, snapshot: SnapshotOrDict) -> Snapshot:
        return save_snapshot(self.db, snapshot)

    def list_snapshots(
        self, video_id: str, **kwargs: Any
    ) -> list[Snapshot]:
        return list_snapshots(self.db, video_id, **kwargs)

    def get_latest_snapshot(
        self, video_id: str, **kwargs: Any
    ) -> Optional[Snapshot]:
        return get_latest_snapshot(self.db, video_id, **kwargs)

    # Channels
    def upsert_channel(self, channel: ChannelOrDict) -> Channel:
        return upsert_channel(self.db, channel)

    def get_channel(self, channel_id: str) -> Optional[Channel]:
        return get_channel(self.db, channel_id)

    def set_channel_status(
        self, channel_id: str, status: ChannelStatus
    ) -> Optional[Channel]:
        return set_channel_status(self.db, channel_id, status)

    def list_channels(self, **kwargs: Any) -> list[Channel]:
        return list_channels(self.db, **kwargs)

    # Keywords
    def upsert_keyword(self, keyword: KeywordOrDict) -> Keyword:
        return upsert_keyword(self.db, keyword)

    def get_keyword(self, niche: str, term: str) -> Optional[Keyword]:
        return get_keyword(self.db, niche, term)

    def list_keywords(self, **kwargs: Any) -> list[Keyword]:
        return list_keywords(self.db, **kwargs)

    def record_keyword_result(
        self, niche: str, term: str, reward: float, **kwargs: Any
    ) -> Optional[Keyword]:
        return record_keyword_result(
            self.db, niche, term, reward, **kwargs
        )

    # Config changelog
    def add_config_change(
        self, change: ConfigChangeOrDict
    ) -> ConfigChangeLog:
        return add_config_change(self.db, change)

    def list_config_changes(self, **kwargs: Any) -> list[ConfigChangeLog]:
        return list_config_changes(self.db, **kwargs)


__all__ = [
    "Repository",
    "add_config_change",
    "get_channel",
    "get_keyword",
    "get_latest_snapshot",
    "get_video",
    "list_channels",
    "list_config_changes",
    "list_keywords",
    "list_snapshots",
    "list_tracking_videos",
    "list_videos",
    "record_keyword_result",
    "save_snapshot",
    "set_channel_status",
    "update_video_status",
    "upsert_channel",
    "upsert_keyword",
    "upsert_video_if_new",
]
