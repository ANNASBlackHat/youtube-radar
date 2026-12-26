"""Missed-video tracking for the YouTube Radar.

A *missed video* is something the radar should have surfaced but did not:
either a video explicitly recorded as missed (owner noticed it, or a
watched channel published it before the radar picked it up) or a rising
video from a watched channel that was not alerted in time.

Records live in the ``missed_videos`` collection so the weekly metrics
report can count them and show a sample to Telegram.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Optional

from pymongo.database import Database

from youtube_radar.db.models import ensure_utc, utcnow

#: Name of the MongoDB collection holding missed-video records.
MISSED_VIDEOS_COLLECTION = "missed_videos"


@dataclass
class MissedVideo:
    """A video the radar missed or failed to alert on time."""

    video_id: str
    #: Why it is considered missed, e.g. ``"recorded_missed"`` or
    #: ``"rising_video_not_alerted"``.
    reason: str = "recorded_missed"
    title: Optional[str] = None
    channel_id: Optional[str] = None
    channel_title: Optional[str] = None
    niche: Optional[str] = None
    url: Optional[str] = None
    published_at: Optional[datetime] = None
    views: Optional[int] = None
    recorded_at: datetime = field(default_factory=utcnow)
    # Free-form extras (e.g. view speed, days since publish).
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mongo(cls, doc: Optional[dict[str, Any]]) -> Optional["MissedVideo"]:
        if doc is None:
            return None
        data = dict(doc)
        data.pop("_id", None)
        data.pop("extra", None)
        extra = dict(doc.get("extra") or {})
        # ``extra`` is stored nested under the key "extra".
        data.pop("reason", None)
        known = {
            "video_id": str(data.pop("video_id", "")),
            "reason": str(data.pop("reason", "recorded_missed")),
            "title": data.pop("title", None),
            "channel_id": data.pop("channel_id", None),
            "channel_title": data.pop("channel_title", None),
            "niche": data.pop("niche", None),
            "url": data.pop("url", None),
            "published_at": ensure_utc(data.pop("published_at", None)),
            "views": data.pop("views", None),
            "recorded_at": ensure_utc(data.pop("recorded_at", None)) or utcnow(),
        }
        extra.update(data)
        return cls(**{**known, "extra": extra})

    def to_mongo(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "video_id": self.video_id,
            "reason": self.reason,
            "title": self.title,
            "channel_id": self.channel_id,
            "channel_title": self.channel_title,
            "niche": self.niche,
            "url": self.url,
            "published_at": self.published_at,
            "views": self.views,
            "recorded_at": self.recorded_at,
            "extra": self.extra,
        }
        # Drop None keys so lookups by absence stay meaningful.
        return {key: value for key, value in doc.items() if value is not None}

    def __dict__(self) -> dict[str, Any]:  # pragma: no cover - alias
        return asdict(self)


def _collection(db: Database):
    """Return the ``missed_videos`` collection of a database handle.

    Accepts a pymongo or mongomock ``Database`` (attribute-style access),
    a mapping-like handle (``db["missed_videos"]``) or an already-resolved
    collection object whose class name contains ``collection``.
    """

    if hasattr(db, "missed_videos"):
        return db.missed_videos
    if hasattr(db, "__getitem__"):
        return db[MISSED_VIDEOS_COLLECTION]
    # A collection was passed directly; trust it.
    cls_name = type(db).__name__.lower()
    if "collection" in cls_name:
        return db
    raise TypeError(
        "expected a pymongo/mongomock Database or a "
        f"{MISSED_VIDEOS_COLLECTION!r} collection, got {type(db).__name__}"
    )


def record_missed_video(
    db: Database,
    video_id: str,
    *,
    reason: str = "recorded_missed",
    title: Optional[str] = None,
    channel_id: Optional[str] = None,
    channel_title: Optional[str] = None,
    niche: Optional[str] = None,
    url: Optional[str] = None,
    published_at: Optional[datetime] = None,
    views: Optional[int] = None,
    extra: Optional[dict[str, Any]] = None,
    now: Optional[datetime] = None,
) -> MissedVideo:
    """Record a missed video in the ``missed_videos`` collection.

    Recording is idempotent per ``(video_id, reason)``: re-recording the
    same pair returns the existing record with its original ``recorded_at``.
    """

    if not str(video_id or "").strip():
        raise ValueError("video_id must be a non-empty string")

    recorded_at = ensure_utc(now) or utcnow()
    collection = _collection(db)

    existing = collection.find_one({"video_id": video_id, "reason": reason})
    if existing is not None:
        return MissedVideo.from_mongo(existing)

    record = MissedVideo(
        video_id=video_id.strip(),
        reason=reason,
        title=title,
        channel_id=channel_id,
        channel_title=channel_title,
        niche=niche,
        url=url,
        published_at=ensure_utc(published_at),
        views=views,
        recorded_at=recorded_at,
        extra=dict(extra or {}),
    )
    collection.insert_one(record.to_mongo())
    return record


def list_missed_videos(
    db: Database,
    *,
    niche: Optional[str] = None,
    since: Optional[datetime] = None,
    limit: Optional[int] = None,
) -> list[MissedVideo]:
    """List missed-video records, newest first.

    ``since`` filters on ``recorded_at``; ``niche`` narrows to one niche.
    """

    query: dict[str, Any] = {}
    if niche is not None:
        query["niche"] = niche
    if since is not None:
        query["recorded_at"] = {"$gte": ensure_utc(since)}

    cursor = _collection(db).find(query).sort([("recorded_at", -1)])
    if limit is not None:
        cursor = cursor.limit(int(limit))
    return [item for item in (MissedVideo.from_mongo(doc) for doc in cursor) if item]


__all__ = [
    "MISSED_VIDEOS_COLLECTION",
    "MissedVideo",
    "list_missed_videos",
    "record_missed_video",
]
