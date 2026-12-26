"""Pydantic models for the YouTube Radar MongoDB storage layer.

Missing values are always represented as ``None`` (never ``0``).  The models
also normalise datetimes to timezone-aware UTC values and know how to convert
themselves to/from plain MongoDB documents.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Literal, Optional

from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

#: YouTube API data must not be stored for longer than 30 days.
API_DATA_TTL_DAYS = 30
API_DATA_TTL_SECONDS = API_DATA_TTL_DAYS * 86400

VideoStatus = Literal["tracking", "rejected", "alerted"]
ChannelStatus = Literal["candidate", "watched", "favorite", "blocked"]
KeywordOrigin = Literal["seed", "algorithm", "llm"]
SnapshotSource = str


def utcnow() -> datetime:
    """Return the current time as a timezone-aware UTC datetime."""

    return datetime.now(timezone.utc)


def ensure_utc(value: Any) -> Any:
    """Normalise datetimes/ISO strings to timezone-aware UTC datetimes."""

    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return value
        return ensure_utc(parsed)
    return value


UTCDateTime = Annotated[datetime, BeforeValidator(ensure_utc)]
OptionalUTCDateTime = Optional[UTCDateTime]


class RadarModel(BaseModel):
    """Base model shared by all storage models."""

    model_config = ConfigDict(
        extra="allow",
        populate_by_name=True,
        validate_assignment=True,
    )

    def to_mongo(self, *, exclude_none: bool = False) -> dict[str, Any]:
        """Return a MongoDB-ready dictionary without ``_id``."""

        data = self.model_dump(exclude_none=exclude_none)
        data.pop("_id", None)
        return data

    @classmethod
    def from_mongo(cls, doc: Optional[dict[str, Any]]):
        """Build a model from a MongoDB document (``None`` passes through)."""

        if doc is None:
            return None
        data = dict(doc)
        data.pop("_id", None)
        return cls.model_validate(data)


class Video(RadarModel):
    """A discovered video and its lifecycle state."""

    video_id: str
    title: Optional[str] = None
    description: Optional[str] = None
    channel_id: Optional[str] = None
    channel_title: Optional[str] = None
    published_at: OptionalUTCDateTime = None
    first_seen_at: UTCDateTime = Field(default_factory=utcnow)
    status: VideoStatus = "tracking"
    reason: Optional[str] = None
    finding_keyword: Optional[str] = None
    niche: Optional[str] = None
    #: Where the video was discovered, e.g. ``youtube_search`` or ``rss``.
    source: Optional[str] = None
    url: Optional[str] = None
    thumbnail_url: Optional[str] = None
    duration_seconds: Optional[int] = None

    # YouTube API-fetched statistics. These fields expire after 30 days.
    view_count: Optional[int] = Field(
        default=None, validation_alias=AliasChoices("view_count", "views")
    )
    like_count: Optional[int] = Field(
        default=None, validation_alias=AliasChoices("like_count", "likes")
    )
    comment_count: Optional[int] = Field(
        default=None, validation_alias=AliasChoices("comment_count", "comments")
    )
    api_stats_source: Optional[str] = None
    api_stats_fetched_at: OptionalUTCDateTime = None
    api_stats_expires_at: OptionalUTCDateTime = None

    last_snapshot_at: OptionalUTCDateTime = None
    created_at: UTCDateTime = Field(default_factory=utcnow)
    updated_at: OptionalUTCDateTime = None

    @field_validator("video_id")
    @classmethod
    def _validate_video_id(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("video_id must be a non-empty string")
        return value.strip()

    @model_validator(mode="after")
    def _fill_api_stats_expiry(self) -> "Video":
        if (
            self.api_stats_fetched_at is not None
            and self.api_stats_expires_at is None
        ):
            self.api_stats_expires_at = self.api_stats_fetched_at + timedelta(
                days=API_DATA_TTL_DAYS
            )
        return self

    @property
    def views(self) -> Optional[int]:
        """Alias used by parts of the spec/pipeline."""

        return self.view_count

    @property
    def likes(self) -> Optional[int]:
        return self.like_count

    @property
    def comments(self) -> Optional[int]:
        return self.comment_count


class Channel(RadarModel):
    """A YouTube channel tracked by the radar."""

    channel_id: str
    title: Optional[str] = None
    description: Optional[str] = None
    handle: Optional[str] = None
    niche: Optional[str] = None
    source: Optional[str] = None
    status: ChannelStatus = "candidate"

    subscriber_count: Optional[int] = Field(
        default=None,
        validation_alias=AliasChoices("subscriber_count", "subscribers"),
    )
    video_count: Optional[int] = None
    recent_median_views: Optional[int] = None
    channel_created_at: OptionalUTCDateTime = None
    useful_video_count: Optional[int] = None
    last_upload_at: OptionalUTCDateTime = None
    last_checked_at: OptionalUTCDateTime = None
    first_seen_at: UTCDateTime = Field(default_factory=utcnow)

    # Channel statistics fetched from the YouTube API expire after 30 days.
    api_stats_source: Optional[str] = None
    api_stats_fetched_at: OptionalUTCDateTime = None
    api_stats_expires_at: OptionalUTCDateTime = None

    notes: Optional[str] = None
    created_at: UTCDateTime = Field(default_factory=utcnow)
    updated_at: OptionalUTCDateTime = None

    @field_validator("channel_id")
    @classmethod
    def _validate_channel_id(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("channel_id must be a non-empty string")
        return value.strip()

    @model_validator(mode="after")
    def _fill_api_stats_expiry(self) -> "Channel":
        if (
            self.api_stats_fetched_at is not None
            and self.api_stats_expires_at is None
        ):
            self.api_stats_expires_at = self.api_stats_fetched_at + timedelta(
                days=API_DATA_TTL_DAYS
            )
        return self

    @property
    def subscribers(self) -> Optional[int]:
        return self.subscriber_count


class Snapshot(RadarModel):
    """A point-in-time view of a video's statistics from one source.

    ``source`` is mandatory so comparisons never mix sources.  Snapshots are
    deleted after 30 days by the TTL index on ``fetched_at`` (and by
    :func:`youtube_radar.db.client.purge_expired_api_data`).
    """

    video_id: str
    source: SnapshotSource
    fetched_at: UTCDateTime = Field(default_factory=utcnow)
    expires_at: OptionalUTCDateTime = None

    view_count: Optional[int] = Field(
        default=None, validation_alias=AliasChoices("view_count", "views")
    )
    like_count: Optional[int] = Field(
        default=None, validation_alias=AliasChoices("like_count", "likes")
    )
    comment_count: Optional[int] = Field(
        default=None, validation_alias=AliasChoices("comment_count", "comments")
    )
    raw: Optional[dict[str, Any]] = None

    @field_validator("video_id")
    @classmethod
    def _validate_video_id(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("video_id must be a non-empty string")
        return value.strip()

    @field_validator("source")
    @classmethod
    def _validate_source(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("source must be a non-empty string")
        return value.strip()

    @model_validator(mode="after")
    def _fill_expiry(self) -> "Snapshot":
        if self.expires_at is None:
            self.expires_at = self.fetched_at + timedelta(days=API_DATA_TTL_DAYS)
        return self

    @property
    def views(self) -> Optional[int]:
        return self.view_count


class Keyword(RadarModel):
    """A discovery keyword with bandit win/loss counters."""

    niche: str
    term: str
    origin: KeywordOrigin = "seed"
    #: Discovery bucket: seed / trending / explore.
    kind: Optional[Literal["seed", "trending", "explore"]] = None
    wins: Optional[float] = None
    losses: Optional[float] = None
    active: bool = True
    paused_until: OptionalUTCDateTime = None
    last_used_at: OptionalUTCDateTime = None
    version: int = 1
    created_at: UTCDateTime = Field(default_factory=utcnow)
    updated_at: OptionalUTCDateTime = None

    @field_validator("niche", "term")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("niche and term must be non-empty strings")
        return value.strip()


class QuotaEntry(RadarModel):
    """Usage counter for a provider in a fixed time window."""

    provider: str
    window: Literal["hour", "day"] = Field(
        default="day", validation_alias=AliasChoices("window", "bucket")
    )
    window_start: UTCDateTime
    used: int = 0
    limit: Optional[int] = None
    updated_at: UTCDateTime = Field(default_factory=utcnow)

    @field_validator("provider")
    @classmethod
    def _validate_provider(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("provider must be a non-empty string")
        return value.strip()

    @field_validator("used")
    @classmethod
    def _validate_used(cls, value: int) -> int:
        if value < 0:
            raise ValueError("used must be non-negative")
        return value

    @property
    def bucket(self) -> str:
        return self.window

    @property
    def remaining(self) -> Optional[int]:
        if self.limit is None:
            return None
        return max(0, self.limit - self.used)


class ConfigChangeLog(RadarModel):
    """An append-only entry describing a configuration change."""

    key: str
    old_value: Any = None
    new_value: Any = None
    changed_by: Optional[str] = None
    reason: Optional[str] = None
    niche: Optional[str] = None
    version: Optional[int] = None
    changed_at: UTCDateTime = Field(default_factory=utcnow)

    @field_validator("key")
    @classmethod
    def _validate_key(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("key must be a non-empty string")
        return value.strip()


__all__ = [
    "API_DATA_TTL_DAYS",
    "API_DATA_TTL_SECONDS",
    "Channel",
    "ChannelStatus",
    "ConfigChangeLog",
    "Keyword",
    "KeywordOrigin",
    "QuotaEntry",
    "RadarModel",
    "Snapshot",
    "SnapshotSource",
    "UTCDateTime",
    "Video",
    "VideoStatus",
    "ensure_utc",
    "utcnow",
]
