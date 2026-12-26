"""Base types and the SourceAdapter protocol for swappable data sources.

Every adapter normalizes raw source data into :class:`NormalizedVideo` and
:class:`NormalizedSnapshot` dataclasses. A value that a source does not
provide MUST be ``None`` -- never ``0``.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class AdapterCapabilities:
    """Static capability declaration of a source adapter.

    Adapters use this to tell the pipeline what they can and cannot do, so
    callers can pick sensible query parameters and detect missing capabilities
    instead of assuming uniform behavior.
    """

    source_name: str
    supports_time_window: bool
    supports_recency_sort: bool
    supports_keyword_search: bool = False
    supports_channel_feed: bool = False
    supports_views_stats: bool = False
    notes: str = ""


@dataclass
class NormalizedVideo:
    """One discovered/retrieved video, normalized across adapters.

    All optional fields default to ``None``. Missing source data must be
    left as ``None`` and never coerced to ``0`` -- ``0`` is a real count.
    """

    video_id: str
    title: str | None = None
    channel_id: str | None = None
    channel_title: str | None = None
    published_at: _dt.datetime | None = None
    duration_seconds: int | None = None
    view_count: int | None = None
    like_count: int | None = None
    comment_count: int | None = None
    thumbnail_url: str | None = None
    description: str | None = None
    tags: list[str] = field(default_factory=list)
    made_for_kids: bool | None = None
    language: str | None = None
    keywords: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        """Stable identity used for deduplication."""
        return self.video_id

    def to_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        for k in ("published_at",):
            if isinstance(d.get(k), _dt.datetime):
                d[k] = d[k].isoformat()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "NormalizedVideo":
        allowed = {f for f in cls.__dataclass_fields__ if f != "video_id"}
        kwargs: dict[str, Any] = {"video_id": d["video_id"]}
        for k, v in d.items():
            if k not in allowed:
                continue
            if k == "published_at" and isinstance(v, str):
                try:
                    v = _dt.datetime.fromisoformat(v)
                except ValueError:
                    v = None
            kwargs[k] = v
        return cls(**kwargs)


@dataclass
class NormalizedSnapshot:
    """A point-in-time stat reading for a video, tagged with its source.

    Snapshots must never be mixed across sources when comparing; the
    ``source`` field makes the provenance explicit.
    """

    video_id: str
    source: str
    captured_at: _dt.datetime | None = None
    view_count: int | None = None
    like_count: int | None = None
    comment_count: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        if isinstance(d.get("captured_at"), _dt.datetime):
            d["captured_at"] = d["captured_at"].isoformat()
        return d


@dataclass
class NormalizedChannel:
    """Normalized channel metadata returned by channel lookup adapters."""

    channel_id: str
    title: str | None = None
    description: str | None = None
    handle: str | None = None
    subscriber_count: int | None = None
    video_count: int | None = None
    view_count: int | None = None
    published_at: _dt.datetime | None = None
    source: str = "youtube_api"


@dataclass(frozen=True)
class SearchQuery:
    """Normalized keyword search request.

    ``published_after`` is ``None`` for "no time-window constraint" (adapters
    that cannot honor time windows are expected to note this via
    :class:`AdapterCapabilities` and ignore it).
    """

    keyword: str
    order: str = "relevance"  # "relevance" | "date" | "viewCount"
    published_after: _dt.datetime | None = None
    region_code: str = "US"
    language: str = "en"
    max_results: int = 50

    def published_after_rfc3339(self) -> str | None:
        if self.published_after is None:
            return None
        return self.published_after.astimezone(_dt.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )


class DiscoveryError(Exception):
    """Adapter-level failure (auth, quota, network, upstream error)."""

    def __init__(self, message: str, *, status: int | None = None,
                 reason: str | None = None):
        super().__init__(message)
        self.status = status
        self.reason = reason


@runtime_checkable
class SourceAdapter(Protocol):
    """Protocol every swappable adapter must implement.

    Implementations MUST be stateless with respect to callers: each call is
    independent and the adapter returns normalized dataclasses.
    """

    capabilities: AdapterCapabilities

    async def search(self, query: SearchQuery) -> list[NormalizedVideo]:
        """Run a keyword search. Raises :class:`DiscoveryError` on failure.

        Returned videos have only the fields the search endpoint exposes
        (``view_count``, ``like_count`` etc. may be ``None`` here; call
        :meth:`fetch_video` for full details).
        """
        ...

    async def fetch_video(self, video_id: str) -> NormalizedVideo:
        """Fetch full details for one video (stats, status, etc.)."""
        ...

    async def batch_get_stats(
        self, video_ids: list[str]
    ) -> dict[str, NormalizedSnapshot]:
        """Fetch current stats for up to a batch of videos.

        Implementations chunk internally as needed (the YouTube API caps
        batch calls at 50 ids). Returns a mapping of video_id -> snapshot;
        ids the source no longer knows about are simply omitted.
        """
        ...

    async def watch_channel(
        self, channel_id: str, *, limit: int = 20
    ) -> list[NormalizedVideo]:
        """List recent videos from a channel (or its long-form playlist).

        Adapters without channel support raise
        :class:`DiscoveryError` with ``reason="unsupported"``.
        """
        ...
