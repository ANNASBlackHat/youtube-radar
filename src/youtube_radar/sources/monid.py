"""Monid API adapter for transcripts, comments, and channel lookups.

Monid's free tier is capped at 50 calls/hour and 200 calls/day (enforced via
:class:`youtube_radar.db.quota.QuotaLedger` with ``provider="monid"``) and
protected by :class:`youtube_radar.db.circuit_breaker.CircuitBreaker`.

IMPORTANT: Monid search cannot sort by date, so this adapter MUST NOT be used
to discover new uploads (``supports_recency_sort=False``,
``supports_time_window=False``, ``supports_keyword_search=False``).

Every missing value is represented as ``None`` -- never ``0``.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx

from youtube_radar.db.circuit_breaker import CircuitBreaker
from youtube_radar.db.quota import QuotaExceededError, QuotaLedger
from youtube_radar.sources.base import (
    AdapterCapabilities,
    DiscoveryError,
    NormalizedSnapshot,
    NormalizedVideo,
    SearchQuery,
)

PROVIDER_NAME = "monid"
_DEFAULT_API_BASE = "https://api.monid.io/v1"

_CAPABILITIES = AdapterCapabilities(
    source_name=PROVIDER_NAME,
    supports_time_window=False,
    supports_recency_sort=False,
    supports_keyword_search=False,
    supports_channel_feed=False,
    supports_views_stats=False,
    notes=(
        "Monid API for transcripts, comments, and channel lookup. "
        "Free tier: 50 calls/hour, 200 calls/day. "
        "Search cannot sort by date; do not use for finding new uploads."
    ),
)


# --------------------------------------------------------------------- #
# Parsing helpers (preserve 0 as int; missing/invalid -> None)
# --------------------------------------------------------------------- #


def _int_or_none(raw: Any) -> int | None:
    """Convert a count to ``int``, preserving ``0`` and returning ``None`` when missing."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _str_or_none(raw: Any) -> str | None:
    """Return a non-empty string or ``None``."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        return str(raw)
    return raw if raw.strip() else None


def _bool_or_none(raw: Any) -> bool | None:
    """Return a ``bool`` when explicitly provided, else ``None``."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    return None


def _parse_datetime(raw: Any) -> _dt.datetime | None:
    """Parse ISO-8601 string, unix epoch seconds, or datetime to UTC datetime."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, _dt.datetime):
        if raw.tzinfo is None:
            return raw.replace(tzinfo=_dt.timezone.utc)
        return raw.astimezone(_dt.timezone.utc)
    if isinstance(raw, (int, float)):
        try:
            return _dt.datetime.fromtimestamp(raw, tz=_dt.timezone.utc)
        except (OSError, OverflowError, ValueError):
            return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            dt = _dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_dt.timezone.utc)
        return dt.astimezone(_dt.timezone.utc)
    return None


# --------------------------------------------------------------------- #
# Enrichment dataclasses (all optional fields default to None)
# --------------------------------------------------------------------- #


@dataclass
class TranscriptResult:
    """Normalized transcript response for a YouTube video."""

    video_id: str
    source: str | None = None
    text: str | None = None
    language: str | None = None
    is_auto_generated: bool | None = None
    segments: list[dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "source": self.source,
            "text": self.text,
            "language": self.language,
            "is_auto_generated": self.is_auto_generated,
            "segments": self.segments,
        }


@dataclass
class CommentItem:
    """Normalized single YouTube comment."""

    comment_id: str | None = None
    video_id: str | None = None
    author: str | None = None
    author_channel_id: str | None = None
    text: str | None = None
    like_count: int | None = None
    reply_count: int | None = None
    published_at: _dt.datetime | None = None
    is_pinned: bool | None = None
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "comment_id": self.comment_id,
            "video_id": self.video_id,
            "author": self.author,
            "author_channel_id": self.author_channel_id,
            "text": self.text,
            "like_count": self.like_count,
            "reply_count": self.reply_count,
            "published_at": (
                self.published_at.isoformat()
                if isinstance(self.published_at, _dt.datetime)
                else None
            ),
            "is_pinned": self.is_pinned,
            "source": self.source,
        }


@dataclass
class ChannelLookupResult:
    """Normalized channel metadata lookup result."""

    channel_id: str | None = None
    title: str | None = None
    handle: str | None = None
    description: str | None = None
    subscriber_count: int | None = None
    video_count: int | None = None
    view_count: int | None = None
    created_at: _dt.datetime | None = None
    thumbnail_url: str | None = None
    country: str | None = None
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel_id": self.channel_id,
            "title": self.title,
            "handle": self.handle,
            "description": self.description,
            "subscriber_count": self.subscriber_count,
            "video_count": self.video_count,
            "view_count": self.view_count,
            "created_at": (
                self.created_at.isoformat()
                if isinstance(self.created_at, _dt.datetime)
                else None
            ),
            "thumbnail_url": self.thumbnail_url,
            "country": self.country,
            "source": self.source,
        }


# --------------------------------------------------------------------- #
# Adapter
# --------------------------------------------------------------------- #


class MonidAdapter:
    """HTTP adapter for Monid enrichment endpoints (transcript, comments, channel).

    Enforces:
    - :class:`QuotaLedger` under ``provider="monid"`` (50/hr, 200/day).
    - :class:`CircuitBreaker` under ``provider="monid"``.
    - Explicit ``missing_credentials`` error when ``api_key`` is absent.
    - Explicit ``unsupported`` error for discovery/search operations.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        api_base: str = _DEFAULT_API_BASE,
        quota: QuotaLedger | None = None,
        breaker: CircuitBreaker | None = None,
        provider: str = PROVIDER_NAME,
        client: httpx.AsyncClient | None = None,
        transport: Any = None,
        timeout: float = 30.0,
    ) -> None:
        self.capabilities = _CAPABILITIES
        self._api_key = api_key
        self._quota = quota
        self._breaker = breaker
        self._provider = provider
        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            kwargs: dict[str, Any] = {}
            if transport is not None:
                kwargs["transport"] = transport
            self._client = httpx.AsyncClient(
                base_url=api_base,
                timeout=httpx.Timeout(timeout, connect=min(10.0, timeout)),
                **kwargs,
            )
            self._owns_client = True

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> "MonidAdapter":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    # ------------------------------------------------------------------ #
    # SourceAdapter protocol -- discovery/search intentionally disabled
    # ------------------------------------------------------------------ #

    async def search(self, query: SearchQuery) -> list[NormalizedVideo]:
        raise DiscoveryError(
            "Monid search cannot sort by date and must not be used for new-upload discovery",
            reason="unsupported",
        )

    async def fetch_video(self, video_id: str) -> NormalizedVideo:
        raise DiscoveryError(
            "Monid adapter does not support fetch_video",
            reason="unsupported",
        )

    async def batch_get_stats(
        self, video_ids: list[str]
    ) -> dict[str, NormalizedSnapshot]:
        raise DiscoveryError(
            "Monid adapter does not support batch_get_stats",
            reason="unsupported",
        )

    async def watch_channel(
        self, channel_id: str, *, limit: int = 20
    ) -> list[NormalizedVideo]:
        raise DiscoveryError(
            "Monid adapter does not support watch_channel",
            reason="unsupported",
        )

    # ------------------------------------------------------------------ #
    # Enrichment endpoints
    # ------------------------------------------------------------------ #

    async def fetch_transcript(
        self, video_id: str, *, language: str | None = None
    ) -> TranscriptResult:
        """Fetch a video transcript from Monid."""
        params: dict[str, Any] = {}
        if language:
            params["language"] = language
        data = await self._get(
            f"/videos/{quote(video_id, safe='')}/transcript",
            params=params,
        )
        if not isinstance(data, dict):
            raise DiscoveryError(
                "Monid returned unexpected transcript payload",
                reason="invalid_response",
            )
        raw_segments = data.get("segments")
        segments: list[dict[str, Any]] | None = None
        if isinstance(raw_segments, list) and len(raw_segments) > 0:
            segments = [dict(s) for s in raw_segments if isinstance(s, dict)]
            if not segments:
                segments = None

        text = _str_or_none(data.get("text"))
        if text is None and segments is not None:
            joined = " ".join(
                s["text"].strip()
                for s in segments
                if isinstance(s.get("text"), str) and s["text"].strip()
            )
            text = joined or None

        is_auto = data.get("is_auto_generated")
        if is_auto is None:
            is_auto = data.get("isAutoGenerated")
        if is_auto is None:
            is_auto = data.get("auto_generated")

        return TranscriptResult(
            video_id=_str_or_none(data.get("video_id")) or video_id,
            source=self._provider,
            text=text,
            language=_str_or_none(data.get("language")),
            is_auto_generated=_bool_or_none(is_auto),
            segments=segments,
        )

    async def fetch_comments(
        self, video_id: str, *, limit: int = 50
    ) -> list[CommentItem]:
        """Fetch top comments for a video from Monid."""
        params: dict[str, Any] = {"limit": limit}
        data = await self._get(
            f"/videos/{quote(video_id, safe='')}/comments",
            params=params,
        )
        if isinstance(data, list):
            raw_items = data
        elif isinstance(data, dict):
            raw_items = data.get("comments")
            if raw_items is None:
                raw_items = data.get("items")
            if raw_items is None:
                raw_items = []
        else:
            raise DiscoveryError(
                "Monid returned unexpected comments payload",
                reason="invalid_response",
            )
        if not isinstance(raw_items, list):
            raise DiscoveryError(
                "Monid comments payload is not a list",
                reason="invalid_response",
            )

        out: list[CommentItem] = []
        for item in raw_items[:limit] if limit > 0 else []:
            if not isinstance(item, dict):
                continue
            like_raw = (
                item.get("like_count")
                if "like_count" in item
                else item.get("likeCount", item.get("likes"))
            )
            reply_raw = (
                item.get("reply_count")
                if "reply_count" in item
                else item.get("replyCount", item.get("replies"))
            )
            published_raw = (
                item.get("published_at")
                if "published_at" in item
                else item.get("publishedAt", item.get("timestamp"))
            )
            pinned_raw = (
                item.get("is_pinned")
                if "is_pinned" in item
                else item.get("isPinned")
            )
            out.append(
                CommentItem(
                    comment_id=_str_or_none(item.get("comment_id") or item.get("id")),
                    video_id=_str_or_none(item.get("video_id")) or video_id,
                    author=_str_or_none(item.get("author") or item.get("author_name")),
                    author_channel_id=_str_or_none(
                        item.get("author_channel_id") or item.get("authorChannelId")
                    ),
                    text=_str_or_none(
                        item.get("text") if "text" in item else item.get("content")
                    ),
                    like_count=_int_or_none(like_raw),
                    reply_count=_int_or_none(reply_raw),
                    published_at=_parse_datetime(published_raw),
                    is_pinned=_bool_or_none(pinned_raw),
                    source=self._provider,
                )
            )
        return out

    async def fetch_channel(
        self, channel_id_or_handle: str
    ) -> ChannelLookupResult:
        """Look up metadata for a YouTube channel by ID or ``@handle``."""
        target = quote(channel_id_or_handle, safe="@")
        data = await self._get(f"/channels/{target}", params={})
        if not isinstance(data, dict):
            raise DiscoveryError(
                "Monid returned unexpected channel payload",
                reason="invalid_response",
            )
        subs_raw = (
            data.get("subscriber_count")
            if "subscriber_count" in data
            else data.get("subscriberCount", data.get("subscribers"))
        )
        videos_raw = (
            data.get("video_count")
            if "video_count" in data
            else data.get("videoCount")
        )
        views_raw = (
            data.get("view_count")
            if "view_count" in data
            else data.get("viewCount")
        )
        created_raw = (
            data.get("created_at")
            if "created_at" in data
            else data.get("published_at", data.get("publishedAt"))
        )
        return ChannelLookupResult(
            channel_id=_str_or_none(data.get("channel_id") or data.get("id")),
            title=_str_or_none(data.get("title") or data.get("name")),
            handle=_str_or_none(
                data.get("handle") or data.get("custom_url") or data.get("customUrl")
            ),
            description=_str_or_none(data.get("description")),
            subscriber_count=_int_or_none(subs_raw),
            video_count=_int_or_none(videos_raw),
            view_count=_int_or_none(views_raw),
            created_at=_parse_datetime(created_raw),
            thumbnail_url=_str_or_none(
                data.get("thumbnail_url") or data.get("thumbnailUrl")
            ),
            country=_str_or_none(data.get("country")),
            source=self._provider,
        )

    # ------------------------------------------------------------------ #
    # Internal HTTP + quota + circuit breaker
    # ------------------------------------------------------------------ #

    def _auth_headers(self) -> dict[str, str]:
        if not self._api_key or not self._api_key.strip():
            raise DiscoveryError(
                "Monid adapter requires an API key",
                reason="missing_credentials",
            )
        return {"Authorization": f"Bearer {self._api_key.strip()}"}

    async def _get(self, path: str, *, params: dict[str, Any]) -> Any:
        headers = self._auth_headers()

        if self._breaker is not None and not self._breaker.allow_request(
            self._provider
        ):
            raise DiscoveryError(
                f"circuit breaker open for provider {self._provider!r}",
                reason="circuit_open",
            )

        if self._quota is not None:
            try:
                self._quota.consume(self._provider, cost=1)
            except QuotaExceededError as exc:
                raise DiscoveryError(
                    str(exc),
                    reason="quota_exceeded",
                ) from exc

        try:
            resp = await self._client.get(path, params=params, headers=headers)
        except httpx.HTTPError as exc:
            if self._breaker is not None:
                self._breaker.record_failure(self._provider)
            raise DiscoveryError(
                f"Monid network error: {exc}",
                reason="network",
            ) from exc

        if resp.status_code == 404:
            raise DiscoveryError(
                f"Monid resource not found: {path}",
                status=404,
                reason="not_found",
            )

        if resp.status_code == 429:
            if self._breaker is not None:
                self._breaker.record_failure(self._provider)
            raise DiscoveryError(
                f"Monid rate limit exceeded (429): {resp.text[:200]}",
                status=429,
                reason="rate_limited",
            )

        if resp.status_code >= 400:
            if self._breaker is not None:
                self._breaker.record_failure(self._provider)
            reason = "upstream_error" if resp.status_code >= 500 else "http_error"
            raise DiscoveryError(
                f"Monid API error {resp.status_code}: {resp.text[:200]}",
                status=resp.status_code,
                reason=reason,
            )

        try:
            payload = resp.json()
        except ValueError as exc:
            if self._breaker is not None:
                self._breaker.record_failure(self._provider)
            raise DiscoveryError(
                f"Monid returned invalid JSON: {exc}",
                status=resp.status_code,
                reason="invalid_response",
            ) from exc

        if self._breaker is not None:
            self._breaker.record_success(self._provider)
        return payload


__all__ = [
    "ChannelLookupResult",
    "CommentItem",
    "MonidAdapter",
    "PROVIDER_NAME",
    "TranscriptResult",
]
