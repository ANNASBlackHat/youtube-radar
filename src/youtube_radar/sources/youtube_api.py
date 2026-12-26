"""Official YouTube Data API v3 adapter (httpx-based)."""

from __future__ import annotations

import datetime as _dt
import re as _re
from typing import Any

import httpx

from youtube_radar.sources.base import (
    AdapterCapabilities,
    DiscoveryError,
    NormalizedChannel,
    NormalizedSnapshot,
    NormalizedVideo,
    SearchQuery,
)

_DEFAULT_API = "https://www.googleapis.com/youtube/v3"

_CAPABILITIES = AdapterCapabilities(
    source_name="youtube_api",
    supports_time_window=True,
    supports_recency_sort=True,
    supports_keyword_search=True,
    supports_channel_feed=True,
    supports_views_stats=True,
    notes="YouTube Data API v3; long-form only (videoDuration medium+long).",
)


def _parse_iso8601(value: str | None) -> _dt.datetime | None:
    """Parse ISO-8601 (``2024-01-01T00:00:00Z``) to an aware datetime.

    Returns ``None`` when the input is missing or unparseable -- never 0.
    """
    if not value:
        return None
    try:
        dt = _dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_dt.timezone.utc)
    return dt


_DURATION_RE = _re.compile(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$")


def _parse_iso8601_duration(value: str | None) -> int | None:
    """Parse ISO-8601 duration (``PT1H``, ``PT1H30M``) to seconds.

    Returns ``None`` when missing/unparseable -- never 0.
    """
    if not value:
        return None
    m = _DURATION_RE.match(value.strip())
    if not m:
        return None
    h, mm, s = m.groups()
    total = (int(h) * 3600 if h else 0) + (int(mm) * 60 if mm else 0) + (int(s) if s else 0)
    return total or None


def _int_or_none(raw: Any) -> int | None:
    """Convert a stats value to int, preserving None for missing fields."""
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


class YouTubeAPIAdapter:
    """Adapter over the official YouTube Data API v3.

    - Keyword discovery via ``search.list`` with ``order="date"`` or
      ``order="viewCount"``, ``publishedAfter`` (default 48h window),
      ``relevanceLanguage="en"`` and long-form only (``medium`` + ``long``;
      shorts excluded).
    - Video details via ``videos.list`` (snippet, contentDetails, statistics,
      status including ``madeForKids``).
    - View snapshots via batched ``videos.list`` calls (up to 50 ids/call).
    - Playlist fallback via ``playlistItems.list`` for watched channels.

    The adapter is transport-pluggable for testing: pass ``transport`` (any
    ``httpx.MockTransport``-compatible callable or ``httpx`` transport) to
    point it at canned responses.
    """

    def __init__(
        self,
        api_key: str | None,
        *,
        api_base: str = _DEFAULT_API,
        client: httpx.AsyncClient | None = None,
        transport: Any = None,
    ) -> None:
        self.capabilities = _CAPABILITIES
        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            kwargs: dict[str, Any] = {}
            if transport is not None:
                kwargs["transport"] = transport
            self._client = httpx.AsyncClient(
                base_url=api_base,
                timeout=httpx.Timeout(30.0, connect=10.0),
                **kwargs,
            )
            self._owns_client = True
        self._api_key = api_key

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #
    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> "YouTubeAPIAdapter":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _auth_params(self) -> dict[str, str]:
        if not self._api_key:
            raise DiscoveryError(
                "YouTube Data API adapter requires an API key",
                reason="missing_credentials",
            )
        return {"key": self._api_key}

    async def _get(
        self, path: str, *, params: dict[str, Any]
    ) -> dict[str, Any]:
        merged: dict[str, Any] = {**params}
        merged.update(self._auth_params())
        try:
            resp = await self._client.get(path, params=merged)
        except httpx.HTTPError as exc:  # network-level failure
            raise DiscoveryError(f"network error: {exc}", reason="network") from exc
        if resp.status_code >= 400:
            reason = "unknown"
            try:
                err = resp.json()
                reason = (
                    err.get("error", {}).get("code")
                    if isinstance(err.get("error"), dict)
                    else err.get("error")
                ) or reason
                if err.get("error", {}).get("errors"):
                    reason = str(err["error"]["errors"][0].get("reason", reason))
            except (ValueError, KeyError, TypeError):
                pass
            raise DiscoveryError(
                f"YouTube API error {resp.status_code}: {resp.text[:200]}",
                status=resp.status_code,
                reason=str(reason),
            )
        return resp.json()

    @staticmethod
    def _video_item_to_normalized(item: dict[str, Any]) -> NormalizedVideo:
        """Map a raw ``videos.list`` item to a :class:`NormalizedVideo`."""
        snippet = item.get("snippet", {})
        content = item.get("contentDetails", {})
        stats = item.get("statistics", {})
        status = item.get("status", {})

        duration_seconds = _parse_iso8601_duration(content.get("duration"))
        if duration_seconds is None:
            duration_seconds = _parse_iso8601_duration(content.get("durationIso8601"))

        made_for_kids: bool | None = None
        raw_kids = status.get("madeForKids")
        if raw_kids is not None:
            made_for_kids = bool(raw_kids)

        owner = (snippet.get("owner") or {}) if isinstance(snippet.get("owner"), dict) else {}
        tags = list(snippet.get("tags") or [])
        owner_refs = snippet.get("ownerId")
        channel_id = (
            snippet.get("channelId")
            or owner.get("channelId")
            or owner_refs
            or None
        )

        return NormalizedVideo(
            video_id=item.get("id", ""),
            title=snippet.get("title"),
            channel_id=channel_id,
            channel_title=snippet.get("channelTitle") or owner.get("displayName"),
            published_at=_parse_iso8601(snippet.get("publishedAt")),
            duration_seconds=duration_seconds,
            view_count=_int_or_none(stats.get("viewCount")),
            like_count=_int_or_none(stats.get("likeCount")),
            comment_count=_int_or_none(stats.get("commentCount")),
            thumbnail_url=(
                (snippet.get("thumbnails") or {}).get("medium", {}).get("url")
            ),
            description=snippet.get("description"),
            tags=tags,
            made_for_kids=made_for_kids,
            language=snippet.get("defaultLanguage") or snippet.get("language"),
        )

    @staticmethod
    def _search_item_to_normalized(item: dict[str, Any]) -> NormalizedVideo:
        """Map a raw ``search.list`` item to a partial :class:`NormalizedVideo`.

        ``search.list`` does not return stats; those fields stay ``None``
        (never 0) and must be enriched via :meth:`fetch_video`.
        """
        vid = ((item.get("id") or {}).get("videoId")) or ""
        snippet = item.get("snippet", {})
        return NormalizedVideo(
            video_id=vid,
            title=snippet.get("title"),
            channel_title=snippet.get("channelTitle"),
            published_at=_parse_iso8601(snippet.get("publishedAt")),
            duration_seconds=None,
            view_count=None,
            like_count=None,
            comment_count=None,
            thumbnail_url=(
                (snippet.get("thumbnails") or {}).get("medium", {}).get("url")
            ),
            description=snippet.get("description"),
        )

    # ------------------------------------------------------------------ #
    # SourceAdapter protocol
    # ------------------------------------------------------------------ #
    async def search(self, query: SearchQuery) -> list[NormalizedVideo]:
        """Keyword discovery via ``search.list``.

        Long-form only: ``videoDuration`` is set to ``medium``, which is the
        API's smallest bucket that excludes shorts (shorts are < 60s and do
        not appear in ``medium``). This keeps medium- and long-length
        long-form content while filtering out shorts.

        The query's ``order`` maps to the API's ``order`` parameter
        (``relevance``, ``date``, or ``viewCount``) and ``published_after``
        maps to ``publishedAfter``.
        """
        params: dict[str, Any] = {
            "part": "snippet",
            "type": "video",
            "order": query.order,
            "q": query.keyword,
            "relevanceLanguage": query.language or "en",
            "regionCode": query.region_code,
            "maxResults": min(query.max_results, 50),
            # "medium" = videos 4 min+ ; excludes shorts (< 60s) per the
            # API docs. Long-form only per owner requirement.
            "videoDuration": "medium",
        }
        published_after_rfc3339 = query.published_after_rfc3339()
        if published_after_rfc3339:
            params["publishedAfter"] = published_after_rfc3339

        data = await self._get("/search", params=params)
        items = data.get("items", [])
        return [self._search_item_to_normalized(it) for it in items if it.get("id")]

    async def fetch_video(self, video_id: str) -> NormalizedVideo:
        """Full details via ``videos.list``."""
        data = await self._get(
            "/videos",
            params={
                "part": "snippet,contentDetails,statistics,status",
                "id": video_id,
            },
        )
        items = data.get("items", [])
        if not items:
            raise DiscoveryError(
                f"video {video_id!r} not found", reason="not_found"
            )
        return self._video_item_to_normalized(items[0])

    async def batch_get_stats(
        self, video_ids: list[str]
    ) -> dict[str, NormalizedSnapshot]:
        """Batched ``videos.list`` calls, up to 50 ids per call.

        Missing stats are returned as ``None`` inside each snapshot.
        """
        result: dict[str, NormalizedSnapshot] = {}
        now = _dt.datetime.now(_dt.timezone.utc)
        for i in range(0, len(video_ids), 50):
            chunk = video_ids[i : i + 50]
            if not chunk:
                continue
            data = await self._get(
                "/videos",
                params={
                    "part": "contentDetails,statistics",
                    "id": ",".join(chunk),
                },
            )
            for item in data.get("items", []):
                vid = item.get("id", "")
                stats = item.get("statistics", {}) or {}
                # Missing stats blocks stay None (never 0).
                result[vid] = NormalizedSnapshot(
                    video_id=vid,
                    source=self.capabilities.source_name,
                    captured_at=now,
                    view_count=_int_or_none(stats.get("viewCount")),
                    like_count=_int_or_none(stats.get("likeCount")),
                    comment_count=_int_or_none(stats.get("commentCount")),
                    extra={"status": item.get("status")},
                )
        return result

    async def batch_fetch_videos(
        self, video_ids: list[str]
    ) -> dict[str, NormalizedVideo]:
        """Batched ``videos.list`` metadata lookup, up to 50 IDs per call."""
        result: dict[str, NormalizedVideo] = {}
        for i in range(0, len(video_ids), 50):
            chunk = [vid for vid in video_ids[i : i + 50] if vid]
            if not chunk:
                continue
            data = await self._get(
                "/videos",
                params={
                    "part": "snippet,contentDetails,statistics,status",
                    "id": ",".join(chunk),
                    "maxResults": 50,
                },
            )
            for item in data.get("items", []):
                norm = self._video_item_to_normalized(item)
                if norm.video_id:
                    result[norm.video_id] = norm
        return result

    async def batch_get_channels(
        self, channel_ids: list[str]
    ) -> dict[str, NormalizedChannel]:
        """Batched ``channels.list`` calls, up to 50 channel IDs per call.

        Hidden or missing subscriber/video counts remain ``None``, never ``0``.
        """
        result: dict[str, NormalizedChannel] = {}
        for i in range(0, len(channel_ids), 50):
            chunk = [cid for cid in channel_ids[i : i + 50] if cid]
            if not chunk:
                continue
            data = await self._get(
                "/channels",
                params={
                    "part": "snippet,statistics",
                    "id": ",".join(chunk),
                    "maxResults": 50,
                },
            )
            for item in data.get("items", []):
                cid = item.get("id")
                if not cid:
                    continue
                snippet = item.get("snippet") or {}
                stats = item.get("statistics") or {}
                hidden_subs = bool(stats.get("hiddenSubscriberCount"))
                subs = None if hidden_subs else _int_or_none(stats.get("subscriberCount"))
                result[cid] = NormalizedChannel(
                    channel_id=cid,
                    title=snippet.get("title"),
                    description=snippet.get("description"),
                    handle=snippet.get("customUrl"),
                    subscriber_count=subs,
                    video_count=_int_or_none(stats.get("videoCount")),
                    view_count=_int_or_none(stats.get("viewCount")),
                    published_at=_parse_iso8601(snippet.get("publishedAt")),
                    source="youtube_api",
                )
        return result

    async def watch_channel(
        self, channel_id: str, *, limit: int = 20
    ) -> list[NormalizedVideo]:
        """Playlist fallback via ``playlistItems.list`` for a channel.

        The channel's uploads playlist is the ``UU``-prefixed form of the
        channel id (``UC...`` -> ``UU...``). The long-form-only UULF variant
        is the ``UULF``-prefixed form (``UULF...``); the pipeline prefers it
        when available and falls back to the plain uploads playlist.
        """
        # Prefer the long-form-only UULF uploads-playlist variant.
        if channel_id.startswith("UC"):
            uulf_id = "UULF" + channel_id[2:]
            uu_id = "UU" + channel_id[2:]
        else:
            uulf_id = None
            uu_id = channel_id

        for playlist_id in (uulf_id, uu_id):
            if not playlist_id:
                continue
            try:
                data = await self._get(
                    "/playlistItems",
                    params={
                        "part": "snippet",
                        "playlistId": playlist_id,
                        "maxResults": min(limit, 50),
                    },
                )
                items = data.get("items", [])
                vids = [
                    it.get("snippet", {}).get("videoId")
                    for it in items
                    if it.get("snippet", {}).get("videoId")
                ]
                if not vids:
                    continue
                details = await self.batch_fetch_videos(vids)
                return [details[v] for v in vids if v in details]
            except DiscoveryError:
                # UULF is unknown/empty -> fall through to the plain UU form.
                continue

        # Last resort: resolve the uploads playlist id via channels.list.
        try:
            data = await self._get(
                "/channels",
                params={
                    "part": "contentDetails",
                    "id": channel_id,
                },
            )
            channels = data.get("items", [])
            if not channels:
                return []
            uploads = (
                channels[0].get("contentDetails", {}).get("relatedPlaylists", {})
            )
            uploads_id = uploads.get("uploads")
            if not uploads_id:
                return []
            data = await self._get(
                "/playlistItems",
                params={
                    "part": "snippet",
                    "playlistId": uploads_id,
                    "maxResults": min(limit, 50),
                },
            )
            items = data.get("items", [])
            vids = [
                it.get("snippet", {}).get("videoId")
                for it in items
                if it.get("snippet", {}).get("videoId")
            ]
            if not vids:
                return []
            details = await self.batch_fetch_videos(vids)
            return [details[v] for v in vids if v in details]
        except DiscoveryError:
            return []

    async def batch_fetch_videos(
        self, video_ids: list[str]
    ) -> dict[str, NormalizedVideo]:
        """Batched ``videos.list`` for full details, up to 50 ids per call."""
        result: dict[str, NormalizedVideo] = {}
        for i in range(0, len(video_ids), 50):
            chunk = video_ids[i : i + 50]
            if not chunk:
                continue
            data = await self._get(
                "/videos",
                params={
                    "part": "snippet,contentDetails,statistics,status",
                    "id": ",".join(chunk),
                },
            )
            for item in data.get("items", []):
                vid = item.get("id", "")
                if vid:
                    result[vid] = self._video_item_to_normalized(item)
        return result
