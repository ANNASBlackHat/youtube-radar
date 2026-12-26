"""RSS / Atom feed adapter for watched YouTube channels.

The YouTube channel feed at
``https://www.youtube.com/feeds/videos.xml?channel_id=UC...`` mixes long
videos with shorts. To honor the "long-form only" owner requirement, this
adapter prefers the uploads-playlist RSS feed built from the channel's
``UU`` playlist id (``UC`` -> ``UU``): when ``channel_id`` starts with
``UC``, the playlist id is ``UU`` + the remaining 22 chars, and the feed
at ``playlist_id=UULF...`` (i.e. ``UU`` followed by the original tail)
exposes only long uploads via the UULF variant. If that feed 404s, is
empty, or fails, the adapter falls back to the plain channel feed at
``channel_id=UC...`` and filters out shorts by duration client-side.

Parsing uses :mod:`xml.etree.ElementTree` so no extra C-extension deps
are required; :mod:`feedparser` is used opportunistically when installed.
"""

from __future__ import annotations

import datetime as _dt
import re
from typing import Any
from xml.etree import ElementTree as _ET

import httpx

from youtube_radar.sources.base import (
    AdapterCapabilities,
    DiscoveryError,
    NormalizedSnapshot,
    NormalizedVideo,
    SearchQuery,
)

_FEED_BASE = "https://www.youtube.com/feeds/videos.xml"
_SHORT_MAX_SECONDS = 180  # shorts are < 60s; use 180s as a conservative cap
_DURATION_RE = re.compile(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$")


_CAPABILITIES = AdapterCapabilities(
    source_name="rss",
    supports_time_window=False,
    supports_recency_sort=True,
    supports_keyword_search=False,
    supports_channel_feed=True,
    supports_views_stats=False,
    notes=(
        "YouTube channel / UULF uploads-playlist RSS. "
        "Long-form only; no stats (view counts are None)."
    ),
)


def _parse_iso8601(value: str | None) -> _dt.datetime | None:
    if not value:
        return None
    try:
        dt = _dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_dt.timezone.utc)
    return dt


def _parse_atom_duration(value: str | None) -> int | None:
    """Parse an ISO-8601 duration (``PT30M``, ``PT1H``) to seconds.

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


def _is_long_form(duration_seconds: int | None) -> bool:
    """True when the video is long-form (not a short).

    A missing duration (``None``) is treated as long-form: feeds that do
    not publish durations are not automatically demoted to shorts.
    """
    if duration_seconds is None:
        return True
    return duration_seconds > _SHORT_MAX_SECONDS


def _to_uulf_playlist_id(channel_id: str) -> str | None:
    """UCxxx -> UULF form of the uploads-playlist id.

    The uploads playlist of channel ``UCabc...`` is the ``UU``-prefixed
    playlist; the UULF variant is formed by replacing the two leading ``U``
    characters with ``UULF`` (e.g. ``UC...xyz`` -> ``UULF...xyz``) and the
    uploads-playlist feed is fetched as
    ``?playlist_id=UULF...``. Returns ``None`` when the channel id is not
    in ``UC`` form.
    """
    if channel_id.startswith("UC"):
        return "UULF" + channel_id[2:]
    return None


class RSSAdapter:
    """Channel-watch adapter backed by YouTube RSS/Atom feeds.

    - ``watch_channel``: tries the UULF uploads-playlist feed first
      (``playlist_id=UULF...``), falling back to the plain channel feed
      (``channel_id=UC...``) on 404/empty/failure, then filters to
      long-form videos.
    - ``search`` / ``batch_get_stats``: unsupported (the adapter declares
      the capabilities accordingly); they raise
      :class:`DiscoveryError` with ``reason="unsupported"``.

    Transport is pluggable for tests (``transport`` arg).
    """

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        transport: Any = None,
        feed_base: str = _FEED_BASE,
    ) -> None:
        self.capabilities = _CAPABILITIES
        self._feed_base = feed_base
        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            kwargs: dict[str, Any] = {}
            if transport is not None:
                kwargs["transport"] = transport
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(30.0, connect=10.0), **kwargs
            )
            self._owns_client = True

    # ------------------------------------------------------------------ #
    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> "RSSAdapter":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    # ------------------------------------------------------------------ #
    # SourceAdapter protocol -- unsupported ops
    # ------------------------------------------------------------------ #
    async def search(self, query: SearchQuery) -> list[NormalizedVideo]:
        raise DiscoveryError(
            "RSS adapter does not support keyword search", reason="unsupported"
        )

    async def fetch_video(self, video_id: str) -> NormalizedVideo:
        raise DiscoveryError(
            "RSS adapter does not support fetching a single video by id",
            reason="unsupported",
        )

    async def batch_get_stats(
        self, video_ids: list[str]
    ) -> dict[str, NormalizedSnapshot]:
        raise DiscoveryError(
            "RSS adapter does not expose view-count stats",
            reason="unsupported",
        )

    # ------------------------------------------------------------------ #
    # channel feeds
    # ------------------------------------------------------------------ #
    async def watch_channel(
        self, channel_id: str, *, limit: int = 20
    ) -> list[NormalizedVideo]:
        """Recent long-form videos from a channel, via UULF then channel feed.

        1. Try ``playlist_id=UULF...`` (uploads playlist, long videos only).
        2. On 404 / empty / HTTP failure, fall back to
           ``channel_id=UC...`` and filter shorts client-side.
        """
        uulf_id = _to_uulf_playlist_id(channel_id)
        feed_id = uulf_id if uulf_id else channel_id
        feed_kind = "playlist" if uulf_id else "channel"

        try:
            entries = await self._fetch_feed(feed_id, feed_kind)
        except DiscoveryError:
            if feed_kind == "playlist":
                # UULF failed -> fall back to plain channel feed.
                entries = await self._fetch_feed(channel_id, "channel")
            else:
                raise

        videos = self._entries_to_videos(entries)
        # Filter long-form only (the UULF feed should already be long-only,
        # but the channel feed fallback needs client-side filtering).
        long_videos = [v for v in videos if _is_long_form(v.duration_seconds)]
        if limit and limit > 0:
            long_videos = long_videos[:limit]
        return long_videos

    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    async def _fetch_feed(self, feed_id: str, kind: str) -> list[dict[str, Any]]:
        """Fetch and parse one feed; raise :class:`DiscoveryError` on failure.

        ``kind`` is ``"playlist"`` (UULF form) or ``"channel"`` (UC form).
        """
        param = "playlist_id" if kind == "playlist" else "channel_id"
        url = f"{self._feed_base}?{param}={feed_id}"
        try:
            resp = await self._client.get(url)
        except httpx.HTTPError as exc:
            raise DiscoveryError(f"network error: {exc}", reason="network") from exc

        if resp.status_code in (404, 403):
            raise DiscoveryError(
                f"feed {param}={feed_id} returned {resp.status_code}",
                status=resp.status_code,
                reason="not_found",
            )
        if resp.status_code >= 400:
            raise DiscoveryError(
                f"feed {param}={feed_id} returned {resp.status_code}",
                status=resp.status_code,
                reason="http_error",
            )
        if not resp.content.strip():
            raise DiscoveryError(
                f"feed {param}={feed_id} was empty", reason="empty"
            )

        entries = _parse_atom_entries(resp.text)
        if not entries:
            raise DiscoveryError(
                f"feed {param}={feed_id} had no entries", reason="empty"
            )
        return entries

    @staticmethod
    def _entries_to_videos(entries: list[dict[str, Any]]) -> list[NormalizedVideo]:
        out: list[NormalizedVideo] = []
        for e in entries:
            entry_id = str(e.get("video_id", ""))
            if not entry_id:
                continue
            out.append(
                NormalizedVideo(
                    video_id=entry_id,
                    title=e.get("title"),
                    channel_id=e.get("channel_id"),
                    channel_title=e.get("channel_title"),
                    published_at=e.get("published_at"),
                    duration_seconds=e.get("duration_seconds"),
                    view_count=None,  # RSS has no stats -> None, never 0
                    like_count=None,
                    comment_count=None,
                    thumbnail_url=e.get("thumbnail_url"),
                    description=e.get("description"),
                    tags=list(e.get("tags") or []),
                    made_for_kids=e.get("made_for_kids"),
                    language=e.get("language"),
                )
            )
        return out


# --------------------------------------------------------------------- #
# XML/Atom parsing
# --------------------------------------------------------------------- #
_YT_NS = "http://search.yahoo.com/mrss/"
_ATOM_NS = "http://www.w3.org/2005/Atom"


def _local_ns(tag: str, ns: str) -> str:
    return f"{{{ns}}}{tag}"


def _find(elem: _ET.Element, *tag_paths: str) -> _ET.Element | None:
    """First-match lookup across candidate tag paths."""
    for path in tag_paths:
        found = elem.find(path)
        if found is not None:
            return found
    return None


def _parse_atom_entries(xml_text: str) -> list[dict[str, Any]]:
    """Parse YouTube Atom feed XML into a list of entry dicts.

    Uses :mod:`xml.etree.ElementTree` (no C deps). When :mod:`feedparser`
    is installed it is used instead for robustness; both paths normalize to
    the same shape.

    To keep the behavior deterministic and testable, the stdlib path is
    always preferred when it succeeds; ``feedparser`` is a fallback only
    when the stdlib parse finds no entries.
    """
    stdlib_entries = _parse_atom_entries_stdlib(xml_text)
    if stdlib_entries:
        return stdlib_entries

    try:
        import feedparser  # type: ignore[import-untyped]
    except ModuleNotFoundError:
        return []

    parsed = feedparser.parse(xml_text)
    entries: list[dict[str, Any]] = []
    for post in parsed.entries:
        video_id = ""
        if post.link:
            m = re.search(r"[?&]v=([^&]+)", post.link)
            if m:
                video_id = m.group(1)
        elif getattr(post, "yt_video_id", None):
            video_id = str(post.yt_video_id)
        channel_id = ""
        if getattr(post, "yt_channel_id", None):
            channel_id = str(post.yt_channel_id)
        duration = None
        if getattr(post, "media_group", None) and getattr(
            post.media_group, "yt_media_duration", None
        ):
            try:
                duration = int(post.media_group.yt_media_duration)
            except (TypeError, ValueError):
                duration = None
        published = None
        if getattr(post, "published", None):
            published = _parse_iso8601(post.published)
        if published is None and getattr(post, "updated", None):
            published = _parse_iso8601(post.updated)
        entries.append(
            {
                "video_id": video_id,
                "title": getattr(post, "title", None),
                "channel_id": channel_id,
                "channel_title": getattr(post, "yt_author", None)
                or (post.get("channel", {}) or {}).get("title"),
                "published_at": published,
                "duration_seconds": duration,
                "thumbnail_url": (
                    (post.get("media_thumbnail", None) or {}).get("url")
                    if isinstance(post.get("media_thumbnail"), dict)
                    else None
                ),
                "description": getattr(post, "summary", None),
                "tags": [],
                "made_for_kids": None,
                "language": getattr(post, "language", None),
            }
        )
    return entries


def _parse_atom_entries_stdlib(xml_text: str) -> list[dict[str, Any]]:
    """Pure-stdlib ET parsing of a YouTube Atom feed."""
    root = _ET.fromstring(xml_text)
    entries = []
    for entry in root.iter(_local_ns("entry", _ATOM_NS)):
        # Video id: prefer the explicit <yt:videoId> tag; otherwise parse
        # the <link> href (?v=<id>); otherwise fall back to <id>yt:video:X</id>.
        video_id = _text(_find(entry, _local_ns("videoId", _YT_NS)))
        if not video_id:
            link_el = entry.find(_local_ns("link", _ATOM_NS))
            if link_el is not None:
                link = link_el.get("href") or _text(link_el)
                if link:
                    m = re.search(r"[?&]v=([^&]+)", link)
                    video_id = m.group(1) if m else None
        if not video_id:
            raw = _text(_find(entry, _local_ns("id", _ATOM_NS)))
            if raw:
                video_id = raw.split(":")[-1] if ":" in raw else raw
        title = _text(_find(entry, _local_ns("title", _ATOM_NS)))
        updated = _text(_find(entry, _local_ns("updated", _ATOM_NS)))
        channel_title = None
        author_el = entry.find(_local_ns("author", _ATOM_NS))
        if author_el is not None:
            channel_title = _text(author_el.find(_local_ns("name", _ATOM_NS)))
        duration_seconds = None
        # The media group is <media:group> in the mrss namespace.
        media_group = entry.find(_local_ns("group", _YT_NS))
        if media_group is not None:
            duration_raw = _text(media_group.find(_local_ns("duration", _YT_NS)))
            duration_seconds = _parse_atom_duration(duration_raw)
        thumbnail_url = None
        thumbnail_el = media_group.find(_local_ns("thumbnail", _YT_NS)) if media_group is not None else None
        if thumbnail_el is not None:
            thumbnail_url = thumbnail_el.get("url")
        description = _text(_find(entry, _local_ns("description", _YT_NS)))
        if description is None:
            description = _text(_find(entry, _local_ns("summary", _ATOM_NS)))
        channel_id = _text(_find(entry, _local_ns("channelId", _YT_NS)))
        entries.append(
            {
                "video_id": video_id,
                "title": title,
                "channel_id": channel_id,
                "channel_title": channel_title,
                "published_at": _parse_iso8601(updated),
                "duration_seconds": duration_seconds,
                "thumbnail_url": thumbnail_url,
                "description": description,
                "tags": [],
                "made_for_kids": None,
                "language": None,
            }
        )
    return entries


def _text(elem: _ET.Element | None) -> str | None:
    if elem is None or elem.text is None:
        return None
    text = elem.text.strip()
    return text or None
