"""Outside-signal feeds for YouTube Radar.

Fetches science and space news feeds — NASA, ESA, arXiv ``astro-ph``,
``r/space``, Quanta Magazine, Phys.org Space News, and ``r/askscience`` — and
normalizes them into :class:`SignalItem` records.  The companion
:mod:`youtube_radar.signals.extractor` pulls specific names and curiosity
concepts out of those items.

Design notes:
- RSS 2.0, Atom 1.0, arXiv's RSS flavour, and Reddit's ``.rss``/``.json``
  feeds are all supported without requiring optional dependencies.  Parsing
  uses :mod:`xml.etree.ElementTree` so it works in minimal environments.
- Missing values are always ``None`` -- never empty strings or ``0``.
- Every feed is fetched independently.  A network/HTTP/parse error on one
  feed is recorded in ``last_errors`` and never prevents the other feeds
  from returning items.
- ``httpx.MockTransport`` can be injected through ``transport`` for tests.
  Both synchronous (``fetch_all``) and asynchronous (``await fetch_all()`` /
  ``fetch_all_async()``) styles are supported.
"""

from __future__ import annotations

import datetime as _dt
import email.utils
import html
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any
from xml.etree import ElementTree as _ET

import httpx

USER_AGENT = "youtube-radar/0.1 (+outside-signals)"

#: Default outside-signal feeds.  Keys are stable source identifiers.
DEFAULT_FEEDS: dict[str, str] = {
    "nasa": "https://www.nasa.gov/feed/",
    "esa": "https://www.esa.int/rssfeed/Our_Activities/Space_News",
    "arxiv": "https://rss.arxiv.org/rss/astro-ph",
    "reddit": "https://www.reddit.com/r/space/.rss",
    "quanta": "https://www.quantamagazine.org/feed/",
    "physorg": "https://phys.org/rss-feed/space-news/",
    "askscience": "https://www.reddit.com/r/askscience/.rss",
}

#: Aliases accepted when callers build a custom feed mapping.
FEED_ALIASES: dict[str, str] = {
    "r/space": "reddit",
    "r-space": "reddit",
    "astro-ph": "arxiv",
    "arxivist": "arxiv",
    "nasa_news": "nasa",
    "esa_news": "esa",
    "quanta_magazine": "quanta",
    "quantamagazine": "quanta",
    "phys.org": "physorg",
    "phys_org": "physorg",
    "r/askscience": "askscience",
    "r-askscience": "askscience",
    "ask_science": "askscience",
}

_TAG_RE = re.compile(r"<[^>]+>")


class SignalFetchError(RuntimeError):
    """A single outside-signal feed could not be fetched or parsed."""

    def __init__(self, message: str, *, source: str | None = None, status: int | None = None) -> None:
        super().__init__(message)
        self.source = source
        self.status = status


@dataclass
class SignalItem:
    """One normalized outside-signal item (news article, paper, Reddit post).

    ``url``, ``published_at`` and ``summary`` are ``None`` when the source
    does not provide them.
    """

    source: str
    title: str | None = None
    url: str | None = None
    published_at: _dt.datetime | None = None
    summary: str | None = None


class _SignalList(list):
    """A list of :class:`SignalItem` that can also be awaited.

    This keeps ``fetcher.fetch_all()`` usable in synchronous code while
    allowing ``await fetcher.fetch_all()`` from async callers/tests without
    duplicating the API.
    """

    def __await__(self):  # type: ignore[no-untyped-def]
        async def _return_self() -> "_SignalList":
            return self

        return _return_self().__await__()


# --------------------------------------------------------------------------- #
# parsing helpers
# --------------------------------------------------------------------------- #


def _clean_text(value: str | None) -> str | None:
    if value is None:
        return None
    text = " ".join(str(value).split())
    return text or None


def _strip_html(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = html.unescape(str(value))
    cleaned = _TAG_RE.sub(" ", cleaned)
    return _clean_text(cleaned)


def _parse_datetime(value: Any) -> _dt.datetime | None:
    """Parse ISO-8601, RFC-2822 (RSS pubDate), or unix epoch timestamps."""
    if value is None:
        return None
    if isinstance(value, _dt.datetime):
        dt = value
    elif isinstance(value, (int, float)):
        try:
            dt = _dt.datetime.fromtimestamp(float(value), tz=_dt.timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
        return dt.astimezone(_dt.timezone.utc)
    else:
        text = str(value).strip()
        if not text:
            return None
        dt = None
        # Numeric strings (Reddit created_utc sometimes arrives as a string).
        try:
            if re.fullmatch(r"\d+(?:\.\d+)?", text):
                dt = _dt.datetime.fromtimestamp(float(text), tz=_dt.timezone.utc)
        except (OverflowError, OSError, ValueError):
            dt = None
        if dt is None:
            iso = text
            if iso.endswith("Z") or iso.endswith("z"):
                iso = iso[:-1] + "+00:00"
            try:
                dt = _dt.datetime.fromisoformat(iso)
            except ValueError:
                dt = None
        if dt is None:
            try:
                dt = email.utils.parsedate_to_datetime(text)
            except (TypeError, ValueError, IndexError):
                dt = None
        if dt is None:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_dt.timezone.utc)
    return dt.astimezone(_dt.timezone.utc)


def _local_name(tag: Any) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1].lower()


def _element_text(elem: _ET.Element | None) -> str | None:
    if elem is None:
        return None
    return _clean_text("".join(elem.itertext()))


def parse_rss_atom(xml_text: str | bytes, *, source: str) -> list[SignalItem]:
    """Parse an RSS 2.0 or Atom 1.0 document into :class:`SignalItem` records."""
    if isinstance(xml_text, (bytes, bytearray)):
        text = bytes(xml_text).decode("utf-8", errors="replace")
    else:
        text = xml_text
    text = text.lstrip("\ufeff \t\r\n")
    if not text:
        return []
    try:
        root = _ET.fromstring(text)
    except _ET.ParseError as exc:
        raise SignalFetchError(
            f"invalid feed XML for {source}: {exc}", source=source
        ) from exc

    items: list[SignalItem] = []
    for node in root.iter():
        if _local_name(node.tag) not in ("item", "entry"):
            continue

        title: str | None = None
        link_candidates: list[tuple[str | None, str]] = []
        date_candidates: dict[str, str] = {}
        summary_raw: str | None = None
        url_fallback: str | None = None

        for child in list(node):
            name = _local_name(child.tag)
            if name == "title" and title is None:
                title = _element_text(child)
            elif name == "link":
                href = child.get("href")
                rel = (child.get("rel") or "").strip().lower() or None
                link_text = _element_text(child)
                value = href or link_text
                if value:
                    link_candidates.append((rel, value))
            elif name in ("pubdate", "published", "updated", "date", "created"):
                raw = _element_text(child)
                if raw and name not in date_candidates:
                    date_candidates[name] = raw
            elif name in ("description", "summary", "content", "encoded"):
                if summary_raw is None:
                    value = _element_text(child)
                    if value:
                        summary_raw = value
            elif name in ("guid", "id"):
                raw = _element_text(child)
                if raw and raw.lower().startswith(("http://", "https://")):
                    url_fallback = raw

        url: str | None = None
        if link_candidates:
            # Prefer rel="alternate" or a link without a rel attribute.
            chosen = None
            for rel, value in link_candidates:
                if rel in (None, "alternate"):
                    chosen = value
                    break
            if chosen is None:
                chosen = link_candidates[0][1]
            chosen = chosen.strip()
            url = chosen or None
        if url is None:
            url = url_fallback

        published_at = None
        for key in ("published", "pubdate", "updated", "date", "created"):
            if key in date_candidates:
                published_at = _parse_datetime(date_candidates[key])
                if published_at is not None:
                    break

        items.append(
            SignalItem(
                source=source,
                title=_clean_text(title),
                url=url,
                published_at=published_at,
                summary=_strip_html(summary_raw),
            )
        )
    return items


def parse_reddit_json(json_text: str | bytes, *, source: str = "reddit") -> list[SignalItem]:
    """Parse Reddit ``.json`` feed payloads into :class:`SignalItem` records."""
    if isinstance(json_text, (bytes, bytearray)):
        text = bytes(json_text).decode("utf-8", errors="replace")
    else:
        text = json_text
    try:
        payload = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise SignalFetchError(
            f"invalid JSON feed for {source}: {exc}", source=source
        ) from exc

    posts: list[Any] = []
    if isinstance(payload, list):
        if payload and isinstance(payload[0], dict) and "data" in payload[0] and isinstance(payload[0]["data"], dict) and "children" in payload[0]["data"]:
            posts = [c.get("data", c) for c in payload[0]["data"].get("children", []) if isinstance(c, dict)]
        else:
            posts = payload
    elif isinstance(payload, dict):
        if isinstance(payload.get("data"), dict) and "children" in payload["data"]:
            children = payload["data"].get("children") or []
            posts = [c.get("data", c) for c in children if isinstance(c, dict)]
        elif "children" in payload and isinstance(payload["children"], list):
            posts = [c.get("data", c) for c in payload["children"] if isinstance(c, dict)]
        else:
            for key in ("items", "articles", "posts", "results", "entries"):
                if isinstance(payload.get(key), list):
                    posts = payload[key]
                    break
            else:
                posts = [payload]

    items: list[SignalItem] = []
    for post in posts:
        if not isinstance(post, Mapping):
            continue
        title = _clean_text(post.get("title"))
        permalink = post.get("permalink")
        url: str | None = None
        if isinstance(permalink, str) and permalink.strip():
            permalink = permalink.strip()
            if permalink.startswith(("http://", "https://")):
                url = permalink
            else:
                url = "https://www.reddit.com" + (
                    permalink if permalink.startswith("/") else "/" + permalink
                )
        else:
            for key in ("url", "link", "href"):
                raw = post.get(key)
                if isinstance(raw, str) and raw.strip():
                    url = raw.strip()
                    break
        summary_raw = (
            post.get("selftext")
            or post.get("summary")
            or post.get("description")
            or post.get("text")
        )
        published_at = None
        for key in ("created_utc", "published_at", "published", "updated", "date", "created"):
            if key in post and post.get(key) is not None:
                published_at = _parse_datetime(post.get(key))
                if published_at is not None:
                    break
        items.append(
            SignalItem(
                source=source,
                title=title,
                url=url,
                published_at=published_at,
                summary=_strip_html(summary_raw if isinstance(summary_raw, str) else None),
            )
        )
    return items


def parse_feed(
    body: str | bytes,
    *,
    source: str,
    content_type: str | None = None,
) -> list[SignalItem]:
    """Auto-detect and parse an RSS/Atom or Reddit JSON feed payload."""
    if isinstance(body, (bytes, bytearray)):
        text = bytes(body).decode("utf-8", errors="replace")
    else:
        text = body
    stripped = text.lstrip("\ufeff \t\r\n")
    if not stripped:
        return []
    ctype = (content_type or "").lower()
    if "json" in ctype or stripped.startswith("{") or stripped.startswith("["):
        return parse_reddit_json(stripped, source=source)
    return parse_rss_atom(stripped, source=source)


# --------------------------------------------------------------------------- #
# fetcher
# --------------------------------------------------------------------------- #


def _normalize_feeds(
    feeds: Mapping[str, Any] | Iterable[Any] | None,
) -> dict[str, str]:
    if feeds is None:
        return dict(DEFAULT_FEEDS)
    normalized: dict[str, str] = {}
    if isinstance(feeds, Mapping):
        entries: Iterable[Any] = feeds.items()
    else:
        entries = feeds
    for entry in entries:
        if isinstance(entry, Mapping):
            source = entry.get("source") or entry.get("name") or entry.get("key")
            url = entry.get("url") or entry.get("feed")
        elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
            source, url = entry[0], entry[1]
        else:
            source = getattr(entry, "source", None) or getattr(entry, "name", None)
            url = getattr(entry, "url", None)
        if not source or not url:
            continue
        key = str(source).strip()
        key = FEED_ALIASES.get(key.lower(), key)
        normalized[key] = str(url).strip()
    return normalized


class OutsideSignalFetcher:
    """Fetch and normalize outside-signal space and science feeds.

    ``feeds`` defaults to :data:`DEFAULT_FEEDS` (NASA, ESA, arXiv ``astro-ph``,
    ``r/space``, Quanta Magazine, Phys.org, and ``r/askscience``); tests can
    pass a custom mapping of ``{source: url}``.  ``transport`` accepts an
    ``httpx.MockTransport`` (or any httpx transport).
    """

    def __init__(
        self,
        *,
        feeds: Mapping[str, Any] | Iterable[Any] | None = None,
        transport: Any = None,
        client: httpx.Client | httpx.AsyncClient | None = None,
        timeout: float = 20.0,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.feeds: dict[str, str] = _normalize_feeds(feeds)
        self._transport = transport
        self._client = client
        self._timeout = timeout
        self._headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/rss+xml, application/atom+xml, application/json, application/xml, text/xml, */*",
        }
        if headers:
            self._headers.update(dict(headers))
        self._owned_sync_client: httpx.Client | None = None
        self._owned_async_client: httpx.AsyncClient | None = None
        #: Errors from the most recent ``fetch_all`` call, keyed by source.
        self.last_errors: dict[str, str] = {}

    # ------------------------------------------------------------------ #
    # clients / lifecycle
    # ------------------------------------------------------------------ #
    def _sync_client(self) -> httpx.Client:
        if isinstance(self._client, httpx.Client):
            return self._client
        if self._owned_sync_client is None:
            kwargs: dict[str, Any] = {
                "timeout": httpx.Timeout(self._timeout, connect=min(10.0, self._timeout)),
                "headers": self._headers,
                "follow_redirects": True,
            }
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._owned_sync_client = httpx.Client(**kwargs)
        return self._owned_sync_client

    def _async_client(self) -> httpx.AsyncClient:
        if isinstance(self._client, httpx.AsyncClient):
            return self._client
        if self._owned_async_client is None:
            kwargs: dict[str, Any] = {
                "timeout": httpx.Timeout(self._timeout, connect=min(10.0, self._timeout)),
                "headers": self._headers,
                "follow_redirects": True,
            }
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._owned_async_client = httpx.AsyncClient(**kwargs)
        return self._owned_async_client

    def close(self) -> None:
        if self._owned_sync_client is not None:
            try:
                self._owned_sync_client.close()
            finally:
                self._owned_sync_client = None

    async def aclose(self) -> None:
        self.close()
        if self._owned_async_client is not None:
            client = self._owned_async_client
            self._owned_async_client = None
            await client.aclose()

    def __enter__(self) -> "OutsideSignalFetcher":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    async def __aenter__(self) -> "OutsideSignalFetcher":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    # ------------------------------------------------------------------ #
    # fetching
    # ------------------------------------------------------------------ #
    def _request_sync(self, source: str, url: str) -> list[SignalItem]:
        try:
            resp = self._sync_client().get(url)
        except httpx.HTTPError as exc:
            raise SignalFetchError(
                f"{source}: network error: {exc}", source=source
            ) from exc
        if resp.status_code >= 400:
            raise SignalFetchError(
                f"{source}: HTTP {resp.status_code}", source=source, status=resp.status_code
            )
        try:
            return parse_feed(
                resp.content,
                source=source,
                content_type=resp.headers.get("content-type"),
            )
        except SignalFetchError:
            raise
        except Exception as exc:  # defensive: malformed feed must not crash
            raise SignalFetchError(
                f"{source}: parse error: {exc}", source=source
            ) from exc

    async def _request_async(self, source: str, url: str) -> list[SignalItem]:
        try:
            resp = await self._async_client().get(url)
        except httpx.HTTPError as exc:
            raise SignalFetchError(
                f"{source}: network error: {exc}", source=source
            ) from exc
        if resp.status_code >= 400:
            raise SignalFetchError(
                f"{source}: HTTP {resp.status_code}", source=source, status=resp.status_code
            )
        try:
            return parse_feed(
                resp.content,
                source=source,
                content_type=resp.headers.get("content-type"),
            )
        except SignalFetchError:
            raise
        except Exception as exc:
            raise SignalFetchError(
                f"{source}: parse error: {exc}", source=source
            ) from exc

    def _resolve_feed(self, source: str, url: str | None) -> tuple[str, str]:
        if url is not None:
            return source, url
        if source in self.feeds:
            return source, self.feeds[source]
        alias = FEED_ALIASES.get(source.lower())
        if alias and alias in self.feeds:
            return alias, self.feeds[alias]
        raise SignalFetchError(f"unknown feed source: {source}", source=source)

    def fetch_feed(
        self,
        source: str,
        url: str | None = None,
        *,
        raise_on_error: bool = False,
    ) -> _SignalList:
        """Fetch a single feed.

        Errors are swallowed into ``last_errors`` by default (returning an
        empty list); pass ``raise_on_error=True`` to raise
        :class:`SignalFetchError`.  The returned list may also be awaited.
        """
        key, feed_url = self._resolve_feed(source, url)
        try:
            items = self._request_sync(key, feed_url)
            self.last_errors.pop(key, None)
            return _SignalList(items)
        except SignalFetchError as exc:
            self.last_errors[key] = str(exc)
            if raise_on_error:
                raise
            return _SignalList()

    # Common aliases for callers that think in terms of "source".
    fetch_source = fetch_feed
    fetch = fetch_feed

    def fetch_all(
        self,
        *,
        feeds: Mapping[str, str] | None = None,
        raise_on_error: bool = False,
    ) -> _SignalList:
        """Fetch every configured feed, isolating failures per feed.

        Returned items preserve feed order.  Failures are collected in
        ``last_errors``; one failing feed never prevents the remaining feeds
        from returning items.  The returned list may also be awaited.
        """
        targets = dict(feeds) if feeds is not None else dict(self.feeds)
        collected = _SignalList()
        errors: dict[str, str] = {}
        for source, url in targets.items():
            try:
                collected.extend(self._request_sync(source, url))
            except SignalFetchError as exc:
                errors[source] = str(exc)
                if raise_on_error:
                    self.last_errors = errors
                    raise
            except Exception as exc:  # pragma: no cover - defensive
                errors[source] = f"{source}: unexpected error: {exc}"
                if raise_on_error:
                    self.last_errors = errors
                    raise
        self.last_errors = errors
        return collected

    fetch_feeds = fetch_all
    fetch_all_sync = fetch_all

    async def fetch_all_async(
        self,
        *,
        feeds: Mapping[str, str] | None = None,
        raise_on_error: bool = False,
    ) -> list[SignalItem]:
        """Async variant of :meth:`fetch_all` using ``httpx.AsyncClient``."""
        targets = dict(feeds) if feeds is not None else dict(self.feeds)
        collected: list[SignalItem] = []
        errors: dict[str, str] = {}
        for source, url in targets.items():
            try:
                collected.extend(await self._request_async(source, url))
            except SignalFetchError as exc:
                errors[source] = str(exc)
                if raise_on_error:
                    self.last_errors = errors
                    raise
            except Exception as exc:  # pragma: no cover - defensive
                errors[source] = f"{source}: unexpected error: {exc}"
                if raise_on_error:
                    self.last_errors = errors
                    raise
        self.last_errors = errors
        return collected

    fetch_async = fetch_all_async


__all__ = [
    "DEFAULT_FEEDS",
    "FEED_ALIASES",
    "OutsideSignalFetcher",
    "SignalFetchError",
    "SignalItem",
    "parse_feed",
    "parse_reddit_json",
    "parse_rss_atom",
]
