"""yt-dlp fallback adapter for video details, transcripts, comments, and channels.

Use sparingly: scraping via yt-dlp runs against YouTube's Terms of Service and
may be blocked on cloud IP addresses. In tests, inject ``extractor`` (callable
returning an info dict) or ``command_runner`` (callable returning JSON stdout),
and optionally ``subtitle_fetcher`` to avoid all network access.

Every missing value is represented as ``None`` -- never ``0``.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import inspect
import json
import re
from typing import Any, Callable

import httpx

from youtube_radar.sources.base import (
    AdapterCapabilities,
    DiscoveryError,
    NormalizedSnapshot,
    NormalizedVideo,
    SearchQuery,
)
from youtube_radar.sources.monid import (
    ChannelLookupResult,
    CommentItem,
    TranscriptResult,
    _bool_or_none,
    _int_or_none,
    _parse_datetime,
    _str_or_none,
)

SOURCE_NAME = "yt_dlp"

_CAPABILITIES = AdapterCapabilities(
    source_name=SOURCE_NAME,
    supports_time_window=False,
    supports_recency_sort=False,
    supports_keyword_search=False,
    supports_channel_feed=False,
    supports_views_stats=True,
    notes=(
        "yt-dlp fallback for video details, transcripts, comments, and channel "
        "lookup. Use sparingly (against YouTube ToS; may be blocked on cloud)."
    ),
)

_VTT_TIMESTAMP_RE = re.compile(
    r"^\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*"
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_TAG_RE = re.compile(r"<[^>]+>")


def _video_url(video_id: str) -> str:
    if video_id.startswith(("http://", "https://")):
        return video_id
    return f"https://www.youtube.com/watch?v={video_id}"


def _channel_url(channel_id_or_handle: str) -> str:
    target = channel_id_or_handle.strip()
    if target.startswith(("http://", "https://")):
        return target
    if target.startswith("@"):
        return f"https://www.youtube.com/{target}"
    if target.startswith("UC"):
        return f"https://www.youtube.com/channel/{target}"
    return f"https://www.youtube.com/@{target}"


def _parse_upload_date(raw: Any) -> _dt.datetime | None:
    """Parse yt-dlp ``YYYYMMDD`` upload_date string into UTC datetime."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if len(text) != 8 or not text.isdigit():
        return None
    try:
        return _dt.datetime(
            int(text[0:4]),
            int(text[4:6]),
            int(text[6:8]),
            tzinfo=_dt.timezone.utc,
        )
    except ValueError:
        return None


def _select_subtitle_track(
    info: dict[str, Any], language: str | None
) -> tuple[str | None, bool | None, dict[str, Any] | None]:
    """Pick the best subtitle track from yt-dlp info dict.

    Prefers manual ``subtitles`` over ``automatic_captions``.
    Returns ``(language_code, is_auto_generated, track_dict)``.
    """
    candidates = [
        (info.get("subtitles"), False),
        (info.get("automatic_captions"), True),
    ]
    preferred_ext_order = ("json3", "vtt", "srv1", "srt")

    for pool, is_auto in candidates:
        if not isinstance(pool, dict) or not pool:
            continue
        selected_lang: str | None = None
        if language:
            if language in pool and pool[language]:
                selected_lang = language
            else:
                prefix = language.lower().split("-")[0]
                for key, tracks in pool.items():
                    if tracks and key.lower().startswith(prefix):
                        selected_lang = key
                        break
        else:
            for preferred in ("en", "en-US", "en-GB"):
                if preferred in pool and pool[preferred]:
                    selected_lang = preferred
                    break
            if selected_lang is None:
                for key, tracks in pool.items():
                    if tracks:
                        selected_lang = key
                        break
        if selected_lang is None:
            continue
        tracks = pool.get(selected_lang)
        if not isinstance(tracks, list) or not tracks:
            continue
        chosen: dict[str, Any] | None = None
        for ext in preferred_ext_order:
            for track in tracks:
                if isinstance(track, dict) and track.get("ext") == ext:
                    chosen = track
                    break
            if chosen is not None:
                break
        if chosen is None:
            for track in tracks:
                if isinstance(track, dict):
                    chosen = track
                    break
        if chosen is not None:
            return selected_lang, is_auto, chosen
    return None, None, None


def _parse_json3_subtitles(raw_text: str) -> tuple[str | None, list[dict[str, Any]] | None]:
    data = json.loads(raw_text)
    events = data.get("events") if isinstance(data, dict) else None
    if not isinstance(events, list):
        return None, None
    segments: list[dict[str, Any]] = []
    texts: list[str] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        segs = ev.get("segs")
        if not isinstance(segs, list):
            continue
        line = "".join(
            s.get("utf8", "") for s in segs if isinstance(s, dict)
        ).replace("\n", " ").strip()
        if not line:
            continue
        start_ms = _int_or_none(ev.get("tStartMs"))
        dur_ms = _int_or_none(ev.get("dDurationMs"))
        segments.append(
            {
                "text": line,
                "start": start_ms / 1000.0 if start_ms is not None else None,
                "duration": dur_ms / 1000.0 if dur_ms is not None else None,
            }
        )
        texts.append(line)
    if not segments:
        return None, None
    return " ".join(texts) or None, segments


def _ts_to_seconds(h: str | None, m: str, s: str, ms: str) -> float:
    return (int(h) * 3600 if h else 0) + int(m) * 60 + int(s) + int(ms) / 1000.0


def _parse_vtt_subtitles(raw_text: str) -> tuple[str | None, list[dict[str, Any]] | None]:
    lines = raw_text.splitlines()
    segments: list[dict[str, Any]] = []
    texts: list[str] = []
    i = 0
    while i < len(lines):
        match = _VTT_TIMESTAMP_RE.match(lines[i])
        if not match:
            i += 1
            continue
        start = _ts_to_seconds(*match.groups()[0:4])
        end = _ts_to_seconds(*match.groups()[4:8])
        i += 1
        cue_lines: list[str] = []
        while i < len(lines) and lines[i].strip():
            cleaned = _TAG_RE.sub("", lines[i]).strip()
            if cleaned:
                cue_lines.append(cleaned)
            i += 1
        cue_text = " ".join(cue_lines).strip()
        if cue_text:
            segments.append(
                {
                    "text": cue_text,
                    "start": start,
                    "duration": max(0.0, round(end - start, 3)),
                }
            )
            texts.append(cue_text)
        i += 1
    if not segments:
        return None, None
    return " ".join(texts) or None, segments


def _parse_subtitle_payload(
    raw_text: str, ext: str | None
) -> tuple[str | None, list[dict[str, Any]] | None]:
    text = raw_text.strip()
    if not text:
        return None, None
    if ext == "json3" or text.startswith("{"):
        try:
            return _parse_json3_subtitles(text)
        except ValueError:
            pass
    parsed_text, segments = _parse_vtt_subtitles(text)
    if parsed_text is not None:
        return parsed_text, segments
    return text, None


ExtractorCallable = Callable[[str, dict[str, Any]], Any]
CommandRunnerCallable = Callable[[list[str]], Any]
SubtitleFetcherCallable = Callable[[str], Any]


class YtDlpAdapter:
    """Fallback adapter backed by ``yt-dlp`` (library or subprocess).

    Supports dependency injection for deterministic offline tests:
    - ``extractor``: callable ``(url, ydl_opts) -> info_dict`` (sync or async).
    - ``command_runner``: callable ``(argv) -> json_stdout`` (sync or async).
    - ``subtitle_fetcher``: callable ``(track_url) -> subtitle_text`` (sync or async).
    """

    def __init__(
        self,
        *,
        extractor: ExtractorCallable | None = None,
        command_runner: CommandRunnerCallable | None = None,
        subtitle_fetcher: SubtitleFetcherCallable | None = None,
        use_subprocess: bool = False,
        binary: str = "yt-dlp",
        transport: Any = None,
        timeout: float = 30.0,
    ) -> None:
        self.capabilities = _CAPABILITIES
        self._extractor = extractor
        self._command_runner = command_runner
        self._subtitle_fetcher = subtitle_fetcher
        self._use_subprocess = use_subprocess
        self._binary = binary
        self._transport = transport
        self._timeout = timeout

    # ------------------------------------------------------------------ #
    # SourceAdapter protocol -- unsupported discovery methods
    # ------------------------------------------------------------------ #

    async def search(self, query: SearchQuery) -> list[NormalizedVideo]:
        raise DiscoveryError(
            "yt-dlp adapter does not support keyword search discovery",
            reason="unsupported",
        )

    async def watch_channel(
        self, channel_id: str, *, limit: int = 20
    ) -> list[NormalizedVideo]:
        raise DiscoveryError(
            "yt-dlp adapter does not support watch_channel",
            reason="unsupported",
        )

    async def batch_get_stats(
        self, video_ids: list[str]
    ) -> dict[str, NormalizedSnapshot]:
        """Fetch stats one video at a time via :meth:`fetch_video`."""
        result: dict[str, NormalizedSnapshot] = {}
        now = _dt.datetime.now(_dt.timezone.utc)
        for vid in video_ids:
            try:
                video = await self.fetch_video(vid)
            except DiscoveryError as exc:
                if exc.reason == "not_found":
                    continue
                raise
            result[vid] = NormalizedSnapshot(
                video_id=video.video_id,
                source=SOURCE_NAME,
                captured_at=now,
                view_count=video.view_count,
                like_count=video.like_count,
                comment_count=video.comment_count,
            )
        return result

    # ------------------------------------------------------------------ #
    # Core fallback methods
    # ------------------------------------------------------------------ #

    async def fetch_video(self, video_id: str) -> NormalizedVideo:
        """Fetch full normalized metadata and stats for one video."""
        url = _video_url(video_id)
        info = await self._extract(
            url,
            {
                "quiet": True,
                "no_warnings": True,
                "skip_download": True,
            },
        )
        published_at = (
            _parse_datetime(info.get("timestamp"))
            or _parse_datetime(info.get("release_timestamp"))
            or _parse_upload_date(info.get("upload_date"))
        )
        raw_tags = info.get("tags")
        tags = list(raw_tags) if isinstance(raw_tags, list) else []

        return NormalizedVideo(
            video_id=_str_or_none(info.get("id")) or video_id,
            title=_str_or_none(info.get("title")),
            channel_id=_str_or_none(info.get("channel_id")),
            channel_title=_str_or_none(info.get("channel") or info.get("uploader")),
            published_at=published_at,
            duration_seconds=_int_or_none(info.get("duration")),
            view_count=_int_or_none(info.get("view_count")),
            like_count=_int_or_none(info.get("like_count")),
            comment_count=_int_or_none(info.get("comment_count")),
            thumbnail_url=_str_or_none(info.get("thumbnail")),
            description=_str_or_none(info.get("description")),
            tags=tags,
            made_for_kids=_bool_or_none(info.get("made_for_kids")),
            language=_str_or_none(info.get("language")),
        )

    async def fetch_transcript(
        self, video_id: str, *, language: str | None = None
    ) -> TranscriptResult:
        """Fetch subtitles/captions for a video via yt-dlp metadata."""
        url = _video_url(video_id)
        opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
        }
        if language:
            opts["subtitleslangs"] = [language]
        info = await self._extract(url, opts)

        lang_code, is_auto, track = _select_subtitle_track(info, language)
        if track is None:
            return TranscriptResult(
                video_id=_str_or_none(info.get("id")) or video_id,
                source=SOURCE_NAME,
                text=None,
                language=None,
                is_auto_generated=None,
                segments=None,
            )

        raw_sub: str | None = None
        inline_data = track.get("data")
        if isinstance(inline_data, str) and inline_data.strip():
            raw_sub = inline_data
        elif isinstance(track.get("url"), str) and track["url"].strip():
            raw_sub = await self._fetch_subtitle_url(track["url"].strip())

        if raw_sub is None:
            return TranscriptResult(
                video_id=_str_or_none(info.get("id")) or video_id,
                source=SOURCE_NAME,
                text=None,
                language=lang_code,
                is_auto_generated=is_auto,
                segments=None,
            )

        text, segments = _parse_subtitle_payload(raw_sub, track.get("ext"))
        return TranscriptResult(
            video_id=_str_or_none(info.get("id")) or video_id,
            source=SOURCE_NAME,
            text=text,
            language=lang_code,
            is_auto_generated=is_auto,
            segments=segments,
        )

    async def fetch_comments(
        self, video_id: str, *, limit: int = 50
    ) -> list[CommentItem]:
        """Fetch top comments for a video via yt-dlp."""
        url = _video_url(video_id)
        opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "getcomments": True,
            "extractor_args": {
                "youtube": {"max_comments": [str(max(0, limit)), "all", "0", "0"]}
            },
        }
        info = await self._extract(url, opts)
        raw_comments = info.get("comments")
        if not isinstance(raw_comments, list) or limit <= 0:
            return []

        out: list[CommentItem] = []
        for c in raw_comments[:limit]:
            if not isinstance(c, dict):
                continue
            out.append(
                CommentItem(
                    comment_id=_str_or_none(c.get("id")),
                    video_id=_str_or_none(info.get("id")) or video_id,
                    author=_str_or_none(c.get("author")),
                    author_channel_id=_str_or_none(c.get("author_id")),
                    text=_str_or_none(c.get("text")),
                    like_count=_int_or_none(c.get("like_count")),
                    reply_count=_int_or_none(c.get("reply_count")),
                    published_at=_parse_datetime(c.get("timestamp")),
                    is_pinned=_bool_or_none(c.get("is_pinned")),
                    source=SOURCE_NAME,
                )
            )
        return out

    async def fetch_channel(
        self, channel_id_or_handle: str
    ) -> ChannelLookupResult:
        """Look up channel metadata via yt-dlp without downloading videos."""
        url = _channel_url(channel_id_or_handle)
        info = await self._extract(
            url,
            {
                "quiet": True,
                "no_warnings": True,
                "skip_download": True,
                "extract_flat": True,
                "playlistend": 0,
            },
        )
        raw_handle = _str_or_none(info.get("uploader_id"))
        handle = raw_handle if raw_handle and raw_handle.startswith("@") else None

        thumb = _str_or_none(info.get("thumbnail"))
        if thumb is None:
            thumbs = info.get("thumbnails")
            if isinstance(thumbs, list):
                for t in thumbs:
                    if isinstance(t, dict) and _str_or_none(t.get("url")):
                        thumb = _str_or_none(t.get("url"))
                        break

        return ChannelLookupResult(
            channel_id=_str_or_none(info.get("channel_id") or info.get("id")),
            title=_str_or_none(
                info.get("channel") or info.get("title") or info.get("uploader")
            ),
            handle=handle,
            description=_str_or_none(info.get("description")),
            subscriber_count=_int_or_none(info.get("channel_follower_count")),
            video_count=_int_or_none(info.get("playlist_count")),
            view_count=_int_or_none(info.get("view_count")),
            created_at=_parse_datetime(info.get("timestamp")),
            thumbnail_url=thumb,
            country=_str_or_none(info.get("country")),
            source=SOURCE_NAME,
        )

    # ------------------------------------------------------------------ #
    # Execution backends
    # ------------------------------------------------------------------ #

    async def _extract(self, url: str, opts: dict[str, Any]) -> dict[str, Any]:
        try:
            if self._extractor is not None:
                res = self._extractor(url, opts)
                if inspect.isawaitable(res):
                    info = await res
                else:
                    info = res
            elif self._command_runner is not None:
                argv = self._build_cli_args(url, opts)
                raw = self._command_runner(argv)
                if inspect.isawaitable(raw):
                    raw = await raw
                info = self._decode_cli_output(raw)
            elif self._use_subprocess:
                info = await self._run_subprocess(url, opts)
            else:
                info = await asyncio.to_thread(self._run_library, url, opts)
        except DiscoveryError:
            raise
        except Exception as exc:
            raise DiscoveryError(
                f"yt-dlp extraction failed for {url}: {exc}",
                reason="ytdlp_error",
            ) from exc

        if not isinstance(info, dict) or not info:
            raise DiscoveryError(
                f"yt-dlp returned no data for {url}",
                reason="not_found",
            )
        return info

    def _run_library(self, url: str, opts: dict[str, Any]) -> dict[str, Any]:
        try:
            import yt_dlp  # type: ignore[import-untyped]
        except ModuleNotFoundError as exc:
            raise DiscoveryError(
                "yt_dlp library is not installed",
                reason="unavailable",
            ) from exc
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
        return info if isinstance(info, dict) else {}

    def _build_cli_args(self, url: str, opts: dict[str, Any]) -> list[str]:
        argv = [self._binary, "--dump-single-json", "--skip-download", "--no-warnings"]
        if opts.get("getcomments"):
            argv.append("--write-comments")
            yt_args = (opts.get("extractor_args") or {}).get("youtube") or {}
            max_c = yt_args.get("max_comments")
            if max_c:
                argv.extend(["--extractor-args", f"youtube:max_comments={','.join(max_c)}"])
        if opts.get("writesubtitles"):
            argv.append("--write-subs")
        if opts.get("writeautomaticsub"):
            argv.append("--write-auto-subs")
        sub_langs = opts.get("subtitleslangs")
        if sub_langs:
            argv.extend(["--sub-langs", ",".join(sub_langs)])
        if opts.get("extract_flat"):
            argv.append("--flat-playlist")
        if opts.get("playlistend") is not None:
            argv.extend(["--playlist-end", str(opts["playlistend"])])
        argv.append(url)
        return argv

    @staticmethod
    def _decode_cli_output(raw: Any) -> dict[str, Any]:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        if not isinstance(raw, str) or not raw.strip():
            return {}
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}

    async def _run_subprocess(self, url: str, opts: dict[str, Any]) -> dict[str, Any]:
        argv = self._build_cli_args(url, opts)
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(), timeout=self._timeout
        )
        if proc.returncode != 0:
            err_msg = stderr.decode("utf-8", errors="replace").strip()[:300]
            raise DiscoveryError(
                f"yt-dlp exited with code {proc.returncode}: {err_msg}",
                reason="ytdlp_error",
            )
        return self._decode_cli_output(stdout)

    async def _fetch_subtitle_url(self, url: str) -> str:
        if self._subtitle_fetcher is not None:
            res = self._subtitle_fetcher(url)
            if inspect.isawaitable(res):
                res = await res
            return str(res)
        kwargs: dict[str, Any] = {}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout, connect=min(10.0, self._timeout)),
                **kwargs,
            ) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                return resp.text
        except httpx.HTTPError as exc:
            raise DiscoveryError(
                f"failed to fetch subtitles from yt-dlp URL: {exc}",
                reason="network",
            ) from exc


__all__ = [
    "CommandRunnerCallable",
    "ExtractorCallable",
    "SOURCE_NAME",
    "SubtitleFetcherCallable",
    "YtDlpAdapter",
]
