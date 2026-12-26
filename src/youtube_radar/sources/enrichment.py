"""Enrichment service: tries Monid first, falls back to yt-dlp.

Monid is preferred for transcripts, comments, and channel lookup to avoid
unnecessary yt-dlp usage. On quota exhaustion, open circuit breaker, missing
credentials, or any upstream Monid error, the service automatically falls back
to :class:`YtDlpAdapter`.
"""

from __future__ import annotations

import logging
from typing import Any

from youtube_radar.db.quota import QuotaExceededError
from youtube_radar.sources.base import DiscoveryError, NormalizedVideo
from youtube_radar.sources.monid import (
    ChannelLookupResult,
    CommentItem,
    MonidAdapter,
    TranscriptResult,
)
from youtube_radar.sources.ytdlp import YtDlpAdapter

logger = logging.getLogger(__name__)


class EnrichmentService:
    """Coordinates Monid-primary, yt-dlp-fallback video/channel enrichment."""

    def __init__(
        self,
        monid: MonidAdapter | None = None,
        ytdlp: YtDlpAdapter | None = None,
    ) -> None:
        self.monid = monid
        self.ytdlp = ytdlp
        self.fallback_count: int = 0
        self.last_fallback_reason: str | None = None

    async def _run_with_fallback(
        self,
        operation: str,
        target: str,
        monid_call: Any,
        ytdlp_call: Any,
    ) -> Any:
        primary_error: Exception | None = None

        if self.monid is not None:
            try:
                return await monid_call()
            except (DiscoveryError, QuotaExceededError) as exc:
                primary_error = exc
                reason = (
                    exc.reason
                    if isinstance(exc, DiscoveryError) and exc.reason
                    else "quota_exceeded"
                    if isinstance(exc, QuotaExceededError)
                    else "monid_error"
                )
                self.fallback_count += 1
                self.last_fallback_reason = reason
                if self.ytdlp is None:
                    raise
                logger.warning(
                    "Monid %s failed for %s (reason=%s); falling back to yt-dlp",
                    operation,
                    target,
                    reason,
                )

        if self.ytdlp is not None:
            return await ytdlp_call()

        if primary_error is not None:
            raise primary_error
        raise DiscoveryError(
            f"no enrichment adapter configured for {operation}",
            reason="unavailable",
        )

    async def fetch_transcript(
        self, video_id: str, *, language: str | None = None
    ) -> TranscriptResult:
        """Fetch transcript via Monid, falling back to yt-dlp on failure."""
        return await self._run_with_fallback(
            "fetch_transcript",
            video_id,
            lambda: self.monid.fetch_transcript(video_id, language=language),  # type: ignore[union-attr]
            lambda: self.ytdlp.fetch_transcript(video_id, language=language),  # type: ignore[union-attr]
        )

    async def fetch_comments(
        self, video_id: str, *, limit: int = 50
    ) -> list[CommentItem]:
        """Fetch comments via Monid, falling back to yt-dlp on failure."""
        return await self._run_with_fallback(
            "fetch_comments",
            video_id,
            lambda: self.monid.fetch_comments(video_id, limit=limit),  # type: ignore[union-attr]
            lambda: self.ytdlp.fetch_comments(video_id, limit=limit),  # type: ignore[union-attr]
        )

    async def fetch_channel(
        self, channel_id_or_handle: str
    ) -> ChannelLookupResult:
        """Look up channel metadata via Monid, falling back to yt-dlp on failure."""
        return await self._run_with_fallback(
            "fetch_channel",
            channel_id_or_handle,
            lambda: self.monid.fetch_channel(channel_id_or_handle),  # type: ignore[union-attr]
            lambda: self.ytdlp.fetch_channel(channel_id_or_handle),  # type: ignore[union-attr]
        )

    async def fetch_video(self, video_id: str) -> NormalizedVideo:
        """Fetch video details via yt-dlp (Monid does not expose video details)."""
        if self.ytdlp is None:
            raise DiscoveryError(
                "yt-dlp adapter is not configured for fetch_video",
                reason="unavailable",
            )
        return await self.ytdlp.fetch_video(video_id)


__all__ = ["EnrichmentService"]
