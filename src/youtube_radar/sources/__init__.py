"""Swappable data-source adapters for YouTube Radar."""

from youtube_radar.sources.base import (
    AdapterCapabilities,
    NormalizedSnapshot,
    NormalizedVideo,
    SourceAdapter,
)
from youtube_radar.sources.enrichment import EnrichmentService
from youtube_radar.sources.monid import (
    ChannelLookupResult,
    CommentItem,
    MonidAdapter,
    TranscriptResult,
)
from youtube_radar.sources.rss import RSSAdapter
from youtube_radar.sources.youtube_api import YouTubeAPIAdapter
from youtube_radar.sources.ytdlp import YtDlpAdapter

__all__ = [
    "AdapterCapabilities",
    "ChannelLookupResult",
    "CommentItem",
    "EnrichmentService",
    "MonidAdapter",
    "NormalizedSnapshot",
    "NormalizedVideo",
    "RSSAdapter",
    "SourceAdapter",
    "TranscriptResult",
    "YouTubeAPIAdapter",
    "YtDlpAdapter",
]
