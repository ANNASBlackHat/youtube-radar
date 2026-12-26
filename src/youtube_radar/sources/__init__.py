"""Swappable data-source adapters for YouTube Radar."""

from youtube_radar.sources.base import (
    AdapterCapabilities,
    NormalizedSnapshot,
    NormalizedVideo,
    SourceAdapter,
)
from youtube_radar.sources.rss import RSSAdapter
from youtube_radar.sources.youtube_api import YouTubeAPIAdapter

__all__ = [
    "AdapterCapabilities",
    "NormalizedSnapshot",
    "NormalizedVideo",
    "RSSAdapter",
    "SourceAdapter",
    "YouTubeAPIAdapter",
]
