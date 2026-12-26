"""YouTube Radar -- swappable data-source adapters and discovery/snapshot pipeline.

This package owns only the source adapters and the pipeline layer. The
storage layer (``db/``), configuration (``config/``), and project
scaffolding (``pyproject.toml``) are owned by parallel work.
"""

from youtube_radar.pipeline.protocols import (
    CircuitBreaker,
    NicheConfig,
    QuotaLedger,
    VideoStore,
)
from youtube_radar.sources.base import (
    AdapterCapabilities,
    DiscoveryError,
    NormalizedSnapshot,
    NormalizedVideo,
    SearchQuery,
    SourceAdapter,
)
from youtube_radar.sources.rss import RSSAdapter
from youtube_radar.sources.youtube_api import YouTubeAPIAdapter

__all__ = [
    "AdapterCapabilities",
    "CircuitBreaker",
    "DiscoveryError",
    "NicheConfig",
    "NormalizedSnapshot",
    "NormalizedVideo",
    "QuotaLedger",
    "RSSAdapter",
    "SearchQuery",
    "SourceAdapter",
    "VideoStore",
    "YouTubeAPIAdapter",
]
