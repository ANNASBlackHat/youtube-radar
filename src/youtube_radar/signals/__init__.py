"""Phase 5 outside signals: NASA/ESA/arXiv/r-space feeds + keyword extraction."""

from youtube_radar.signals.extractor import extract_signal_keywords
from youtube_radar.signals.feeds import (
    DEFAULT_FEEDS,
    OutsideSignalFetcher,
    SignalFetchError,
    SignalItem,
    parse_feed,
    parse_reddit_json,
    parse_rss_atom,
)

__all__ = [
    "DEFAULT_FEEDS",
    "OutsideSignalFetcher",
    "SignalFetchError",
    "SignalItem",
    "extract_signal_keywords",
    "parse_feed",
    "parse_reddit_json",
    "parse_rss_atom",
]
