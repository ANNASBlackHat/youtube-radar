"""Core Protocols the pipeline is wired against.

The pipeline only depends on these protocols, never on concrete storage or
quota implementations. The merged ``db/`` layer (owned by a parallel
worker) can satisfy them directly.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from typing import Any, Protocol

from youtube_radar.sources.base import NormalizedSnapshot, NormalizedVideo


class VideoStore(Protocol):
    """Storage for videos and snapshots."""

    def load_tracked_videos(
        self, max_age: _dt.timedelta
    ) -> list[NormalizedVideo]:
        """Videos with status ``tracking`` published within ``max_age``."""
        ...

    def save_video(self, video: NormalizedVideo) -> None:
        """Insert or update a video row."""
        ...

    def save_snapshot(self, snapshot: NormalizedSnapshot) -> None:
        """Append a stat snapshot row (tagged with its source)."""
        ...

    def known_video_ids(self) -> set[str]:
        """Video ids already present in the store (for dedup)."""
        ...


class QuotaLedger(Protocol):
    """Per-period API quota accounting."""

    def check_available(self, cost: int = 1) -> bool:
        """Whether a call of ``cost`` quota units fits in the period."""
        ...

    def record(self, cost: int) -> None:
        """Consume ``cost`` quota units after a successful call."""
        ...


class CircuitBreaker(Protocol):
    """Trips after repeated upstream failures to stop quota-bleeding."""

    def record_success(self) -> None: ...

    def record_failure(self) -> None: ...

    @property
    def open(self) -> bool:
        """Whether the breaker is currently open (calls must stop)."""
        ...


@dataclass
class NicheConfig:
    """Per-niche pipeline configuration."""

    niche: str
    keywords: list[str]
    watched_channels: list[str] = None  # type: ignore[assignment]
    snapshot_window_hours: int = 72
    search_window_hours: int = 48
    search_order: str = "date"
    search_orders: list[str] | None = None

    def __post_init__(self) -> None:
        if self.watched_channels is None:
            self.watched_channels = []


__all__ = [
    "CircuitBreaker",
    "NicheConfig",
    "QuotaLedger",
    "VideoStore",
]
