"""Snapshot pipeline.

Fetches view-count snapshots for tracked videos under 72h old, batching
up to 50 ids per adapter call, and saves each snapshot tagged with its
``source`` so snapshots from different sources are never compared.
"""

from __future__ import annotations

import datetime as _dt
import logging
from dataclasses import dataclass, field
from typing import Any

from youtube_radar.pipeline.protocols import NicheConfig, VideoStore
from youtube_radar.sources.base import NormalizedSnapshot, NormalizedVideo, SourceAdapter

log = logging.getLogger(__name__)


@dataclass
class SnapshotResult:
    """Outcome of a snapshot run."""

    source: str
    total: int = 0
    snapshotted: int = 0
    snapshots: list[NormalizedSnapshot] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "total": self.total,
            "snapshotted": self.snapshotted,
        }


def _batched(video_ids: list[str], batch_size: int = 50) -> list[list[str]]:
    return [video_ids[i : i + batch_size] for i in range(0, len(video_ids), batch_size)]


async def run_snapshot(
    *,
    adapter: SourceAdapter,
    config: NicheConfig,
    store: VideoStore,
    now: _dt.datetime | None = None,
    batch_size: int = 50,
) -> SnapshotResult:
    """Snapshot all tracked videos under ``config.snapshot_window_hours``.

    - Pulls tracking videos via ``store.load_tracked_videos(max_age)``.
    - Batches ids (up to ``batch_size``, default 50) and calls
      ``adapter.batch_get_stats`` for each batch.
    - Tags every snapshot with ``source`` (the adapter's
      :attr:`SourceAdapter.capabilities.source_name`) so that snapshots
      from different sources are never mixed when comparing.
    - Persists each snapshot via ``store.save_snapshot``.
    """
    now = now or _dt.datetime.now(_dt.timezone.utc)
    window = _dt.timedelta(hours=config.snapshot_window_hours)
    videos: list[NormalizedVideo] = store.load_tracked_videos(window)
    ids = [v.video_id for v in videos if v.video_id]

    result = SnapshotResult(source=adapter.capabilities.source_name, total=len(ids))
    for batch in _batched(ids, batch_size):
        if not batch:
            continue
        stats = await adapter.batch_get_stats(batch)
        for vid in batch:
            snap = stats.get(vid)
            if snap is None:
                # Adapter did not return this id (e.g. delisted). Record a
                # missing-signal snapshot with None stats, never 0.
                snap = NormalizedSnapshot(
                    video_id=vid,
                    source=adapter.capabilities.source_name,
                    captured_at=now,
                    view_count=None,
                    like_count=None,
                    comment_count=None,
                )
            else:
                # Ensure provenance is always stamped, even if the adapter
                # omitted it.
                snap.source = adapter.capabilities.source_name
                if snap.captured_at is None:
                    snap.captured_at = now
            result.snapshots.append(snap)
            store.save_snapshot(snap)
    result.snapshotted = len(result.snapshots)
    return result


__all__ = ["SnapshotResult", "run_snapshot"]
