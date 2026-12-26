"""Discovery & snapshot pipeline for YouTube Radar.

The pipeline is wired against Protocols (storage, quota ledger, circuit
breaker) so it can be dropped onto the merged ``db/`` storage layer without
changes.

The runner (``pipeline.runner``) is intentionally NOT imported eagerly
because it instantiates concrete adapters; import it explicitly when you
need the CLI entrypoint::

    from youtube_radar.pipeline.runner import Runner, main
"""

from youtube_radar.pipeline.discover import DiscoverResult, run_discovery
from youtube_radar.pipeline.protocols import (
    CircuitBreaker,
    NicheConfig,
    QuotaLedger,
    VideoStore,
)
from youtube_radar.pipeline.snapshot import SnapshotResult, run_snapshot

__all__ = [
    "CircuitBreaker",
    "DiscoverResult",
    "NicheConfig",
    "QuotaLedger",
    "SnapshotResult",
    "VideoStore",
    "run_discovery",
    "run_snapshot",
]
