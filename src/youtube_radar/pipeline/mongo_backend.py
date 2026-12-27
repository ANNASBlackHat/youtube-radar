"""Adapters bridging ``youtube_radar.db`` and ``youtube_radar.pipeline.protocols``."""

from __future__ import annotations

import datetime as _dt
from typing import Any

from youtube_radar.db.circuit_breaker import CircuitBreaker as DBCircuitBreaker
from youtube_radar.db.models import Snapshot, Video
from youtube_radar.db.quota import QuotaLedger as DBQuotaLedger
from youtube_radar.db.repositories import Repository
from youtube_radar.sources.base import NormalizedSnapshot, NormalizedVideo


class MongoVideoStore:
    """``VideoStore`` implementation backed by ``youtube_radar.db.Repository``."""

    def __init__(
        self,
        repo: Repository,
        *,
        niche: str,
        source: str = "youtube_api",
    ) -> None:
        self._repo = repo
        self._niche = niche
        self._source = source

    def load_tracked_videos(
        self, max_age: _dt.timedelta
    ) -> list[NormalizedVideo]:
        max_age_hours = int(max_age.total_seconds() // 3600)
        rows = self._repo.list_tracking_videos(
            max_age_hours=max_age_hours,
            niche=self._niche,
        )
        return [
            NormalizedVideo(
                video_id=v.video_id,
                title=v.title,
                channel_id=v.channel_id,
                channel_title=v.channel_title,
                published_at=v.published_at,
                duration_seconds=v.duration_seconds,
                view_count=v.view_count,
                like_count=v.like_count,
                comment_count=v.comment_count,
                thumbnail_url=v.thumbnail_url,
                description=v.description,
                tags=list(v.tags or []),
                made_for_kids=v.made_for_kids,
                language=v.language,
                keywords=[v.finding_keyword] if v.finding_keyword else [],
            )
            for v in rows
        ]

    def save_video(self, video: NormalizedVideo) -> None:
        finding_keyword = video.keywords[0] if video.keywords else None
        doc = Video(
            video_id=video.video_id,
            niche=self._niche,
            title=video.title,
            channel_id=video.channel_id,
            channel_title=video.channel_title,
            published_at=video.published_at,
            duration_seconds=video.duration_seconds,
            view_count=video.view_count,
            like_count=video.like_count,
            comment_count=video.comment_count,
            thumbnail_url=video.thumbnail_url,
            description=video.description,
            tags=list(video.tags or []),
            made_for_kids=video.made_for_kids,
            language=video.language,
            status="tracking",
            finding_keyword=finding_keyword,
            source=self._source,
        )
        self._repo.upsert_video_if_new(doc)

    def save_snapshot(self, snapshot: NormalizedSnapshot) -> None:
        kwargs: dict[str, Any] = {
            "video_id": snapshot.video_id,
            "source": snapshot.source,
            "view_count": snapshot.view_count,
            "like_count": snapshot.like_count,
            "comment_count": snapshot.comment_count,
        }
        if snapshot.captured_at is not None:
            kwargs["fetched_at"] = snapshot.captured_at
        doc = Snapshot(**kwargs)
        self._repo.save_snapshot(doc)
        fetched_at = doc.fetched_at
        from youtube_radar.db.models import API_DATA_TTL_DAYS

        expires_at = fetched_at + _dt.timedelta(days=API_DATA_TTL_DAYS)
        self._repo.db.videos.update_one(
            {"video_id": snapshot.video_id},
            {
                "$set": {
                    "view_count": snapshot.view_count,
                    "like_count": snapshot.like_count,
                    "comment_count": snapshot.comment_count,
                    "api_stats_source": snapshot.source,
                    "api_stats_fetched_at": fetched_at,
                    "api_stats_expires_at": expires_at,
                    "last_snapshot_at": fetched_at,
                    "updated_at": fetched_at,
                }
            },
        )

    def known_video_ids(self) -> set[str]:
        return {
            v.video_id
            for v in self._repo.list_videos(niche=self._niche, limit=10_000)
        }


class ProviderQuotaAdapter:
    """Bridges ``db.quota.QuotaLedger`` to ``pipeline.protocols.QuotaLedger``."""

    def __init__(
        self,
        ledger: DBQuotaLedger,
        provider: str = "youtube_search",
        *,
        cost_override: int | None = None,
    ) -> None:
        self._ledger = ledger
        self._provider = provider
        self._cost_override = cost_override

    def _effective_cost(self, cost: int) -> int:
        return self._cost_override if self._cost_override is not None else cost

    def check_available(self, cost: int = 1) -> bool:
        return self._ledger.can_consume(self._provider, cost=self._effective_cost(cost))

    def record(self, cost: int) -> None:
        self._ledger.consume(self._provider, cost=self._effective_cost(cost))


class ProviderBreakerAdapter:
    """Bridges ``db.circuit_breaker.CircuitBreaker`` to ``pipeline.protocols.CircuitBreaker``."""

    def __init__(
        self,
        breaker: DBCircuitBreaker,
        provider: str = "youtube_api",
        endpoint: str | None = "search",
    ) -> None:
        self._breaker = breaker
        self._provider = provider
        self._endpoint = endpoint

    def record_success(self) -> None:
        self._breaker.record_success(self._provider, endpoint=self._endpoint)

    def record_failure(self) -> None:
        self._breaker.record_failure(self._provider, endpoint=self._endpoint)

    @property
    def open(self) -> bool:
        return not self._breaker.allow_request(self._provider, endpoint=self._endpoint)


__all__ = [
    "MongoVideoStore",
    "ProviderBreakerAdapter",
    "ProviderQuotaAdapter",
]
