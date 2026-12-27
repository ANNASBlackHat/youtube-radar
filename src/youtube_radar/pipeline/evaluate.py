"""Phase 2 evaluation & Telegram alerting stage for tracked videos."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from youtube_radar.config import FiltersConfig
from youtube_radar.db.repositories import Repository
from youtube_radar.filters.hard import apply_hard_filters
from youtube_radar.filters.reupload import check_reupload_suspect
from youtube_radar.scoring.models import ScoringConfig
from youtube_radar.scoring.routing import classify_alert_route
from youtube_radar.scoring.velocity import score_video
from youtube_radar.telegram.bot import TelegramBot
from youtube_radar.telegram.formatter import AlertPayload


@dataclass
class EvaluationResult:
    """Summary of one filter -> score -> alert pass."""

    niche: str
    evaluated: int = 0
    rejected: int = 0
    alerted_immediate: int = 0
    queued_digest: int = 0
    near_misses: int = 0
    reupload_suspects: int = 0
    digest_payloads: list[AlertPayload] = field(default_factory=list)
    near_miss_payloads: list[AlertPayload] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "niche": self.niche,
            "evaluated": self.evaluated,
            "rejected": self.rejected,
            "alerted_immediate": self.alerted_immediate,
            "queued_digest": self.queued_digest,
            "near_misses": self.near_misses,
            "reupload_suspects": self.reupload_suspects,
        }


def _to_alert_payload(
    video: Any,
    channel: Any | None,
    *,
    niche: str,
    reason: str,
    reupload_suspect: bool,
    latest_views: int | None,
    now: datetime,
) -> AlertPayload:
    subs = getattr(channel, "subscriber_count", None) if channel is not None else None
    return AlertPayload(
        video_id=video.video_id,
        channel_id=video.channel_id,
        title=video.title,
        niche=niche,
        thumbnail_url=video.thumbnail_url,
        channel_subscribers=subs,
        view_count=latest_views if latest_views is not None else video.view_count,
        reason=reason,
        reupload_suspect=reupload_suspect,
        published_at=video.published_at,
        now=now,
    )


def evaluate_and_alert(
    repo: Repository,
    *,
    niche: str,
    bot: TelegramBot | None = None,
    filters_config: FiltersConfig | None = None,
    scoring_config: ScoringConfig | None = None,
    blocklist_terms: list[str] | None = None,
    max_age_hours: int = 72,
    now: datetime | None = None,
) -> EvaluationResult:
    """Filter, score, route, and alert on ``tracking`` videos in ``repo``."""
    now = now or datetime.now(timezone.utc)
    tracking_videos = repo.list_tracking_videos(max_age_hours=max_age_hours, niche=niche)
    result = EvaluationResult(niche=niche, evaluated=len(tracking_videos))

    for video in tracking_videos:
        channel = repo.get_channel(video.channel_id) if video.channel_id else None
        decision = apply_hard_filters(
            video,
            channel,
            config=filters_config,
            blocklist_terms=blocklist_terms,
            now=now,
        )
        filter_checks = [
            {
                "rule": "hard_filter",
                "passed": decision.passed,
                "reason": decision.reason,
                "channel_tier": decision.channel_tier,
            }
        ]
        if not decision.passed:
            repo.db.videos.update_one(
                {"video_id": video.video_id},
                {
                    "$set": {
                        "filter_checks": filter_checks,
                        "topic": video.finding_keyword,
                        "updated_at": now,
                    }
                },
            )
            repo.update_video_status(video.video_id, "rejected", reason=decision.reason)
            result.rejected += 1
            continue

        reupload = check_reupload_suspect(
            video,
            [v for v in tracking_videos if v.video_id != video.video_id],
            channel=channel,
            now=now,
        )
        if reupload.is_reupload_suspect:
            result.reupload_suspects += 1

        snapshots = repo.list_snapshots(video.video_id, source=video.source)
        score_res = score_video(
            video,
            snapshots,
            config=scoring_config,
            now=now,
            channel=channel,
            source=video.source,
        )
        latest_views = snapshots[-1].view_count if snapshots else video.view_count
        repo.db.videos.update_one(
            {"video_id": video.video_id},
            {
                "$set": {
                    "topic": video.finding_keyword,
                    "filter_checks": filter_checks,
                    "score_details": {
                        "passed": score_res.passed,
                        "score": score_res.score,
                        "views_per_hour": score_res.views_per_hour,
                        "views_to_subs_ratio": score_res.views_to_subs_ratio,
                        "age_hours": score_res.age_hours,
                        "source_used": score_res.source_used,
                        "reason": score_res.reason,
                        "near_miss": score_res.near_miss,
                    },
                    "updated_at": now,
                }
            },
        )

        if not score_res.passed:
            if score_res.near_miss:
                result.near_misses += 1
                result.near_miss_payloads.append(
                    _to_alert_payload(
                        video,
                        channel,
                        niche=niche,
                        reason=score_res.reason,
                        reupload_suspect=reupload.is_reupload_suspect,
                        latest_views=latest_views,
                        now=now,
                    )
                )
            continue

        payload = _to_alert_payload(
            video,
            channel,
            niche=niche,
            reason=score_res.reason,
            reupload_suspect=reupload.is_reupload_suspect,
            latest_views=latest_views,
            now=now,
        )
        route = classify_alert_route(
            video,
            title=video.title,
            description=video.description,
            niche=niche,
        )
        if route == "immediate":
            if bot is not None:
                bot.send_alert(payload)
            repo.update_video_status(video.video_id, "alerted", reason=score_res.reason)
            result.alerted_immediate += 1
        else:
            result.queued_digest += 1
            result.digest_payloads.append(payload)

    return result


__all__ = ["EvaluationResult", "evaluate_and_alert"]
