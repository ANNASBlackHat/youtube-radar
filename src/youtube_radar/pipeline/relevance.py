"""Niche-sentence relevance check stage with description_version caching."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable

from youtube_radar.ai.client import GeminiClient
from youtube_radar.ai.tasks import check_relevance
from youtube_radar.db.repositories import Repository


@dataclass
class RelevanceStageResult:
    """Summary of one relevance-check pass."""

    niche: str
    description_version: int
    checked: int = 0
    skipped_already_judged: int = 0
    kept: int = 0
    rejected: int = 0
    llm_decided: int = 0
    fallback_decided: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "niche": self.niche,
            "description_version": self.description_version,
            "checked": self.checked,
            "skipped_already_judged": self.skipped_already_judged,
            "kept": self.kept,
            "rejected": self.rejected,
            "llm_decided": self.llm_decided,
            "fallback_decided": self.fallback_decided,
        }


def run_relevance_check(
    repo: Repository,
    *,
    niche: str,
    niche_description: str | None = None,
    description_version: int = 1,
    seed_keywords: Iterable[str] = (),
    blocklist_terms: Iterable[str] = (),
    client: GeminiClient | None = None,
    max_age_hours: int = 72,
    batch_size: int = 25,
    now: datetime | None = None,
) -> RelevanceStageResult:
    """Judge ``tracking`` videos once per ``description_version``.

    - Videos already judged at ``description_version`` are skipped (no repeat LLM calls).
    - Without Gemini (or on failure), ``check_relevance`` falls back deterministically
      to keywords, trusted channels, and blocklist rules.
    - Irrelevant videos are marked ``status="rejected"`` with their reason preserved.
    """
    now = now or datetime.now(timezone.utc)
    tracking = repo.list_tracking_videos(max_age_hours=max_age_hours, niche=niche)
    result = RelevanceStageResult(niche=niche, description_version=description_version)

    to_judge: list[Any] = []
    for video in tracking:
        raw_extra = video.model_dump()
        judged_version = raw_extra.get("description_version")
        if judged_version == description_version and raw_extra.get("relevant") is not None:
            result.skipped_already_judged += 1
            continue
        to_judge.append(video)

    if not to_judge:
        return result

    # Enrich trusted-channel context for fallback mode
    channels = {c.channel_id: c for c in repo.list_channels()}
    items_for_check: list[dict[str, Any]] = []
    for video in to_judge:
        ch = channels.get(video.channel_id) if video.channel_id else None
        trusted = ch is not None and ch.status in ("watched", "favorite")
        items_for_check.append(
            {
                "video_id": video.video_id,
                "title": video.title,
                "description": video.description,
                "finding_keyword": video.finding_keyword or ("trusted_channel" if trusted else ""),
                "channel_title": video.channel_title,
            }
        )

    judgments = check_relevance(
        items_for_check,
        niche=niche,
        niche_description=niche_description,
        seed_keywords=list(seed_keywords),
        blocklist_terms=list(blocklist_terms),
        client=client,
        batch_size=batch_size,
    )
    result.checked = len(judgments)

    for j in judgments:
        decided_by = "fallback" if j.used_fallback else "llm"
        if j.used_fallback:
            result.fallback_decided += 1
        else:
            result.llm_decided += 1

        update_fields: dict[str, Any] = {
            "relevant": j.relevant,
            "relevance_reason": j.reason,
            "relevance_decided_by": decided_by,
            "description_version": description_version,
            "updated_at": now,
        }
        repo.db.videos.update_one({"video_id": j.video_id}, {"$set": update_fields})
        if j.relevant:
            result.kept += 1
        else:
            repo.update_video_status(j.video_id, "rejected", reason=j.reason)
            result.rejected += 1

    return result


__all__ = ["RelevanceStageResult", "run_relevance_check"]
