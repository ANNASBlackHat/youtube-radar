"""Re-upload suspicion detection (label-only, never deletes videos)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from typing import Any, Sequence

from youtube_radar.filters.channel_rules import resolve_channel_age_days

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class ReuploadConfig:
    """Configurable thresholds for re-upload suspicion labeling."""

    title_similarity_threshold: float = 0.78
    token_overlap_threshold: float = 0.70
    duration_ratio_threshold: float = 0.90
    young_channel_max_age_days: float = 90.0


@dataclass(frozen=True)
class ReuploadCheck:
    """Outcome of comparing a video against candidate originals.

    Suspects are labeled only (``is_reupload_suspect=True``) and never deleted.
    """

    is_reupload_suspect: bool
    reupload_reason: str | None = None
    matched_video_id: str | None = None
    title_similarity: float | None = None
    token_overlap: float | None = None
    duration_ratio: float | None = None
    channel_age_days: float | None = None


def _normalize_title(text: str | None) -> str:
    if not isinstance(text, str):
        return ""
    lowered = text.lower()
    cleaned = _NON_ALNUM_RE.sub(" ", lowered)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _title_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def _token_overlap(a: str, b: str) -> float:
    tokens_a = set(a.split())
    tokens_b = set(b.split())
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _duration_ratio(a: int | None, b: int | None) -> float | None:
    """Return ``min(a, b) / max(a, b)`` or ``None`` if either duration is missing."""
    if a is None or b is None:
        return None
    if a <= 0 or b <= 0:
        return None
    return min(a, b) / max(a, b)


def check_reupload_suspect(
    video: Any,
    candidates: Sequence[Any],
    *,
    channel: Any | None = None,
    channel_age_days: float | None = None,
    config: ReuploadConfig | None = None,
    now: datetime | None = None,
) -> ReuploadCheck:
    """Compare ``video`` against ``candidates`` to label potential re-uploads.

    Combines stdlib :class:`difflib.SequenceMatcher` title similarity, Jaccard
    token overlap, duration closeness ratio, and channel age. Videos are only
    labeled and never mutated or deleted.
    """
    cfg = config if config is not None else ReuploadConfig()
    resolved_age = resolve_channel_age_days(
        channel, channel_age_days=channel_age_days, now=now
    )
    is_young_channel = (
        resolved_age is not None and resolved_age <= cfg.young_channel_max_age_days
    )

    video_id = getattr(video, "video_id", None)
    norm_title = _normalize_title(getattr(video, "title", None))
    video_duration = getattr(video, "duration_seconds", None)

    if not norm_title or not candidates:
        return ReuploadCheck(
            is_reupload_suspect=False,
            reupload_reason=None,
            channel_age_days=resolved_age,
        )

    best_score = -1.0
    best_match: ReuploadCheck | None = None

    for candidate in candidates:
        cand_id = getattr(candidate, "video_id", None)
        if video_id is not None and cand_id == video_id:
            continue

        cand_title = _normalize_title(getattr(candidate, "title", None))
        if not cand_title:
            continue

        title_sim = _title_similarity(norm_title, cand_title)
        tok_overlap = _token_overlap(norm_title, cand_title)
        title_match = (
            title_sim >= cfg.title_similarity_threshold
            or tok_overlap >= cfg.token_overlap_threshold
        )
        if not title_match:
            continue

        dur_ratio = _duration_ratio(
            video_duration, getattr(candidate, "duration_seconds", None)
        )
        duration_match = (
            dur_ratio is not None and dur_ratio >= cfg.duration_ratio_threshold
        )

        # Require either close duration OR (missing duration + young channel).
        if duration_match and is_young_channel:
            label = "title_duration_and_young_channel_match"
            age_bonus = 0.2
        elif duration_match:
            label = "title_and_duration_match"
            age_bonus = 0.0
        elif dur_ratio is None and is_young_channel:
            label = "title_match_young_channel"
            age_bonus = 0.1
        else:
            continue

        dur_score = dur_ratio if dur_ratio is not None else 0.0
        score = (title_sim * 0.4) + (tok_overlap * 0.3) + (dur_score * 0.3) + age_bonus
        if score <= best_score:
            continue

        details = [
            f"title_sim={title_sim:.2f}",
            f"token_overlap={tok_overlap:.2f}",
        ]
        if dur_ratio is not None:
            details.append(f"duration_ratio={dur_ratio:.2f}")
        if resolved_age is not None:
            details.append(f"channel_age_days={resolved_age:.1f}")
        if cand_id is not None:
            details.insert(0, f"candidate={cand_id}")

        best_score = score
        best_match = ReuploadCheck(
            is_reupload_suspect=True,
            reupload_reason=f"{label}:{','.join(details)}",
            matched_video_id=cand_id,
            title_similarity=round(title_sim, 4),
            token_overlap=round(tok_overlap, 4),
            duration_ratio=round(dur_ratio, 4) if dur_ratio is not None else None,
            channel_age_days=resolved_age,
        )

    if best_match is not None:
        return best_match

    return ReuploadCheck(
        is_reupload_suspect=False,
        reupload_reason=None,
        channel_age_days=resolved_age,
    )


__all__ = ["ReuploadCheck", "ReuploadConfig", "check_reupload_suspect"]
