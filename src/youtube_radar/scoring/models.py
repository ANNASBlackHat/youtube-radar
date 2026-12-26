"""Configuration and result models for Phase 2 view-velocity scoring.

The defaults here are starting guesses from Section 5 of the handover spec and
are meant to be kept in config and calibrated after a week of collecting data.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from youtube_radar.db.models import ensure_utc

#: Views counting changed in August and November 2026, so historical baselines
#: recorded before this instant must not be compared against current readings.
BASELINE_CUTOFF = datetime(2026, 12, 1, tzinfo=timezone.utc)

#: ``(max_age_hours, min_views)`` defaults used until enough history exists.
DEFAULT_AGE_THRESHOLDS: tuple[tuple[float, int], ...] = (
    (6.0, 500),
    (24.0, 2000),
    (48.0, 5000),
    (72.0, 10000),
)

#: Words in a title/description/topic that mark the video as time-sensitive.
DEFAULT_NEWS_KEYWORDS: tuple[str, ...] = (
    "breaking",
    "just in",
    "announcement",
    "announces",
    "announced",
    "launch",
    "launches",
    "launched",
    "liftoff",
    "discovery",
    "discovers",
    "discovered",
    "confirms",
    "confirmed",
    "unveils",
    "unveiled",
    "first images",
    "new study",
    "mission update",
    "mission",
    "alert",
    "nasa",
    "esa",
    "spacex",
    "emergency",
    "live",
)

#: Structured signals (e.g. source/feed names) that mean "route immediately".
DEFAULT_NEWS_SIGNALS: tuple[str, ...] = (
    "breaking",
    "news_feed",
    "nasa_news",
    "esa_news",
    "arxiv",
    "press_release",
    "official_announcement",
    "launch",
    "alert",
)


class AgeBucket(BaseModel):
    """A fixed view threshold that applies up to ``max_age_hours``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_age_hours: float = Field(gt=0)
    min_views: int = Field(ge=0)


class ScoringConfig(BaseModel):
    """All tunables used by velocity scoring and alert routing."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    #: Fixed age-bucket thresholds for when there is not enough history yet.
    age_thresholds: list[AgeBucket] = Field(
        default_factory=lambda: [
            AgeBucket(max_age_hours=hours, min_views=views)
            for hours, views in DEFAULT_AGE_THRESHOLDS
        ]
    )
    #: A video is a near miss when its views are within this fraction of the
    #: threshold (inclusive) while still failing to pass.
    near_miss_min_ratio: float = 0.70
    near_miss_max_ratio: float = 0.99
    #: Historical baselines older than this instant are ignored.
    baseline_cutoff: datetime = BASELINE_CUTOFF
    #: Text keywords that mark an alert as news (immediate route).
    news_keywords: list[str] = Field(
        default_factory=lambda: list(DEFAULT_NEWS_KEYWORDS)
    )
    #: Explicit signals (feed/source tags) that mean immediate routing.
    news_signals: list[str] = Field(
        default_factory=lambda: list(DEFAULT_NEWS_SIGNALS)
    )

    @field_validator("age_thresholds", mode="before")
    @classmethod
    def _coerce_age_thresholds(cls, value: Any) -> Any:
        if value is None:
            return value
        coerced: list[Any] = []
        for item in value:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                coerced.append(
                    {"max_age_hours": item[0], "min_views": item[1]}
                )
            else:
                coerced.append(item)
        return coerced

    @field_validator("age_thresholds")
    @classmethod
    def _validate_age_thresholds(cls, value: list[AgeBucket]) -> list[AgeBucket]:
        if not value:
            raise ValueError("age_thresholds must contain at least one bucket")
        ordered = sorted(value, key=lambda bucket: bucket.max_age_hours)
        hours = [bucket.max_age_hours for bucket in ordered]
        if len(set(hours)) != len(hours):
            raise ValueError("age_thresholds must have unique max_age_hours")
        return ordered

    @field_validator("near_miss_min_ratio", "near_miss_max_ratio")
    @classmethod
    def _validate_ratio(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("near miss ratios must be between 0 and 1")
        return value

    @field_validator("baseline_cutoff")
    @classmethod
    def _validate_baseline_cutoff(cls, value: datetime) -> datetime:
        normalised = ensure_utc(value)
        if not isinstance(normalised, datetime):
            raise ValueError("baseline_cutoff must be a datetime")
        return normalised

    @field_validator("news_keywords", "news_signals")
    @classmethod
    def _normalise_keywords(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            if item is None:
                continue
            text = str(item).strip().lower()
            if text and text not in cleaned:
                cleaned.append(text)
        return cleaned

    @model_validator(mode="after")
    def _validate_near_miss_range(self) -> "ScoringConfig":
        if self.near_miss_min_ratio > self.near_miss_max_ratio:
            raise ValueError(
                "near_miss_min_ratio must be <= near_miss_max_ratio"
            )
        return self


class ScoreResult(BaseModel):
    """Outcome of scoring one video against its comparable-age threshold."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    score: float
    views_per_hour: float | None = None
    views_to_subs_ratio: float | None = None
    age_hours: float | None = None
    source_used: str | None = None
    reason: str = ""
    near_miss: bool = False


__all__ = [
    "AgeBucket",
    "BASELINE_CUTOFF",
    "DEFAULT_AGE_THRESHOLDS",
    "DEFAULT_NEWS_KEYWORDS",
    "DEFAULT_NEWS_SIGNALS",
    "ScoreResult",
    "ScoringConfig",
]
