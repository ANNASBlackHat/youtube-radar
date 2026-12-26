"""Comparable-age view-velocity scoring.

Rules implemented here (spec Section 5):

* Snapshots are only compared with snapshots from the **same source**; mixing
  ``youtube_api`` and ``rss`` readings is rejected.
* Views are scored against fixed thresholds for the video's age bucket until
  enough history exists.
* Velocity (``views_per_hour``) comes from a same-source snapshot delta when a
  usable baseline exists, otherwise from views divided by age.
* Baselines recorded before ``ScoringConfig.baseline_cutoff`` (2026-12-01 UTC)
  are ignored because YouTube changed how views are counted in 2026.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from youtube_radar.db.models import ensure_utc
from youtube_radar.scoring.models import AgeBucket, ScoreResult, ScoringConfig


class MixedSourceError(ValueError):
    """Raised when a comparison would mix snapshots from different sources."""


@dataclass(frozen=True)
class SnapshotDelta:
    """Views gained between two same-source snapshots."""

    source: str
    baseline_at: datetime
    latest_at: datetime
    baseline_views: int
    latest_views: int
    delta_views: int
    delta_hours: float
    views_per_hour: float | None


# --------------------------------------------------------------------- #
# Generic accessors: work with db Snapshot/Video models, source dataclasses
# (NormalizedSnapshot/NormalizedVideo), plain dicts, or simple namespaces.
# --------------------------------------------------------------------- #


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        for name in names:
            if name in obj and obj[name] is not None:
                return obj[name]
        return default
    for name in names:
        if hasattr(obj, name):
            value = getattr(obj, name)
            if value is not None and not callable(value):
                return value
    return default


def _as_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    normalised = ensure_utc(value)
    if isinstance(normalised, datetime):
        if normalised.tzinfo is None:
            normalised = normalised.replace(tzinfo=timezone.utc)
        return normalised.astimezone(timezone.utc)
    return None


def snapshot_source(snapshot: Any) -> str | None:
    value = _get(snapshot, "source", "snapshot_source", "api_stats_source")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def snapshot_views(snapshot: Any) -> int | None:
    value = _get(snapshot, "view_count", "views")
    return _as_int(value)


def snapshot_timestamp(snapshot: Any) -> datetime | None:
    value = _get(snapshot, "fetched_at", "captured_at", "created_at")
    return _as_datetime(value)


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def video_views(video: Any) -> int | None:
    return _as_int(_get(video, "view_count", "views"))


def video_published_at(video: Any) -> datetime | None:
    return _as_datetime(_get(video, "published_at", "published"))


def subscriber_count_of(
    channel: Any = None, fallback: Any = None
) -> int | None:
    """Read a subscriber count from a channel-like object or number."""

    for candidate in (channel, fallback):
        if candidate is None:
            continue
        if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
            return int(candidate)
        value = _as_int(
            _get(candidate, "subscriber_count", "subscribers")
        )
        if value is not None:
            return value
    return None


# --------------------------------------------------------------------- #
# Same-source snapshot selection and deltas
# --------------------------------------------------------------------- #


def is_baseline_usable(
    timestamp: datetime | None, config: ScoringConfig | None = None
) -> bool:
    """Whether a snapshot timestamp may be used as a historical baseline."""

    cfg = config or ScoringConfig()
    moment = _as_datetime(timestamp)
    if moment is None:
        return False
    return moment >= cfg.baseline_cutoff


def group_snapshots_by_source(
    snapshots: Sequence[Any],
) -> dict[str, list[Any]]:
    """Group snapshots by their source string."""

    grouped: dict[str, list[Any]] = {}
    for snapshot in snapshots or ():
        source = snapshot_source(snapshot)
        if source is None:
            continue
        grouped.setdefault(source, []).append(snapshot)
    return grouped


def select_same_source_snapshots(
    snapshots: Sequence[Any], source: str | None
) -> list[Any]:
    """Valid snapshots for one source, sorted oldest to newest.

    Snapshots from any other source are discarded (never merged), even when
    they are newer or have higher view counts.
    """

    if not source:
        return []
    selected: list[tuple[datetime, int, Any]] = []
    for index, snapshot in enumerate(snapshots or ()):
        if snapshot_source(snapshot) != source:
            continue
        timestamp = snapshot_timestamp(snapshot)
        views = snapshot_views(snapshot)
        if timestamp is None or views is None:
            continue
        selected.append((timestamp, index, snapshot))
    selected.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in selected]


def choose_source(snapshots: Sequence[Any]) -> str | None:
    """Pick the source of the newest valid snapshot.

    When multiple sources exist, the newest snapshot decides which single
    source is scored; other sources are ignored rather than combined.
    """

    newest: tuple[datetime, int, str] | None = None
    for index, snapshot in enumerate(snapshots or ()):
        source = snapshot_source(snapshot)
        timestamp = snapshot_timestamp(snapshot)
        views = snapshot_views(snapshot)
        if source is None or timestamp is None or views is None:
            continue
        candidate = (timestamp, index, source)
        if newest is None or candidate > newest:
            newest = candidate
    return newest[2] if newest else None


def compute_snapshot_delta(
    baseline: Any,
    latest: Any,
    config: ScoringConfig | None = None,
) -> SnapshotDelta | None:
    """Compute the views gained between two snapshots of the same source.

    Raises :class:`MixedSourceError` if the snapshots come from different
    sources. Returns ``None`` when a delta cannot be computed (missing values
    or a non-positive time span).
    """

    baseline_source = snapshot_source(baseline)
    latest_source = snapshot_source(latest)
    if baseline_source is None or latest_source is None:
        return None
    if baseline_source != latest_source:
        raise MixedSourceError(
            "cannot compare snapshots from different sources: "
            f"{baseline_source!r} vs {latest_source!r}"
        )

    baseline_at = snapshot_timestamp(baseline)
    latest_at = snapshot_timestamp(latest)
    baseline_views = snapshot_views(baseline)
    latest_views = snapshot_views(latest)
    if (
        baseline_at is None
        or latest_at is None
        or baseline_views is None
        or latest_views is None
    ):
        return None

    delta_hours = (latest_at - baseline_at).total_seconds() / 3600.0
    if delta_hours <= 0:
        return None

    delta_views = latest_views - baseline_views
    return SnapshotDelta(
        source=latest_source,
        baseline_at=baseline_at,
        latest_at=latest_at,
        baseline_views=baseline_views,
        latest_views=latest_views,
        delta_views=delta_views,
        delta_hours=delta_hours,
        views_per_hour=delta_views / delta_hours,
    )


def same_source_delta(
    snapshots: Sequence[Any],
    *,
    source: str | None = None,
    config: ScoringConfig | None = None,
) -> SnapshotDelta | None:
    """Delta between the latest snapshot and the newest usable baseline.

    Only snapshots from ``source`` (or the newest snapshot's source when
    ``source`` is omitted) are considered. Baselines older than the config's
    ``baseline_cutoff`` are ignored.
    """

    cfg = config or ScoringConfig()
    chosen_source = source or choose_source(snapshots)
    if chosen_source is None:
        return None
    same = select_same_source_snapshots(snapshots, chosen_source)
    if len(same) < 2:
        return None

    latest = same[-1]
    latest_at = snapshot_timestamp(latest)
    if latest_at is None:
        return None

    baseline = None
    for candidate in reversed(same[:-1]):
        timestamp = snapshot_timestamp(candidate)
        if timestamp is None or timestamp >= latest_at:
            continue
        if not is_baseline_usable(timestamp, cfg):
            continue
        baseline = candidate
        break
    if baseline is None:
        return None

    return compute_snapshot_delta(baseline, latest, cfg)


def excluded_old_baselines(
    snapshots: Sequence[Any], *, source: str | None = None,
    config: ScoringConfig | None = None,
) -> list[Any]:
    """Older same-source snapshots that were dropped by the cutoff rule."""

    cfg = config or ScoringConfig()
    chosen_source = source or choose_source(snapshots)
    if chosen_source is None:
        return []
    same = select_same_source_snapshots(snapshots, chosen_source)
    if not same:
        return []
    latest = same[-1]
    latest_at = snapshot_timestamp(latest)
    excluded: list[Any] = []
    for candidate in same[:-1]:
        timestamp = snapshot_timestamp(candidate)
        if timestamp is None or latest_at is None:
            continue
        if timestamp < latest_at and not is_baseline_usable(timestamp, cfg):
            excluded.append(candidate)
    return excluded


# --------------------------------------------------------------------- #
# Comparable-age helpers
# --------------------------------------------------------------------- #


def estimate_views_at_age(
    snapshots: Sequence[Any],
    *,
    published_at: datetime | None,
    target_age_hours: float,
    source: str | None = None,
    config: ScoringConfig | None = None,
) -> float | None:
    """Views at a comparable age for one video, from same-source snapshots.

    Linearly interpolates between the two same-source snapshots that bracket
    ``target_age_hours`` (measured from ``published_at``). Targets outside the
    observed range clamp to the nearest observation instead of extrapolating.
    """

    published = _as_datetime(published_at)
    if published is None:
        return None
    chosen_source = source or choose_source(snapshots)
    if chosen_source is None:
        return None
    same = select_same_source_snapshots(snapshots, chosen_source)
    if not same:
        return None

    observations: list[tuple[float, int]] = []
    for snapshot in same:
        timestamp = snapshot_timestamp(snapshot)
        views = snapshot_views(snapshot)
        if timestamp is None or views is None:
            continue
        age_hours = (timestamp - published).total_seconds() / 3600.0
        if age_hours < 0:
            continue
        observations.append((age_hours, views))
    if not observations:
        return None
    observations.sort(key=lambda item: item[0])

    target = max(float(target_age_hours), 0.0)
    if target <= observations[0][0]:
        return float(observations[0][1])
    if target >= observations[-1][0]:
        return float(observations[-1][1])

    for (age_a, views_a), (age_b, views_b) in zip(
        observations, observations[1:]
    ):
        if age_a <= target <= age_b:
            if age_b == age_a:
                return float(views_b)
            weight = (target - age_a) / (age_b - age_a)
            return views_a + (views_b - views_a) * weight
    return float(observations[-1][1])


def select_age_bucket(
    age_hours: float | None, config: ScoringConfig | None = None
) -> AgeBucket:
    """Return the fixed threshold bucket covering ``age_hours``.

    Ages beyond the longest bucket keep using the longest bucket's threshold.
    A missing age falls back to the longest (most conservative) bucket.
    """

    cfg = config or ScoringConfig()
    if age_hours is None:
        return cfg.age_thresholds[-1]
    age = max(float(age_hours), 0.0)
    for bucket in cfg.age_thresholds:
        if age <= bucket.max_age_hours:
            return bucket
    return cfg.age_thresholds[-1]


def fixed_view_threshold(
    age_hours: float | None, config: ScoringConfig | None = None
) -> int:
    """Fixed minimum view count for an age, from the configured buckets."""

    return select_age_bucket(age_hours, config).min_views


def compute_views_per_hour(
    views: int | None, age_hours: float | None
) -> float | None:
    """Average views per hour since publication."""

    if views is None or age_hours is None:
        return None
    if age_hours <= 0:
        return None
    return views / age_hours


def compute_views_to_subs_ratio(
    views: int | None, subscriber_count: int | None
) -> float | None:
    """Views divided by channel subscribers.

    Returns ``None`` when the subscriber count is unknown or not positive.
    """

    if views is None or subscriber_count is None:
        return None
    if subscriber_count <= 0:
        return None
    return views / subscriber_count


def _format_hours(value: float) -> str:
    if value == int(value):
        return f"{int(value)}h"
    return f"{value:g}h"


# --------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------- #


def score_video(
    video: Any = None,
    snapshots: Sequence[Any] | None = None,
    *,
    config: ScoringConfig | None = None,
    now: datetime | None = None,
    subscriber_count: int | None = None,
    channel: Any = None,
    source: str | None = None,
    age_hours: float | None = None,
    views: int | None = None,
) -> ScoreResult:
    """Score one video on views at a comparable age.

    Parameters
    ----------
    video:
        A ``Video``, ``NormalizedVideo``, mapping, or any object exposing
        ``view_count``/``views`` and ``published_at``.
    snapshots:
        Snapshot-like readings. Only snapshots from a single source are used;
        ``source`` selects it explicitly, otherwise the newest snapshot's
        source wins and all other sources are ignored.
    config:
        :class:`ScoringConfig`; defaults are used when omitted.
    now:
        Reference time when the latest snapshot carries no timestamp.
    subscriber_count / channel:
        Subscriber count for ``views_to_subs_ratio``. A channel-like object
        may be passed instead; ``None`` or ``<= 0`` keeps the ratio ``None``.
    source:
        Force scoring against snapshots from this source only.
    age_hours:
        Explicit age override (used when ``published_at`` is unavailable).
    views:
        Explicit current view count override (used when no snapshot exists).
    """

    cfg = config or ScoringConfig()
    snapshots = list(snapshots or ())

    notes: list[str] = []

    # ---- select one source and the latest reading from it --------------
    chosen_source = source or choose_source(snapshots)
    same_source = select_same_source_snapshots(snapshots, chosen_source)
    latest_snapshot = same_source[-1] if same_source else None

    ignored_sources = sorted(
        {
            snapshot_source(snapshot)
            for snapshot in snapshots
            if snapshot_source(snapshot) is not None
            and snapshot_source(snapshot) != chosen_source
        }
    )

    observed_views = _as_int(views) if views is not None else None
    observed_at: datetime | None = None
    source_used: str | None = None

    if observed_views is not None:
        source_used = chosen_source
        observed_at = snapshot_timestamp(latest_snapshot) if latest_snapshot else None
    elif latest_snapshot is not None:
        observed_views = snapshot_views(latest_snapshot)
        observed_at = snapshot_timestamp(latest_snapshot)
        source_used = snapshot_source(latest_snapshot)
    else:
        fallback_views = video_views(video)
        if fallback_views is not None:
            observed_views = fallback_views
            notes.append("no snapshots; used video view_count")
        if chosen_source is not None:
            notes.append(f"no usable snapshots for source {chosen_source!r}")

    if ignored_sources:
        notes.append(
            "ignored snapshots from other sources: " + ", ".join(ignored_sources)
        )

    # ---- age ----------------------------------------------------------
    reference_time = observed_at or _as_datetime(now) or datetime.now(timezone.utc)
    published_at = video_published_at(video)
    if age_hours is None:
        if published_at is not None:
            age_hours = max(
                (reference_time - published_at).total_seconds() / 3600.0, 0.0
            )
    else:
        age_hours = max(float(age_hours), 0.0)
        if published_at is None:
            notes.append("age supplied explicitly")

    # ---- threshold / pass / near miss ---------------------------------
    bucket = select_age_bucket(age_hours, cfg)
    threshold = bucket.min_views
    bucket_label = f"<={_format_hours(bucket.max_age_hours)}"
    if age_hours is None:
        notes.append(
            f"age unknown; using longest bucket threshold {threshold}"
        )

    subs = (
        _as_int(subscriber_count)
        if subscriber_count is not None
        else subscriber_count_of(channel)
    )
    ratio = compute_views_to_subs_ratio(observed_views, subs)

    if observed_views is None:
        notes.insert(0, "no view count available")
        return ScoreResult(
            passed=False,
            score=0.0,
            views_per_hour=None,
            views_to_subs_ratio=ratio,
            age_hours=age_hours,
            source_used=source_used,
            reason="; ".join(notes),
            near_miss=False,
        )

    passed = observed_views >= threshold
    if threshold > 0:
        score = observed_views / threshold
    else:
        score = 1.0 if observed_views >= 0 else 0.0

    near_miss = False
    if not passed and threshold > 0:
        near_miss = (
            cfg.near_miss_min_ratio
            <= score
            <= cfg.near_miss_max_ratio
        )

    # ---- velocity -----------------------------------------------------
    views_per_hour: float | None = None
    delta = None
    if latest_snapshot is not None and chosen_source is not None:
        delta = same_source_delta(
            snapshots, source=chosen_source, config=cfg
        )

    if delta is not None and delta.views_per_hour is not None:
        views_per_hour = delta.views_per_hour
        notes.append(
            "velocity from same-source delta "
            f"({delta.baseline_views}->{delta.latest_views} views over "
            f"{delta.delta_hours:.2f}h, source={delta.source})"
        )
    else:
        old_baselines = excluded_old_baselines(
            snapshots, source=chosen_source, config=cfg
        )
        if old_baselines:
            cutoff = cfg.baseline_cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")
            notes.append(
                f"ignored {len(old_baselines)} baseline(s) older than {cutoff}"
            )
        views_per_hour = compute_views_per_hour(observed_views, age_hours)
        if views_per_hour is not None:
            notes.append("velocity from views/age (no usable same-source baseline)")

    # ---- reason -------------------------------------------------------
    age_text = f"{age_hours:.2f}h" if age_hours is not None else "unknown"
    outcome = "passed" if passed else (
        "near miss" if near_miss else "below threshold"
    )
    primary = (
        f"{outcome}: views={observed_views} vs threshold={threshold} "
        f"(bucket {bucket_label}, age={age_text}, "
        f"source={source_used or 'none'})"
    )
    reason = primary
    if notes:
        reason = primary + "; " + "; ".join(notes)

    return ScoreResult(
        passed=passed,
        score=score,
        views_per_hour=views_per_hour,
        views_to_subs_ratio=ratio,
        age_hours=age_hours,
        source_used=source_used,
        reason=reason,
        near_miss=near_miss,
    )


__all__ = [
    "MixedSourceError",
    "SnapshotDelta",
    "choose_source",
    "compute_snapshot_delta",
    "compute_views_per_hour",
    "compute_views_to_subs_ratio",
    "estimate_views_at_age",
    "excluded_old_baselines",
    "fixed_view_threshold",
    "group_snapshots_by_source",
    "is_baseline_usable",
    "same_source_delta",
    "score_video",
    "select_age_bucket",
    "select_same_source_snapshots",
    "snapshot_source",
    "snapshot_timestamp",
    "snapshot_views",
    "subscriber_count_of",
    "video_published_at",
    "video_views",
]
