"""Weekly metrics computation for the YouTube Radar (spec section 8).

Metrics are computed over a rolling window ending at ``now`` and read from
the same MongoDB database as the rest of the radar:

* ``videos``            -- alerted/rejected video lifecycle records,
* ``feedback``          -- user reactions recorded by the Telegram bot
                           (actions ``like`` / ``dislike`` / ``made``),
* ``quota_ledger``      -- per-provider API consumption,
* ``channels``          -- watched channels,
* ``missed_videos``     -- records produced by
                           :func:`youtube_radar.metrics.missed.record_missed_video`.

All metrics return ``None`` (never ``0``) when their denominator is zero or
the inputs are missing, so downstream formatting can render "no data"
instead of a fabricated zero.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from youtube_radar.db.models import ensure_utc, utcnow

from .missed import list_missed_videos

#: Feedback actions that count as "useful" (spec section 8: 👍 or "made").
POSITIVE_FEEDBACK_ACTIONS = ("like", "made")

#: Quota provider whose ledger entries count as searches.
SEARCH_PROVIDER = "youtube_search"


@dataclass
class WeeklyMetricsReport:
    """One week's radar metrics.

    Counters are ``int``; ratios and durations are ``float`` or ``None``.
    ``None`` always means "not computable in this window" and must be
    rendered as missing, never as zero.
    """

    niche: Optional[str]
    now: datetime
    days: int
    window_start: datetime

    #: Window counters
    alerted_count: int
    useful_count: int
    search_calls: int

    #: Derived metrics (``None`` when uncomputable)
    useful_rate: Optional[float]
    useful_per_100_searches: Optional[float]
    median_alert_earliness_hours: Optional[float]

    #: Missed videos (count + a short sample)
    missed_video_count: int
    missed_video_sample: list[dict[str, Any]] = field(default_factory=list)

    @property
    def window_label(self) -> str:
        start = self.window_start.strftime("%a %Y-%m-%d")
        end = self.now.strftime("%a %Y-%m-%d")
        return f"{start} → {end}"


def _alert_time(video_doc: dict[str, Any]) -> Optional[datetime]:
    """Best-effort alert timestamp for a video document.

    ``updated_at`` is written when a video's status changes to ``alerted``
    (see ``youtube_radar.db.repositories.update_video_status``), so it is
    the alert time for alerted videos.
    """

    raw = video_doc.get("updated_at")
    return ensure_utc(raw) if raw is not None else None


def _window_alerted_videos(
    db: Any, niche: Optional[str], window_start: datetime, now: datetime
) -> list[dict[str, Any]]:
    """Video docs alerted within ``[window_start, now]`` for ``niche``.

    A video counts as alerted in the window when its alert time
    (``updated_at``) is known and in range; videos without a recorded
    alert time fall back to ``first_seen_at``.
    """

    # An alerted video is in the window when its recorded alert time
    # (``updated_at``, written by ``update_video_status``) is known and in
    # range.  Documents without a recorded alert time fall back to
    # ``first_seen_at``; those are the only ones this branch matches.
    query: dict[str, Any] = {
        "status": "alerted",
        "$or": [
            {"updated_at": {"$gte": window_start, "$lte": now}},
            {
                "updated_at": None,
                "first_seen_at": {"$gte": window_start},
            },
        ],
    }
    if niche is not None:
        query["niche"] = niche

    docs = list(db.videos.find(query))
    result: list[dict[str, Any]] = []
    for doc in docs:
        alert_at = _alert_time(doc) or ensure_utc(doc.get("first_seen_at"))
        if alert_at is not None and window_start <= alert_at <= now:
            result.append(doc)
    return result


def _positive_feedback_count(
    db: Any,
    video_ids: set[str],
    niche: Optional[str],
    window_start: datetime,
    now: datetime,
) -> int:
    """Number of distinct alerted videos with at least one positive reaction.

    The ``feedback`` collection has no timestamp of its own, so a reaction
    only counts when the video it belongs to was alerted in the window.
    """

    if not video_ids:
        return 0
    query: dict[str, Any] = {
        "video_id": {"$in": sorted(video_ids)},
        "action": {"$in": list(POSITIVE_FEEDBACK_ACTIONS)},
    }
    if niche is not None:
        query["niche"] = niche
    docs = db.feedback.find(query)
    seen: set[str] = set()
    for doc in docs:
        seen.add(doc.get("video_id"))
    return len(seen)


def _search_calls_in_window(
    db: Any, window_start: datetime, now: datetime
) -> int:
    """Total YouTube search units consumed in the window.

    Sums ``used`` over all ``quota_ledger`` entries of the
    ``youtube_search`` provider whose ``window_start`` falls inside the
    metric window.  (Daily/hourly entries are disjoint, so a plain sum
    counts each call exactly once.)
    """

    query = {
        "provider": SEARCH_PROVIDER,
        "window_start": {"$gte": window_start, "$lte": now},
    }
    total = 0
    for doc in db.quota_ledger.find(query):
        total += int(doc.get("used") or 0)
    return total


def compute_weekly_metrics(
    db: Any,
    niche: Optional[str] = None,
    *,
    now: Optional[datetime] = None,
    days: int = 7,
) -> WeeklyMetricsReport:
    """Compute the spec's weekly metrics over the last ``days`` days.

    ``db`` is a pymongo/mongomock ``Database`` handle.  ``niche`` filters
    alerts, feedback and missed videos to one niche; quota usage is global.
    """

    if days < 1:
        raise ValueError("days must be >= 1")

    current = ensure_utc(now) or utcnow()
    window_start = current - timedelta(days=int(days))

    # -- alerts in the window -------------------------------------------
    alerted = _window_alerted_videos(db, niche, window_start, current)
    alerted_count = len(alerted)
    alerted_ids = {doc.get("video_id") for doc in alerted if doc.get("video_id")}

    # -- useful rate ------------------------------------------------------
    useful_count = _positive_feedback_count(
        db, alerted_ids, niche, window_start, current
    )
    if alerted_count:
        useful_rate: Optional[float] = useful_count / alerted_count
    else:
        useful_rate = None

    # -- useful per 100 searches -----------------------------------------
    search_calls = _search_calls_in_window(db, window_start, current)
    if search_calls > 0:
        useful_per_100_searches = (useful_count / search_calls) * 100.0
    else:
        useful_per_100_searches = None

    # -- median alert earliness -------------------------------------------
    earliness_hours: list[float] = []
    for doc in alerted:
        published = ensure_utc(doc.get("published_at"))
        alert_at = _alert_time(doc)
        if published is not None and alert_at is not None:
            hours = (alert_at - published).total_seconds() / 3600.0
            if hours >= 0:
                earliness_hours.append(hours)
    median_earliness = (
        statistics.median(earliness_hours) if earliness_hours else None
    )

    # -- missed videos ------------------------------------------------------
    missed_since = window_start
    missed_all = list_missed_videos(db, niche=niche, since=missed_since)
    missed_sample: list[dict[str, Any]] = []
    for item in missed_all[:5]:
        sample: dict[str, Any] = {"video_id": item.video_id}
        if item.title:
            sample["title"] = item.title
        if item.url or item.video_id:
            sample["url"] = item.url or (
                f"https://www.youtube.com/watch?v={item.video_id}"
            )
        if item.channel_title or item.channel_id:
            sample["channel"] = item.channel_title or item.channel_id
        if item.views is not None:
            sample["views"] = item.views
        if item.reason and item.reason != "recorded_missed":
            sample["reason"] = item.reason
        missed_sample.append(sample)

    return WeeklyMetricsReport(
        niche=niche,
        now=current,
        days=int(days),
        window_start=window_start,
        alerted_count=alerted_count,
        useful_count=useful_count,
        search_calls=search_calls,
        useful_rate=useful_rate,
        useful_per_100_searches=useful_per_100_searches,
        median_alert_earliness_hours=median_earliness,
        missed_video_count=len(missed_all),
        missed_video_sample=missed_sample,
    )


def format_weekly_metrics_message(report: WeeklyMetricsReport) -> str:
    """Render a Telegram-ready weekly summary message for a report.

    Missing metrics render as "no data" instead of fabricated zeros; an
    empty window still produces a short, explicit message.
    """

    niche_label = report.niche or "all niches"
    lines = [
        f"📊 <b>Weekly radar metrics · {niche_label}</b>",
        f"window: {report.window_label} ({report.days}d)",
        "",
        f"Alerts: {report.alerted_count:,} video(s)",
    ]

    if report.useful_rate is None:
        lines.append("Useful rate: no data (no alerts this window)")
    else:
        pct = report.useful_rate * 100.0
        lines.append(
            f"Useful rate: {report.useful_count}/{report.alerted_count} "
            f"({pct:.0f}%)"
        )

    if report.useful_per_100_searches is None:
        lines.append("Useful per 100 searches: no data (0 searches)")
    else:
        lines.append(
            f"Useful per 100 searches: "
            f"{report.useful_per_100_searches:.1f} "
            f"({report.search_calls:,} searches)"
        )

    if report.median_alert_earliness_hours is None:
        lines.append("Median alert earliness: no data")
    else:
        hours = report.median_alert_earliness_hours
        if hours >= 24:
            early = f"{int(hours // 24)}d {int(hours % 24)}h"
        else:
            early = f"{hours:.1f}h"
        lines.append(f"Median alert earliness: {early} after publish")

    lines.append("")
    if report.missed_video_count == 0:
        lines.append("Missed videos: 0")
    else:
        lines.append(
            f"Missed videos: {report.missed_video_count:,} this week"
        )
        for item in report.missed_video_sample:
            title = item.get("title") or item.get("video_id", "?")
            detail = []
            if item.get("channel"):
                detail.append(str(item["channel"]))
            if item.get("views") is not None:
                detail.append(f"{int(item['views']):,} views")
            suffix = f" ({', '.join(detail)})" if detail else ""
            lines.append(f"  • {title}{suffix}")
            if item.get("url"):
                lines.append(f"    🔗 {item['url']}")

    return "\n".join(lines)


__all__ = [
    "POSITIVE_FEEDBACK_ACTIONS",
    "SEARCH_PROVIDER",
    "WeeklyMetricsReport",
    "compute_weekly_metrics",
    "format_weekly_metrics_message",
]
