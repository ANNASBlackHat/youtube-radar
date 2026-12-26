"""Unit tests for weekly metrics and missed-video reporting (Phase 3).

All storage is in-memory via mongomock; no network or real MongoDB.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import mongomock
import pytest

from youtube_radar.metrics import (
    WeeklyMetricsReport,
    compute_weekly_metrics,
    format_weekly_metrics_message,
    list_missed_videos,
    record_missed_video,
)

UTC = timezone.utc
NOW = datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC)
DAY = timedelta(days=1)


@pytest.fixture()
def db():
    client = mongomock.MongoClient()
    database = client["youtube_radar_metrics_test"]
    # Minimal indexes so queries behave like the real schema.
    database.videos.create_index("video_id", unique=True, name="uniq_video_id")
    database.quota_ledger.create_index(
        [
            ("provider", 1),
            ("window", 1),
            ("window_start", 1),
        ],
        unique=True,
        name="uniq_provider_window_start",
    )
    return database


def _alert_video(
    db,
    video_id: str,
    *,
    niche: str = "ai",
    published: datetime,
    alerted_at: datetime,
    channel_id: str | None = None,
    title: str | None = None,
) -> None:
    db.videos.insert_one(
        {
            "video_id": video_id,
            "title": title or f"video {video_id}",
            "channel_id": channel_id,
            "channel_title": "Some Channel",
            "niche": niche,
            "status": "alerted",
            "published_at": published,
            "first_seen_at": alerted_at,
            "updated_at": alerted_at,
            "url": f"https://www.youtube.com/watch?v={video_id}",
        }
    )


def _feedback(db, video_id: str, action: str, niche: str = "ai") -> None:
    db.feedback.insert_one(
        {"video_id": video_id, "niche": niche, "action": action}
    )


def _quota(db, window_start: datetime, used: int, window: str = "day") -> None:
    db.quota_ledger.insert_one(
        {
            "provider": "youtube_search",
            "window": window,
            "window_start": window_start,
            "used": used,
        }
    )


# ---------------------------------------------------------------------------
# useful_rate
# ---------------------------------------------------------------------------


def test_useful_rate_counts_positive_feedback_over_alerted(db):
    # 4 alerts in the window; 2 have positive feedback.
    _alert_video(db, "a1", published=NOW - 3 * DAY, alerted_at=NOW - 3 * DAY + timedelta(hours=5))
    _alert_video(db, "a2", published=NOW - 2 * DAY, alerted_at=NOW - 2 * DAY + timedelta(hours=1))
    _alert_video(db, "a3", published=NOW - DAY, alerted_at=NOW - DAY + timedelta(hours=2))
    _alert_video(db, "a4", published=NOW - 5 * DAY, alerted_at=NOW - 5 * DAY + timedelta(hours=9))
    _feedback(db, "a1", "like")
    _feedback(db, "a2", "made")
    _feedback(db, "a3", "dislike")
    _feedback(db, "a1", "like")  # duplicate reaction for the same video

    report = compute_weekly_metrics(db, "ai", now=NOW)
    assert report.alerted_count == 4
    assert report.useful_count == 2
    assert report.useful_rate == pytest.approx(0.5)


def test_useful_rate_none_when_no_alerts(db, now=NOW):
    report = compute_weekly_metrics(db, "ai", now=now)
    assert report.alerted_count == 0
    assert report.useful_count == 0
    assert report.useful_rate is None  # not fabricated 0.0


def test_useful_rate_ignores_alerts_outside_window(db):
    _alert_video(db, "old", published=NOW - 30 * DAY, alerted_at=NOW - 30 * DAY)
    _feedback(db, "old", "like")
    report = compute_weekly_metrics(db, "ai", now=NOW, days=7)
    assert report.alerted_count == 0
    assert report.useful_rate is None


def test_useful_rate_filters_by_niche(db):
    _alert_video(db, "ai1", niche="ai", published=NOW - DAY, alerted_at=NOW - DAY)
    _alert_video(db, "ml1", niche="ml", published=NOW - DAY, alerted_at=NOW - DAY)
    _feedback(db, "ml1", "like")
    report = compute_weekly_metrics(db, "ai", now=NOW)
    assert report.alerted_count == 1
    assert report.useful_count == 0
    assert report.useful_rate == 0.0


# ---------------------------------------------------------------------------
# useful_per_100_searches
# ---------------------------------------------------------------------------


def test_useful_per_100_searches(db):
    _alert_video(db, "a1", published=NOW - 2 * DAY, alerted_at=NOW - 2 * DAY)
    _alert_video(db, "a2", published=NOW - DAY, alerted_at=NOW - DAY)
    _feedback(db, "a1", "like")
    _feedback(db, "a2", "made")
    _quota(db, NOW - 5 * DAY, 30)
    _quota(db, NOW - 2 * DAY, 70)

    report = compute_weekly_metrics(db, "ai", now=NOW)
    assert report.search_calls == 100
    assert report.useful_per_100_searches == pytest.approx(2.0)


def test_useful_per_100_searches_none_without_searches(db):
    _alert_video(db, "a1", published=NOW - DAY, alerted_at=NOW - DAY)
    _feedback(db, "a1", "like")
    report = compute_weekly_metrics(db, "ai", now=NOW)
    assert report.search_calls == 0
    assert report.useful_per_100_searches is None


def test_useful_per_100_searches_ignores_quota_outside_window(db):
    _quota(db, NOW - 20 * DAY, 500)  # older than the 7-day window
    report = compute_weekly_metrics(db, "ai", now=NOW)
    assert report.search_calls == 0
    assert report.useful_per_100_searches is None


# ---------------------------------------------------------------------------
# median_alert_earliness_hours
# ---------------------------------------------------------------------------


def test_median_alert_earliness_hours(db):
    # Alerts arriving 4, 6 and 8 hours after publish -> median 6.
    _alert_video(db, "e1", published=NOW - 2 * DAY, alerted_at=NOW - 2 * DAY + timedelta(hours=4))
    _alert_video(db, "e2", published=NOW - DAY, alerted_at=NOW - DAY + timedelta(hours=6))
    _alert_video(db, "e3", published=NOW - 5 * DAY, alerted_at=NOW - 5 * DAY + timedelta(hours=8))

    report = compute_weekly_metrics(db, "ai", now=NOW)
    assert report.median_alert_earliness_hours == pytest.approx(6.0)


def test_median_alert_earliness_hours_even_count(db):
    # Two values -> mean of the middle pair (statistics.median).
    _alert_video(db, "e1", published=NOW - 2 * DAY, alerted_at=NOW - 2 * DAY + timedelta(hours=2))
    _alert_video(db, "e2", published=NOW - DAY, alerted_at=NOW - DAY + timedelta(hours=8))
    report = compute_weekly_metrics(db, "ai", now=NOW)
    assert report.median_alert_earliness_hours == pytest.approx(5.0)


def test_median_alert_earliness_hours_none_when_no_alerts(db):
    report = compute_weekly_metrics(db, "ai", now=NOW)
    assert report.median_alert_earliness_hours is None


def test_median_alert_earliness_hours_skips_missing_published_at(db):
    db.videos.insert_one(
        {
            "video_id": "no-pub",
            "niche": "ai",
            "status": "alerted",
            "first_seen_at": NOW - DAY,
            "updated_at": NOW - DAY,
        }
    )
    _alert_video(db, "ok", published=NOW - DAY, alerted_at=NOW - DAY + timedelta(hours=3))
    report = compute_weekly_metrics(db, "ai", now=NOW)
    assert report.alerted_count == 2
    assert report.median_alert_earliness_hours == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# missed videos: record + list
# ---------------------------------------------------------------------------


def test_record_and_list_missed_video(db):
    recorded = record_missed_video(
        db,
        "miss1",
        title="Missed upload",
        channel_id="ch1",
        channel_title="Watched Channel",
        niche="ai",
        views=12345,
        published_at=NOW - 2 * DAY,
        now=NOW,
    )
    assert recorded.video_id == "miss1"
    assert recorded.recorded_at == NOW

    found = list_missed_videos(db)
    assert [m.video_id for m in found] == ["miss1"]
    assert found[0].views == 12345
    assert found[0].published_at == NOW - 2 * DAY
    assert found[0].reason == "recorded_missed"


def test_record_missed_video_is_idempotent(db):
    first = record_missed_video(db, "dup1", now=NOW)
    second = record_missed_video(db, "dup1", now=NOW + DAY)
    assert second.recorded_at == first.recorded_at
    assert db.missed_videos.count_documents({}) == 1


def test_list_missed_videos_filters_by_niche_and_since(db):
    record_missed_video(db, "n1", niche="ai", now=NOW - 2 * DAY)
    record_missed_video(db, "n2", niche="ml", now=NOW - DAY)
    record_missed_video(db, "n3", niche="ai", now=NOW - 3 * DAY)

    assert [m.video_id for m in list_missed_videos(db, niche="ai")] == [
        "n1",
        "n3",
    ]
    assert [
        m.video_id
        for m in list_missed_videos(db, niche="ai", since=NOW - 2 * DAY)
    ] == ["n1"]


def test_list_missed_videos_limit(db):
    for i in range(5):
        record_missed_video(db, f"l{i}", now=NOW + timedelta(minutes=i))
    assert len(list_missed_videos(db, limit=2)) == 2


def test_record_missed_video_rejects_empty_id(db):
    with pytest.raises(ValueError):
        record_missed_video(db, "   ")


def test_missed_count_in_report(db):
    record_missed_video(db, "m1", niche="ai", now=NOW - DAY)
    record_missed_video(db, "m2", niche="ml", now=NOW - DAY)
    report = compute_weekly_metrics(db, "ai", now=NOW)
    assert report.missed_video_count == 1
    assert report.missed_video_sample[0]["video_id"] == "m1"
    assert report.missed_video_sample[0]["url"].startswith(
        "https://www.youtube.com/watch?v=m1"
    )


def test_missed_count_none_window(db):
    record_missed_video(db, "m1", now=NOW - 30 * DAY)  # outside the window
    report = compute_weekly_metrics(db, "ai", now=NOW)
    assert report.missed_video_count == 0
    assert report.missed_video_sample == []


# ---------------------------------------------------------------------------
# report shape
# ---------------------------------------------------------------------------


def test_report_is_dataclass_with_expected_fields(db):
    report = compute_weekly_metrics(db, "ai", now=NOW, days=3)
    assert isinstance(report, WeeklyMetricsReport)
    assert report.niche == "ai"
    assert report.days == 3
    assert report.now == NOW
    assert report.window_start == NOW - timedelta(days=3)
    assert report.alerted_count == 0
    assert report.useful_count == 0
    assert report.search_calls == 0
    assert report.useful_rate is None
    assert report.useful_per_100_searches is None
    assert report.median_alert_earliness_hours is None


def test_compute_with_naive_now(db):
    _alert_video(
        db,
        "tz",
        published=datetime(2026, 12, 20, 9, 0, tzinfo=timezone.utc),
        alerted_at=datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc),
    )
    # Naive datetime is normalised to UTC.
    report = compute_weekly_metrics(db, "ai", now=datetime(2026, 12, 26, 12, 0))
    assert report.now.tzinfo is not None
    assert report.alerted_count == 1


# ---------------------------------------------------------------------------
# message formatting
# ---------------------------------------------------------------------------


def _empty_report(**overrides) -> WeeklyMetricsReport:
    base = dict(
        niche="ai",
        now=NOW,
        days=7,
        window_start=NOW - 7 * DAY,
        alerted_count=0,
        useful_count=0,
        search_calls=0,
        useful_rate=None,
        useful_per_100_searches=None,
        median_alert_earliness_hours=None,
        missed_video_count=0,
        missed_video_sample=[],
    )
    base.update(overrides)
    return WeeklyMetricsReport(**base)


def test_format_empty_window_shows_no_data():
    message = format_weekly_metrics_message(_empty_report())
    assert "Weekly radar metrics" in message
    assert "no data" in message
    assert "0 searches" in message
    assert "Missed videos: 0" in message
    # Never fabricate percentages for missing metrics.
    assert "0%" not in message


def test_format_full_report():
    report = _empty_report(
        alerted_count=10,
        useful_count=3,
        search_calls=250,
        useful_rate=0.3,
        useful_per_100_searches=1.2,
        median_alert_earliness_hours=6.5,
        missed_video_count=2,
        missed_video_sample=[
            {
                "video_id": "v1",
                "title": "Rising video",
                "url": "https://www.youtube.com/watch?v=v1",
                "channel": "Watched Channel",
                "views": 54321,
                "reason": "rising_video_not_alerted",
            },
            {"video_id": "v2"},
        ],
    )
    message = format_weekly_metrics_message(report)
    assert "Useful rate: 3/10 (30%)" in message
    assert "Useful per 100 searches: 1.2 (250 searches)" in message
    assert "Median alert earliness: 6.5h" in message
    assert "Missed videos: 2" in message
    assert "Rising video" in message
    assert "Watched Channel" in message
    assert "54,321 views" in message
    assert "v2" in message
    assert "no data" not in message


def test_format_earliness_multi_day():
    report = _empty_report(median_alert_earliness_hours=50.0)  # 2d 2h
    assert "2d 2h" in format_weekly_metrics_message(report)


def test_format_zero_alerts_still_reports_searches():
    report = _empty_report(search_calls=42, useful_per_100_searches=0.0)
    message = format_weekly_metrics_message(report)
    assert "Useful rate: no data" in message
    assert "Useful per 100 searches: 0.0 (42 searches)" in message


def test_format_global_report_without_niche():
    report = _empty_report(niche=None)
    assert "all niches" in format_weekly_metrics_message(report)


def test_roundtrip_compute_then_format(db):
    _alert_video(db, "a1", published=NOW - 2 * DAY, alerted_at=NOW - 2 * DAY + timedelta(hours=4))
    _feedback(db, "a1", "like")
    _quota(db, NOW - 3 * DAY, 80)
    record_missed_video(db, "m1", title="Slipped past", niche="ai", now=NOW - DAY)
    report = compute_weekly_metrics(db, "ai", now=NOW)
    assert report.useful_per_100_searches == pytest.approx((1 / 80) * 100.0)
    message = format_weekly_metrics_message(report)
    assert "Useful rate: 1/1 (100%)" in message
    assert "Useful per 100 searches: 1.2 (80 searches)" in message
    assert "Slipped past" in message
