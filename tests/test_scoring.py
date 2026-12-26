"""Unit tests for Phase 2 comparable-age scoring and alert routing."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from youtube_radar.db.models import Channel, Snapshot, Video
from youtube_radar.scoring import (
    BASELINE_CUTOFF,
    DAILY_DIGEST,
    IMMEDIATE,
    MixedSourceError,
    ScoreResult,
    ScoringConfig,
    classify_alert_route,
    compute_snapshot_delta,
    compute_views_per_hour,
    compute_views_to_subs_ratio,
    estimate_views_at_age,
    excluded_old_baselines,
    fixed_view_threshold,
    same_source_delta,
    score_video,
    select_age_bucket,
    select_same_source_snapshots,
)

T0 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)


def _snap(
    source: str,
    views: int | None,
    hours: float,
    *,
    video_id: str = "v1",
    base: datetime = T0,
) -> Snapshot:
    return Snapshot(
        video_id=video_id,
        source=source,
        fetched_at=base + timedelta(hours=hours),
        view_count=views,
    )


def _video(
    *,
    published_hours_ago: float = 2.0,
    views: int | None = None,
    title: str = "A space video",
    video_id: str = "v1",
) -> Video:
    return Video(
        video_id=video_id,
        title=title,
        published_at=T0 - timedelta(hours=published_hours_ago),
        view_count=views,
    )


# --------------------------------------------------------------------- #
# Config defaults and validation
# --------------------------------------------------------------------- #


def test_scoring_config_defaults_and_custom_buckets() -> None:
    cfg = ScoringConfig()
    assert [(b.max_age_hours, b.min_views) for b in cfg.age_thresholds] == [
        (6, 500),
        (24, 2000),
        (48, 5000),
        (72, 10000),
    ]
    assert cfg.baseline_cutoff == BASELINE_CUTOFF
    assert cfg.baseline_cutoff == datetime(2026, 12, 1, tzinfo=timezone.utc)

    custom = ScoringConfig(age_thresholds=[(24, 100), (6, 10)])
    assert [(b.max_age_hours, b.min_views) for b in custom.age_thresholds] == [
        (6, 10),
        (24, 100),
    ]

    with pytest.raises(ValueError):
        ScoringConfig(near_miss_min_ratio=0.9, near_miss_max_ratio=0.5)
    with pytest.raises(ValueError):
        ScoringConfig(age_thresholds=[])


def test_score_result_has_expected_fields() -> None:
    result = ScoreResult(passed=True, score=1.5, reason="ok")
    assert result.passed is True
    assert result.score == 1.5
    assert result.views_per_hour is None
    assert result.views_to_subs_ratio is None
    assert result.age_hours is None
    assert result.source_used is None
    assert result.reason == "ok"
    assert result.near_miss is False


# --------------------------------------------------------------------- #
# Fixed age-bucket thresholds
# --------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("age_hours", "views", "passed", "threshold"),
    [
        (3.0, 500, True, 500),
        (3.0, 499, False, 500),
        (6.0, 500, True, 500),
        (6.5, 1999, False, 2000),
        (10.0, 2000, True, 2000),
        (30.0, 4999, False, 5000),
        (40.0, 5000, True, 5000),
        (60.0, 9999, False, 10000),
        (60.0, 10000, True, 10000),
        (500.0, 10000, True, 10000),
    ],
)
def test_fixed_age_bucket_thresholds(
    age_hours: float, views: int, passed: bool, threshold: int
) -> None:
    result = score_video(
        _video(), views=views, age_hours=age_hours, source="youtube_api"
    )
    assert result.passed is passed
    assert result.age_hours == age_hours
    assert result.source_used == "youtube_api"
    assert result.score == pytest.approx(views / threshold)
    assert f"threshold={threshold}" in result.reason


def test_age_bucket_boundaries_and_helper() -> None:
    cfg = ScoringConfig()
    assert select_age_bucket(0.0, cfg).min_views == 500
    assert select_age_bucket(6.0, cfg).min_views == 500
    assert select_age_bucket(6.01, cfg).min_views == 2000
    assert select_age_bucket(24.0, cfg).min_views == 2000
    assert select_age_bucket(24.01, cfg).min_views == 5000
    assert select_age_bucket(48.0, cfg).min_views == 5000
    assert select_age_bucket(48.01, cfg).min_views == 10000
    assert select_age_bucket(72.0, cfg).min_views == 10000
    assert select_age_bucket(1000.0, cfg).min_views == 10000
    assert fixed_view_threshold(20.0, cfg) == 2000
    assert fixed_view_threshold(None, cfg) == 10000


def test_age_is_measured_at_latest_snapshot_time() -> None:
    video = _video(published_hours_ago=3.0)  # published at T0 - 3h
    snapshots = [_snap("rss", 400, 2.0)]  # latest at T0 + 2h -> age 5h
    result = score_video(video, snapshots)
    assert result.age_hours == pytest.approx(5.0)
    assert result.passed is False  # 400 < 500 threshold for <=6h
    assert result.source_used == "rss"


# --------------------------------------------------------------------- #
# Same-source snapshot isolation and mixed-source rejection
# --------------------------------------------------------------------- #


def test_same_source_snapshot_isolation_uses_only_chosen_source() -> None:
    rss0 = _snap("rss", 100, 0.0)
    api = _snap("youtube_api", 9000, 1.0)
    rss2 = _snap("rss", 400, 2.0)
    video = _video(published_hours_ago=1.0)

    result = score_video(video, [rss0, api, rss2])
    assert result.source_used == "rss"
    assert result.passed is False  # 400 views < 500 for <=6h
    assert result.views_per_hour == pytest.approx(150.0)  # (400-100)/2h
    assert "ignored snapshots from other sources: youtube_api" in result.reason

    selected = select_same_source_snapshots([rss0, api, rss2], "rss")
    assert selected == [rss0, rss2]


def test_explicit_source_ignores_newer_other_source() -> None:
    rss0 = _snap("rss", 100, 0.0)
    rss2 = _snap("rss", 400, 2.0)
    api_newer = _snap("youtube_api", 50_000, 5.0)
    video = _video(published_hours_ago=1.0)

    result = score_video(
        video, [rss0, rss2, api_newer], source="rss"
    )
    assert result.source_used == "rss"
    assert result.passed is False
    assert result.views_per_hour == pytest.approx(150.0)
    assert "ignored snapshots from other sources: youtube_api" in result.reason


def test_newest_snapshot_source_wins_when_not_specified() -> None:
    api = _snap("youtube_api", 3000, 2.0)
    rss_old = _snap("rss", 10, 0.0)
    video = _video(published_hours_ago=1.0)

    result = score_video(video, [rss_old, api])
    assert result.source_used == "youtube_api"
    assert result.passed is True  # 3000 >= 2000? age 3h -> threshold 500
    assert "ignored snapshots from other sources: rss" in result.reason


def test_mixed_source_delta_is_rejected() -> None:
    rss = _snap("rss", 100, 0.0)
    api = _snap("youtube_api", 900, 2.0)

    with pytest.raises(MixedSourceError):
        compute_snapshot_delta(rss, api)
    with pytest.raises(MixedSourceError):
        compute_snapshot_delta(api, rss)

    # same_source_delta never forms a cross-source pair: the newest source
    # (youtube_api) has only one snapshot, so no delta is produced.
    assert same_source_delta([rss, api]) is None

    ok = compute_snapshot_delta(_snap("rss", 100, 0.0), _snap("rss", 400, 2.0))
    assert ok is not None
    assert ok.source == "rss"
    assert ok.delta_views == 300
    assert ok.delta_hours == pytest.approx(2.0)
    assert ok.views_per_hour == pytest.approx(150.0)


# --------------------------------------------------------------------- #
# views_per_hour
# --------------------------------------------------------------------- #


def test_views_per_hour_from_same_source_snapshot_delta() -> None:
    baseline = _snap("rss", 100, 0.0)
    latest = _snap("rss", 700, 2.0)
    video = _video(published_hours_ago=1.0)  # age 3h at latest snapshot

    result = score_video(video, [baseline, latest])
    assert result.source_used == "rss"
    assert result.age_hours == pytest.approx(3.0)
    assert result.views_per_hour == pytest.approx(300.0)
    assert result.passed is True  # 700 >= 500
    assert result.score == pytest.approx(700 / 500)
    assert "same-source delta" in result.reason


def test_views_per_hour_falls_back_to_views_over_age() -> None:
    latest = _snap("rss", 700, 2.0)
    video = _video(published_hours_ago=1.0)  # age 3h

    result = score_video(video, [latest])
    assert result.views_per_hour == pytest.approx(700 / 3.0)
    assert "views/age" in result.reason


def test_views_per_hour_helpers() -> None:
    assert compute_views_per_hour(600, 3.0) == pytest.approx(200.0)
    assert compute_views_per_hour(600, 0.0) is None
    assert compute_views_per_hour(600, None) is None
    assert compute_views_per_hour(None, 3.0) is None


# --------------------------------------------------------------------- #
# views_to_subs_ratio
# --------------------------------------------------------------------- #


def test_views_to_subs_ratio_with_none_and_zero_subscribers() -> None:
    snapshots = [_snap("rss", 4000, 2.0)]
    video = _video(published_hours_ago=1.0)

    unknown = score_video(video, snapshots)
    assert unknown.views_to_subs_ratio is None

    zero = score_video(video, snapshots, subscriber_count=0)
    assert zero.views_to_subs_ratio is None

    known = score_video(video, snapshots, subscriber_count=20_000)
    assert known.views_to_subs_ratio == pytest.approx(0.2)

    channel = Channel(channel_id="c1", subscriber_count=20_000)
    via_channel = score_video(video, snapshots, channel=channel)
    assert via_channel.views_to_subs_ratio == pytest.approx(0.2)

    assert compute_views_to_subs_ratio(4000, None) is None
    assert compute_views_to_subs_ratio(4000, 0) is None
    assert compute_views_to_subs_ratio(4000, -5) is None
    assert compute_views_to_subs_ratio(None, 1000) is None
    assert compute_views_to_subs_ratio(4000, 20_000) == pytest.approx(0.2)


# --------------------------------------------------------------------- #
# near_miss detection
# --------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("views", "expected_near_miss", "expected_passed"),
    [
        (1399, False, False),  # 69.95% of 2000
        (1400, True, False),  # exactly 70%
        (1500, True, False),  # 75%
        (1980, True, False),  # exactly 99%
        (1990, False, False),  # 99.5% is above the near-miss band
        (2000, False, True),  # threshold passed
        (2500, False, True),
    ],
)
def test_near_miss_detection(
    views: int, expected_near_miss: bool, expected_passed: bool
) -> None:
    result = score_video(_video(), views=views, age_hours=20.0)
    # 20h falls in the <=24h bucket: threshold 2000
    assert "threshold=2000" in result.reason
    assert result.passed is expected_passed
    assert result.near_miss is expected_near_miss


def test_near_miss_uses_bucket_threshold_for_age() -> None:
    video = _video(published_hours_ago=3.0)
    snapshots = [_snap("rss", 400, 2.0)]  # age 5h, threshold 500
    result = score_video(video, snapshots)
    assert result.passed is False
    assert result.near_miss is True  # 400 is 80% of 500


def test_near_miss_band_is_configurable() -> None:
    cfg = ScoringConfig(near_miss_min_ratio=0.5, near_miss_max_ratio=0.6)
    result = score_video(_video(), views=1100, age_hours=20.0, config=cfg)
    assert result.passed is False
    assert result.near_miss is True  # 55% falls in configured band


# --------------------------------------------------------------------- #
# Baseline cutoff (views counting changed in 2026)
# --------------------------------------------------------------------- #


def test_baseline_older_than_cutoff_is_excluded() -> None:
    old_baseline = Snapshot(
        video_id="v1",
        source="rss",
        fetched_at=datetime(2026, 11, 30, 20, 0, tzinfo=timezone.utc),
        view_count=100,
    )
    latest = Snapshot(
        video_id="v1",
        source="rss",
        fetched_at=T0,
        view_count=1200,
    )
    video = _video(published_hours_ago=4.0)  # age 4h at T0

    assert same_source_delta([old_baseline, latest]) is None
    assert excluded_old_baselines([old_baseline, latest]) == [old_baseline]

    result = score_video(video, [old_baseline, latest])
    assert result.source_used == "rss"
    assert result.passed is True  # 1200 >= 500 for <=6h
    # The pre-cutoff baseline cannot be used, so velocity falls back to
    # total views divided by age rather than the inflated delta.
    assert result.views_per_hour == pytest.approx(300.0)
    assert "older than 2026-12-01T00:00:00Z" in result.reason


def test_baseline_at_or_after_cutoff_is_usable() -> None:
    baseline = Snapshot(
        video_id="v1",
        source="rss",
        fetched_at=BASELINE_CUTOFF,
        view_count=100,
    )
    latest = Snapshot(
        video_id="v1",
        source="rss",
        fetched_at=BASELINE_CUTOFF + timedelta(hours=2),
        view_count=700,
    )
    delta = same_source_delta([baseline, latest])
    assert delta is not None
    assert delta.views_per_hour == pytest.approx(300.0)


# --------------------------------------------------------------------- #
# Comparable-age estimation helper
# --------------------------------------------------------------------- #


def test_estimate_views_at_age_interpolates_same_source_only() -> None:
    video = _video(published_hours_ago=10.0)  # published at T0 - 10h
    published = video.published_at
    snapshots = [
        # ages 2h and 6h from published_at
        Snapshot(
            video_id="v1",
            source="rss",
            fetched_at=published + timedelta(hours=2),
            view_count=100,
        ),
        Snapshot(
            video_id="v1",
            source="rss",
            fetched_at=published + timedelta(hours=6),
            view_count=500,
        ),
        # Other source must be ignored even though it is between the samples.
        Snapshot(
            video_id="v1",
            source="youtube_api",
            fetched_at=published + timedelta(hours=4),
            view_count=999_999,
        ),
    ]

    assert estimate_views_at_age(
        snapshots, published_at=published, target_age_hours=4.0
    ) == pytest.approx(300.0)
    # Clamped to nearest observations outside the observed range.
    assert estimate_views_at_age(
        snapshots, published_at=published, target_age_hours=1.0
    ) == pytest.approx(100.0)
    assert estimate_views_at_age(
        snapshots, published_at=published, target_age_hours=24.0
    ) == pytest.approx(500.0)
    assert estimate_views_at_age(
        snapshots, published_at=None, target_age_hours=4.0
    ) is None


# --------------------------------------------------------------------- #
# Missing data handling
# --------------------------------------------------------------------- #


def test_missing_views_and_missing_age_are_handled() -> None:
    no_views = score_video(_video(views=None), [])
    assert no_views.passed is False
    assert no_views.score == 0.0
    assert no_views.views_per_hour is None
    assert no_views.source_used is None
    assert "no view count available" in no_views.reason

    no_age_video = Video(video_id="v2", view_count=12_000)
    result = score_video(no_age_video, [])
    assert result.age_hours is None
    assert result.passed is True  # conservative longest bucket threshold
    assert "threshold=10000" in result.reason
    assert "age unknown" in result.reason


def test_fallback_to_video_view_count_without_snapshots() -> None:
    video = _video(published_hours_ago=20.0, views=2500)
    result = score_video(video, [], now=T0)
    assert result.source_used is None
    assert result.passed is True  # 2500 >= 2000 for <=24h
    assert result.views_per_hour == pytest.approx(2500 / 20.0)
    assert "no snapshots; used video view_count" in result.reason


# --------------------------------------------------------------------- #
# Alert routing: news -> immediate, evergreen -> daily_digest
# --------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "title",
    [
        "NASA announces new mission to Europa",
        "Breaking: SpaceX launch delayed",
        "James Webb discovery confirmed",
        "New study reveals ocean world",
    ],
)
def test_news_topics_route_immediately(title: str) -> None:
    assert classify_alert_route(title) == IMMEDIATE


@pytest.mark.parametrize(
    "title",
    [
        "What if you fell into a black hole",
        "Planet where it rains glass",
        "Rogue planet drifting in the dark",
        "What lives under Europa's ice",
    ],
)
def test_evergreen_topics_go_to_daily_digest(title: str) -> None:
    assert classify_alert_route(title) == DAILY_DIGEST


def test_routing_accepts_video_objects_and_fields() -> None:
    news_video = Video(video_id="v1", title="Breaking: rocket explodes")
    assert classify_alert_route(news_video) == IMMEDIATE

    evergreen_video = Video(
        video_id="v2",
        title="What if you fell into a black hole",
        description="A calm explainer about gravity",
        niche="space_science",
    )
    assert classify_alert_route(evergreen_video) == DAILY_DIGEST

    assert classify_alert_route(topic="nasa announcement") == IMMEDIATE
    assert classify_alert_route(description="confirmed sighting") == IMMEDIATE
    assert classify_alert_route(topic="astronomy basics") == DAILY_DIGEST


def test_routing_keywords_and_signals_are_configurable() -> None:
    cfg = ScoringConfig(
        news_keywords=["eclipse", "meteor shower"],
        news_signals=["observatory_alert"],
    )
    assert (
        classify_alert_route(
            "Total solar eclipse tomorrow", config=cfg
        )
        == IMMEDIATE
    )
    assert (
        classify_alert_route(
            "Total solar eclipse tomorrow"
        )
        == DAILY_DIGEST
    )
    assert (
        classify_alert_route(
            "Quiet explainer about stars",
            signals=["observatory_alert"],
            config=cfg,
        )
        == IMMEDIATE
    )
    assert (
        classify_alert_route(
            "Quiet explainer about stars",
            signals=["rss_channel"],
            config=cfg,
        )
        == DAILY_DIGEST
    )


def test_routing_matches_whole_words_only() -> None:
    # "missionary" must not match the news keyword "mission".
    assert classify_alert_route("Missionary stories from deep space") == DAILY_DIGEST
    # Plain evergreen text with no news words stays in the digest.
    assert classify_alert_route("") == DAILY_DIGEST
