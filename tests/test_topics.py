"""Unit tests for Phase 5 rising-topic alert detection and formatting."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from youtube_radar.db.models import Channel, Video
from youtube_radar.topics import (
    TopicAlert,
    detect_rising_topics,
    format_topic_alert_message,
)

NOW = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)


def _channel(channel_id: str, subscriber_count: int | None = 5_000) -> Channel:
    return Channel(
        channel_id=channel_id,
        title=f"Channel {channel_id}",
        subscriber_count=subscriber_count,
    )


def _video(
    video_id: str,
    channel_id: str,
    *,
    title: str = "Untitled Space Video",
    finding_keyword: str | None = None,
    niche: str | None = "space_science",
    published_at: datetime | None = None,
) -> Video:
    return Video(
        video_id=video_id,
        channel_id=channel_id,
        title=title,
        finding_keyword=finding_keyword,
        niche=niche,
        published_at=NOW - timedelta(hours=2) if published_at is None else published_at,
    )


def test_three_distinct_small_channels_trigger_alert_from_keyword() -> None:
    channels = {
        "ch_1": _channel("ch_1", 1_200),
        "ch_2": _channel("ch_2", 9_999),
        "ch_3": _channel("ch_3", 0),
    }
    videos = [
        _video("v1", "ch_1", finding_keyword="James Webb"),
        _video("v2", "ch_2", finding_keyword="  james   webb "),
        _video("v3", "ch_3", finding_keyword="JAMES-WEBB!"),
    ]

    alerts = detect_rising_topics(videos, channels, now=NOW)

    assert len(alerts) == 1
    alert = alerts[0]
    assert isinstance(alert, TopicAlert)
    assert alert.topic == "james webb"
    assert alert.niche == "space_science"
    assert alert.channel_ids == ["ch_1", "ch_2", "ch_3"]
    assert alert.video_ids == ["v1", "v2", "v3"]
    assert alert.channel_count == 3
    assert alert.video_count == 3
    assert alert.window_hours == 48
    assert alert.detected_at == NOW


def test_fewer_than_three_channels_do_not_trigger_alert() -> None:
    channels = {
        "ch_1": _channel("ch_1", 2_000),
        "ch_2": _channel("ch_2", 4_000),
    }
    videos = [
        _video("v1", "ch_1", finding_keyword="europa clipper"),
        _video("v2", "ch_2", finding_keyword="europa clipper"),
    ]

    assert detect_rising_topics(videos, channels, now=NOW) == []


def test_multiple_videos_from_same_channel_count_once() -> None:
    channels = {
        "ch_1": _channel("ch_1", 2_000),
        "ch_2": _channel("ch_2", 3_000),
    }
    videos_two_channels = [
        _video("v1", "ch_1", finding_keyword="black hole"),
        _video("v2", "ch_1", finding_keyword="black hole"),
        _video("v3", "ch_1", finding_keyword="black hole"),
        _video("v4", "ch_2", finding_keyword="black hole"),
    ]
    assert detect_rising_topics(videos_two_channels, channels, now=NOW) == []

    channels["ch_3"] = _channel("ch_3", 4_000)
    videos_three_channels = [
        *videos_two_channels,
        _video("v5", "ch_3", finding_keyword="black hole"),
    ]
    alerts = detect_rising_topics(videos_three_channels, channels, now=NOW)
    assert len(alerts) == 1
    assert alerts[0].channel_count == 3
    assert alerts[0].video_count == 5
    assert alerts[0].channel_ids == ["ch_1", "ch_2", "ch_3"]


def test_videos_older_than_window_are_excluded() -> None:
    channels = {
        "ch_1": _channel("ch_1", 1_000),
        "ch_2": _channel("ch_2", 2_000),
        "ch_3": _channel("ch_3", 3_000),
    }
    videos = [
        _video(
            "v1",
            "ch_1",
            finding_keyword="dark matter",
            published_at=NOW - timedelta(hours=48),
        ),
        _video(
            "v2",
            "ch_2",
            finding_keyword="dark matter",
            published_at=NOW - timedelta(hours=12),
        ),
        _video(
            "v3",
            "ch_3",
            finding_keyword="dark matter",
            published_at=NOW - timedelta(hours=48, minutes=1),
        ),
    ]

    assert detect_rising_topics(videos, channels, window_hours=48, now=NOW) == []


def test_large_channels_and_threshold_boundary_are_excluded() -> None:
    channels = {
        "ch_1": _channel("ch_1", 9_999),
        "ch_2": _channel("ch_2", 10_000),
        "ch_3": _channel("ch_3", 250_000),
        "ch_4": _channel("ch_4", 500),
    }
    videos = [
        _video("v1", "ch_1", finding_keyword="solar flare"),
        _video("v2", "ch_2", finding_keyword="solar flare"),
        _video("v3", "ch_3", finding_keyword="solar flare"),
        _video("v4", "ch_4", finding_keyword="solar flare"),
    ]

    assert detect_rising_topics(videos, channels, small_max_subs=10_000, now=NOW) == []

    # Raising small_max_subs admits ch_2 (10_000).
    alerts = detect_rising_topics(videos, channels, small_max_subs=15_000, now=NOW)
    assert len(alerts) == 1
    assert alerts[0].channel_ids == ["ch_1", "ch_2", "ch_4"]


def test_none_subscriber_count_and_missing_channel_are_excluded() -> None:
    channels = {
        "ch_1": _channel("ch_1", 1_500),
        "ch_2": _channel("ch_2", 2_500),
        "ch_3": _channel("ch_3", None),
    }
    videos = [
        _video("v1", "ch_1", finding_keyword="neutron star"),
        _video("v2", "ch_2", finding_keyword="neutron star"),
        _video("v3", "ch_3", finding_keyword="neutron star"),
        _video("v4", "ch_missing", finding_keyword="neutron star"),
    ]

    assert detect_rising_topics(videos, channels, now=NOW) == []


def test_title_token_grouping_when_finding_keyword_missing() -> None:
    channels = {
        "ch_1": _channel("ch_1", 800),
        "ch_2": _channel("ch_2", 1_600),
        "ch_3": _channel("ch_3", 3_200),
    }
    videos = [
        _video("v1", "ch_1", title="James Webb Discovers Ocean on Exoplanet"),
        _video("v2", "ch_2", title="Why James Webb Found Water Signatures"),
        _video("v3", "ch_3", title="James Webb Telescope Update Today"),
    ]

    alerts = detect_rising_topics(videos, channels, now=NOW)

    assert len(alerts) == 1
    assert alerts[0].topic == "james webb"
    assert alerts[0].channel_count == 3
    assert alerts[0].video_count == 3
    assert alerts[0].video_ids == ["v1", "v2", "v3"]


def test_niche_filtering_and_duplicate_video_ids() -> None:
    channels = {
        "ch_1": _channel("ch_1", 1_000),
        "ch_2": _channel("ch_2", 2_000),
        "ch_3": _channel("ch_3", 3_000),
    }
    videos = [
        _video("v1", "ch_1", finding_keyword="artemis", niche="space_science"),
        _video("v1", "ch_1", finding_keyword="artemis", niche="space_science"),
        _video("v2", "ch_2", finding_keyword="artemis", niche=None),
        _video("v3", "ch_3", finding_keyword="artemis", niche="finance"),
    ]

    assert detect_rising_topics(videos, channels, niche="space_science", now=NOW) == []

    videos.append(_video("v4", "ch_3", finding_keyword="artemis", niche="space_science"))
    alerts = detect_rising_topics(videos, channels, niche="space_science", now=NOW)
    assert len(alerts) == 1
    assert alerts[0].video_ids == ["v1", "v2", "v4"]
    assert alerts[0].video_count == 3


def test_format_topic_alert_message_for_telegram() -> None:
    alert = TopicAlert(
        topic="james webb",
        niche="space_science",
        channel_ids=["ch_1", "ch_2", "ch_3"],
        video_ids=["v1", "v2", "v3", "v4"],
        channel_count=3,
        video_count=4,
        window_hours=48,
        detected_at=NOW,
    )

    text = format_topic_alert_message(alert)

    assert "<b>Rising topic alert</b>" in text
    assert "james webb" in text
    assert "space_science" in text
    assert "3 (4 videos)" in text
    assert "48h" in text
    assert "2026-12-26 12:00 UTC" in text
    assert "ch_1, ch_2, ch_3" in text
    assert "v1, v2, v3, v4" in text


def test_format_topic_alert_message_escapes_html_and_truncates_ids() -> None:
    alert = TopicAlert(
        topic="a < b & c",
        niche="space_science",
        channel_ids=[f"ch_{i}" for i in range(12)],
        video_ids=[f"v_{i}" for i in range(12)],
        channel_count=12,
        video_count=12,
        window_hours=48,
        detected_at=NOW,
    )

    text = format_topic_alert_message(alert)

    assert "a &lt; b &amp; c" in text
    assert "(+2 more)" in text


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"window_hours": 0}, "window_hours"),
        ({"min_small_channels": 0}, "min_small_channels"),
        ({"small_max_subs": 0}, "small_max_subs"),
    ],
)
def test_invalid_thresholds_raise_value_error(
    kwargs: dict[str, int], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        detect_rising_topics([], {}, now=NOW, **kwargs)
