"""Unit tests for Phase 2 hard filters, channel rules, and re-upload detection."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from youtube_radar.config import FiltersConfig
from youtube_radar.db.models import Channel, Video
from youtube_radar.filters import (
    FilterConfig,
    FilterDecision,
    ReuploadCheck,
    ReuploadConfig,
    apply_hard_filters,
    check_reupload_suspect,
    classify_channel_tier,
    evaluate_channel_rules,
    is_new_channel,
    resolve_channel_age_days,
)
from youtube_radar.sources.base import NormalizedVideo

NOW = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)


def _video(**overrides: object) -> NormalizedVideo:
    defaults: dict[str, object] = {
        "video_id": "vid_001",
        "title": "What Happens If You Fall Into a Black Hole",
        "description": "An astrophysics explainer about event horizons.",
        "channel_id": "ch_001",
        "duration_seconds": 720,
        "view_count": 5_000,
        "tags": ["space", "black hole", "physics"],
        "made_for_kids": False,
        "language": "en",
    }
    defaults.update(overrides)
    return NormalizedVideo(**defaults)  # type: ignore[arg-type]


def _channel(**overrides: object) -> Channel:
    defaults: dict[str, object] = {
        "channel_id": "ch_001",
        "title": "Deep Cosmos",
        "status": "candidate",
        "subscriber_count": 5_000,
        "video_count": 25,
    }
    defaults.update(overrides)
    return Channel(**defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Hard reject: kids content, blocked channel, blocklisted terms, language
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("made_for_kids", "expected_passed", "expected_reason"),
    [
        (True, False, "made_for_kids"),
        (False, True, "small_channel"),
        (None, True, "small_channel"),
    ],
)
def test_made_for_kids_filter(
    made_for_kids: bool | None,
    expected_passed: bool,
    expected_reason: str,
) -> None:
    decision = apply_hard_filters(_video(made_for_kids=made_for_kids), _channel())
    assert isinstance(decision, FilterDecision)
    assert decision.passed is expected_passed
    assert decision.reason == expected_reason


@pytest.mark.parametrize("status", ["candidate", "watched", "favorite"])
def test_non_blocked_channel_statuses_pass(status: str) -> None:
    decision = apply_hard_filters(_video(), _channel(status=status))
    assert decision.passed is True


def test_blocked_channel_rejected_even_when_small_or_new() -> None:
    ch = _channel(
        status="blocked",
        subscriber_count=100,
        video_count=2,
        published_at=NOW - timedelta(days=5),
    )
    decision = apply_hard_filters(_video(view_count=50_000), ch, now=NOW)
    assert decision.passed is False
    assert decision.reason == "blocked_channel"
    assert decision.channel_tier == "new_channel"


def test_blocklist_matches_title_description_and_tags_case_insensitive() -> None:
    terms = ["flat earth", "astrology", "   "]

    d_title = apply_hard_filters(
        _video(title="Why FLAT EARTH Fails Physics"),
        _channel(),
        blocklist_terms=terms,
    )
    assert d_title.passed is False
    assert d_title.reason == "blocklisted_term:flat earth"

    d_desc = apply_hard_filters(
        _video(description="Daily Astrology horoscopes for December"),
        _channel(),
        blocklist_terms=terms,
    )
    assert d_desc.passed is False
    assert d_desc.reason == "blocklisted_term:astrology"

    d_tag = apply_hard_filters(
        _video(tags=["space", "Flat  Earth"]),
        _channel(),
        blocklist_terms=terms,
    )
    assert d_tag.passed is False
    assert d_tag.reason == "blocklisted_term:flat earth"

    # Must not match across separate fields (title end + description start).
    d_cross_field = apply_hard_filters(
        _video(title="The plane looks flat", description="Earth is a sphere"),
        _channel(),
        blocklist_terms=terms,
    )
    assert d_cross_field.passed is True


def test_blocklist_respects_word_boundaries_and_config_field() -> None:
    cfg = FilterConfig(blocklist_terms=["ass", "astrology"])
    d_safe = apply_hard_filters(
        _video(title="Astronomy Class on Neutron Stars", description="Pass the exam"),
        _channel(),
        config=cfg,
    )
    assert d_safe.passed is True

    d_hit = apply_hard_filters(
        _video(title="Astrology Explained"),
        _channel(),
        config=cfg,
    )
    assert d_hit.passed is False
    assert d_hit.reason == "blocklisted_term:astrology"


def test_language_filter_allows_english_and_none_rejects_others() -> None:
    assert apply_hard_filters(_video(language="en"), _channel()).passed is True
    assert apply_hard_filters(_video(language="en-US"), _channel()).passed is True
    assert apply_hard_filters(_video(language=None), _channel()).passed is True

    d_es = apply_hard_filters(_video(language="es"), _channel())
    assert d_es.passed is False
    assert d_es.reason == "unsupported_language:es"

    d_disabled = apply_hard_filters(
        _video(language="es"), _channel(), allowed_languages=None
    )
    assert d_disabled.passed is True


# ---------------------------------------------------------------------------
# Long-form format / Shorts rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("duration", [0, 15, 60])
def test_shorts_rejected_by_duration(duration: int) -> None:
    decision = apply_hard_filters(_video(duration_seconds=duration), _channel())
    assert decision.passed is False
    assert decision.reason == "short_form_duration"


@pytest.mark.parametrize("duration", [61, 600, None])
def test_long_form_and_missing_duration_pass(duration: int | None) -> None:
    decision = apply_hard_filters(_video(duration_seconds=duration), _channel())
    assert decision.passed is True


def test_shorts_rejected_by_hashtag_in_title_or_tags() -> None:
    assert (
        apply_hard_filters(
            _video(title="Black Hole Fact #Shorts"), _channel()
        ).reason
        == "short_form_tag"
    )
    assert (
        apply_hard_filters(
            _video(title="Black Hole Fact #short"), _channel()
        ).reason
        == "short_form_tag"
    )
    assert (
        apply_hard_filters(_video(tags=["space", "#shorts"]), _channel()).reason
        == "short_form_tag"
    )
    assert (
        apply_hard_filters(_video(tags=["space", "shorts"]), _channel()).reason
        == "short_form_tag"
    )
    # Plain word "short" without hashtag must NOT trigger Shorts rejection.
    assert (
        apply_hard_filters(
            _video(title="A Short History of Dark Matter", tags=["space"]),
            _channel(),
        ).passed
        is True
    )


def test_shorts_allowed_when_require_long_form_false() -> None:
    decision = apply_hard_filters(
        _video(duration_seconds=30, title="Quick fact #shorts"),
        _channel(),
        require_long_form=False,
    )
    assert decision.passed is True


# ---------------------------------------------------------------------------
# Channel tier classification & size/median rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("subs", "expected_tier"),
    [
        (0, "small"),
        (9_999, "small"),
        (10_000, "medium"),
        (50_000, "medium"),
        (100_000, "medium"),
        (100_001, "large"),
        (1_000_000, "large"),
        (None, "unknown"),
    ],
)
def test_classify_channel_tier_boundaries(
    subs: int | None, expected_tier: str
) -> None:
    assert classify_channel_tier(subs) == expected_tier


def test_small_and_medium_channels_pass() -> None:
    small = apply_hard_filters(_video(), _channel(subscriber_count=9_999))
    assert small == FilterDecision(passed=True, reason="small_channel", channel_tier="small")

    medium_low = apply_hard_filters(_video(), _channel(subscriber_count=10_000))
    assert medium_low == FilterDecision(
        passed=True, reason="medium_channel", channel_tier="medium"
    )

    medium_high = apply_hard_filters(_video(), _channel(subscriber_count=100_000))
    assert medium_high == FilterDecision(
        passed=True, reason="medium_channel", channel_tier="medium"
    )


def test_large_channel_requires_low_known_median_views() -> None:
    large_ch = _channel(subscriber_count=150_000)

    keep = apply_hard_filters(_video(), large_ch, recent_median_views=14_999)
    assert keep == FilterDecision(
        passed=True, reason="large_channel_low_median", channel_tier="large"
    )

    keep_zero = apply_hard_filters(_video(), large_ch, recent_median_views=0)
    assert keep_zero == FilterDecision(
        passed=True, reason="large_channel_low_median", channel_tier="large"
    )

    reject_at_limit = apply_hard_filters(_video(), large_ch, recent_median_views=15_000)
    assert reject_at_limit == FilterDecision(
        passed=False, reason="large_channel_high_median", channel_tier="large"
    )

    reject_high = apply_hard_filters(_video(), large_ch, recent_median_views=80_000)
    assert reject_high == FilterDecision(
        passed=False, reason="large_channel_high_median", channel_tier="large"
    )

    # Missing median MUST NOT be treated as 0.
    reject_none = apply_hard_filters(_video(), large_ch, recent_median_views=None)
    assert reject_none == FilterDecision(
        passed=False, reason="large_channel_median_unknown", channel_tier="large"
    )


def test_large_channel_reads_median_from_channel_extra_field() -> None:
    ch = _channel(subscriber_count=200_000, recent_median_views=8_000)
    decision = apply_hard_filters(_video(), ch)
    assert decision.passed is True
    assert decision.reason == "large_channel_low_median"
    assert decision.channel_tier == "large"


def test_missing_subscriber_count_is_unknown_not_zero() -> None:
    ch = _channel(subscriber_count=None)
    decision = apply_hard_filters(_video(), ch)
    assert decision == FilterDecision(
        passed=True, reason="channel_size_unknown", channel_tier="unknown"
    )


def test_no_channel_object_passes_with_unknown_tier() -> None:
    decision = apply_hard_filters(_video(), None)
    assert decision == FilterDecision(
        passed=True, reason="passed_no_channel_data", channel_tier="unknown"
    )


# ---------------------------------------------------------------------------
# New-channel breakout rules & DB created_at safety
# ---------------------------------------------------------------------------


def test_new_channel_breakout_passes_even_for_large_subscriber_count() -> None:
    ch = _channel(
        subscriber_count=250_000,
        video_count=6,
        published_at=NOW - timedelta(days=30),
    )
    decision = apply_hard_filters(
        _video(view_count=50_000),
        ch,
        recent_median_views=100_000,
        now=NOW,
    )
    assert decision == FilterDecision(
        passed=True, reason="new_channel_breakout", channel_tier="new_channel"
    )


def test_new_channel_boundaries_and_none_handling() -> None:
    assert is_new_channel(channel_age_days=59.9, video_count=10) is True
    assert is_new_channel(channel_age_days=60, video_count=10) is False
    assert is_new_channel(channel_age_days=20, video_count=11) is False
    assert is_new_channel(channel_age_days=None, video_count=5) is False
    assert is_new_channel(channel_age_days=20, video_count=None) is False

    # Missing view_count never counts as breakout; falls back to subscriber rule.
    res = evaluate_channel_rules(
        subscriber_count=200_000,
        recent_median_views=50_000,
        channel_age_days=20,
        video_count=5,
        view_count=None,
    )
    assert res.passed is False
    assert res.channel_tier == "large"
    assert res.reason == "large_channel_high_median"

    # Low view_count on new small channel falls back to small_channel.
    res_small = evaluate_channel_rules(
        subscriber_count=500,
        channel_age_days=20,
        video_count=5,
        view_count=200,
    )
    assert res_small.passed is True
    assert res_small.channel_tier == "small"
    assert res_small.reason == "small_channel"


def test_resolve_channel_age_ignores_db_created_at() -> None:
    ch = Channel(
        channel_id="ch_db",
        subscriber_count=500,
        video_count=3,
        created_at=NOW - timedelta(days=1),
    )
    assert resolve_channel_age_days(ch, now=NOW) is None

    ch_with_pub = Channel(
        channel_id="ch_pub",
        subscriber_count=500,
        video_count=3,
        published_at=NOW - timedelta(days=14),
    )
    age = resolve_channel_age_days(ch_with_pub, now=NOW)
    assert age is not None
    assert pytest.approx(age, rel=1e-3) == 14.0

    # Explicit override wins.
    assert resolve_channel_age_days(ch_with_pub, channel_age_days=3.5, now=NOW) == 3.5


def test_custom_filters_config_thresholds() -> None:
    base_cfg = FiltersConfig(
        small_channel_max_subs=5_000,
        medium_channel_min_subs=5_000,
        medium_channel_max_subs=25_000,
        large_channel_min_subs=25_000,
        large_channel_max_median_views=20_000,
        new_channel_max_age_days=30,
    )
    assert classify_channel_tier(4_999, config=base_cfg) == "small"
    assert classify_channel_tier(5_000, config=base_cfg) == "medium"
    assert classify_channel_tier(25_001, config=base_cfg) == "large"

    ext_cfg = FilterConfig(
        new_channel_max_age_days=30,
        new_channel_max_videos=5,
        new_channel_min_views=50_000,
        shorts_max_duration_seconds=90,
    )
    assert (
        apply_hard_filters(_video(duration_seconds=75), _channel(), config=ext_cfg).reason
        == "short_form_duration"
    )
    assert (
        apply_hard_filters(
            _video(duration_seconds=300, view_count=49_999),
            _channel(subscriber_count=200_000, video_count=3, published_at=NOW - timedelta(days=10)),
            config=ext_cfg,
            recent_median_views=50_000,
            now=NOW,
        ).passed
        is False
    )
    assert (
        apply_hard_filters(
            _video(duration_seconds=300, view_count=50_000),
            _channel(subscriber_count=200_000, video_count=3, published_at=NOW - timedelta(days=10)),
            config=ext_cfg,
            recent_median_views=50_000,
            now=NOW,
        ).reason
        == "new_channel_breakout"
    )


def test_accepts_db_video_model() -> None:
    db_video = Video(
        video_id="db_vid_1",
        title="Inside a Rogue Planet",
        description="Deep dive into drifting worlds.",
        duration_seconds=900,
        view_count=2_000,
    )
    decision = apply_hard_filters(db_video, _channel(subscriber_count=1_200))
    assert decision.passed is True
    assert decision.channel_tier == "small"


# ---------------------------------------------------------------------------
# Re-upload suspicion labeling (never deletes)
# ---------------------------------------------------------------------------


def test_reupload_labels_title_duration_and_young_channel() -> None:
    suspect = _video(
        video_id="vid_copy",
        title="What Happens If You Fall Into a Black Hole!",
        duration_seconds=718,
    )
    original = _video(
        video_id="vid_orig",
        title="What Happens If You Fall Into a Black Hole",
        duration_seconds=720,
    )
    candidates = [original]

    result = check_reupload_suspect(
        suspect,
        candidates,
        channel=_channel(published_at=NOW - timedelta(days=12)),
        now=NOW,
    )
    assert isinstance(result, ReuploadCheck)
    assert result.is_reupload_suspect is True
    assert result.matched_video_id == "vid_orig"
    assert result.reupload_reason is not None
    assert result.reupload_reason.startswith("title_duration_and_young_channel_match:")
    assert result.title_similarity is not None and result.title_similarity > 0.95
    assert result.token_overlap == 1.0
    assert result.duration_ratio is not None and result.duration_ratio > 0.99
    assert result.channel_age_days is not None and pytest.approx(result.channel_age_days, rel=1e-3) == 12.0
    # Never deletes or mutates candidate list.
    assert len(candidates) == 1
    assert candidates[0].video_id == "vid_orig"


def test_reupload_labels_title_and_duration_match_on_older_channel() -> None:
    suspect = _video(
        video_id="vid_copy",
        title="The Planet Where It Rains Glass Sideways",
        duration_seconds=600,
    )
    original = _video(
        video_id="vid_orig",
        title="The Planet Where It Rains Glass",
        duration_seconds=610,
    )
    result = check_reupload_suspect(
        suspect,
        [original],
        channel_age_days=400.0,
    )
    assert result.is_reupload_suspect is True
    assert result.matched_video_id == "vid_orig"
    assert result.reupload_reason is not None
    assert result.reupload_reason.startswith("title_and_duration_match:")


def test_reupload_labels_missing_duration_when_channel_is_young() -> None:
    suspect = _video(
        video_id="vid_copy",
        title="Dark Matter Might Not Exist",
        duration_seconds=None,
    )
    original = _video(
        video_id="vid_orig",
        title="Dark Matter Might Not Exist Explained",
        duration_seconds=840,
    )
    result = check_reupload_suspect(
        suspect,
        [original],
        channel_age_days=20.0,
    )
    assert result.is_reupload_suspect is True
    assert result.duration_ratio is None
    assert result.reupload_reason is not None
    assert result.reupload_reason.startswith("title_match_young_channel:")


def test_reupload_does_not_flag_when_duration_differs_or_titles_unrelated() -> None:
    vid = _video(
        video_id="vid_1",
        title="What Happens If You Fall Into a Black Hole",
        duration_seconds=600,
    )
    # Same title, drastically different duration -> not a re-upload.
    long_podcast = _video(
        video_id="vid_2",
        title="What Happens If You Fall Into a Black Hole",
        duration_seconds=3_600,
    )
    res_dur = check_reupload_suspect(vid, [long_podcast], channel_age_days=10.0)
    assert res_dur.is_reupload_suspect is False
    assert res_dur.reupload_reason is None

    # Unrelated title, identical duration -> not a re-upload.
    other_topic = _video(
        video_id="vid_3",
        title="Ancient Roman Aqueducts Engineering",
        duration_seconds=600,
    )
    res_title = check_reupload_suspect(vid, [other_topic], channel_age_days=10.0)
    assert res_title.is_reupload_suspect is False


def test_reupload_does_not_flag_missing_duration_without_young_channel() -> None:
    suspect = _video(
        video_id="vid_copy",
        title="Dark Matter Might Not Exist",
        duration_seconds=None,
    )
    original = _video(
        video_id="vid_orig",
        title="Dark Matter Might Not Exist",
        duration_seconds=None,
    )
    assert check_reupload_suspect(suspect, [original], channel_age_days=None).is_reupload_suspect is False
    assert check_reupload_suspect(suspect, [original], channel_age_days=300.0).is_reupload_suspect is False


def test_reupload_skips_self_handles_missing_title_and_picks_best_match() -> None:
    vid = _video(
        video_id="vid_self",
        title="James Webb Discovery Just Changed Astronomy",
        duration_seconds=900,
    )
    assert check_reupload_suspect(vid, [vid], channel_age_days=5.0).is_reupload_suspect is False

    missing_title = _video(video_id="vid_none", title=None, duration_seconds=900)
    assert (
        check_reupload_suspect(missing_title, [vid], channel_age_days=5.0).is_reupload_suspect
        is False
    )

    weaker = _video(
        video_id="vid_weak",
        title="James Webb Discovery Changed Astronomy Forever",
        duration_seconds=840,
    )
    exact = _video(
        video_id="vid_exact",
        title="James Webb Discovery Just Changed Astronomy",
        duration_seconds=900,
    )
    best = check_reupload_suspect(
        vid,
        [weaker, exact],
        channel_age_days=15.0,
        config=ReuploadConfig(duration_ratio_threshold=0.90),
    )
    assert best.is_reupload_suspect is True
    assert best.matched_video_id == "vid_exact"
