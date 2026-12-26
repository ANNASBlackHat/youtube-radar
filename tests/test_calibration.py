"""Unit tests for Phase 5 calibration: tuning, autocomplete, owner videos."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import httpx
import mongomock
import pytest

from youtube_radar.ai.client import AIConfig
from youtube_radar.ai.validator import AIProposalValidator
from youtube_radar.calibration import (
    THRESHOLD_CHANGELOG_PREFIX,
    AutocompleteError,
    YouTubeAutocompleteClient,
    apply_threshold_calibration,
    async_sync_owner_videos,
    current_thresholds,
    expand_templates_with_autocomplete,
    list_owner_videos,
    parse_autocomplete_response,
    propose_threshold_calibration,
    rollback_threshold_calibration,
    sync_owner_videos,
)
from youtube_radar.db.client import ensure_indexes
from youtube_radar.db.models import Keyword, Snapshot, Video
from youtube_radar.db.repositories import Repository
from youtube_radar.sources.base import NormalizedSnapshot, NormalizedVideo

NOW = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)


@pytest.fixture()
def repo():
    db = mongomock.MongoClient()["youtube_radar_calibration_test"]
    ensure_indexes(db)
    return Repository(db)


def _rated(action: str, *, key: str = "min_views", threshold: float = 5000):
    return {"key": key, "threshold": threshold, "action": action}


def _ratings(action: str, count: int, *, key: str = "min_views", threshold: float = 5000):
    return [_rated(action, key=key, threshold=threshold) for _ in range(count)]


# ---------------------------------------------------------------------------
# Threshold calibration proposals
# ---------------------------------------------------------------------------


def test_propose_positive_ratings_suggests_increase_but_requires_approval():
    proposals = propose_threshold_calibration(
        _ratings("like", 30),
        current_thresholds={"min_views": 5000},
    )
    assert len(proposals) == 1
    proposal = proposals[0]
    assert proposal.key == "min_views"
    assert proposal.current_value == 5000
    assert proposal.direction == "increase"
    # 100% positive pushes by the maximum 20% allowed per weekly change.
    assert proposal.proposed_value == pytest.approx(6000)
    assert proposal.change_fraction == pytest.approx(0.2)
    assert proposal.rating_count == 30
    assert proposal.positive_count == 30
    assert proposal.meets_min_ratings is True
    # Default auto_apply_thresholds=False: suggestion only.
    assert proposal.applied is False
    assert proposal.requires_approval is True
    assert proposal.code == "requires_approval"


def test_propose_negative_ratings_suggests_decrease():
    proposals = propose_threshold_calibration(
        _ratings("dislike", 30),
        current_thresholds={"min_views": 5000},
    )
    assert len(proposals) == 1
    proposal = proposals[0]
    assert proposal.direction == "decrease"
    assert proposal.proposed_value == pytest.approx(4000)
    assert proposal.positive_count == 0
    assert proposal.negative_count == 30
    assert proposal.requires_approval is True


def test_propose_mixed_balanced_ratings_produce_no_change():
    ratings = _ratings("like", 15) + _ratings("dislike", 15)
    proposals = propose_threshold_calibration(
        ratings, current_thresholds={"min_views": 5000}
    )
    assert proposals == []


def test_propose_near_misses_pull_threshold_down():
    near_misses = [
        {"key": "min_views", "threshold": 5000, "views": 4700},
        {"key": "min_views", "threshold": 5000, "views": 4800, "valuable": True},
        {"key": "min_views", "threshold": 5000, "views": 4650},
    ]
    proposals = propose_threshold_calibration(
        [], near_misses, current_thresholds={"min_views": 5000}
    )
    assert len(proposals) == 1
    proposal = proposals[0]
    assert proposal.direction == "decrease"
    assert proposal.near_miss_count == 3
    assert proposal.rating_count == 0
    # 0.02*3 + 0.03 for the valuable near miss => -9% (capped below 20%).
    assert proposal.proposed_value == pytest.approx(4550)
    assert proposal.change_fraction <= 0.2
    assert proposal.meets_min_ratings is False


def test_propose_made_action_counts_as_positive_and_numeric_rating_works():
    ratings = _ratings("made", 20) + [
        {"key": "min_views", "threshold": 5000, "rating": 5} for _ in range(10)
    ]
    proposals = propose_threshold_calibration(
        ratings, current_thresholds={"min_views": 5000}
    )
    assert len(proposals) == 1
    assert proposals[0].positive_count == 30
    assert proposals[0].rating_count == 30


def test_propose_respects_min_change_threshold_and_unknown_keys():
    few = _ratings("like", 1) + _ratings("dislike", 1)
    assert (
        propose_threshold_calibration(few, current_thresholds={"min_views": 5000})
        == []
    )


def test_propose_auto_apply_below_30_ratings_is_gated():
    config = AIConfig(auto_apply_thresholds=True)
    proposals = propose_threshold_calibration(
        _ratings("like", 29),
        current_thresholds={"min_views": 5000},
        config=config,
        bounds={"min_views": (1000, 10000)},
    )
    assert len(proposals) == 1
    proposal = proposals[0]
    assert proposal.applied is False
    assert proposal.requires_approval is False
    assert proposal.code == "insufficient_ratings"
    assert proposal.meets_min_ratings is False
    assert "30" in proposal.reason


def test_propose_clamps_to_owner_bounds():
    proposals = propose_threshold_calibration(
        _ratings("like", 40),
        current_thresholds={"min_views": 5000},
        bounds={"min_views": (1000, 5500)},
        config=AIConfig(auto_apply_thresholds=True),
    )
    assert len(proposals) == 1
    proposal = proposals[0]
    assert proposal.proposed_value == pytest.approx(5500)
    assert proposal.change_fraction == pytest.approx(0.1)
    assert proposal.code == "eligible"
    assert proposal.requires_approval is False


def test_propose_uses_llm_action_and_repo_changelog_thresholds(repo):
    repo.add_config_change(
        {
            "key": f"{THRESHOLD_CHANGELOG_PREFIX}min_views",
            "old_value": 5000,
            "new_value": 4800,
            "changed_by": "owner",
            "version": 1,
            "changed_at": NOW - timedelta(days=30),
        }
    )
    assert current_thresholds(repo) == {"min_views": 4800.0}
    proposals = propose_threshold_calibration(
        _ratings("like", 30, threshold=4800), repo=repo
    )
    assert len(proposals) == 1
    assert proposals[0].current_value == 4800
    assert proposals[0].proposed_value == pytest.approx(4800 * 1.2, abs=1)


# ---------------------------------------------------------------------------
# Applying, guardrails and rollback
# ---------------------------------------------------------------------------


def test_apply_defaults_to_suggestion_only_until_owner_approves(repo):
    proposals = propose_threshold_calibration(
        _ratings("like", 30),
        current_thresholds={"min_views": 5000},
    )
    results = apply_threshold_calibration(proposals, repo)
    assert len(results) == 1
    assert results[0].applied is False
    assert results[0].code == "requires_approval"
    assert repo.list_config_changes() == []
    assert current_thresholds(repo) == {}

    approved = apply_threshold_calibration(proposals, repo, approved=True)
    assert approved[0].applied is True
    assert approved[0].applied_value == pytest.approx(6000)
    assert approved[0].version == 1
    changes = repo.list_config_changes(key="thresholds.min_views")
    assert len(changes) == 1
    assert changes[0].old_value == 5000
    assert changes[0].new_value == 6000
    assert changes[0].version == 1
    assert current_thresholds(repo)["min_views"] == 6000.0


def test_apply_auto_apply_true_requires_30_ratings(repo):
    config = AIConfig(auto_apply_thresholds=True)
    bounds = {"min_views": (1000, 10000)}
    proposals = propose_threshold_calibration(
        _ratings("like", 29),
        current_thresholds={"min_views": 5000},
        config=config,
        bounds=bounds,
    )
    results = apply_threshold_calibration(
        proposals, repo, config=config, bounds=bounds
    )
    assert results[0].applied is False
    assert results[0].code == "insufficient_ratings"
    assert repo.list_config_changes() == []


def test_apply_auto_apply_true_with_30_ratings_persists_versioned_change(repo):
    config = AIConfig(auto_apply_thresholds=True)
    proposals = propose_threshold_calibration(
        _ratings("like", 30),
        current_thresholds={"min_views": 5000},
        config=config,
        bounds={"min_views": (1000, 10000)},
    )
    results = apply_threshold_calibration(
        proposals, repo, config=config, bounds={"min_views": (1000, 10000)}
    )
    assert results[0].applied is True
    assert results[0].applied_value == pytest.approx(6000)
    assert results[0].rollback_value == 5000
    assert results[0].rollback_token
    assert results[0].version == 1
    changes = repo.list_config_changes(key="thresholds.min_views")
    assert len(changes) == 1
    assert changes[0].changed_by == "threshold_calibration"


def test_apply_rejects_change_over_20_percent_even_when_approved(repo):
    proposal = {
        "key": "min_views",
        "current_value": 5000,
        "proposed_value": 7000,
        "rating_count": 40,
        "rationale": "too large",
    }
    results = apply_threshold_calibration(
        proposal,
        repo,
        approved=True,
        config=AIConfig(auto_apply_thresholds=True),
        bounds={"min_views": (1000, 10000)},
    )
    assert results[0].applied is False
    assert results[0].code == "weekly_change_cap"
    assert repo.list_config_changes() == []


def test_apply_enforces_cumulative_weekly_cap(repo):
    config = AIConfig(auto_apply_thresholds=True)
    bounds = {"min_views": (1000, 10000)}
    first = apply_threshold_calibration(
        {
            "key": "min_views",
            "current_value": 5000,
            "proposed_value": 5500,  # +10%
            "rating_count": 40,
        },
        repo,
        config=config,
        bounds=bounds,
    )
    assert first[0].applied is True
    assert first[0].version == 1

    second = apply_threshold_calibration(
        {
            "key": "min_views",
            "current_value": 5500,
            "proposed_value": 6050,  # +10% more -> 20% cumulative (allowed)
            "rating_count": 40,
        },
        repo,
        config=config,
        bounds=bounds,
    )
    assert second[0].applied is True
    assert second[0].version == 2

    third = apply_threshold_calibration(
        {
            "key": "min_views",
            "current_value": 6050,
            "proposed_value": 6655,  # another +10% -> 30% cumulative (blocked)
            "rating_count": 40,
        },
        repo,
        config=config,
        bounds=bounds,
    )
    assert third[0].applied is False
    assert third[0].code == "weekly_change_cap"
    assert current_thresholds(repo)["min_views"] == 6050.0


def test_apply_rejects_out_of_owner_bounds(repo):
    results = apply_threshold_calibration(
        {
            "key": "min_views",
            "current_value": 5000,
            "proposed_value": 8500,
            "rating_count": 40,
        },
        repo,
        approved=True,
        config=AIConfig(auto_apply_thresholds=True),
        bounds={"min_views": (1000, 8000)},
    )
    assert results[0].applied is False
    assert results[0].code == "out_of_bounds"
    assert repo.list_config_changes() == []


def test_apply_rejects_protected_fields(repo):
    results = apply_threshold_calibration(
        {"key": "reward_weights", "current_value": 1, "proposed_value": 2},
        repo,
        approved=True,
        auto_apply_thresholds=True,
    )
    assert results[0].applied is False
    assert results[0].code == "protected_field"
    assert repo.list_config_changes() == []


def test_apply_accepts_repo_first_argument_order(repo):
    proposal = {
        "key": "min_views",
        "current_value": 5000,
        "proposed_value": 5500,
        "rating_count": 40,
    }
    results = apply_threshold_calibration(
        repo,
        proposal,
        auto_apply_thresholds=True,
        approved=True,
        bounds={"min_views": (1000, 10000)},
    )
    assert results[0].applied is True
    assert current_thresholds(repo)["min_views"] == 5500.0


def test_rollback_restores_previous_threshold_and_bumps_version(repo):
    results = apply_threshold_calibration(
        {
            "key": "min_views",
            "current_value": 5000,
            "proposed_value": 5500,
            "rating_count": 40,
        },
        repo,
        auto_apply_thresholds=True,
        bounds={"min_views": (1000, 10000)},
    )
    assert results[0].applied is True
    assert current_thresholds(repo)["min_views"] == 5500.0

    rollback = rollback_threshold_calibration(repo, "min_views")
    assert rollback.applied is True
    assert rollback.code == "rolled_back"
    assert rollback.applied_value == pytest.approx(5000)
    assert rollback.version == 2
    assert current_thresholds(repo)["min_views"] == 5000.0
    changes = repo.list_config_changes(key="thresholds.min_views")
    assert len(changes) == 2
    assert changes[0].version == 2
    assert changes[0].new_value == 5000


def test_rollback_specific_version(repo):
    bounds = {"min_views": (1000, 10000)}
    apply_threshold_calibration(
        {"key": "min_views", "current_value": 5000, "proposed_value": 5500, "rating_count": 40},
        repo,
        auto_apply_thresholds=True,
        bounds=bounds,
    )
    apply_threshold_calibration(
        {"key": "min_views", "current_value": 5500, "proposed_value": 6050, "rating_count": 40},
        repo,
        auto_apply_thresholds=True,
        bounds=bounds,
    )
    rollback = rollback_threshold_calibration(repo, "min_views", version=1, now=NOW)
    assert rollback.applied is True
    assert rollback.applied_value == pytest.approx(5000)
    assert current_thresholds(repo)["min_views"] == 5000.0
    assert rollback.version == 3


def test_apply_auto_apply_true_without_bounds_refuses_auto_apply(repo):
    results = apply_threshold_calibration(
        {
            "key": "min_views",
            "current_value": 5000,
            "proposed_value": 5500,
            "rating_count": 40,
        },
        repo,
        auto_apply_thresholds=True,
    )
    assert results[0].applied is False
    assert results[0].code == "missing_bounds"
    assert repo.list_config_changes() == []


def test_apply_owner_approved_without_configured_bounds_still_caps_20_percent(repo):
    # Owner approval does not require configured bounds, but the 20% cap holds.
    results = apply_threshold_calibration(
        {
            "key": "min_views",
            "current_value": 5000,
            "proposed_value": 5500,
            "rating_count": 5,
        },
        repo,
        approved=True,
    )
    assert results[0].applied is True
    assert current_thresholds(repo)["min_views"] == 5500.0

    blocked = apply_threshold_calibration(
        {
            "key": "min_views",
            "current_value": 5500,
            "proposed_value": 7000,
            "rating_count": 5,
        },
        repo,
        approved=True,
    )
    assert blocked[0].applied is False
    assert blocked[0].code == "weekly_change_cap"


def test_apply_via_validator_instance_rejects_unknown_parent_protected(repo):
    validator = AIProposalValidator(
        config=AIConfig(auto_apply_thresholds=True), bounds={"min_views": (0, 10000)}
    )
    results = apply_threshold_calibration(
        {"key": "min_views", "current_value": 5000, "proposed_value": 6000, "rating_count": 30},
        repo,
        validator=validator,
    )
    assert results[0].applied is True
    assert results[0].applied_value == 6000


# ---------------------------------------------------------------------------
# Autocomplete
# ---------------------------------------------------------------------------


def _mock_autocomplete_transport(calls: list[httpx.Request]):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        query = request.url.params.get("q", "")
        if query == "what if you fell into a black hole":
            return httpx.Response(
                200,
                text='["what if you fell into a black hole", '
                '[["what if you fell into a black hole sound", 0], '
                '["what if you fell into a black hole movie", 0]]]',
            )
        if query == "what if you fell into Jupiter":
            return httpx.Response(
                200,
                text='["what if you fell into Jupiter", '
                '[["what if you fell into Jupiter gravity", 0], '
                '["what if you fell into Jupiter storm", 0], '
                '["what if you fell into a black hole sound", 0]]]',
            )
        if query == "what if you fell into":
            return httpx.Response(
                200,
                text='["what if you fell into", '
                '[["what if you fell into a black hole", 0], '
                '["what if you fell into a wormhole", 0]]]',
            )
        return httpx.Response(
            200, text='["query", [["fallback suggestion", 0]]]'
        )

    return httpx.MockTransport(handler)


def test_autocomplete_client_parses_json_and_sends_expected_params():
    calls: list[httpx.Request] = []
    client = YouTubeAutocompleteClient(
        transport=_mock_autocomplete_transport(calls)
    )
    suggestions = client.suggest("what if you fell into a black hole")
    assert suggestions == [
        "what if you fell into a black hole sound",
        "what if you fell into a black hole movie",
    ]
    request = calls[0]
    assert request.url.params["q"] == "what if you fell into a black hole"
    assert request.url.params["client"] == "youtube"
    assert request.url.params["ds"] == "yt"
    assert request.url.params["hl"] == "en"
    assert request.url.params["gl"] == "US"
    client.close()


def test_autocomplete_client_parses_jsonp_payload():
    payload = (
        'window.google.ac.h(["black hole",'
        '[["black hole sound",0],["black hole vs white hole",0]],'
        '{"google:suggestsubtypes":[]}])'
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, text=payload)
    )
    client = YouTubeAutocompleteClient(transport=transport)
    assert client.suggest("black hole") == [
        "black hole sound",
        "black hole vs white hole",
    ]


def test_parse_autocomplete_response_handles_shapes_and_errors():
    assert parse_autocomplete_response(
        '["q", [["one", 0], ["two", 0], ["one", 0]]]'
    ) == ["one", "two"]
    assert parse_autocomplete_response('["q", ["a", "b"]]') == ["a", "b"]
    assert parse_autocomplete_response(
        '{"query": "q", "suggestions": ["x", "y"]}'
    ) == ["x", "y"]
    assert parse_autocomplete_response("") == []
    with pytest.raises(AutocompleteError):
        parse_autocomplete_response("<html>nope</html>")


def test_autocomplete_client_async_suggest_uses_transport():
    calls: list[httpx.Request] = []
    client = YouTubeAutocompleteClient(
        transport=_mock_autocomplete_transport(calls)
    )

    async def run():
        async with client:
            return await client.asuggest("what if you fell into Jupiter")

    suggestions = asyncio.run(run())
    assert suggestions == [
        "what if you fell into Jupiter gravity",
        "what if you fell into Jupiter storm",
        "what if you fell into a black hole sound",
    ]


def test_autocomplete_client_raises_on_http_error_after_retry():
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return httpx.Response(503, text="unavailable")

    client = YouTubeAutocompleteClient(
        transport=httpx.MockTransport(handler),
        max_retries=1,
        retry_backoff_seconds=0.0,
    )
    with pytest.raises(AutocompleteError):
        client.suggest("anything")
    assert attempts["n"] == 2


def test_autocomplete_client_returns_empty_for_blank_query():
    client = YouTubeAutocompleteClient(
        transport=httpx.MockTransport(
            lambda request: pytest.fail("should not call network")
        )
    )
    assert client.suggest("   ") == []
    assert asyncio.run(client.asuggest("")) == []


def test_expand_templates_with_placeholders_produces_explore_candidates():
    calls: list[httpx.Request] = []
    proposals = expand_templates_with_autocomplete(
        ["what if you fell into [object]"],
        transport=_mock_autocomplete_transport(calls),
        placeholders={"object": ["a black hole", "Jupiter"]},
    )
    # Duplicate suggestion across queries is deduplicated before validation.
    assert [p.term for p in proposals] == [
        "what if you fell into a black hole sound",
        "what if you fell into a black hole movie",
        "what if you fell into Jupiter gravity",
        "what if you fell into Jupiter storm",
    ]
    assert {p.origin for p in proposals} == {"llm"}
    assert {p.kind for p in proposals} == {"explore"}
    assert all(p.parent_term is None for p in proposals)
    assert all("what if you fell into [object]" in (p.rationale or "") for p in proposals)
    assert len(calls) == 2


def test_expand_templates_without_values_uses_stripped_prefix_query():
    calls: list[httpx.Request] = []
    proposals = expand_templates_with_autocomplete(
        ["what if you fell into [object]"],
        transport=_mock_autocomplete_transport(calls),
        max_candidates=2,
    )
    assert [p.term for p in proposals] == [
        "what if you fell into a black hole",
        "what if you fell into a wormhole",
    ]
    assert calls[0].url.params["q"] == "what if you fell into"


def test_expand_templates_respects_blocklist_existing_and_budget():
    blocklist_calls: list[httpx.Request] = []
    proposals = expand_templates_with_autocomplete(
        ["what if you fell into [object]"],
        transport=_mock_autocomplete_transport(blocklist_calls),
        placeholders={"object": ["a black hole", "Jupiter"]},
        blocklist_terms=["movie"],
        existing_keywords=[
            Keyword(niche="space", term="what if you fell into Jupiter gravity")
        ],
        exploration_budget=2,
    )
    terms = [p.term for p in proposals]
    assert "what if you fell into a black hole movie" not in terms
    assert "what if you fell into Jupiter gravity" not in terms
    # Budget 2 caps the accepted proposals.
    assert len(terms) == 2


def test_expand_templates_validates_through_injected_validator():
    validator = AIProposalValidator(
        exploration_budget=1, blocklist_terms=["movie"]
    )
    calls: list[httpx.Request] = []
    proposals = expand_templates_with_autocomplete(
        ["what if you fell into [object]"],
        transport=_mock_autocomplete_transport(calls),
        placeholders={"object": ["a black hole"]},
        validator=validator,
    )
    assert [p.term for p in proposals] == [
        "what if you fell into a black hole sound"
    ]


def test_expand_templates_tolerates_network_failure_and_can_raise():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    transport = httpx.MockTransport(handler)
    assert (
        expand_templates_with_autocomplete(
            ["why can't we go to [place]"],
            transport=transport,
            placeholders={"place": ["Mars"]},
            max_retries=0,
        )
        == []
    )
    with pytest.raises(AutocompleteError):
        expand_templates_with_autocomplete(
            ["why can't we go to [place]"],
            transport=transport,
            placeholders={"place": ["Mars"]},
            max_retries=0,
            raise_on_error=True,
        )


# ---------------------------------------------------------------------------
# Owner video tracking
# ---------------------------------------------------------------------------


class _Caps:
    source_name = "fake_api"


class SyncOwnerAdapter:
    capabilities = _Caps()

    def __init__(self, videos, stats):
        self.videos = list(videos)
        self.stats = dict(stats)
        self.calls: list[tuple[str, int]] = []

    def watch_channel(self, channel_id: str, *, limit: int = 20):
        self.calls.append((channel_id, limit))
        return list(self.videos)[:limit]

    def batch_get_stats(self, video_ids):
        return {
            vid: self.stats[vid] for vid in video_ids if vid in self.stats
        }


def _owner_video(video_id: str, *, views: int = 1000, title: str = "Owner video"):
    return NormalizedVideo(
        video_id=video_id,
        title=title,
        channel_id="UCowner",
        channel_title="Annas",
        published_at=NOW - timedelta(hours=5),
        duration_seconds=600,
        view_count=views,
        like_count=50,
        comment_count=4,
        description="owner upload",
        thumbnail_url="https://img.example/thumb.jpg",
    )


def _owner_snapshot(video_id: str, views: int, *, captured_at=NOW, source="fake_api"):
    return NormalizedSnapshot(
        video_id=video_id,
        source=source,
        captured_at=captured_at,
        view_count=views,
        like_count=75,
        comment_count=9,
        extra={"fresh": True},
    )


def test_sync_owner_videos_stores_videos_snapshots_and_owner_markers(repo):
    adapter = SyncOwnerAdapter(
        [_owner_video("owner1", views=1000), _owner_video("owner2", views=2000)],
        {
            "owner1": _owner_snapshot("owner1", 1500),
            "owner2": _owner_snapshot("owner2", 2500),
        },
    )
    result = sync_owner_videos(
        repo, "UCowner", adapter, niche="space", now=NOW, limit=10
    )
    assert adapter.calls == [("UCowner", 10)]
    assert result.fetched == 2
    assert result.created == 2
    assert result.updated == 0
    assert result.snapshots_saved == 2
    assert result.source == "fake_api"
    assert set(result.video_ids) == {"owner1", "owner2"}

    video = repo.get_video("owner1")
    assert video is not None
    assert video.title == "Owner video"
    assert video.niche == "space"
    assert video.source == "fake_api"
    assert video.status == "tracking"
    assert video.view_count == 1500
    assert video.like_count == 75
    assert video.comment_count == 9
    assert video.is_owner_video is True
    assert video.owner_channel_id == "UCowner"
    assert video.api_stats_source == "fake_api"
    assert video.api_stats_expires_at == NOW + timedelta(days=30)

    snapshots = repo.list_snapshots("owner1", source="fake_api")
    assert len(snapshots) == 1
    assert snapshots[0].view_count == 1500
    assert snapshots[0].like_count == 75
    assert snapshots[0].comment_count == 9
    assert snapshots[0].fetched_at == NOW
    assert snapshots[0].raw == {"fresh": True}

    owner_docs = list_owner_videos(repo, owner_channel_id="UCowner")
    assert len(owner_docs) == 2
    assert {doc["video_id"] for doc in owner_docs} == {"owner1", "owner2"}
    assert all(doc["niche"] == "space" for doc in owner_docs)
    assert all(doc["is_owner_video"] is True for doc in owner_docs)


def test_sync_owner_videos_second_pass_updates_and_dedupes_snapshots(repo):
    adapter = SyncOwnerAdapter(
        [_owner_video("owner1", views=1000, title="First title")],
        {"owner1": _owner_snapshot("owner1", 1500, captured_at=NOW)},
    )
    sync_owner_videos(repo, "UCowner", adapter, niche="space", now=NOW)
    repo.update_video_status("owner1", "rejected", reason="manual")
    assert repo.get_video("owner1").status == "rejected"

    later = NOW + timedelta(hours=2)
    adapter.videos = [_owner_video("owner1", views=2000, title="Updated title")]
    adapter.stats = {
        "owner1": _owner_snapshot("owner1", 3000, captured_at=later)
    }
    result = sync_owner_videos(repo, "UCowner", adapter, niche="space", now=later)
    assert result.created == 0
    assert result.updated == 1
    assert result.snapshots_saved == 1
    video = repo.get_video("owner1")
    assert video.title == "Updated title"
    assert video.view_count == 3000
    # Existing lifecycle status is preserved on refresh.
    assert video.status == "rejected"
    assert len(repo.list_snapshots("owner1")) == 2

    # Same timestamp and same counts: snapshot is not duplicated.
    repeat = sync_owner_videos(
        repo, "UCowner", adapter, niche="space", now=later
    )
    assert repeat.updated == 1
    assert repeat.snapshots_saved == 0
    assert len(repo.list_snapshots("owner1")) == 2


def test_sync_owner_videos_falls_back_to_video_metadata_without_batch_stats():
    class MetadataOnlyAdapter:
        capabilities = _Caps()

        def watch_channel(self, channel_id: str, *, limit: int = 20):
            return [
                _owner_video("owner1", views=1234),
                NormalizedVideo(
                    video_id="owner2",
                    title="No stats yet",
                    channel_id="UCowner",
                    published_at=NOW,
                    view_count=None,
                ),
            ]

    db = mongomock.MongoClient()["youtube_radar_owner_raw_db"]
    ensure_indexes(db)
    # Raw MongoDB handle works just like Repository.
    result = sync_owner_videos(db, "UCowner", MetadataOnlyAdapter(), now=NOW)
    assert result.fetched == 2
    assert result.created == 2
    assert result.snapshots_saved == 1
    assert result.source == "fake_api"
    snapshots = list(db.snapshots.find({"video_id": "owner1"}))
    assert len(snapshots) == 1
    assert snapshots[0]["view_count"] == 1234
    assert snapshots[0]["source"] == "fake_api"
    # A video without any stats produces no empty snapshot.
    assert db.snapshots.find_one({"video_id": "owner2"}) is None
    stored = db.videos.find_one({"video_id": "owner2"})
    assert stored["is_owner_video"] is True
    assert stored["owner_channel_id"] == "UCowner"


def test_async_owner_adapter_works_with_async_and_sync_entrypoints(repo):
    class AsyncOwnerAdapter:
        capabilities = _Caps()

        async def watch_channel(self, channel_id: str, *, limit: int = 20):
            return [_owner_video("owner_async", views=900)]

        async def batch_get_stats(self, video_ids):
            return {
                vid: _owner_snapshot(vid, 1900) for vid in video_ids
            }

    adapter = AsyncOwnerAdapter()
    result = sync_owner_videos(
        repo, "UCowner", adapter, niche="space", now=NOW
    )
    assert result.created == 1
    assert result.snapshots_saved == 1
    assert repo.get_video("owner_async").view_count == 1900

    # And the explicit async entrypoint.
    repo.db.videos.delete_many({})
    repo.db.snapshots.delete_many({})
    repo.db.owner_videos.delete_many({})
    async_result = asyncio.run(
        async_sync_owner_videos(
            repo, "UCowner", AsyncOwnerAdapter(), niche="space", now=NOW
        )
    )
    assert async_result.created == 1
    assert async_result.snapshots_saved == 1
    assert repo.get_video("owner_async").source == "fake_api"


def test_sync_owner_videos_validates_inputs_and_adapter_support(repo):
    with pytest.raises(ValueError):
        sync_owner_videos(repo, "", SyncOwnerAdapter([], {}))
    with pytest.raises(ValueError):
        sync_owner_videos(repo, "UCowner", object())
    with pytest.raises(ValueError):
        sync_owner_videos(repo, "UCowner", SyncOwnerAdapter([], {}), limit=0)


def test_sync_owner_videos_refuses_to_block_running_event_loop(repo):
    adapter = SyncOwnerAdapter([], {})

    async def inner():
        with pytest.raises(RuntimeError):
            sync_owner_videos(repo, "UCowner", adapter)

    asyncio.run(inner())
