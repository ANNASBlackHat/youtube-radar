"""Unit tests for Phase 3 learning: bandit, rewards and keyword lifecycle."""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

import mongomock
import pytest

from youtube_radar.db.client import ensure_indexes
from youtube_radar.db.models import Keyword, Video
from youtube_radar.db.repositories import Repository
from youtube_radar.learning import (
    HopLimitError,
    KeywordManager,
    SeedProtectionError,
    WeeklyChangeLimitError,
    compute_search_run_reward,
    evaluate_pending_rewards,
    pick_keywords,
    update_keyword_stats,
)

NOW = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)


@pytest.fixture()
def repo():
    db = mongomock.MongoClient()["youtube_radar_learning_test"]
    ensure_indexes(db)
    return Repository(db)


def _kw(
    term: str,
    *,
    niche: str = "space",
    wins: float | None = None,
    losses: float | None = None,
    origin: str = "seed",
    kind: str | None = None,
    active: bool = True,
    paused_until: datetime | None = None,
) -> Keyword:
    return Keyword(
        niche=niche,
        term=term,
        origin=origin,
        kind=kind,
        wins=wins,
        losses=losses,
        active=active,
        paused_until=paused_until,
    )


# ---------------------------------------------------------------------------
# Thompson sampling
# ---------------------------------------------------------------------------


def test_pick_keywords_prefers_high_win_keyword_with_seeded_rng():
    strong = _kw("strong", wins=50.0, losses=1.0)
    weak = _kw("weak", wins=0.0, losses=50.0)
    rng = random.Random(1234)
    picks = pick_keywords([weak, strong], 1, rng=rng, exploration_share=0.0)
    assert [k.term for k in picks] == ["strong"]


def test_pick_keywords_is_deterministic_for_same_seed():
    keywords = [
        _kw("a", wins=5.0, losses=2.0),
        _kw("b", wins=4.0, losses=1.0),
        _kw("c", wins=1.0, losses=3.0),
        _kw("d", wins=2.0, losses=2.0),
    ]
    first = pick_keywords(keywords, 3, rng=random.Random(42))
    second = pick_keywords(keywords, 3, rng=random.Random(42))
    assert [k.term for k in first] == [k.term for k in second]
    assert len(first) == 3
    assert len({k.term for k in first}) == 3


def test_pick_keywords_returns_all_when_n_exceeds_available():
    keywords = [_kw("a", wins=1.0, losses=1.0), _kw("b", wins=2.0, losses=0.0)]
    picks = pick_keywords(keywords, 10, rng=random.Random(7))
    assert {k.term for k in picks} == {"a", "b"}


def test_pick_keywords_handles_empty_and_non_positive_n():
    assert pick_keywords([], 3) == []
    assert pick_keywords([_kw("a", wins=1.0, losses=0.0)], 0) == []
    assert pick_keywords([_kw("a", wins=1.0, losses=0.0)], -2) == []


def test_pick_keywords_reserves_share_for_explore_keyword():
    exploit = [
        _kw(f"proven{i}", wins=80.0, losses=1.0, kind="trending")
        for i in range(5)
    ]
    explore = _kw("fresh angle", wins=0.0, losses=80.0, origin="llm", kind="explore")

    # 5 picks * 0.2 = 1 reserved exploration slot.
    picks = pick_keywords(
        [*exploit, explore],
        5,
        rng=random.Random(99),
        exploration_share=0.2,
    )
    assert len(picks) == 5
    assert explore in picks

    # With exploration disabled the poor explore keyword is not selected.
    no_explore = pick_keywords(
        [*exploit, explore],
        5,
        rng=random.Random(99),
        exploration_share=0.0,
    )
    assert explore not in no_explore


def test_pick_keywords_treats_never_scored_keywords_as_exploration():
    proven = [
        _kw(f"old{i}", wins=60.0, losses=2.0, kind="trending")
        for i in range(4)
    ]
    new_keyword = _kw("brand new", wins=None, losses=None, kind="trending")
    picks = pick_keywords(
        [*proven, new_keyword],
        5,
        rng=random.Random(5),
        exploration_share=0.2,
    )
    assert new_keyword in picks


def test_pick_keywords_skips_inactive_and_paused_keywords():
    active = _kw("active", wins=1.0, losses=0.0)
    inactive = _kw("inactive", wins=100.0, losses=0.0, active=False)
    paused = _kw(
        "paused",
        wins=100.0,
        losses=0.0,
        active=False,
        paused_until=NOW + timedelta(days=10),
    )
    due = _kw(
        "due",
        wins=1.0,
        losses=1.0,
        active=False,
        paused_until=NOW - timedelta(days=1),
    )
    picks = pick_keywords(
        [active, inactive, paused, due],
        10,
        rng=random.Random(3),
        now=NOW,
    )
    # Inactive keywords (even with an elapsed pause) are reactivated by the
    # lifecycle manager before the bandit picks them again.
    assert {k.term for k in picks} == {"active"}


# ---------------------------------------------------------------------------
# Decay update math
# ---------------------------------------------------------------------------


def test_update_keyword_stats_applies_decay_math():
    keyword = _kw("europa", wins=None, losses=None)
    update_keyword_stats(keyword, 1.0)
    assert keyword.wins == pytest.approx(1.0)
    assert keyword.losses == pytest.approx(0.0)

    update_keyword_stats(keyword, 0.0)
    assert keyword.wins == pytest.approx(0.98)
    assert keyword.losses == pytest.approx(1.0)

    update_keyword_stats(keyword, 0.3, decay=0.5)
    assert keyword.wins == pytest.approx(0.98 * 0.5 + 0.3)
    assert keyword.losses == pytest.approx(1.0 * 0.5 + 0.7)


def test_update_keyword_stats_validates_reward_and_decay():
    keyword = _kw("europa", wins=1.0, losses=1.0)
    with pytest.raises(ValueError):
        update_keyword_stats(keyword, 1.1)
    with pytest.raises(ValueError):
        update_keyword_stats(keyword, -0.1)
    with pytest.raises(ValueError):
        update_keyword_stats(keyword, 1.0, decay=0.0)
    with pytest.raises(ValueError):
        update_keyword_stats(keyword, 1.0, decay=1.5)


# ---------------------------------------------------------------------------
# 48h reward scoring
# ---------------------------------------------------------------------------


def test_reward_like_or_made_is_one():
    video = Video(video_id="v1", status="alerted")
    assert compute_search_run_reward(video, "like") == 1.0
    assert compute_search_run_reward(video, "made") == 1.0
    assert compute_search_run_reward(video, "I made this") == 1.0
    assert compute_search_run_reward(video, "👍") == 1.0
    assert compute_search_run_reward(
        video, feedback={"video_id": "v1", "action": "like"}
    ) == 1.0


def test_reward_passed_without_feedback_is_point_three():
    assert compute_search_run_reward(
        Video(video_id="v1", status="alerted")
    ) == 0.3
    assert compute_search_run_reward(
        Video(video_id="v2", status="tracking")
    ) == 0.3
    assert compute_search_run_reward(
        {"video_id": "v3", "passed_filters": True}
    ) == 0.3


def test_reward_dislike_or_nothing_passed_is_zero():
    rejected = Video(video_id="v1", status="rejected")
    assert compute_search_run_reward(rejected) == 0.0
    assert compute_search_run_reward(
        Video(video_id="v2", status="alerted"), "dislike"
    ) == 0.0
    assert compute_search_run_reward(
        Video(video_id="v3", status="alerted"), "👎"
    ) == 0.0
    assert compute_search_run_reward([]) == 0.0
    assert compute_search_run_reward(None) == 0.0


def test_reward_uses_best_video_in_run():
    rejected = Video(video_id="r1", status="rejected")
    passed = Video(video_id="p1", status="alerted")
    liked = Video(video_id="l1", status="alerted")
    run = {"videos": [rejected, passed]}
    assert compute_search_run_reward(run) == 0.3

    run_with_feedback = {
        "videos": [rejected, passed, liked],
        "feedback": [{"video_id": "l1", "action": "like"}],
    }
    assert compute_search_run_reward(run_with_feedback) == 1.0

    mapping_feedback = {
        "videos": [rejected, passed],
        "feedback": {"r1": "dislike", "p1": "made"},
    }
    assert compute_search_run_reward(mapping_feedback) == 1.0


# ---------------------------------------------------------------------------
# Delayed pending reward evaluation
# ---------------------------------------------------------------------------


def test_evaluate_pending_rewards_waits_48h_and_updates_keyword(repo):
    repo.upsert_keyword(Keyword(niche="space", term="rogue planet", origin="seed"))

    old_run = {
        "niche": "space",
        "keyword": "rogue planet",
        "created_at": NOW - timedelta(hours=49),
        "videos": [Video(video_id="v_old", status="alerted")],
        "feedback": "like",
    }
    fresh_run = {
        "niche": "space",
        "keyword": "rogue planet",
        "created_at": NOW - timedelta(hours=47),
        "videos": [Video(video_id="v_new", status="alerted")],
        "feedback": "dislike",
    }

    outcomes = evaluate_pending_rewards(
        [old_run, fresh_run], keyword_repo=repo, now=NOW
    )
    assert len(outcomes) == 1
    assert outcomes[0].reward == 1.0
    assert outcomes[0].term == "rogue planet"
    assert outcomes[0].keyword_updated is True

    keyword = repo.get_keyword("space", "rogue planet")
    assert keyword.wins == pytest.approx(1.0)
    assert keyword.losses == pytest.approx(0.0)

    # Already-evaluated run is skipped on a second pass.
    assert evaluate_pending_rewards(
        [old_run, fresh_run], keyword_repo=repo, now=NOW
    ) == []

    # The fresh run becomes due once 48h have passed (reward 0.0 for dislike).
    later = NOW + timedelta(hours=2)
    outcomes = evaluate_pending_rewards(
        [fresh_run], keyword_repo=repo, now=later
    )
    assert len(outcomes) == 1
    assert outcomes[0].reward == 0.0
    keyword = repo.get_keyword("space", "rogue planet")
    assert keyword.wins == pytest.approx(0.98)
    assert keyword.losses == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("status", "feedback", "expected"),
    [
        ("alerted", "like", 1.0),
        ("alerted", "made", 1.0),
        ("alerted", None, 0.3),
        ("rejected", None, 0.0),
        ("alerted", "dislike", 0.0),
    ],
)
def test_evaluate_pending_rewards_scores_all_reward_tiers(
    repo, status, feedback, expected
):
    repo.upsert_keyword(Keyword(niche="space", term="tiered", origin="seed"))
    run = {
        "niche": "space",
        "keyword": "tiered",
        "created_at": NOW - timedelta(hours=60),
        "videos": [Video(video_id="vt", status=status)],
    }
    if feedback is not None:
        run["feedback"] = feedback

    outcomes = evaluate_pending_rewards([run], keyword_repo=repo, now=NOW)
    assert len(outcomes) == 1
    assert outcomes[0].reward == pytest.approx(expected)
    keyword = repo.get_keyword("space", "tiered")
    assert keyword.wins == pytest.approx(expected)
    assert keyword.losses == pytest.approx(1.0 - expected)


def test_evaluate_pending_rewards_updates_in_memory_keyword_list():
    keyword = Keyword(niche="space", term="europa", origin="seed")
    run = {
        "niche": "space",
        "keyword": "europa",
        "created_at": NOW - timedelta(hours=50),
        "videos": [Video(video_id="ve", status="alerted")],
    }
    outcomes = evaluate_pending_rewards(
        [run], keywords=[keyword], now=NOW
    )
    assert len(outcomes) == 1
    assert outcomes[0].reward == 0.3
    assert keyword.wins == pytest.approx(0.3)
    assert keyword.losses == pytest.approx(0.7)


def test_evaluate_pending_rewards_from_repository_videos_and_feedback(repo):
    repo.upsert_keyword(Keyword(niche="space", term="europa", origin="seed"))
    video = Video(
        video_id="v_repo",
        niche="space",
        status="alerted",
        finding_keyword="europa",
        first_seen_at=NOW - timedelta(hours=50),
    )
    repo.upsert_video_if_new(video)
    repo.db.feedback.insert_one({"video_id": "v_repo", "action": "like"})

    outcomes = evaluate_pending_rewards(repo, now=NOW)
    assert len(outcomes) == 1
    assert outcomes[0].reward == 1.0
    keyword = repo.get_keyword("space", "europa")
    assert keyword.wins == pytest.approx(1.0)
    assert keyword.losses == pytest.approx(0.0)

    # Videos are marked evaluated, so a second pass does nothing.
    assert evaluate_pending_rewards(repo, now=NOW) == []


# ---------------------------------------------------------------------------
# Keyword lifecycle
# ---------------------------------------------------------------------------


def test_seed_keyword_is_never_deleted(repo):
    manager = KeywordManager(repo, now=NOW)
    seed = manager.add_keyword("space", "rogue planet", origin="seed")
    assert seed.origin == "seed"
    assert seed.kind == "seed"
    assert seed.hop == 0
    assert seed.version == 1

    with pytest.raises(SeedProtectionError):
        manager.remove_keyword("space", "rogue planet")
    with pytest.raises(SeedProtectionError):
        manager.delete_keyword("space", "rogue planet")

    still_there = repo.get_keyword("space", "rogue planet")
    assert still_there is not None
    assert still_there.active is True


def test_derived_keyword_hop_limit_is_two(repo):
    manager = KeywordManager(repo, now=NOW)
    manager.add_keyword("space", "seed", origin="seed")

    hop1 = manager.add_keyword(
        "space", "child", origin="algorithm", parent="seed"
    )
    hop2 = manager.add_keyword(
        "space", "grandchild", origin="algorithm", parent="child"
    )
    assert hop1.hop == 1
    assert hop2.hop == 2

    with pytest.raises(HopLimitError):
        manager.add_keyword(
            "space", "greatgrandchild", origin="algorithm", parent="grandchild"
        )
    with pytest.raises(HopLimitError):
        manager.add_keyword(
            "space", "too-deep", origin="algorithm", hop=3
        )

    assert repo.get_keyword("space", "greatgrandchild") is None


def test_weekly_change_limit_blocks_extra_keyword_changes(repo):
    manager = KeywordManager(repo, max_weekly_changes=3, now=NOW)
    # Seed setup does not consume the weekly change budget.
    manager.add_keyword("space", "seed", origin="seed")
    assert manager.weekly_change_count("space") == 0

    for i in range(3):
        manager.add_keyword("space", f"derived{i}", parent="seed")
    assert manager.weekly_change_count("space") == 3

    with pytest.raises(WeeklyChangeLimitError):
        manager.add_keyword("space", "derived3", parent="seed")
    assert repo.get_keyword("space", "derived3") is None

    # Rolling 7-day window: changes are allowed again after a week.
    later = NOW + timedelta(days=8)
    manager.add_keyword("space", "derived3", parent="seed", now=later)
    assert repo.get_keyword("space", "derived3") is not None


def test_every_keyword_change_is_versioned_in_config_changelog(repo):
    manager = KeywordManager(repo, now=NOW)
    manager.add_keyword("space", "seed", origin="seed")
    added = manager.add_keyword("space", "child", parent="seed")
    paused = manager.pause_keyword("space", "child")
    removed = manager.remove_keyword("space", "child")

    assert added.version == 1
    assert paused.version == 2
    assert removed.version == 3

    changes = [
        c
        for c in repo.list_config_changes(niche="space")
        if c.key == "keywords.space.child"
    ]
    assert {c.version for c in changes} == {1, 2, 3}
    assert all(c.niche == "space" for c in changes)
    assert all(c.changed_by == "keyword_manager" for c in changes)


def test_pause_and_retry_paused_keyword_after_30_days(repo):
    manager = KeywordManager(repo, max_weekly_changes=10, now=NOW)
    manager.add_keyword("space", "seed", origin="seed")
    manager.add_keyword("space", "child", parent="seed")

    paused = manager.pause_keyword("space", "child", now=NOW)
    assert paused.active is False
    assert paused.paused_until == NOW + timedelta(days=30)

    # Not yet due at 29 days.
    assert manager.retry_paused_keywords(now=NOW + timedelta(days=29)) == []
    assert repo.get_keyword("space", "child").active is False

    retried = manager.retry_paused_keywords(
        now=NOW + timedelta(days=31)
    )
    assert len(retried) == 1
    restored = repo.get_keyword("space", "child")
    assert restored.active is True
    assert restored.paused_until is None
    assert restored.version == paused.version + 1


def test_rollback_restores_previous_keyword_state(repo):
    manager = KeywordManager(repo, max_weekly_changes=10, now=NOW)
    manager.add_keyword("space", "seed", origin="seed")
    added = manager.add_keyword("space", "child", parent="seed")
    paused = manager.pause_keyword("space", "child", now=NOW)
    assert paused.active is False

    restored = manager.rollback_keyword_change("space", "child")
    assert restored is not None
    assert restored.active is True
    assert restored.paused_until is None
    assert restored.version == paused.version + 1

    changes = [
        c
        for c in repo.list_config_changes(niche="space")
        if c.key == "keywords.space.child"
    ]
    rollback_change = next(
        c for c in changes if c.version == restored.version
    )
    assert rollback_change.reason == f"rollback to version {paused.version}"
    assert rollback_change.version == restored.version

    # Rolling back the original addition removes the derived keyword.
    rolled_back_add = manager.rollback_keyword_change(
        "space", "child", version=added.version
    )
    assert rolled_back_add is None
    assert repo.get_keyword("space", "child") is None


def test_rollback_accepts_change_log_entry(repo):
    manager = KeywordManager(repo, max_weekly_changes=10, now=NOW)
    manager.add_keyword("space", "seed", origin="seed")
    manager.add_keyword("space", "child", parent="seed")
    paused = manager.pause_keyword("space", "child", now=NOW)
    pause_change = next(
        c
        for c in repo.list_config_changes(niche="space")
        if c.key == "keywords.space.child" and c.version == paused.version
    )

    restored = manager.rollback_keyword_change(pause_change)
    assert restored is not None
    assert restored.active is True
    assert restored.paused_until is None


def test_ensure_seed_keywords_is_idempotent(repo):
    manager = KeywordManager(repo, max_weekly_changes=1, now=NOW)
    seeds = manager.ensure_seed_keywords(
        "space", ["falling into a black hole", "rogue planet"]
    )
    assert [k.term for k in seeds] == [
        "falling into a black hole",
        "rogue planet",
    ]
    assert all(k.origin == "seed" and k.hop == 0 for k in seeds)

    again = manager.ensure_seed_keywords(
        "space", ["falling into a black hole", "rogue planet"]
    )
    assert [k.term for k in again] == [
        "falling into a black hole",
        "rogue planet",
    ]
    assert len(repo.list_keywords(niche="space")) == 2


def test_manager_accepts_raw_database_handle():
    db = mongomock.MongoClient()["youtube_radar_raw_db_test"]
    ensure_indexes(db)
    manager = KeywordManager(db, now=NOW)
    seed = manager.add_keyword("space", "seed", origin="seed")
    assert seed.term == "seed"
    assert Repository(db).get_keyword("space", "seed") is not None
