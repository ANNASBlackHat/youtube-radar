"""Delayed (48h) reward evaluation for keyword search runs.

Reward rules from the spec, taken from a search run's best video after about
48 hours:

* ``👍`` (``like``) or ``I made this`` (``made``) -> ``1.0``
* passed filters with no feedback -> ``0.3``
* ``👎`` (``dislike``) or nothing passed -> ``0.0``
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping, Optional

from youtube_radar.db.models import Keyword, ensure_utc, utcnow
from youtube_radar.db.repositories import Repository

from .bandit import DEFAULT_DECAY, update_keyword_stats

REWARD_LIKE_OR_MADE = 1.0
REWARD_PASSED_NO_FEEDBACK = 0.3
REWARD_DISLIKE_OR_NOTHING = 0.0
DEFAULT_DELAY_HOURS = 48.0

_ACTION_ALIASES = {
    "like": "like",
    "liked": "like",
    "thumbs_up": "like",
    "thumbsup": "like",
    "thumbs up": "like",
    "👍": "like",
    "made": "made",
    "made_this": "made",
    "made this": "made",
    "i made this": "made",
    "i_made_this": "made",
    "i-made-this": "made",
    "🛠": "made",
    "🛠️": "made",
    "dislike": "dislike",
    "disliked": "dislike",
    "thumbs_down": "dislike",
    "thumbsdown": "dislike",
    "thumbs down": "dislike",
    "👎": "dislike",
}

__all__ = [
    "DEFAULT_DELAY_HOURS",
    "REWARD_DISLIKE_OR_NOTHING",
    "REWARD_LIKE_OR_MADE",
    "REWARD_PASSED_NO_FEEDBACK",
    "RewardOutcome",
    "compute_search_run_reward",
    "evaluate_pending_rewards",
    "normalize_feedback_action",
]


# ---------------------------------------------------------------------------
# Generic attribute / mapping access
# ---------------------------------------------------------------------------


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _first_field(obj: Any, names: Iterable[str], default: Any = None) -> Any:
    for name in names:
        value = _field(obj, name, None)
        if value is not None:
            return value
    return default


def normalize_feedback_action(action: Any) -> Optional[str]:
    """Map a button action / emoji / free-form label to like|made|dislike."""

    if action is None:
        return None
    text = str(action).strip().lower()
    if not text:
        return None
    return _ACTION_ALIASES.get(text)


# ---------------------------------------------------------------------------
# Feedback normalisation
# ---------------------------------------------------------------------------


def _feedback_entries(feedback: Any) -> tuple[dict[str, str], Optional[str]]:
    """Return ``(video_id -> action, default_action)`` for feedback input."""

    by_video: dict[str, str] = {}
    default_action: Optional[str] = None
    if feedback is None:
        return by_video, default_action

    # A plain action string/emoji applies to the whole run (single-video run).
    if isinstance(feedback, str):
        action = normalize_feedback_action(feedback)
        if action is not None:
            default_action = action
        return by_video, default_action

    if isinstance(feedback, Mapping):
        # A single feedback record, e.g. {"video_id": "v1", "action": "like"}.
        if "action" in feedback or "feedback" in feedback or "reaction" in feedback:
            video_id = _first_field(feedback, ("video_id", "video", "id"))
            action = normalize_feedback_action(
                _first_field(feedback, ("action", "feedback", "reaction"))
            )
            if action is not None:
                if video_id is not None:
                    by_video[str(video_id)] = action
                else:
                    default_action = action
            return by_video, default_action

        # Otherwise treat as {video_id: action} (or {video_id: [records]}).
        for video_id, value in feedback.items():
            if isinstance(value, Mapping) or hasattr(value, "action"):
                action = normalize_feedback_action(
                    _first_field(value, ("action", "feedback", "reaction"))
                )
            elif isinstance(value, (list, tuple)):
                action = None
                for item in value:
                    candidate = normalize_feedback_action(
                        _first_field(item, ("action", "feedback", "reaction"), item)
                    )
                    if candidate is not None:
                        action = candidate
            else:
                action = normalize_feedback_action(value)
            if action is not None:
                by_video[str(video_id)] = action
        return by_video, default_action

    # Iterable of feedback records or (video_id, action) pairs.
    if isinstance(feedback, Iterable):
        for item in feedback:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                video_id, raw_action = item
                action = normalize_feedback_action(raw_action)
                if action is not None:
                    by_video[str(video_id)] = action
                continue
            video_id = _first_field(item, ("video_id", "video", "id"))
            action = normalize_feedback_action(
                _first_field(item, ("action", "feedback", "reaction"))
            )
            if action is None:
                continue
            if video_id is None:
                default_action = action
            else:
                by_video[str(video_id)] = action
    return by_video, default_action


def _video_feedback(
    video: Any,
    by_video: Mapping[str, str],
    default_action: Optional[str],
) -> Optional[str]:
    # Feedback embedded on the video itself wins over an external map.
    own = _first_field(
        video,
        ("feedback_action", "feedback", "reaction", "action"),
        None,
    )
    own_action = normalize_feedback_action(own)
    if own_action is not None:
        return own_action
    video_id = _first_field(video, ("video_id", "id"))
    if video_id is not None and str(video_id) in by_video:
        return by_video[str(video_id)]
    return default_action


# ---------------------------------------------------------------------------
# Reward computation
# ---------------------------------------------------------------------------


def _video_passed(video: Any) -> bool:
    explicit = _first_field(
        video, ("passed", "passed_filters", "passes_filters"), None
    )
    if explicit is not None:
        return bool(explicit)

    status = _field(video, "status", None)
    if status is None:
        return True
    text = str(status).strip().lower()
    if text in {"rejected", "failed", "blocked", "dropped"}:
        return False
    if text in {"alerted", "tracking", "passed", "kept", "digest"}:
        return True
    # Unknown non-rejected statuses are treated as passed.
    return True


def _single_video_reward(
    video: Any,
    by_video: Mapping[str, str],
    default_action: Optional[str],
) -> float:
    action = _video_feedback(video, by_video, default_action)
    if action in ("like", "made"):
        return REWARD_LIKE_OR_MADE
    if action == "dislike":
        return REWARD_DISLIKE_OR_NOTHING
    if _video_passed(video):
        return REWARD_PASSED_NO_FEEDBACK
    return REWARD_DISLIKE_OR_NOTHING


def _extract_videos(value: Any) -> tuple[list[Any], Optional[str]]:
    """Normalise a run / video list / single video into ``(videos, run_feedback)``."""

    if value is None:
        return [], None
    if isinstance(value, Mapping):
        if "videos" in value or "results" in value or "items" in value:
            videos = _first_field(value, ("videos", "results", "items"), []) or []
            run_feedback = _first_field(value, ("feedback", "reactions"), None)
            return list(videos), run_feedback
        # A single video mapping.
        return [value], _first_field(value, ("feedback", "reaction"), None)
    if isinstance(value, (str, bytes)):
        return [], None
    # Pydantic models (Video, etc.) implement __iter__, so check for video
    # shape / model_dump before falling back to generic iterables.
    if hasattr(value, "video_id") or hasattr(value, "model_dump"):
        return [value], _first_field(value, ("feedback", "reaction"), None)
    if isinstance(value, (list, tuple, set, frozenset)):
        return list(value), None
    if isinstance(value, Iterable):
        return list(value), None
    # A single duck-typed video object.
    return [value], _first_field(value, ("feedback", "reaction"), None)


def compute_search_run_reward(
    videos: Any = None,
    feedback: Any = None,
    *,
    run: Any = None,
    video: Any = None,
    now: Optional[datetime] = None,
    delay_hours: float = DEFAULT_DELAY_HOURS,
    require_ready: bool = False,
) -> float:
    """Compute the reward for one search run from its best video.

    ``videos`` may be a list of videos, a single video, or a run mapping with
    a ``videos`` list (and optional ``feedback``).  ``feedback`` can be a
    plain action (``like``/``made``/``dislike``), a ``{video_id: action}``
    mapping, or an iterable of feedback records.
    """

    del now, delay_hours, require_ready  # timing is enforced by evaluate_pending_rewards
    source = run if run is not None else (video if video is not None else videos)
    video_items, run_feedback = _extract_videos(source)
    if not video_items:
        return REWARD_DISLIKE_OR_NOTHING

    merged_feedback = feedback if feedback is not None else run_feedback
    by_video, default_action = _feedback_entries(merged_feedback)
    # Also merge feedback embedded in a run mapping when both are supplied.
    if feedback is not None and run_feedback is not None:
        extra_by_video, extra_default = _feedback_entries(run_feedback)
        extra_by_video.update(by_video)
        by_video = extra_by_video
        if default_action is None:
            default_action = extra_default

    rewards = [
        _single_video_reward(item, by_video, default_action)
        for item in video_items
    ]
    return max(rewards) if rewards else REWARD_DISLIKE_OR_NOTHING


# ---------------------------------------------------------------------------
# Pending reward evaluation
# ---------------------------------------------------------------------------


@dataclass
class RewardOutcome:
    """Result of evaluating one pending search run."""

    run: Any
    niche: Optional[str]
    term: Optional[str]
    reward: float
    keyword: Any = None
    keyword_updated: bool = False
    evaluated_at: Optional[datetime] = None

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


def _run_time(run: Any) -> Optional[datetime]:
    value = _first_field(
        run,
        (
            "created_at",
            "ran_at",
            "searched_at",
            "started_at",
            "timestamp",
            "at",
            "run_at",
        ),
        None,
    )
    return ensure_utc(value)


def _run_term(run: Any) -> Optional[str]:
    value = _first_field(run, ("term", "keyword_term", "keyword"), None)
    if value is not None and not isinstance(value, str):
        value = _field(value, "term", None)
    return str(value) if value is not None else None


def _run_niche(run: Any) -> Optional[str]:
    value = _field(run, "niche", None)
    return str(value) if value is not None else None


def _run_evaluated(run: Any) -> bool:
    if isinstance(run, Mapping):
        for key in ("reward_evaluated", "evaluated", "rewarded"):
            if run.get(key):
                return True
        if run.get("evaluated_at") is not None:
            return True
        return False
    for name in ("reward_evaluated", "evaluated", "rewarded"):
        if getattr(run, name, False):
            return True
    return getattr(run, "evaluated_at", None) is not None


def _mark_run_evaluated(
    run: Any, reward: float, now: datetime
) -> None:
    if isinstance(run, Mapping):
        try:
            run["reward"] = reward
            run["reward_evaluated"] = True
            run["evaluated_at"] = now
        except Exception:
            pass
        return
    for name, value in (
        ("reward", reward),
        ("reward_evaluated", True),
        ("evaluated_at", now),
    ):
        try:
            setattr(run, name, value)
        except Exception:
            pass


def _run_videos(run: Any, repo: Any = None) -> list[Any]:
    videos = _first_field(run, ("videos", "results", "items"), None)
    if videos is not None:
        items = list(videos)
        if (
            items
            and repo is not None
            and callable(getattr(repo, "get_video", None))
            and all(isinstance(item, str) for item in items)
        ):
            loaded = []
            for video_id in items:
                video = repo.get_video(video_id)
                if video is not None:
                    loaded.append(video)
            return loaded
        return items
    video_ids = _first_field(run, ("video_ids",), None)
    if video_ids and repo is not None and callable(
        getattr(repo, "get_video", None)
    ):
        loaded = []
        for video_id in video_ids:
            video = repo.get_video(str(video_id))
            if video is not None:
                loaded.append(video)
        return loaded
    return []


def _feedback_from_repo(repo: Any) -> Any:
    """Best-effort load of feedback records from a MongoDB-backed repo."""

    db = getattr(repo, "db", None)
    if db is None:
        db = getattr(repo, "_db", None)
    if db is None:
        return None
    try:
        docs = list(db["feedback"].find({}))
    except Exception:
        return None
    return docs


def _looks_like_repository(value: Any) -> bool:
    if isinstance(value, Repository):
        return True
    if hasattr(value, "db_name") or hasattr(value, "list_collection_names"):
        return False
    return callable(getattr(value, "list_keywords", None)) or callable(
        getattr(value, "list_videos", None)
    )


def _as_repository(value: Any) -> Any:
    if isinstance(value, Repository):
        return value
    if hasattr(value, "db_name") or hasattr(value, "list_collection_names"):
        return Repository(value)
    return value


def _runs_from_repo(
    repo: Any,
    *,
    niche: Optional[str],
    now: datetime,
    delay_hours: float,
) -> list[dict[str, Any]]:
    db = getattr(repo, "db", None)
    if db is not None:
        try:
            docs = list(db["search_runs"].find({}))
        except Exception:
            docs = []
        if docs:
            if niche is not None:
                docs = [doc for doc in docs if doc.get("niche") == niche]
            return docs

    if not hasattr(repo, "list_videos"):
        return []

    cutoff = now - timedelta(hours=float(delay_hours))
    videos = repo.list_videos(niche=niche)
    grouped: dict[tuple[Optional[str], str], dict[str, Any]] = {}
    for video in videos:
        if _field(video, "reward_evaluated", False):
            continue
        term = _field(video, "finding_keyword", None)
        if not term:
            continue
        group_niche = _field(video, "niche", None) or niche
        key = (group_niche, str(term))
        run = grouped.setdefault(
            key,
            {
                "niche": group_niche,
                "keyword": str(term),
                "videos": [],
                "created_at": None,
            },
        )
        run["videos"].append(video)
        stamp = ensure_utc(
            _first_field(video, ("first_seen_at", "published_at", "created_at"))
        )
        if stamp is not None and (
            run["created_at"] is None or stamp < run["created_at"]
        ):
            run["created_at"] = stamp

    eligible = []
    for run in grouped.values():
        created = run.get("created_at")
        if created is not None and created > cutoff:
            continue
        eligible.append(run)
    return eligible


def evaluate_pending_rewards(
    runs_or_repo: Any,
    *,
    now: Optional[datetime] = None,
    delay_hours: float = DEFAULT_DELAY_HOURS,
    decay: float = DEFAULT_DECAY,
    feedback: Any = None,
    keywords: Optional[Iterable[Keyword]] = None,
    keyword_repo: Any = None,
    repo: Any = None,
    niche: Optional[str] = None,
    mark_evaluated: bool = True,
) -> list[RewardOutcome]:
    """Evaluate search runs that are at least ``delay_hours`` old.

    ``runs_or_repo`` can be an iterable of run mappings / objects (each with
    ``keyword``/``term``, ``niche``, ``created_at`` and ``videos``), or a
    repository / database handle.  For a repository, pending runs are loaded
    from a ``search_runs`` collection when present, otherwise grouped from
    older videos by ``finding_keyword``.

    Rewards update keyword bandit counters through ``keyword_repo`` (anything
    exposing ``record_keyword_result``) or an in-memory ``keywords`` list.
    Returns one :class:`RewardOutcome` per evaluated run.
    """

    current = ensure_utc(now) or utcnow()
    cutoff = current - timedelta(hours=float(delay_hours))

    if keyword_repo is None:
        keyword_repo = repo
    repo = keyword_repo
    source = runs_or_repo

    looks_like_repo = _looks_like_repository(source) or (
        hasattr(source, "db_name") or hasattr(source, "list_collection_names")
    )
    if looks_like_repo:
        source_repo = _as_repository(source)
        if repo is None:
            repo = source_repo
        runs = _runs_from_repo(
            source_repo, niche=niche, now=current, delay_hours=delay_hours
        )
    else:
        if source is None:
            runs = []
        elif isinstance(source, Mapping):
            runs = [source]
        else:
            runs = list(source)

    if feedback is None:
        feedback = _feedback_from_repo(repo) if repo is not None else None
        if feedback is None:
            feedback = _feedback_from_repo(source) if looks_like_repo else None

    keyword_list = list(keywords) if keywords is not None else None
    outcomes: list[RewardOutcome] = []

    for run in runs:
        if _run_evaluated(run):
            continue

        run_time = _run_time(run)
        if run_time is not None and run_time > cutoff:
            continue

        run_niche = _run_niche(run) or niche
        term = _run_term(run)
        run_videos = _run_videos(run, repo if hasattr(repo, "get_video") else None)

        run_feedback = _first_field(run, ("feedback", "reactions"), None)
        if run_feedback is None:
            reward = compute_search_run_reward(run_videos, feedback=feedback)
        else:
            # Merge global feedback (video-id map) with run-level feedback.
            by_video, default_action = _feedback_entries(feedback)
            run_by_video, run_default = _feedback_entries(run_feedback)
            by_video.update(run_by_video)
            merged: list[dict[str, Any]] = [
                {"video_id": vid, "action": act}
                for vid, act in by_video.items()
            ]
            fallback = run_default or default_action
            if fallback:
                merged.append({"action": fallback})
            reward = compute_search_run_reward(run_videos, feedback=merged)

        updated_keyword: Any = None
        keyword_updated = False

        if repo is not None and hasattr(repo, "record_keyword_result"):
            if run_niche is not None and term is not None:
                updated_keyword = repo.record_keyword_result(
                    run_niche, term, reward, decay=decay
                )
                keyword_updated = updated_keyword is not None
        elif keyword_list is not None and run_niche is not None and term is not None:
            for keyword in keyword_list:
                if (
                    _field(keyword, "niche") == run_niche
                    and _field(keyword, "term") == term
                ):
                    updated_keyword = update_keyword_stats(
                        keyword, reward, decay=decay, now=current
                    )
                    keyword_updated = True
                    break

        if mark_evaluated:
            _mark_run_evaluated(run, reward, current)
            # Mark grouped videos too so repository-derived runs are not
            # evaluated a second time.
            db = getattr(repo, "db", None)
            if db is not None and run_videos:
                ids = [
                    vid
                    for vid in (
                        _field(v, "video_id", None) for v in run_videos
                    )
                    if vid is not None
                ]
                if ids:
                    try:
                        db["videos"].update_many(
                            {"video_id": {"$in": ids}},
                            {"$set": {"reward_evaluated": True}},
                        )
                    except Exception:
                        pass

        outcomes.append(
            RewardOutcome(
                run=run,
                niche=run_niche,
                term=term,
                reward=reward,
                keyword=updated_keyword,
                keyword_updated=keyword_updated,
                evaluated_at=current,
            )
        )

    return outcomes
