"""Thompson-sampling keyword bandit (one bandit per niche).

The spec keeps the algorithm deliberately simple::

    def pick(keywords, n):
        return sorted(keywords,
            key=lambda k: random.betavariate(k.wins + 1, k.losses + 1),
            reverse=True)[:n]

    def update(k, reward, decay=0.98):
        k.wins = k.wins * decay + reward
        k.losses = k.losses * decay + (1 - reward)

On top of that, :func:`pick_keywords` reserves a small share of the picks for
new / ``explore`` keywords and skips inactive or currently paused keywords.
All randomness goes through an injectable ``rng`` (a
:class:`random.Random` instance, or an integer seed) so tests are fully
deterministic.
"""

from __future__ import annotations

import math
import random
from datetime import datetime
from typing import Any, Iterable, Mapping, Optional

from youtube_radar.db.models import Keyword, ensure_utc, utcnow

DEFAULT_DECAY = 0.98
DEFAULT_EXPLORATION_SHARE = 0.1

__all__ = [
    "DEFAULT_DECAY",
    "DEFAULT_EXPLORATION_SHARE",
    "is_exploration_keyword",
    "pick_keywords",
    "thompson_score",
    "update_keyword_stats",
]


# ---------------------------------------------------------------------------
# Small helpers that work with Keyword models, dicts or duck-typed objects.
# ---------------------------------------------------------------------------


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _term_of(keyword: Any) -> str:
    term = _field(keyword, "term", None)
    if term is None:
        term = _field(keyword, "keyword", "")
    return str(term or "")


def _counter(keyword: Any, name: str) -> float:
    value = _field(keyword, name, None)
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _resolve_rng(rng: Any) -> Any:
    """Return an object exposing ``betavariate``."""

    if rng is None:
        return random
    if isinstance(rng, (int, float)):
        return random.Random(rng)
    return rng


def is_exploration_keyword(keyword: Any) -> bool:
    """Whether a keyword belongs to the exploration budget.

    A keyword is an exploration candidate when it is explicitly ``explore``,
    was proposed by the LLM layer (``origin="llm"``), or has never been
    scored / used yet (new keyword).
    """

    kind = str(_field(keyword, "kind", "") or "").lower()
    origin = str(_field(keyword, "origin", "") or "").lower()
    if kind == "explore":
        return True
    if origin == "llm":
        return True

    wins = _field(keyword, "wins", None)
    losses = _field(keyword, "losses", None)
    wins_zero = wins is None or float(wins) == 0.0
    losses_zero = losses is None or float(losses) == 0.0
    if wins_zero and losses_zero:
        return True
    if _field(keyword, "last_used_at", None) is None and wins_zero:
        return True
    return False


def _is_eligible(keyword: Any, now: datetime) -> bool:
    active = _field(keyword, "active", True)
    if active is False:
        return False
    paused_until = ensure_utc(_field(keyword, "paused_until", None))
    if paused_until is not None and paused_until > now:
        return False
    return True


def thompson_score(keyword: Any, *, rng: Any = None) -> float:
    """Sample one Beta draw for a keyword."""

    sampler = _resolve_rng(rng)
    wins = _counter(keyword, "wins")
    losses = _counter(keyword, "losses")
    return float(sampler.betavariate(wins + 1.0, losses + 1.0))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def pick_keywords(
    keywords: Iterable[Any],
    n: int,
    rng: Any = None,
    exploration_share: float = DEFAULT_EXPLORATION_SHARE,
    *,
    now: Optional[datetime] = None,
) -> list[Any]:
    """Pick up to ``n`` keywords using Thompson sampling.

    Parameters
    ----------
    keywords:
        Iterable of :class:`~youtube_radar.db.models.Keyword` (or dicts /
        duck-typed objects with ``wins`` / ``losses``).
    n:
        Maximum number of keywords to return.
    rng:
        Injectable randomness source: a :class:`random.Random` instance, an
        integer seed, or ``None`` to use the module-level :mod:`random`.
    exploration_share:
        Fraction of the requested slots reserved for new / ``explore``
        keywords.  When positive and exploration candidates exist, at least
        one slot is reserved (capped by ``n`` and candidate count).  Pass
        ``0`` to disable exploration.
    now:
        Clock used to decide whether a paused keyword is due for retry.
    """

    if not isinstance(n, int):
        n = int(n)
    if n <= 0:
        return []

    current = ensure_utc(now) or utcnow()
    items = list(keywords)
    eligible = [k for k in items if _is_eligible(k, current)]
    if not eligible:
        return []
    n = min(n, len(eligible))

    sampler = _resolve_rng(rng)
    scored: list[tuple[int, float, Any]] = []
    for index, keyword in enumerate(eligible):
        score = thompson_score(keyword, rng=sampler)
        scored.append((index, score, keyword))

    def sort_key(entry: tuple[int, float, Any]) -> tuple[float, str, int]:
        index, score, keyword = entry
        return (-score, _term_of(keyword), index)

    selected_entries: list[tuple[int, float, Any]] = []
    selected_ids: set[int] = set()

    explore_entries = [
        entry for entry in scored if is_exploration_keyword(entry[2])
    ]
    if (
        exploration_share is not None
        and float(exploration_share) > 0.0
        and explore_entries
    ):
        slots = max(1, int(round(n * float(exploration_share))))
        slots = min(slots, n, len(explore_entries))
        for entry in sorted(explore_entries, key=sort_key)[:slots]:
            selected_entries.append(entry)
            selected_ids.add(entry[0])

    remaining = n - len(selected_entries)
    if remaining > 0:
        pool = [entry for entry in scored if entry[0] not in selected_ids]
        selected_entries.extend(sorted(pool, key=sort_key)[:remaining])

    # Keep the spec's descending-sample order in the returned list.
    selected_entries.sort(key=sort_key)
    return [keyword for _, _, keyword in selected_entries]


def update_keyword_stats(
    keyword: Any,
    reward: float,
    decay: float = DEFAULT_DECAY,
    *,
    now: Optional[datetime] = None,
) -> Any:
    """Apply one bandit reward update in place and return the keyword.

    ``wins = wins * decay + reward`` and
    ``losses = losses * decay + (1 - reward)``.  ``None`` counters are
    treated as zero, matching the storage layer's "missing is null" policy.
    """

    reward_value = float(reward)
    decay_value = float(decay)
    if not math.isfinite(reward_value) or not 0.0 <= reward_value <= 1.0:
        raise ValueError("reward must be between 0 and 1")
    if not math.isfinite(decay_value) or not 0.0 < decay_value <= 1.0:
        raise ValueError("decay must be in (0, 1]")

    wins = _counter(keyword, "wins") * decay_value + reward_value
    losses = _counter(keyword, "losses") * decay_value + (1.0 - reward_value)
    timestamp = ensure_utc(now) or utcnow()

    if isinstance(keyword, Mapping):
        keyword["wins"] = wins
        keyword["losses"] = losses
        keyword["updated_at"] = timestamp
        return keyword

    keyword.wins = wins
    keyword.losses = losses
    try:
        keyword.updated_at = timestamp
    except Exception:
        # Duck-typed objects without updated_at still get the counters.
        pass
    return keyword
