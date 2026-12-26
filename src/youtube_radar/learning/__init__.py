"""Phase 3 learning layer: Thompson bandit, delayed rewards, keyword lifecycle."""

from youtube_radar.learning.bandit import (
    DEFAULT_DECAY,
    DEFAULT_EXPLORATION_SHARE,
    is_exploration_keyword,
    pick_keywords,
    thompson_score,
    update_keyword_stats,
)
from youtube_radar.learning.keywords import (
    DEFAULT_MAX_HOPS,
    DEFAULT_MAX_WEEKLY_CHANGES,
    DEFAULT_RETRY_AFTER_DAYS,
    HopLimitError,
    KeywordManager,
    SeedProtectionError,
    WeeklyChangeLimitError,
)
from youtube_radar.learning.rewards import (
    DEFAULT_DELAY_HOURS,
    REWARD_DISLIKE_OR_NOTHING,
    REWARD_LIKE_OR_MADE,
    REWARD_PASSED_NO_FEEDBACK,
    RewardOutcome,
    compute_search_run_reward,
    evaluate_pending_rewards,
    normalize_feedback_action,
)

__all__ = [
    "DEFAULT_DECAY",
    "DEFAULT_DELAY_HOURS",
    "DEFAULT_EXPLORATION_SHARE",
    "DEFAULT_MAX_HOPS",
    "DEFAULT_MAX_WEEKLY_CHANGES",
    "DEFAULT_RETRY_AFTER_DAYS",
    "HopLimitError",
    "KeywordManager",
    "REWARD_DISLIKE_OR_NOTHING",
    "REWARD_LIKE_OR_MADE",
    "REWARD_PASSED_NO_FEEDBACK",
    "RewardOutcome",
    "SeedProtectionError",
    "WeeklyChangeLimitError",
    "compute_search_run_reward",
    "evaluate_pending_rewards",
    "is_exploration_keyword",
    "normalize_feedback_action",
    "pick_keywords",
    "thompson_score",
    "update_keyword_stats",
]
