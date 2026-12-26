"""Phase 2 hard filters, channel tier rules, and re-upload suspicion labeling."""

from youtube_radar.filters.channel_rules import (
    ChannelRuleResult,
    ChannelTier,
    FilterConfig,
    classify_channel_tier,
    evaluate_channel_rules,
    is_new_channel,
    resolve_channel_age_days,
)
from youtube_radar.filters.hard import FilterDecision, apply_hard_filters
from youtube_radar.filters.reupload import (
    ReuploadCheck,
    ReuploadConfig,
    check_reupload_suspect,
)

__all__ = [
    "ChannelRuleResult",
    "ChannelTier",
    "FilterConfig",
    "FilterDecision",
    "ReuploadCheck",
    "ReuploadConfig",
    "apply_hard_filters",
    "check_reupload_suspect",
    "classify_channel_tier",
    "evaluate_channel_rules",
    "is_new_channel",
    "resolve_channel_age_days",
]
