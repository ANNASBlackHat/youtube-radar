"""Channel lifecycle management and watched-channel polling."""

from .lifecycle import (
    DEFAULT_FAVORITE_INTERVAL_HOURS,
    DEFAULT_WATCHED_INTERVAL_HOURS,
    USEFUL_VIDEOS_TO_WATCH,
    mark_channel_checked,
    record_useful_video,
    select_channels_for_poll,
    set_channel_blocked,
    set_channel_favorite,
)
from .watcher import (
    DEFAULT_PER_CHANNEL_LIMIT,
    ChannelPollResult,
    poll_watched_channels,
)

__all__ = [
    "ChannelPollResult",
    "DEFAULT_FAVORITE_INTERVAL_HOURS",
    "DEFAULT_PER_CHANNEL_LIMIT",
    "DEFAULT_WATCHED_INTERVAL_HOURS",
    "USEFUL_VIDEOS_TO_WATCH",
    "mark_channel_checked",
    "poll_watched_channels",
    "record_useful_video",
    "select_channels_for_poll",
    "set_channel_blocked",
    "set_channel_favorite",
]
