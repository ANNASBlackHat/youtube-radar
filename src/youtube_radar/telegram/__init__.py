"""Telegram alert formatting, callback handling, and bot process.

Phase 2 of YouTube Radar: formats alert/digest/warning messages, stores
callback context tokens in a backing store so every ``callback_data`` value
stays within Telegram's 64-byte limit, and runs a long-running polling bot.
"""

from __future__ import annotations

from .callbacks import (
    CALLBACK_ACTIONS,
    MAX_CALLBACK_DATA_BYTES,
    FeedbackStore,
    InMemoryFeedbackStore,
    MongoFeedbackStore,
    build_alert_keyboard,
    handle_callback_data,
)
from .formatter import (
    AlertPayload,
    format_alert_message,
    format_daily_digest,
    format_silent_warning,
    format_weekly_near_miss,
)

__all__ = [
    "CALLBACK_ACTIONS",
    "MAX_CALLBACK_DATA_BYTES",
    "AlertPayload",
    "FeedbackStore",
    "InMemoryFeedbackStore",
    "MongoFeedbackStore",
    "build_alert_keyboard",
    "format_alert_message",
    "format_daily_digest",
    "format_silent_warning",
    "format_weekly_near_miss",
    "handle_callback_data",
]
