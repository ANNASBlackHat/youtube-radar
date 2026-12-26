"""Phase 5 rising-topic alert detection and Telegram formatting."""

from youtube_radar.topics.detector import TopicAlert, detect_rising_topics
from youtube_radar.topics.formatter import format_topic_alert_message

__all__ = [
    "TopicAlert",
    "detect_rising_topics",
    "format_topic_alert_message",
]
