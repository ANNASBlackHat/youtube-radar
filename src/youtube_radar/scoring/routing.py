"""Alert routing: news topics alert immediately, evergreen goes to digest.

Routing is intentionally simple and configurable: a video is routed to
``"immediate"`` when its title/description/topic/niche or an explicit signal
matches the configured news keywords/signals, otherwise it falls through to
``"daily_digest"``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any, Literal

from youtube_radar.scoring.models import ScoringConfig

IMMEDIATE: Literal["immediate"] = "immediate"
DAILY_DIGEST: Literal["daily_digest"] = "daily_digest"

AlertRoute = Literal["immediate", "daily_digest"]

_NON_WORD = re.compile(r"[^a-z0-9]+")


def _normalise_text(value: str) -> str:
    return _NON_WORD.sub(" ", value.lower()).strip()


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    normalised = _normalise_text(phrase)
    return re.compile(rf"(?<![a-z0-9]){re.escape(normalised)}(?![a-z0-9])")


def _matches_any(texts: Iterable[str], phrases: Iterable[str]) -> str | None:
    patterns = [
        (phrase, _phrase_pattern(phrase))
        for phrase in phrases
        if _normalise_text(phrase)
    ]
    if not patterns:
        return None
    for text in texts:
        haystack = _normalise_text(text)
        if not haystack:
            continue
        for phrase, pattern in patterns:
            if pattern.search(haystack):
                return phrase
    return None


def _collect_texts(
    subject: Any,
    *,
    title: str | None,
    description: str | None,
    topic: str | None,
    niche: str | None,
    keywords: Iterable[str] | None,
) -> list[str]:
    texts: list[str] = []

    def add(value: Any) -> None:
        if value is None:
            return
        if isinstance(value, str):
            if value.strip():
                texts.append(value)
            return
        if isinstance(value, Iterable) and not isinstance(value, (bytes, bytearray)):
            for item in value:
                add(item)
            return
        # Object like Video / NormalizedVideo / dict.
        if isinstance(value, dict):
            for key in ("title", "description", "topic", "niche", "reason"):
                add(value.get(key))
            return
        for attr in ("title", "description", "topic", "niche", "reason"):
            add(getattr(value, attr, None))

    add(subject)
    add(title)
    add(description)
    add(topic)
    add(niche)
    add(keywords)
    return texts


def classify_alert_route(
    subject: Any = None,
    *,
    title: str | None = None,
    description: str | None = None,
    topic: str | None = None,
    niche: str | None = None,
    keywords: Iterable[str] | None = None,
    signals: Iterable[str] | None = None,
    config: ScoringConfig | None = None,
) -> AlertRoute:
    """Return ``"immediate"`` for news topics, else ``"daily_digest"``.

    ``subject`` may be a string, a video-like object (``Video``,
    ``NormalizedVideo``, mapping), or an iterable of strings. ``signals`` are
    explicit metadata tokens (e.g. ``"nasa_news"``, ``"breaking"``) checked
    against the configured news signals and keywords.
    """

    cfg = config or ScoringConfig()
    texts = _collect_texts(
        subject,
        title=title,
        description=description,
        topic=topic,
        niche=niche,
        keywords=keywords,
    )

    phrase_pool = [*cfg.news_keywords, *cfg.news_signals]
    if _matches_any(texts, phrase_pool) is not None:
        return IMMEDIATE

    if signals:
        signal_texts: list[str] = []
        for signal in signals:
            if signal is None:
                continue
            signal_texts.append(str(signal))
        if _matches_any(signal_texts, phrase_pool) is not None:
            return IMMEDIATE

    return DAILY_DIGEST


__all__ = [
    "AlertRoute",
    "DAILY_DIGEST",
    "IMMEDIATE",
    "classify_alert_route",
]
