"""DB-backed inline-keyboard callbacks for Telegram alerts.

Telegram limits ``callback_data`` to **64 bytes UTF-8**, so the full
context (video id, channel id, niche, action) cannot ride along in the
button payload.  Instead:

1. When an alert is sent, each button action stores its context under a
   compact random token in a :class:`FeedbackStore` and the button's
   ``callback_data`` is just ``yr:<action>:<token>`` (always <= 64 bytes).
2. When Telegram echoes the callback back, :func:`handle_callback_data`
   resolves the token, applies the action to the store
   (:meth:`FeedbackStore.record_feedback` /
   :meth:`FeedbackStore.set_channel_status`), and returns a
   human-readable confirmation.

Store backends
--------------
* :class:`InMemoryFeedbackStore` -- for tests / single-process runs.
* :class:`MongoFeedbackStore` -- tokens and feedback in MongoDB
  (collections ``callback_tokens``, ``feedback`` and ``channels``),
  takes a ``pymongo`` ``Database``.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Protocol

from .formatter import AlertPayload

__all__ = [
    "CALLBACK_ACTIONS",
    "MAX_CALLBACK_DATA_BYTES",
    "CallbackTokenContext",
    "FeedbackStore",
    "InMemoryFeedbackStore",
    "MongoFeedbackStore",
    "build_alert_keyboard",
    "format_callback_data",
    "handle_callback_data",
    "parse_callback_data",
]

#: Telegram's hard cap on ``callback_data`` size, in bytes (UTF-8).
MAX_CALLBACK_DATA_BYTES = 64

#: Actions supported by the alert keyboard, in display order.
CALLBACK_ACTIONS: tuple[str, ...] = ("like", "dislike", "made", "fav_ch", "blk_ch")

#: Channel statuses the channel-level actions map to.
_CHANNEL_STATUS_BY_ACTION: dict[str, Literal["favorite", "blocked"]] = {
    "fav_ch": "favorite",
    "blk_ch": "blocked",
}

TokenAction = Literal["like", "dislike", "made", "fav_ch", "blk_ch"]


def format_callback_data(action: str, token: str) -> str:
    """Build the compact ``callback_data`` for one button.

    Raises :class:`ValueError` if the result would exceed the 64-byte cap.
    """

    if action not in CALLBACK_ACTIONS:
        raise ValueError(f"unknown action: {action!r}; expected one of {CALLBACK_ACTIONS}")
    data = f"yr:{action}:{token}"
    if len(data.encode("utf-8")) > MAX_CALLBACK_DATA_BYTES:
        raise ValueError(
            f"callback_data would be {len(data.encode('utf-8'))} bytes > {MAX_CALLBACK_DATA_BYTES}"
        )
    return data


def parse_callback_data(data: Optional[str]) -> Optional[tuple[str, str]]:
    """Parse ``callback_data`` into ``(action, token)`` or ``None``."""

    if not data:
        return None
    parts = data.split(":")
    if len(parts) != 3 or parts[0] != "yr":
        return None
    if parts[1] not in CALLBACK_ACTIONS or not parts[2]:
        return None
    return parts[1], parts[2]


def _make_token() -> str:
    """URL-safe, URL-safe-safe: 16 hex chars from a 64-bit random value.

    Fits inside the 64-byte budget with room to spare (``yr:`` + 6 +
    ``:`` + 16 = 25 bytes max for the current action names).
    """

    return secrets.token_hex(8)


# --------------------------------------------------------------------- #
# token context + stores
# --------------------------------------------------------------------- #


@dataclass
class CallbackTokenContext:
    """The full context hidden behind a compact button token."""

    video_id: str
    channel_id: Optional[str] = None
    niche: Optional[str] = None
    action: Optional[str] = None
    created_at: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)


class FeedbackStore(Protocol):
    """Protocol for callback-token storage and feedback recording.

    Implementations must be safe for concurrent use within a single
    process; cross-process safety comes from the backing store.
    """

    def issue_token(
        self,
        *,
        video_id: str,
        channel_id: Optional[str] = None,
        niche: Optional[str] = None,
        action: Optional[str] = None,
    ) -> str:
        """Store the context and return a compact token for it."""
        ...

    def resolve_token(self, token: str) -> Optional[CallbackTokenContext]:
        """Return the stored context for ``token`` (or ``None``)."""
        ...

    def record_feedback(
        self, *, video_id: str, action: str, user: Optional[str] = None,
        chat_id: Optional[str] = None, context: Optional[CallbackTokenContext] = None,
    ) -> None:
        """Record a like/dislike/made reaction for a video."""
        ...

    def set_channel_status(
        self,
        *,
        channel_id: str,
        status: Literal["favorite", "blocked"],
        user: Optional[str] = None,
        chat_id: Optional[str] = None,
        context: Optional[CallbackTokenContext] = None,
    ) -> None:
        """Mark a channel as ``favorite`` or ``blocked``."""
        ...


class InMemoryFeedbackStore:
    """Dict-backed implementation for tests and single-process use."""

    def __init__(self) -> None:
        self._tokens: dict[str, CallbackTokenContext] = {}
        self._feedback: list[dict[str, Any]] = []
        self._channel_statuses: dict[str, str] = {}

    # -- token management ------------------------------------------- #

    def issue_token(
        self,
        *,
        video_id: str,
        channel_id: Optional[str] = None,
        niche: Optional[str] = None,
        action: Optional[str] = None,
    ) -> str:
        token = _make_token()
        self._tokens[token] = CallbackTokenContext(
            video_id=video_id,
            channel_id=channel_id,
            niche=niche,
            action=action,
        )
        return token

    def resolve_token(self, token: str) -> Optional[CallbackTokenContext]:
        return self._tokens.get(token)

    # -- feedback ------------------------------------------------------ #

    def record_feedback(
        self,
        *,
        video_id: str,
        action: str,
        user: Optional[str] = None,
        chat_id: Optional[str] = None,
        context: Optional[CallbackTokenContext] = None,
    ) -> None:
        self._feedback.append(
            {
                "video_id": video_id,
                "channel_id": (context.channel_id if context else None),
                "niche": (context.niche if context else None),
                "action": action,
                "user": user,
                "chat_id": chat_id,
            }
        )

    def set_channel_status(
        self,
        *,
        channel_id: str,
        status: Literal["favorite", "blocked"],
        user: Optional[str] = None,
        chat_id: Optional[str] = None,
        context: Optional[CallbackTokenContext] = None,
    ) -> None:
        self._channel_statuses[channel_id] = status

    # -- inspection helpers (tests) ------------------------------------ #

    @property
    def feedback_records(self) -> list[dict[str, Any]]:
        return list(self._feedback)

    @property
    def channel_statuses(self) -> dict[str, str]:
        return dict(self._channel_statuses)


class MongoFeedbackStore:
    """MongoDB-backed token + feedback store.

    Collections:
      * ``callback_tokens`` -- one doc per issued token,
      * ``feedback`` -- appended user reactions,
      * ``channels`` -- upserted ``status`` for favourite/block actions.
    """

    TOKENS = "callback_tokens"
    FEEDBACK = "feedback"
    CHANNELS = "channels"

    def __init__(self, db: Any) -> None:
        self._db = db

    # -- token management -------------------------------------------- #

    def issue_token(
        self,
        *,
        video_id: str,
        channel_id: Optional[str] = None,
        niche: Optional[str] = None,
        action: Optional[str] = None,
    ) -> str:
        token = _make_token()
        self._db[self.TOKENS].insert_one(
            {
                "token": token,
                "video_id": video_id,
                "channel_id": channel_id,
                "niche": niche,
                "action": action,
            }
        )
        return token

    def resolve_token(self, token: str) -> Optional[CallbackTokenContext]:
        doc = self._db[self.TOKENS].find_one({"token": token})
        if doc is None:
            return None
        return CallbackTokenContext(
            video_id=doc.get("video_id", ""),
            channel_id=doc.get("channel_id"),
            niche=doc.get("niche"),
            action=doc.get("action"),
        )

    # -- feedback ------------------------------------------------------ #

    def record_feedback(
        self,
        *,
        video_id: str,
        action: str,
        user: Optional[str] = None,
        chat_id: Optional[str] = None,
        context: Optional[CallbackTokenContext] = None,
    ) -> None:
        self._db[self.FEEDBACK].insert_one(
            {
                "video_id": video_id,
                "channel_id": context.channel_id if context else None,
                "niche": context.niche if context else None,
                "action": action,
                "user": user,
                "chat_id": chat_id,
            }
        )
        if action in ("like", "made") and context is not None and context.channel_id:
            try:
                from youtube_radar.channels.lifecycle import record_useful_video
                from youtube_radar.db.repositories import Repository

                record_useful_video(Repository(self._db), context.channel_id)
            except Exception:
                pass

    def set_channel_status(
        self,
        *,
        channel_id: str,
        status: Literal["favorite", "blocked"],
        user: Optional[str] = None,
        chat_id: Optional[str] = None,
        context: Optional[CallbackTokenContext] = None,
    ) -> None:
        self._db[self.CHANNELS].update_one(
            {"channel_id": channel_id},
            {"$set": {"status": status}, "$setOnInsert": {"channel_id": channel_id}},
            upsert=True,
        )


# --------------------------------------------------------------------- #
# keyboard building + callback handling
# --------------------------------------------------------------------- #


def build_alert_keyboard(
    store: FeedbackStore,
    payload: AlertPayload,
) -> list[list[dict[str, Any]]]:
    """Return a ``reply_keyboard``/``inline_keyboard`` for one alert.

    One row of five buttons::

        👍  👎  I made this  Favorite channel  Block channel

    Every ``callback_data`` is ``yr:<action>:<token>`` and guaranteed to be
    at most :data:`MAX_CALLBACK_DATA_BYTES` bytes of UTF-8.
    """

    labels = {
        "like": "👍",
        "dislike": "👎",
        "made": "I made this",
        "fav_ch": "Favorite channel",
        "blk_ch": "Block channel",
    }
    keyboard: list[list[dict[str, Any]]] = []
    row: list[dict[str, Any]] = []
    for action in CALLBACK_ACTIONS:
        token = store.issue_token(
            video_id=payload.video_id,
            channel_id=payload.channel_id,
            niche=payload.niche,
            action=action,
        )
        row.append({"text": labels[action], "callback_data": format_callback_data(action, token)})
    if row:
        keyboard.append(row)
    return keyboard


def handle_callback_data(
    data: Optional[str],
    store: FeedbackStore,
    *,
    user_id: Optional[int] = None,
    chat_id: Optional[str] = None,
) -> Optional[str]:
    """Resolve and apply a ``callback_data`` payload; return a confirmation.

    * Unknown / malformed data -> ``None`` (bot should just answer the
      callback without side effects).
    * Unresolvable token -> a "token expired" note (bot may still answer).
    * ``like`` / ``dislike`` / ``made`` -> recorded in the store.
    * ``fav_ch`` / ``blk_ch`` -> channel status updated in the store.
    """

    parsed = parse_callback_data(data)
    if parsed is None:
        return None
    action, token = parsed
    context = store.resolve_token(token)
    if context is None:
        return "⌛ token expired"

    user = str(user_id) if user_id is not None else None
    if action in ("like", "dislike", "made"):
        store.record_feedback(
            video_id=context.video_id,
            action=action,
            user=user,
            chat_id=chat_id,
            context=context,
        )
        messages = {
            "like": "✅ liked — recorded",
            "dislike": "❌ disliked — recorded",
            "made": "🛠 marked as 'I made this' — recorded",
        }
        return messages[action]

    status = _CHANNEL_STATUS_BY_ACTION.get(action)
    if status is None:  # pragma: no cover -- guarded by parse
        return None
    if not context.channel_id:
        return "⚠️ channel unknown for this video"
    store.set_channel_status(
        channel_id=context.channel_id,
        status=status,
        user=user,
        chat_id=chat_id,
        context=context,
    )
    return f"{'⭐' if status == 'favorite' else '🚫'} channel {status}d"
