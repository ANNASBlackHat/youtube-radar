"""Unit tests for the Phase 2 Telegram layer.

Covers alert/digest/warning/near-miss formatting, the 64-byte
``callback_data`` cap, token round-tripping, all five button actions,
MongoFeedbackStore (via mongomock), and the polling bot update loop
(hooks in via httpx.MockTransport so no network is touched).
"""

from __future__ import annotations

import json
from typing import Any, Optional
from unittest.mock import patch

import httpx
import pytest
from youtube_radar.telegram.bot import TelegramBot, TelegramClient
from youtube_radar.telegram.callbacks import (
    CALLBACK_ACTIONS,
    MAX_CALLBACK_DATA_BYTES,
    InMemoryFeedbackStore,
    MongoFeedbackStore,
    build_alert_keyboard,
    handle_callback_data,
    parse_callback_data,
)
from youtube_radar.telegram.formatter import (
    AlertPayload,
    NearMissItem,
    format_alert_message,
    format_daily_digest,
    format_silent_warning,
    format_weekly_near_miss,
)


# --------------------------------------------------------------------- #
# fixtures / helpers
# --------------------------------------------------------------------- #


def make_payload(**overrides: Any) -> AlertPayload:
    base = dict(
        video_id="abc123",
        channel_id="ch1",
        title="My Awesome Video",
        niche="ai",
        channel_subscribers=42_000,
        channel_age_days=30,
        view_count=12_345,
        reason="outlier: high views vs channel size",
        reupload_suspect=False,
    )
    base.update(overrides)
    return AlertPayload(**base)


class RecordingTransport(httpx.MockTransport):
    """httpx.MockTransport that records every request and returns ok."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.queue: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.calls.append(
                {
                    "method": request.method,
                    "url": str(request.url),
                    "body": json.loads(request.content or b"{}"),
                }
            )
            payload = self.queue.pop(0) if self.queue else {"result": {}}
            return httpx.Response(200, json={"ok": True, **payload})

        super().__init__(handler)

    @property
    def last(self) -> Optional[dict[str, Any]]:
        return self.calls[-1] if self.calls else None


@pytest.fixture
def transport() -> RecordingTransport:
    return RecordingTransport()


@pytest.fixture
def client(transport: RecordingTransport) -> TelegramClient:
    return TelegramClient("TOKEN", transport=transport)


@pytest.fixture
def store() -> InMemoryFeedbackStore:
    return InMemoryFeedbackStore()


def find_button(keyboard: list[list[dict[str, Any]]], text: str) -> dict[str, Any]:
    for row in keyboard:
        for button in row:
            if button["text"] == text:
                return button
    raise AssertionError(f"button {text!r} not found")


# --------------------------------------------------------------------- #
# formatting: alerts
# --------------------------------------------------------------------- #


def test_format_alert_message_full() -> None:
    payload = make_payload()
    text = format_alert_message(payload)
    assert "My Awesome Video" in text
    assert "https://www.youtube.com/watch?v=abc123" in text
    assert "42,000 subs" in text
    assert "30 days old" in text
    assert "views: 12,345" in text
    assert "outlier: high views vs channel size" in text
    assert "re-upload" not in text


def test_format_alert_reupload_flag() -> None:
    payload = make_payload(reupload_suspect=True)
    text = format_alert_message(payload)
    assert "re-upload suspect" in text.lower()


def test_format_alert_missing_stats() -> None:
    payload = make_payload(
        channel_subscribers=None, channel_age_days=None,
        view_count=None, published_at=None, reason=None,
    )
    text = format_alert_message(payload)
    assert "unknown subs" in text
    assert "unknown" in text  # views also unknown
    assert "age unknown" in text


def test_alert_link_fallback() -> None:
    payload = make_payload(link=None)
    assert payload.video_link == "https://www.youtube.com/watch?v=abc123"
    payload = make_payload(link="https://youtu.be/xyz")
    assert payload.video_link == "https://youtu.be/xyz"


def test_alert_thumbnail_fallback() -> None:
    payload = make_payload()
    assert payload.thumbnail == "https://i.ytimg.com/vi/abc123/hqdefault.jpg"
    assert make_payload(thumbnail_url="").thumbnail is None


# --------------------------------------------------------------------- #
# formatting: digest / warning / near-miss
# --------------------------------------------------------------------- #


def test_format_daily_digest_empty() -> None:
    text = format_daily_digest([])
    assert "Daily digest" in text
    assert "No new alerts today." in text


def test_format_daily_digest_items() -> None:
    alerts = [make_payload(), make_payload(video_id="def456", title="Second")]
    text = format_daily_digest(alerts)
    assert "2 new alert(s)" in text
    assert "My Awesome Video" in text
    assert "Second" in text


def test_format_silent_warning() -> None:
    text = format_silent_warning("ai", "youtube_search", {"last_seen_at": "2026-12-20T00:00:00Z"})
    assert "Silence warning" in text
    assert "niche: ai" in text
    assert "provider: youtube_search" in text
    assert "2026-12-20T00:00:00Z" in text


def test_format_silent_warning_minimal() -> None:
    text = format_silent_warning("ai", "rss")
    assert "ai" in text and "rss" in text


def test_format_weekly_near_miss_empty() -> None:
    text = format_weekly_near_miss([])
    assert "Weekly near misses" in text
    assert "No near misses this week." in text


def test_format_weekly_near_miss_items() -> None:
    items = [
        NearMissItem(video_id="v1", title="Almost", niche="ai", reason="views 19k vs 20k threshold",
                     channel_subscribers=900, view_count=19_000),
    ]
    text = format_weekly_near_miss(items)
    assert "1 video(s) came close" in text
    assert "Almost" in text
    assert "https://www.youtube.com/watch?v=v1" in text
    assert "views 19k vs 20k threshold" in text
    assert "👥 900 subs" in text
    assert "👁 19,000" in text


# --------------------------------------------------------------------- #
# callback_data: 64-byte cap + round-trip
# --------------------------------------------------------------------- #


def test_callback_data_within_limit() -> None:
    store = InMemoryFeedbackStore()
    keyboard = build_alert_keyboard(store, make_payload())
    assert len(keyboard) == 1
    row = keyboard[0]
    assert len(row) == len(CALLBACK_ACTIONS)
    for button in row:
        data = button["callback_data"]
        assert len(data.encode("utf-8")) <= 64, f"{data!r} exceeds 64 bytes"
        parsed = parse_callback_data(data)
        assert parsed is not None
        action, token = parsed
        assert action in CALLBACK_ACTIONS
        assert store.resolve_token(token) is not None


def test_build_keyboard_button_labels() -> None:
    store = InMemoryFeedbackStore()
    keyboard = build_alert_keyboard(store, make_payload())
    labels = [b["text"] for b in keyboard[0]]
    assert labels == ["👍", "👎", "I made this", "Favorite channel", "Block channel"]


def test_token_resolution_in_memory() -> None:
    store = InMemoryFeedbackStore()
    token = store.issue_token(video_id="v1", channel_id="c1", niche="ai", action="like")
    ctx = store.resolve_token(token)
    assert ctx is not None
    assert ctx.video_id == "v1"
    assert ctx.channel_id == "c1"
    assert ctx.niche == "ai"
    assert ctx.action == "like"
    assert store.resolve_token("nope") is None


# --------------------------------------------------------------------- #
# handle_callback_data: all five actions
# --------------------------------------------------------------------- #


def _make_data(store: InMemoryFeedbackStore, payload: AlertPayload, action: str) -> str:
    token = store.issue_token(
        video_id=payload.video_id, channel_id=payload.channel_id,
        niche=payload.niche, action=action,
    )
    return f"yr:{action}:{token}"


def test_callback_like() -> None:
    store = InMemoryFeedbackStore()
    data = _make_data(store, make_payload(), "like")
    result = handle_callback_data(data, store, user_id=42, chat_id="chat1")
    assert "liked" in result
    record = store.feedback_records[0]
    assert record["video_id"] == "abc123"
    assert record["action"] == "like"
    assert record["user"] == "42"
    assert record["niche"] == "ai"


def test_callback_dislike() -> None:
    store = InMemoryFeedbackStore()
    data = _make_data(store, make_payload(), "dislike")
    result = handle_callback_data(data, store, user_id=42)
    assert "disliked" in result
    assert store.feedback_records[0]["action"] == "dislike"


def test_callback_made() -> None:
    store = InMemoryFeedbackStore()
    data = _make_data(store, make_payload(), "made")
    result = handle_callback_data(data, store, user_id=42)
    assert "made" in result
    assert store.feedback_records[0]["action"] == "made"


def test_callback_fav_channel() -> None:
    store = InMemoryFeedbackStore()
    data = _make_data(store, make_payload(), "fav_ch")
    result = handle_callback_data(data, store, user_id=42)
    assert "favorite" in result.lower()
    assert store.channel_statuses["ch1"] == "favorite"


def test_callback_block_channel() -> None:
    store = InMemoryFeedbackStore()
    data = _make_data(store, make_payload(), "blk_ch")
    result = handle_callback_data(data, store, user_id=42)
    assert "blocked" in result.lower()
    assert store.channel_statuses["ch1"] == "blocked"


def test_callback_unknown_data() -> None:
    store = InMemoryFeedbackStore()
    assert handle_callback_data(None, store) is None
    assert handle_callback_data("", store) is None
    assert handle_callback_data("junk", store) is None
    assert handle_callback_data("yr:bogus:tok", store) is None


def test_callback_stale_token() -> None:
    store = InMemoryFeedbackStore()
    result = handle_callback_data("yr:like:deadbeef", store)
    assert result is not None
    assert "expired" in result.lower()
    assert store.feedback_records == []


def test_callback_fav_without_channel_id() -> None:
    store = InMemoryFeedbackStore()
    payload = make_payload(channel_id=None)
    data = _make_data(store, payload, "fav_ch")
    result = handle_callback_data(data, store, user_id=1)
    assert "unknown" in result.lower()


# --------------------------------------------------------------------- #
# MongoFeedbackStore via mongomock
# --------------------------------------------------------------------- #


@pytest.fixture
def mongo_db() -> Any:
    import mongomock

    return mongomock.MongoClient().youtube_radar


def test_mongo_store_issue_and_resolve(mongo_db: Any) -> None:
    store = MongoFeedbackStore(mongo_db)
    token = store.issue_token(
        video_id="v1", channel_id="c1", niche="ai", action="like"
    )
    ctx = store.resolve_token(token)
    assert ctx is not None
    assert ctx.video_id == "v1" and ctx.channel_id == "c1"
    assert store.resolve_token("missing") is None


def test_mongo_store_like_and_favorite(mongo_db: Any) -> None:
    store = MongoFeedbackStore(mongo_db)
    token = store.issue_token(video_id="v1", channel_id="c1", action="like")
    ctx = store.resolve_token(token)
    store.record_feedback(video_id="v1", action="like", user="99", context=ctx)
    assert mongo_db["feedback"].find_one({"video_id": "v1"})["action"] == "like"

    token2 = store.issue_token(video_id="v1", channel_id="c1", action="fav_ch")
    ctx2 = store.resolve_token(token2)
    store.set_channel_status(channel_id="c1", status="favorite", context=ctx2)
    assert mongo_db["channels"].find_one({"channel_id": "c1"})["status"] == "favorite"


def test_mongo_store_full_callback_flow(mongo_db: Any) -> None:
    store = MongoFeedbackStore(mongo_db)
    keyboard = build_alert_keyboard(store, make_payload())
    button = find_button(keyboard, "Block channel")
    result = handle_callback_data(
        button["callback_data"], store, user_id=7, chat_id="chat"
    )
    assert "blocked" in result.lower()
    assert mongo_db["channels"].find_one({"channel_id": "ch1"})["status"] == "blocked"


# --------------------------------------------------------------------- #
# TelegramClient via MockTransport
# --------------------------------------------------------------------- #


def test_client_send_text(transport: RecordingTransport, client: TelegramClient) -> None:
    client.send_text("chat1", "hello", reply_markup={"inline_keyboard": []})
    call = transport.last
    assert call is not None
    assert "/sendMessage" in call["url"]
    assert call["body"]["chat_id"] == "chat1"
    assert call["body"]["text"] == "hello"
    assert "inline_keyboard" in call["body"]["reply_markup"]


def test_client_send_photo(transport: RecordingTransport, client: TelegramClient) -> None:
    client.send_photo("chat1", "https://img.example/x.jpg", "cap")
    call = transport.last
    assert "/sendPhoto" in call["url"]
    assert call["body"]["photo"] == "https://img.example/x.jpg"


def test_client_answer_callback(transport: RecordingTransport, client: TelegramClient) -> None:
    client.answer_callback_query("cb1", "ok")
    call = transport.last
    assert "/answerCallbackQuery" in call["url"]
    assert call["body"]["callback_query_id"] == "cb1"


def test_client_get_updates(transport: RecordingTransport, client: TelegramClient) -> None:
    transport.queue.append({"result": [{"update_id": 1}]})
    result = client.get_updates(0)
    assert result == [{"update_id": 1}]
    call = transport.last
    assert "/getUpdates" in call["url"]
    assert call["body"]["offset"] == 0


def test_client_error_propagates() -> None:
    def failing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": False, "error_code": 400, "description": "bad"})

    bad = TelegramClient("T", transport=httpx.MockTransport(failing))
    with pytest.raises(RuntimeError, match="bad"):
        bad.send_text("chat1", "x")
    bad.close()


# --------------------------------------------------------------------- #
# TelegramBot: send_alert + update handling + polling loop
# --------------------------------------------------------------------- #


def test_bot_send_alert_with_thumbnail(
    transport: RecordingTransport, store: InMemoryFeedbackStore
) -> None:
    bot = TelegramBot(
        "TOKEN", "chat1", store=store,
        client=TelegramClient("TOKEN", transport=transport),
    )
    payload = make_payload()
    bot.send_alert(payload)
    call = transport.last
    assert "/sendPhoto" in call["url"]
    assert call["body"]["photo"] == "https://i.ytimg.com/vi/abc123/hqdefault.jpg"
    keyboard = call["body"]["reply_markup"]["inline_keyboard"]
    for button in keyboard[0]:
        assert len(button["callback_data"].encode("utf-8")) <= 64
    assert len(store.feedback_records) == 0  # tokens issued, no feedback yet


def test_bot_send_alert_without_thumbnail(
    transport: RecordingTransport, store: InMemoryFeedbackStore
) -> None:
    bot = TelegramBot(
        "TOKEN", "chat1", store=store,
        client=TelegramClient("TOKEN", transport=transport),
    )
    payload = make_payload(thumbnail_url="")
    bot.send_alert(payload)
    assert "/sendMessage" in transport.last["url"]
    assert "reply_markup" in transport.last["body"]


def test_bot_handle_callback_update(
    transport: RecordingTransport, store: InMemoryFeedbackStore
) -> None:
    bot = TelegramBot(
        "TOKEN", "chat1", store=store,
        client=TelegramClient("TOKEN", transport=transport),
    )
    data = _make_data(store, make_payload(), "like")
    update = {
        "update_id": 10,
        "callback_query": {
            "id": "cb-10",
            "data": data,
            "from": {"id": 55},
            "chat": {"id": "chat1"},
        },
    }
    bot.handle_update(update)
    call = transport.last
    assert "/answerCallbackQuery" in call["url"]
    assert call["body"]["callback_query_id"] == "cb-10"
    assert "liked" in call["body"]["text"]
    assert store.feedback_records[0]["user"] == "55"


def test_bot_handle_ignores_non_callback_updates(
    transport: RecordingTransport, store: InMemoryFeedbackStore
) -> None:
    bot = TelegramBot(
        "TOKEN", "chat1", store=store,
        client=TelegramClient("TOKEN", transport=transport),
    )
    bot.handle_update({"update_id": 1, "message": {"text": "hi"}})
    assert transport.last is None


def test_bot_polling_loop_processes_callbacks(
    transport: RecordingTransport, store: InMemoryFeedbackStore
) -> None:
    bot = TelegramBot(
        "TOKEN", "chat1", store=store,
        client=TelegramClient("TOKEN", transport=transport),
    )
    data = _make_data(store, make_payload(), "dislike")
    transport.queue.extend([
        {"result": [{"update_id": 1, "callback_query": {"id": "c1", "data": data,
                                                        "from": {"id": 1}}}]},
        {"result": []},  # second poll: no more updates, then stop
    ])

    stop = {"done": False}

    original_poll = bot._poll_once

    def bounded_poll() -> bool:
        if stop["done"]:
            return False
        stop["done"] = True
        return original_poll()

    with patch.object(bot, "_poll_once", bounded_poll), \
         patch("youtube_radar.telegram.bot.signal.signal"):
        bot.run()

    assert transport.last is not None
    assert "/answerCallbackQuery" in transport.last["url"]
    assert store.feedback_records[0]["action"] == "dislike"


def test_bot_digest_and_warning_senders(
    transport: RecordingTransport, store: InMemoryFeedbackStore
) -> None:
    bot = TelegramBot(
        "TOKEN", "chat1", store=store,
        client=TelegramClient("TOKEN", transport=transport),
    )
    bot.send_daily_digest([make_payload()])
    assert "Daily digest" in transport.last["body"]["text"]
    bot.send_silent_warning("ai", "rss", {"last_seen_at": "x"})
    assert "Silence warning" in transport.last["body"]["text"]
    bot.send_weekly_near_miss([NearMissItem(video_id="v", title="T")])
    assert "near misses" in transport.last["body"]["text"].lower()


# --------------------------------------------------------------------- #
# main() CLI wiring
# --------------------------------------------------------------------- #


def test_main_missing_env_exits() -> None:
    import importlib
    import youtube_radar.telegram.bot as botmod

    with patch.dict(
        "os.environ",
        {"TELEGRAM_TOKEN": "", "TELEGRAM_CHAT_ID": "", "MONGODB_URI": ""},
        clear=True,
    ), patch("youtube_radar.telegram.bot.log"):
        with pytest.raises(SystemExit):
            botmod.main()
