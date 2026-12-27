"""Tests for TelegramBot.drain_updates() and runner --mode cycle."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx
import mongomock
import pytest

from youtube_radar.db.client import ensure_indexes
from youtube_radar.db.repositories import Repository
from youtube_radar.pipeline import runner as runner_mod
from youtube_radar.sources.base import (
    AdapterCapabilities,
    NormalizedSnapshot,
    NormalizedVideo,
    SearchQuery,
)
from youtube_radar.telegram.bot import TelegramBot, TelegramClient
from youtube_radar.telegram.callbacks import InMemoryFeedbackStore
from youtube_radar.telegram.formatter import AlertPayload


def test_telegram_drain_updates_processes_pending_callbacks_non_blocking() -> None:
    store = InMemoryFeedbackStore()
    token = store.issue_token(
        video_id="vid_1",
        channel_id="UC_1",
        niche="space_science",
        action="like",
    )
    calls: list[tuple[str, dict]] = []
    poll_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        body = json.loads(request.content.decode("utf-8"))
        calls.append((request.url.path, body))
        if request.url.path.endswith("/getUpdates"):
            poll_count += 1
            if poll_count == 1:
                return httpx.Response(
                    200,
                    json={
                        "ok": True,
                        "result": [
                            {
                                "update_id": 500,
                                "callback_query": {
                                    "id": "cb_1",
                                    "data": f"yr:like:{token}",
                                    "from": {"id": 42},
                                },
                            }
                        ],
                    },
                )
            return httpx.Response(200, json={"ok": True, "result": []})
        return httpx.Response(200, json={"ok": True, "result": True})

    client = TelegramClient(token="123:test", transport=httpx.MockTransport(handler))
    bot = TelegramBot(token="123:test", chat_id="-1001", client=client, store=store)

    processed = bot.drain_updates()
    assert processed == 1
    assert any(path.endswith("/answerCallbackQuery") for path, _ in calls)
    assert store._feedback[0]["action"] == "like"


def test_runner_cycle_mode_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    now = datetime.now(timezone.utc)
    mongo_client = mongomock.MongoClient()
    db = mongo_client["youtube_radar_cycle_test"]
    ensure_indexes(db)

    class _StubAdapter:
        capabilities = AdapterCapabilities(
            source_name="youtube_api",
            supports_time_window=True,
            supports_recency_sort=True,
            supports_keyword_search=True,
            supports_views_stats=True,
        )

        async def search(self, query: SearchQuery) -> list[NormalizedVideo]:
            return [
                NormalizedVideo(
                    video_id="vid_cycle_1",
                    title="Breaking: NASA James Webb discovery on Europa",
                    channel_id="UC_cycle",
                    channel_title="Cycle Channel",
                    published_at=now - timedelta(hours=3),
                    duration_seconds=700,
                    keywords=[query.keyword],
                )
            ]

        async def fetch_video(self, video_id: str) -> NormalizedVideo | None:
            return NormalizedVideo(
                video_id=video_id,
                title="Breaking: NASA James Webb discovery on Europa",
                channel_id="UC_cycle",
                channel_title="Cycle Channel",
                published_at=now - timedelta(hours=3),
                duration_seconds=700,
                view_count=1500,
                made_for_kids=False,
            )

        async def batch_get_stats(self, video_ids: list[str]) -> dict[str, NormalizedSnapshot]:
            return {
                vid: NormalizedSnapshot(
                    video_id=vid,
                    source="youtube_api",
                    captured_at=now,
                    view_count=1800,
                )
                for vid in video_ids
            }

    monkeypatch.setenv("MONGODB_URI", "mongodb://localhost:27017/test")
    monkeypatch.setenv("YOUTUBE_API_KEY", "yt-test")
    monkeypatch.delenv("TELEGRAM_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.setattr("youtube_radar.db.client.get_database", lambda uri, name: db)
    monkeypatch.setattr(runner_mod, "_build_adapter", lambda args: _StubAdapter())

    rc = runner_mod.main(
        ["--mode", "cycle", "--niche", "space_science", "--storage", "mongo", "--json"]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "cycle"
    assert payload["result"]["discover"]["new"] == 1
    assert payload["result"]["snapshot"]["snapshotted"] == 1
    assert payload["result"]["evaluate"]["evaluated"] == 1
    assert payload["result"]["topics"]["count"] == 0
    assert payload["result"]["learn"]["updated_keywords"] == 0

    repo = Repository(db)
    saved = repo.get_video("vid_cycle_1")
    assert saved is not None
    assert saved.view_count == 1800
    assert db.niches.find_one({"key": "space_science"}) is not None
    assert db.run_logs.count_documents({"mode": "cycle", "status": "ok"}) == 1
