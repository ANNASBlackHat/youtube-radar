"""End-to-end Phase 2 integration tests: filter -> score -> route -> Telegram alert."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx
import mongomock

from youtube_radar.db.client import ensure_indexes
from youtube_radar.db.models import Channel, Snapshot, Video
from youtube_radar.db.repositories import Repository
from youtube_radar.pipeline.evaluate import evaluate_and_alert
from youtube_radar.telegram.bot import TelegramBot, TelegramClient
from youtube_radar.telegram.callbacks import MongoFeedbackStore


def test_evaluate_and_alert_end_to_end() -> None:
    now = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
    client = mongomock.MongoClient()
    db = client["youtube_radar_p2_test"]
    ensure_indexes(db)
    repo = Repository(db)

    # 1. Blocked / kids video -> rejected
    repo.upsert_video_if_new(
        Video(
            video_id="vid_kids",
            niche="space_science",
            title="Space cartoons for kids",
            channel_id="UC_kids",
            published_at=now - timedelta(hours=3),
            duration_seconds=600,
            made_for_kids=True,
            source="youtube_api",
        )
    )

    # 2. Rising breaking news video on small channel -> immediate Telegram alert
    repo.upsert_channel(
        Channel(
            channel_id="UC_small",
            title="Astro Pulse",
            subscriber_count=4500,
            status="candidate",
        )
    )
    repo.upsert_video_if_new(
        Video(
            video_id="vid_news_hit",
            niche="space_science",
            title="Breaking: NASA James Webb discovery on Europa",
            channel_id="UC_small",
            published_at=now - timedelta(hours=4),
            duration_seconds=720,
            view_count=1200,
            made_for_kids=False,
            source="youtube_api",
        )
    )
    repo.save_snapshot(
        Snapshot(
            video_id="vid_news_hit",
            source="youtube_api",
            fetched_at=now - timedelta(hours=3),
            view_count=200,
        )
    )
    repo.save_snapshot(
        Snapshot(
            video_id="vid_news_hit",
            source="youtube_api",
            fetched_at=now - timedelta(minutes=10),
            view_count=1500,
        )
    )

    # 3. Rising evergreen video -> queued for daily digest
    repo.upsert_video_if_new(
        Video(
            video_id="vid_evergreen_hit",
            niche="space_science",
            title="What happens inside a black hole?",
            channel_id="UC_small",
            published_at=now - timedelta(hours=5),
            duration_seconds=900,
            view_count=1400,
            made_for_kids=False,
            source="youtube_api",
        )
    )
    repo.save_snapshot(
        Snapshot(
            video_id="vid_evergreen_hit",
            source="youtube_api",
            fetched_at=now - timedelta(hours=4),
            view_count=100,
        )
    )
    repo.save_snapshot(
        Snapshot(
            video_id="vid_evergreen_hit",
            source="youtube_api",
            fetched_at=now - timedelta(minutes=10),
            view_count=1400,
        )
    )

    sent_calls: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_calls.append((request.url.path, body))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 101}})

    tg_client = TelegramClient(token="123:test", transport=httpx.MockTransport(handler))
    feedback_store = MongoFeedbackStore(db)
    bot = TelegramBot(token="123:test", chat_id="-1001", client=tg_client, store=feedback_store)

    res = evaluate_and_alert(
        repo,
        niche="space_science",
        bot=bot,
        blocklist_terms=["flat earth", "astrology"],
        now=now,
    )

    assert res.evaluated == 3
    assert res.rejected == 1
    assert res.alerted_immediate == 1
    assert res.queued_digest == 1
    assert len(sent_calls) == 1
    msg_text = sent_calls[0][1].get("text") or sent_calls[0][1].get("caption") or ""
    assert "Breaking: NASA James Webb discovery on Europa" in msg_text

    # Check callback_data length <= 64 bytes on every button
    buttons = sent_calls[0][1]["reply_markup"]["inline_keyboard"]
    for row in buttons:
        for btn in row:
            assert len(btn["callback_data"].encode("utf-8")) <= 64

    assert repo.get_video("vid_kids").status == "rejected"
    assert repo.get_video("vid_news_hit").status == "alerted"
    assert repo.get_video("vid_evergreen_hit").status == "tracking"
