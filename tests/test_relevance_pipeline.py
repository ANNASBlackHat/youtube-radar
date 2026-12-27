"""Tests for niche-sentence relevance stage and description_version caching."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx
import mongomock

from youtube_radar.ai.client import AIConfig, GeminiClient
from youtube_radar.db.client import ensure_indexes
from youtube_radar.db.models import Video
from youtube_radar.db.repositories import Repository
from youtube_radar.pipeline.relevance import run_relevance_check


def test_relevance_check_skips_already_judged_version_and_rechecks_on_bump() -> None:
    now = datetime.now(timezone.utc)
    client = mongomock.MongoClient()
    db = client["youtube_radar_rel_test"]
    ensure_indexes(db)
    repo = Repository(db)

    repo.upsert_video_if_new(
        Video(
            video_id="v_rel_1",
            niche="space_science",
            title="Why Earth's oceans exist",
            finding_keyword="origin of water",
            published_at=now - timedelta(hours=4),
        )
    )
    repo.upsert_video_if_new(
        Video(
            video_id="v_rel_2",
            niche="space_science",
            title="Astrology zodiac predictions",
            finding_keyword="space",
            published_at=now - timedelta(hours=4),
        )
    )

    llm_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal llm_calls
        llm_calls += 1
        body = json.loads(request.content.decode("utf-8"))
        text = body["contents"][0]["parts"][0]["text"]
        assert "Surprising questions about the universe" in text
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "results": [
                                                {
                                                    "video_id": "v_rel_1",
                                                    "relevant": True,
                                                    "confidence": 0.92,
                                                    "reason": "Fits cosmic origin question",
                                                },
                                                {
                                                    "video_id": "v_rel_2",
                                                    "relevant": False,
                                                    "confidence": 0.99,
                                                    "reason": "Astrology is excluded",
                                                },
                                            ]
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    ai_client = GeminiClient(
        AIConfig(api_key="test-key", model="gemini-flash-lite-latest"),
        transport=httpx.MockTransport(handler),
    )

    r1 = run_relevance_check(
        repo,
        niche="space_science",
        niche_description="Surprising questions about the universe, nature and physics.",
        description_version=1,
        seed_keywords=["origin of water"],
        blocklist_terms=["astrology"],
        client=ai_client,
        now=now,
    )
    assert r1.checked == 2
    assert r1.kept == 1
    assert r1.rejected == 1
    assert r1.llm_decided == 1
    assert r1.fallback_decided == 1  # blocklist forces deterministic rejection
    assert llm_calls == 1

    assert repo.get_video("v_rel_1").status == "tracking"
    assert repo.get_video("v_rel_2").status == "rejected"

    # Second run at same description_version=1 makes 0 LLM calls!
    r2 = run_relevance_check(
        repo,
        niche="space_science",
        niche_description="Surprising questions about the universe, nature and physics.",
        description_version=1,
        seed_keywords=["origin of water"],
        blocklist_terms=["astrology"],
        client=ai_client,
        now=now,
    )
    assert r2.checked == 0
    assert r2.skipped_already_judged == 1
    assert llm_calls == 1

    # Bumping description_version=2 rechecks only the tracking video (v_rel_1)
    r3 = run_relevance_check(
        repo,
        niche="space_science",
        niche_description="Surprising questions about the universe and deep time.",
        description_version=2,
        seed_keywords=["origin of water"],
        blocklist_terms=["astrology"],
        client=ai_client,
        now=now,
    )
    assert r3.checked == 1
    assert llm_calls == 2


def test_relevance_check_fallback_without_gemini() -> None:
    now = datetime.now(timezone.utc)
    client = mongomock.MongoClient()
    db = client["youtube_radar_rel_fb"]
    ensure_indexes(db)
    repo = Repository(db)

    repo.upsert_video_if_new(
        Video(
            video_id="v_fb_1",
            niche="space_science",
            title="Falling into a black hole",
            finding_keyword="falling into a black hole",
            published_at=now - timedelta(hours=3),
        )
    )
    res = run_relevance_check(
        repo,
        niche="space_science",
        niche_description="Ignored without Gemini",
        description_version=1,
        seed_keywords=["falling into a black hole"],
        blocklist_terms=["flat earth"],
        client=None,
        now=now,
    )
    assert res.checked == 1
    assert res.fallback_decided == 1
    assert res.kept == 1
