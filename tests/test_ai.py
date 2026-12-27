"""Unit tests for the optional Phase 4 Gemini AI layer.

Covers:
* Gemini client JSON mode, transport injection, and clean failure handling.
* Non-AI deterministic fallbacks for missing key / HTTP error / timeout /
  malformed JSON / schema errors across all four tasks.
* Validator enforcement: blocklist protection, exploration-only keyword
  budget, ``auto_apply_thresholds=False`` default, owner-set bounds,
  >=30 ratings gate, 20% weekly change cap, and auto rollback.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Callable

import httpx
import mongomock
import pytest

from youtube_radar.ai import (
    AINotConfiguredError,
    AIProposalValidator,
    AIResponseError,
    AIConfig,
    GeminiClient,
    GeminiError,
    IdeaCard,
    KeywordProposal,
    KeywordValidationResult,
    check_relevance,
    generate_idea_card,
    group_topics,
    propose_and_register_explore_keywords,
    propose_keywords,
)
from youtube_radar.ai.client import parse_json_text
from youtube_radar.db import Keyword, Repository, Video, ensure_indexes

MODEL = "gemini-2.5-flash"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def gemini_response(payload: Any) -> httpx.Response:
    """Build a Gemini ``generateContent`` HTTP response."""

    text = payload if isinstance(payload, str) else json.dumps(payload)
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {"parts": [{"text": text}]},
                    "finishReason": "STOP",
                }
            ]
        },
    )


def make_client(
    handler: Callable[[httpx.Request], httpx.Response],
    **config_overrides: Any,
) -> tuple[GeminiClient, AIConfig, list[httpx.Request]]:
    """Create a GeminiClient backed by ``httpx.MockTransport``."""

    seen: list[httpx.Request] = []

    def _recording_handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    overrides: dict[str, Any] = {
        "api_key": "test-gemini-key",
        "model": MODEL,
        "max_retries": 0,
        "max_output_tokens": 512,
    }
    overrides.update(config_overrides)
    config = AIConfig(**overrides)
    transport = httpx.MockTransport(_recording_handler)
    client = GeminiClient(config, transport=transport)
    return client, config, seen


def failing_handler(status: int = 500) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": "boom"}})

    return handler


def timeout_handler(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("timed out", request=request)


# ===========================================================================
# AIConfig / client
# ===========================================================================


def test_ai_config_defaults_and_availability():
    config = AIConfig()
    assert config.model == "gemini-flash-lite-latest"
    assert config.auto_apply_thresholds is False
    assert config.min_ratings_for_auto_apply == 30
    assert config.max_weekly_threshold_change_fraction == pytest.approx(0.2)
    assert config.is_available is False

    config = AIConfig(api_key="  secret  ", model="  gemini-2.5-pro ")
    assert config.api_key == "secret"
    assert config.model == "gemini-2.5-pro"
    assert config.is_available is True

    disabled = AIConfig(api_key="secret", enabled=False)
    assert disabled.is_available is False

    from_settings = AIConfig.from_settings(
        SimpleNamespace(gemini_api_key="from-settings"),
        model="gemini-2.5-flash",
    )
    assert from_settings.api_key == "from-settings"
    assert from_settings.model == "gemini-2.5-flash"


def test_ai_config_normalises_threshold_bounds():
    config = AIConfig(
        threshold_bounds={
            "min_views": (1000, 5000),
            "min_useful_rate": {"min": 0.1, "max": 0.9},
        }
    )
    assert config.threshold_bounds["min_views"] == (1000.0, 5000.0)
    assert config.threshold_bounds["min_useful_rate"] == (0.1, 0.9)

    with pytest.raises(Exception):
        AIConfig(threshold_bounds={"bad": (10, 1)})


def test_gemini_client_uses_json_mode_and_configured_model():
    payload = {"keywords": [{"term": "rogue planet", "rationale": "angle"}]}
    client, config, seen = make_client(lambda request: gemini_response(payload))

    result = client.generate_json(
        "propose something", system_instruction="system rules"
    )

    assert result == payload
    assert len(seen) == 1
    request = seen[0]
    assert request.url.path.endswith(f"/models/{MODEL}:generateContent")
    assert request.headers["x-goog-api-key"] == "test-gemini-key"
    body = json.loads(request.content)
    assert body["contents"][0]["parts"][0]["text"] == "propose something"
    assert body["systemInstruction"]["parts"][0]["text"] == "system rules"
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["generationConfig"]["maxOutputTokens"] == 512


def test_gemini_client_parses_markdown_fenced_json():
    fenced = '```json\n{"keywords": [{"term": "europa ocean"}]}\n```'
    client, _, _ = make_client(lambda request: gemini_response(fenced))
    assert client.generate_json("prompt") == {
        "keywords": [{"term": "europa ocean"}]
    }


def test_parse_json_text_rejects_malformed_and_empty():
    assert parse_json_text('{"a": 1}') == {"a": 1}
    assert parse_json_text('prefix {"a": 2} suffix') == {"a": 2}
    for bad in ("", "   ", "not json at all", "{incomplete", "[1, 2"):
        with pytest.raises(ValueError):
            parse_json_text(bad)


def test_gemini_client_missing_api_key_falls_back_without_request():
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("no HTTP request should be made without an API key")

    client, _, seen = make_client(handler, api_key="")
    assert client.available is False
    assert client.generate_json("prompt") is None
    assert seen == []
    with pytest.raises(AINotConfiguredError):
        client.generate_content("prompt")


def test_gemini_client_disabled_falls_back_without_request():
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("no HTTP request should be made when disabled")

    client, _, seen = make_client(handler, enabled=False)
    assert client.available is False
    assert client.generate_json("prompt") is None
    assert seen == []


def test_gemini_client_http_error_returns_none_and_raises_cleanly():
    client, _, seen = make_client(failing_handler(500))
    assert client.generate_json("prompt") is None
    assert len(seen) == 1
    with pytest.raises(AIResponseError):
        client.generate_content("prompt")

    bad_request, _, _ = make_client(failing_handler(400))
    with pytest.raises(AIResponseError) as exc_info:
        bad_request.generate_content("prompt")
    assert "400" in str(exc_info.value)
    assert bad_request.generate_json("prompt") is None


def test_gemini_client_timeout_returns_none():
    client, _, seen = make_client(timeout_handler)
    assert client.generate_json("prompt") is None
    assert len(seen) == 1
    with pytest.raises(GeminiError):
        client.generate_content("prompt")


def test_gemini_client_malformed_json_body_or_text_returns_none():
    text_client, _, _ = make_client(lambda request: gemini_response("not json {"))
    assert text_client.generate_json("prompt") is None

    bad_body_client, _, _ = make_client(
        lambda request: httpx.Response(200, text="<html>oops</html>")
    )
    assert bad_body_client.generate_json("prompt") is None


def test_gemini_client_blocked_prompt_returns_none():
    blocked = {
        "promptFeedback": {"blockReason": "SAFETY"},
        "candidates": [],
    }
    client, _, _ = make_client(lambda request: httpx.Response(200, json=blocked))
    assert client.generate_json("prompt") is None
    with pytest.raises(AIResponseError):
        client.generate_content("prompt")


def test_gemini_client_retries_server_errors_when_configured():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": "unavailable"})
        return gemini_response({"ok": True})

    client, _, _ = make_client(
        handler, max_retries=1, retry_backoff_seconds=0.0
    )
    assert client.generate_json("prompt") == {"ok": True}
    assert calls["n"] == 2


# ===========================================================================
# propose_keywords
# ===========================================================================


def test_propose_keywords_valid_json_is_validated():
    payload = {
        "keywords": [
            {
                "term": "rogue planet",
                "rationale": "existing seed duplicate",
                "confidence": 0.7,
            },
            {
                "term": "Europa ocean vents",
                "rationale": "fresh angle under the ice",
                "parent_term": "what lives under Europa's ice",
                "confidence": 0.82,
            },
        ]
    }
    client, _, seen = make_client(lambda request: gemini_response(payload))

    result = propose_keywords(
        "space_science",
        seed_keywords=["rogue planet", "what lives under Europa's ice"],
        existing_keywords=["rogue planet", "what lives under Europa's ice"],
        blocklist_terms=["flat earth", "astrology"],
        client=client,
        exploration_budget=5,
    )

    assert isinstance(result, KeywordValidationResult)
    assert result.used_fallback is False
    assert result.accepted_terms == ["Europa ocean vents"]
    accepted = result.accepted[0]
    assert accepted.origin == "llm"
    assert accepted.kind == "explore"
    assert accepted.hop == 1
    # Duplicate rejected against seed/existing.
    assert any(
        rejected.term == "rogue planet"
        and rejected.code == "duplicate_existing"
        for rejected in result.rejected
    )
    # The prompt mentions the niche and follows the JSON-mode contract.
    assert len(seen) == 1
    body = json.loads(seen[0].content)
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    prompt_text = body["contents"][0]["parts"][0]["text"]
    assert "space_science" in prompt_text
    assert "flat earth" in prompt_text
    system_text = body["systemInstruction"]["parts"][0]["text"]
    assert "rewards, feedback, the blocklist" in system_text
    assert "do not predict" in system_text.lower()


def test_propose_keywords_schema_error_falls_back_deterministically():
    # Empty term fails Pydantic validation -> whole response falls back.
    payload = {"keywords": [{"term": "", "confidence": 0.9}]}
    client, _, _ = make_client(lambda request: gemini_response(payload))

    result = propose_keywords(
        "space_science",
        existing_keywords=["rogue planet"],
        blocklist_terms=["flat earth"],
        winners=[
            {"finding_keyword": "Europa ocean vent"},
            {"title": "Exact winning title is not used as a keyword"},
        ],
        fallback_terms=["Dark matter mystery"],
        client=client,
        exploration_budget=5,
    )

    assert result.used_fallback is True
    assert result.accepted_terms == ["Dark matter mystery", "Europa ocean vent"]
    assert all(p.origin == "llm" and p.kind == "explore" for p in result.accepted)


def test_propose_keywords_malformed_json_and_http_and_timeout_fall_back():
    cases = [
        lambda request: gemini_response("not json {{{"),
        failing_handler(503),
        timeout_handler,
    ]
    for handler in cases:
        client, _, _ = make_client(handler)
        result = propose_keywords(
            "space_science",
            winners=[{"finding_keyword": "Europa ocean vent"}],
            client=client,
            exploration_budget=3,
        )
        assert result.used_fallback is True
        assert result.accepted_terms == ["Europa ocean vent"]


def test_propose_keywords_missing_api_key_skips_http_and_falls_back():
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("missing key must not perform HTTP requests")

    client, _, seen = make_client(handler, api_key="")
    result = propose_keywords(
        "space_science",
        fallback_terms=["asteroid mining economics"],
        client=client,
        exploration_budget=2,
    )
    assert seen == []
    assert result.used_fallback is True
    assert result.accepted_terms == ["asteroid mining economics"]


def test_propose_keywords_rejects_blocklist_terms_from_ai_and_fallback():
    payload = {
        "keywords": [
            {"term": "flat earth explained", "confidence": 0.9},
            {"term": "astrology for beginners", "confidence": 0.9},
            {"term": "Europa ice drilling", "confidence": 0.8},
        ]
    }
    client, _, _ = make_client(lambda request: gemini_response(payload))

    result = propose_keywords(
        "space_science",
        blocklist_terms=["flat earth", "astrology"],
        client=client,
        exploration_budget=5,
    )

    assert result.accepted_terms == ["Europa ice drilling"]
    codes = {r.term: r.code for r in result.rejected}
    assert codes["flat earth explained"] == "blocklisted"
    assert codes["astrology for beginners"] == "blocklisted"

    fallback = propose_keywords(
        "space_science",
        blocklist_terms=["flat earth", "astrology"],
        fallback_terms=["astrology explained", "Pulsar timing"],
        client=None,
        exploration_budget=5,
    )
    assert fallback.used_fallback is True
    assert fallback.accepted_terms == ["Pulsar timing"]
    assert fallback.rejected[0].code == "blocklisted"


def test_propose_keywords_enforces_exploration_budget():
    payload = {
        "keywords": [
            {"term": "mm one", "confidence": 0.5},
            {"term": "mm two", "confidence": 0.5},
            {"term": "mm three", "confidence": 0.5},
        ]
    }
    client, _, _ = make_client(lambda request: gemini_response(payload))

    result = propose_keywords(
        "space_science",
        client=client,
        exploration_budget=1,
    )

    assert result.accepted_terms == ["mm one"]
    exhausted = [
        r for r in result.rejected if r.code == "exploration_budget_exhausted"
    ]
    assert [r.term for r in exhausted] == ["mm two", "mm three"]


def test_propose_keywords_rejects_seed_or_trending_origin_and_hop_violations():
    payload = {
        "keywords": [
            {"term": "sneaky seed", "origin": "seed", "kind": "explore"},
            {"term": "trending only", "origin": "llm", "kind": "trending"},
            {"term": "too deep", "hop": 3},
            {"term": "good term", "hop": 1},
        ]
    }
    client, _, _ = make_client(lambda request: gemini_response(payload))

    result = propose_keywords(
        "space_science",
        client=client,
        exploration_budget=10,
    )

    codes = {r.term: r.code for r in result.rejected}
    assert codes["sneaky seed"] == "exploration_only"
    assert codes["trending only"] == "exploration_only"
    assert codes["too deep"] == "hop_limit"
    assert result.accepted_terms == ["good term"]


def test_propose_keywords_prompt_requests_lateral_curiosity_expansion():
    payload = {
        "keywords": [
            {
                "term": "physics paradoxes",
                "rationale": "adjacent curiosity lane",
                "confidence": 0.8,
            }
        ]
    }
    client, _, seen = make_client(lambda request: gemini_response(payload))

    result = propose_keywords(
        "space_science",
        existing_keywords=["rogue planet"],
        winners=[
            {
                "title": "Why water worlds defy physics",
                "tags": ["water worlds", "deep time"],
                "finding_keyword": "rogue planet",
            }
        ],
        blocklist_terms=["flat earth"],
        client=client,
        exploration_budget=5,
    )

    assert result.used_fallback is False
    assert result.accepted_terms == ["physics paradoxes"]
    prompt_text = json.loads(seen[0].content)["contents"][0]["parts"][0]["text"]
    lowered = prompt_text.lower()
    assert "lateral" in lowered
    assert "adjacent" in lowered
    assert "physics paradoxes" in lowered
    assert "cosmic origins" in lowered
    assert "earth and water mysteries" in lowered
    assert "deep time" in lowered
    assert "3-body dynamics" in lowered
    assert "NASA/ESA" in prompt_text
    assert "Why water worlds defy physics" in prompt_text
    assert "water worlds" in prompt_text


def _ai_repo() -> Repository:
    db = mongomock.MongoClient()["youtube_radar_ai_test"]
    ensure_indexes(db)
    return Repository(db)


def test_propose_and_register_explore_keywords_saves_llm_keywords():
    repo = _ai_repo()
    repo.upsert_keyword(
        Keyword(
            niche="space_science",
            term="rogue planet",
            origin="seed",
            kind="seed",
            active=True,
        )
    )
    repo.upsert_video_if_new(
        Video(
            video_id="v1",
            title="Why water worlds defy physics",
            niche="space_science",
            status="alerted",
            finding_keyword="rogue planet",
            tags=["water worlds", "deep time"],
        )
    )
    repo.db.videos.insert_one(
        {
            "video_id": "v2",
            "title": "The 3-body problem that breaks orbits",
            "niche": "space_science",
            "status": "tracking",
            "tags": ["cosmic origins"],
        }
    )
    repo.db.feedback.insert_one(
        {"video_id": "v2", "niche": "space_science", "action": "like"}
    )

    payload = {
        "keywords": [
            {"term": "cosmic origins", "confidence": 0.9},
            {"term": "physics paradoxes", "confidence": 0.8},
            {"term": "flat earth cosmology", "confidence": 0.9},
            {"term": "Rogue Planet", "confidence": 0.9},
        ]
    }
    client, _, seen = make_client(lambda request: gemini_response(payload))

    registered = propose_and_register_explore_keywords(
        repo,
        niche="space_science",
        client=client,
        blocklist_terms=["flat earth"],
        max_new=5,
    )

    assert registered == ["cosmic origins", "physics paradoxes"]
    for term in registered:
        stored = repo.get_keyword("space_science", term)
        assert stored is not None
        assert stored.origin == "llm"
        assert stored.kind == "explore"
        assert stored.hop == 1
        assert stored.active is True
    assert repo.get_keyword("space_science", "flat earth cosmology") is None
    assert repo.get_keyword("space_science", "Rogue Planet") is None

    # Prompt drew inspiration from both alerted and positively-rated videos.
    prompt_text = json.loads(seen[0].content)["contents"][0]["parts"][0]["text"]
    assert "Why water worlds defy physics" in prompt_text
    assert "The 3-body problem that breaks orbits" in prompt_text
    assert "cosmic origins" in prompt_text
    assert "water worlds" in prompt_text


def test_propose_and_register_explore_keywords_fallback_filters_blocklist_and_duplicates():
    repo = _ai_repo()
    repo.upsert_keyword(
        Keyword(
            niche="space_science",
            term="physics paradoxes",
            origin="seed",
            kind="seed",
            active=True,
        )
    )

    registered = propose_and_register_explore_keywords(
        repo,
        niche="space_science",
        client=None,
        blocklist_terms=["deep time"],
        max_new=5,
    )

    # Existing duplicate and blocklisted fallback term are skipped.
    assert "physics paradoxes" not in registered
    assert "deep time" not in registered
    assert registered
    for term in registered:
        stored = repo.get_keyword("space_science", term)
        assert stored is not None
        assert stored.origin == "llm"
        assert stored.hop == 1
        assert stored.active is True

    # A second run finds everything already registered (duplicate skipping).
    assert (
        propose_and_register_explore_keywords(
            repo,
            niche="space_science",
            client=None,
            blocklist_terms=["deep time"],
            max_new=5,
        )
        == []
    )


def test_propose_and_register_explore_keywords_respects_max_new():
    repo = _ai_repo()
    payload = {
        "keywords": [
            {"term": "cosmic origins", "confidence": 0.9},
            {"term": "physics paradoxes", "confidence": 0.8},
            {"term": "deep time", "confidence": 0.8},
        ]
    }
    client, _, _ = make_client(lambda request: gemini_response(payload))

    registered = propose_and_register_explore_keywords(
        repo,
        niche="space_science",
        client=client,
        blocklist_terms=[],
        max_new=2,
    )
    assert registered == ["cosmic origins", "physics paradoxes"]


# ===========================================================================
# check_relevance
# ===========================================================================


def test_check_relevance_valid_json_batched():
    responses = [
        {
            "results": [
                {
                    "video_id": "v1",
                    "relevant": True,
                    "confidence": 0.9,
                    "reason": "space topic",
                },
                {
                    "video_id": "v2",
                    "relevant": False,
                    "confidence": 0.8,
                    "reason": "off-topic",
                },
            ]
        },
        {
            "results": [
                {
                    "video_id": "v3",
                    "relevant": True,
                    "confidence": 0.7,
                    "reason": "space topic",
                }
            ]
        },
    ]
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = responses[calls["n"]]
        calls["n"] += 1
        return gemini_response(payload)

    client, _, _ = make_client(handler, batch_size=2)
    items = [
        {"video_id": "v1", "title": "Black hole dive"},
        {"video_id": "v2", "title": "Cooking pasta"},
        {"video_id": "v3", "title": "Europa ice"},
    ]
    results = check_relevance(
        items,
        niche="space_science",
        seed_keywords=["black hole"],
        blocklist_terms=["flat earth"],
        client=client,
    )

    assert calls["n"] == 2  # batched by config.batch_size=2
    assert [r.video_id for r in results] == ["v1", "v2", "v3"]
    assert [r.relevant for r in results] == [True, False, True]
    assert results[0].confidence == pytest.approx(0.9)
    assert all(r.used_fallback is False for r in results)


def test_check_relevance_prompt_is_not_a_fact_check():
    payload = {
        "results": [
            {
                "video_id": "v1",
                "relevant": True,
                "confidence": 0.5,
                "reason": "fits niche",
            }
        ]
    }
    client, _, seen = make_client(lambda request: gemini_response(payload))
    check_relevance(
        [{"video_id": "v1", "title": "Anything"}],
        niche="space_science",
        client=client,
    )
    body = json.loads(seen[0].content)
    system_text = body["systemInstruction"]["parts"][0]["text"]
    assert "do not fact-check" in system_text.lower()
    assert "do not predict" in system_text.lower()


def test_check_relevance_blocklist_forces_irrelevant_even_if_ai_says_relevant():
    payload = {
        "results": [
            {
                "video_id": "v1",
                "relevant": True,
                "confidence": 0.99,
                "reason": "AI ignored blocklist",
            }
        ]
    }
    client, _, _ = make_client(lambda request: gemini_response(payload))
    results = check_relevance(
        [{"video_id": "v1", "title": "Flat Earth proof"}],
        niche="space_science",
        blocklist_terms=["flat earth"],
        client=client,
    )
    assert len(results) == 1
    assert results[0].relevant is False
    assert results[0].confidence == 0.0
    assert results[0].used_fallback is True
    assert "blocklist" in results[0].reason.lower()


def test_check_relevance_fallback_on_malformed_json_and_http_error():
    items = [
        {"video_id": "v1", "title": "Flat earth documentary"},
        {"video_id": "v2", "title": "Falling into a black hole"},
        {"video_id": "v3", "title": "Some other space thing"},
    ]
    for handler in (
        lambda request: gemini_response("not-json"),
        failing_handler(500),
        timeout_handler,
    ):
        client, _, _ = make_client(handler)
        results = check_relevance(
            items,
            niche="space_science",
            seed_keywords=["falling into a black hole"],
            blocklist_terms=["flat earth"],
            client=client,
        )
        assert [r.video_id for r in results] == ["v1", "v2", "v3"]
        assert results[0].relevant is False
        assert results[0].confidence == 0.0
        assert results[1].relevant is True
        assert results[1].confidence == pytest.approx(0.65)
        assert results[2].relevant is True
        assert results[2].confidence == pytest.approx(0.4)
        assert all(r.used_fallback is True for r in results)


def test_check_relevance_missing_api_key_falls_back_without_http():
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("missing key must not perform HTTP requests")

    client, _, seen = make_client(handler, api_key="")
    results = check_relevance(
        [{"video_id": "v1", "title": "Rogue planet"}],
        niche="space_science",
        seed_keywords=["rogue planet"],
        client=client,
    )
    assert seen == []
    assert len(results) == 1
    assert results[0].used_fallback is True
    assert results[0].relevant is True


def test_check_relevance_missing_items_fall_back_individually():
    payload = {
        "results": [
            {
                "video_id": "v1",
                "relevant": True,
                "confidence": 0.8,
                "reason": "AI says yes",
            }
        ]
    }
    client, _, _ = make_client(lambda request: gemini_response(payload))
    results = check_relevance(
        [
            {"video_id": "v1", "title": "Rogue planet"},
            {"video_id": "v2", "title": "Astrology basics"},
        ],
        niche="space_science",
        blocklist_terms=["astrology"],
        client=client,
    )
    assert results[0].used_fallback is False
    assert results[1].used_fallback is True
    assert results[1].relevant is False


def test_check_relevance_empty_input_returns_empty_without_http():
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("no request for empty input")

    client, _, seen = make_client(handler)
    assert check_relevance([], niche="space_science", client=client) == []
    assert seen == []


# ===========================================================================
# group_topics
# ===========================================================================


def test_group_topics_valid_json_and_uncovered_items_are_kept():
    payload = {
        "topics": [
            {
                "topic": "Europa ocean vents",
                "video_ids": ["v1", "unknown-id"],
                "summary": "Under-ice exploration",
            },
            {"topic": "Empty", "video_ids": []},
        ]
    }
    client, _, _ = make_client(lambda request: gemini_response(payload))
    items = [
        {"video_id": "v1", "title": "Europa vents", "finding_keyword": "Europa"},
        {"video_id": "v2", "title": "Astrology weekly", "finding_keyword": "astrology"},
    ]
    groups = group_topics(items, niche="space_science", client=client)

    by_topic = {group.topic: group for group in groups}
    assert "Europa ocean vents" in by_topic
    assert by_topic["Europa ocean vents"].video_ids == ["v1"]
    assert by_topic["Europa ocean vents"].used_fallback is False
    # Uncovered v2 appears in a deterministic fallback group.
    covered_ids = [vid for group in groups for vid in group.video_ids]
    assert sorted(covered_ids) == ["v1", "v2"]
    assert any(
        group.used_fallback and "v2" in group.video_ids for group in groups
    )


def test_group_topics_fallback_is_deterministic_on_failure():
    items = [
        {"video_id": "v1", "title": "What if the Sun disappeared", "finding_keyword": "sun disappearance"},
        {"video_id": "v2", "title": "Rogue planet wandering", "finding_keyword": "rogue planet"},
        {"video_id": "v3", "title": "Rogue planet gravity", "finding_keyword": "Rogue Planet"},
    ]

    no_client = group_topics(items, niche="space_science", client=None)
    malformed_client, _, _ = make_client(
        lambda request: gemini_response("not json")
    )
    malformed = group_topics(items, niche="space_science", client=malformed_client)
    http_error_client, _, _ = make_client(failing_handler(500))
    http_error = group_topics(items, niche="space_science", client=http_error_client)

    assert no_client == malformed == http_error
    assert all(group.used_fallback for group in no_client)
    topics = {group.topic: group.video_ids for group in no_client}
    assert topics["rogue planet"] == ["v2", "v3"]
    assert topics["sun disappearance"] == ["v1"]


def test_group_topics_schema_error_and_missing_key_fall_back():
    payload = {"topics": [{"topic": "", "video_ids": ["v1"]}]}
    client, _, _ = make_client(lambda request: gemini_response(payload))
    groups = group_topics([{"video_id": "v1", "title": "Rogue planet"}], client=client)
    assert len(groups) == 1
    assert groups[0].used_fallback is True

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("missing key must not perform HTTP requests")

    no_key_client, _, seen = make_client(handler, api_key="")
    groups = group_topics(
        [{"video_id": "v1", "title": "Rogue planet"}], client=no_key_client
    )
    assert seen == []
    assert groups[0].topic.lower() == "rogue planet"
    assert groups[0].used_fallback is True


def test_group_topics_max_groups_merges_overflow():
    items = [
        {"video_id": f"v{i}", "title": f"Unique topic{i} alpha", "finding_keyword": f"topic{i}"}
        for i in range(4)
    ]
    groups = group_topics(items, max_groups=2)
    assert len(groups) == 2
    all_ids = [vid for group in groups for vid in group.video_ids]
    assert sorted(all_ids) == ["v0", "v1", "v2", "v3"]


# ===========================================================================
# generate_idea_card
# ===========================================================================


def test_generate_idea_card_valid_json():
    payload = {
        "title": "What lies beneath Europa's ice?",
        "hook": "Start with the ocean under the ice.",
        "angle": "Explain how a probe could sample it.",
        "key_points": ["Europa's ice shell", "Ocean evidence", "Mission plans"],
        "summary": "An original take on Europa exploration.",
    }
    client, _, seen = make_client(lambda request: gemini_response(payload))
    card = generate_idea_card(
        {
            "video_id": "vid-1",
            "title": "Europa ocean discovery",
            "channel_title": "Space Channel",
            "finding_keyword": "Europa ocean",
        },
        niche="space_science",
        related_videos=[{"video_id": "vid-2", "title": "Ice moons"}],
        client=client,
    )

    assert isinstance(card, IdeaCard)
    assert card.used_fallback is False
    assert card.title == "What lies beneath Europa's ice?"
    assert card.hook == "Start with the ocean under the ice."
    assert card.angle == "Explain how a probe could sample it."
    assert card.key_points == ["Europa's ice shell", "Ocean evidence", "Mission plans"]
    assert card.source_video_id == "vid-1"
    assert card.source_title == "Europa ocean discovery"
    assert card.niche == "space_science"

    body = json.loads(seen[0].content)
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    system_text = body["systemInstruction"]["parts"][0]["text"]
    assert "do not fact-check" in system_text.lower()
    assert "do not predict" in system_text.lower()


def test_generate_idea_card_malformed_json_and_http_timeout_fall_back():
    subject = {
        "video_id": "vid-1",
        "title": "Rogue planet discovery",
        "channel_title": "Space Channel",
        "finding_keyword": "rogue planet",
    }
    fallback_cards = []
    for handler in (
        lambda request: gemini_response("not json"),
        failing_handler(500),
        timeout_handler,
    ):
        client, _, _ = make_client(handler)
        card = generate_idea_card(subject, niche="space_science", client=client)
        assert card.used_fallback is True
        assert card.source_video_id == "vid-1"
        assert card.source_title == "Rogue planet discovery"
        assert card.title
        assert card.hook
        assert card.angle
        assert card.key_points
        assert "rogue planet" in " ".join(card.key_points).lower()
        fallback_cards.append(card)

    # Deterministic across failures.
    assert fallback_cards[0] == fallback_cards[1] == fallback_cards[2]


def test_generate_idea_card_schema_error_falls_back():
    # key_points missing -> schema error -> fallback.
    payload = {
        "title": "Title",
        "hook": "Hook",
        "angle": "Angle",
    }
    client, _, _ = make_client(lambda request: gemini_response(payload))
    card = generate_idea_card(
        {"video_id": "vid-1", "title": "Rogue planet"},
        niche="space_science",
        client=client,
    )
    assert card.used_fallback is True
    assert card.key_points

    # Empty key_points -> schema error -> fallback.
    payload["key_points"] = []
    client, _, _ = make_client(lambda request: gemini_response(payload))
    card = generate_idea_card(
        {"video_id": "vid-1", "title": "Rogue planet"},
        niche="space_science",
        client=client,
    )
    assert card.used_fallback is True


def test_generate_idea_card_missing_api_key_falls_back_without_http():
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("missing key must not perform HTTP requests")

    client, _, seen = make_client(handler, api_key="")
    card = generate_idea_card(
        {"video_id": "vid-1", "title": "Rogue planet"},
        niche="space_science",
        client=client,
    )
    assert seen == []
    assert card.used_fallback is True
    assert card.title == "My take on: Rogue planet"


def test_generate_idea_card_accepts_plain_string_subject():
    card = generate_idea_card("Rogue planet", niche="space_science")
    assert card.used_fallback is True
    assert card.source_title == "Rogue planet"
    assert "Rogue planet" in card.title


# ===========================================================================
# AIProposalValidator: keyword rules
# ===========================================================================


def test_validator_blocklist_protection_is_case_insensitive_phrase_match():
    validator = AIProposalValidator(blocklist_terms=["Flat Earth", "astrology"])
    result = validator.validate_keywords(
        [
            "Is the FLAT   EARTH real?",
            "astrology explained",
            "astrology-ish nonsense",
            "Europa ocean vents",
        ],
        exploration_budget=10,
    )
    assert result.accepted_terms == ["Europa ocean vents"]
    assert [r.code for r in result.rejected] == [
        "blocklisted",
        "blocklisted",
        "blocklisted",
    ]
    assert all("blocklisted term" in r.reason for r in result.rejected)


def test_validator_enforces_exploration_only_origin_and_kind():
    validator = AIProposalValidator()
    result = validator.validate_keywords(
        [
            {"term": "seed smuggled", "origin": "seed"},
            {"term": "algorithm smuggled", "origin": "algorithm"},
            {"term": "trending kind", "kind": "trending"},
            {"term": "valid explore", "origin": "llm", "kind": "explore"},
        ],
        exploration_budget=10,
    )
    assert result.accepted_terms == ["valid explore"]
    assert [r.code for r in result.rejected] == [
        "exploration_only",
        "exploration_only",
        "exploration_only",
    ]
    accepted = result.accepted[0]
    assert accepted.origin == "llm"
    assert accepted.kind == "explore"


def test_validator_protected_fields_cannot_be_smuggled_into_keywords():
    validator = AIProposalValidator()
    result = validator.validate_keywords(
        [
            {
                "term": "sneaky proposal",
                "origin": "llm",
                "blocklist_terms": ["flat earth"],
            },
            {
                "term": "another sneaky one",
                "origin": "llm",
                "reward_weights": {"like": 100},
            },
            {"term": "clean proposal", "origin": "llm"},
        ],
        exploration_budget=10,
    )
    assert result.accepted_terms == ["clean proposal"]
    assert [r.code for r in result.rejected] == [
        "protected_field",
        "protected_field",
    ]


def test_validator_rejects_duplicates_hop_violations_and_unknown_parents():
    existing = [
        {"term": "rogue planet", "origin": "seed", "kind": "seed", "hop": 0},
        {"term": "europa ice", "origin": "seed", "kind": "seed", "hop": 0},
        {"term": "europa ocean", "origin": "algorithm", "hop": 1},
        {"term": "deep two", "origin": "llm", "kind": "explore", "hop": 2},
    ]
    validator = AIProposalValidator(existing_keywords=existing)
    result = validator.validate_keywords(
        [
            {"term": "Rogue   Planet"},
            {"term": "europa ocean"},
            {"term": "too deep from seed", "parent_term": "rogue planet", "hop": 3},
            {"term": "three hops from seed", "parent_term": "europa ocean", "hop": 1},
            {"term": "orphan child", "parent_term": "does not exist", "hop": 1},
            {"term": "good child", "parent_term": "europa ice", "hop": 1},
        ],
        exploration_budget=10,
    )
    codes = {r.term: r.code for r in result.rejected}
    assert codes["Rogue Planet"] == "duplicate_existing"
    assert codes["europa ocean"] == "duplicate_existing"
    assert codes["too deep from seed"] == "hop_limit"
    # Parent hop 1 -> child hop 2 allowed.
    assert result.accepted_terms == ["three hops from seed", "good child"]
    assert codes["orphan child"] == "unknown_parent"

    # Hop 3 directly is rejected.
    direct = validator.validate_keywords(
        [{"term": "direct too deep", "hop": 3}], exploration_budget=10
    )
    assert direct.rejected[0].code == "hop_limit"


def test_validator_exploration_budget_uses_config_share_and_existing_llm():
    existing = [
        {"term": f"seed {i}", "origin": "seed", "kind": "seed", "hop": 0}
        for i in range(10)
    ]
    config = AIConfig(api_key="k", exploration_share=0.1)
    validator = AIProposalValidator(config=config, existing_keywords=existing)
    # 10 keywords * 0.1 = 1 exploration slot.
    assert validator.exploration_budget_remaining() == 1
    result = validator.validate_keywords(
        [
            {"term": "one new", "origin": "llm"},
            {"term": "two new", "origin": "llm"},
        ]
    )
    assert result.accepted_terms == ["one new"]
    assert result.rejected[0].code == "exploration_budget_exhausted"

    config_two = AIConfig(api_key="k", exploration_share=0.2)
    validator_two = AIProposalValidator(config=config_two, existing_keywords=existing)
    assert validator_two.exploration_budget_remaining() == 2

    # Existing llm keywords already consume the exploration budget.
    with_llm = existing + [
        {"term": "existing llm", "origin": "llm", "kind": "explore", "hop": 1}
    ]
    validator_used = AIProposalValidator(config=config, existing_keywords=with_llm)
    assert validator_used.exploration_budget_remaining() == 0
    blocked = validator_used.validate_keywords([{"term": "no room"}])
    assert blocked.accepted == []
    assert blocked.rejected[0].code == "exploration_budget_exhausted"


def test_validator_explicit_exploration_budget_overrides_share():
    validator = AIProposalValidator(existing_keywords=[{"term": "seed", "origin": "seed"}])
    assert validator.exploration_budget_remaining() == 1
    assert validator.exploration_budget_remaining(requested_budget=4) == 4
    result = validator.validate_keywords(
        [{"term": f"term {i}"} for i in range(3)], exploration_budget=2
    )
    assert result.accepted_terms == ["term 0", "term 1"]
    assert result.rejected[0].code == "exploration_budget_exhausted"


def test_validator_rejects_invalid_keyword_proposal_objects_without_crashing():
    validator = AIProposalValidator()
    result = validator.validate_keywords(
        [
            {"term": ""},
            {"term": "x" * 300},
            {"term": "valid one", "confidence": 2.0},
            {"term": "valid two", "confidence": 0.5},
        ],
        exploration_budget=10,
    )
    assert result.accepted_terms == ["valid two"]
    assert [r.code for r in result.rejected] == [
        "invalid_proposal",
        "invalid_proposal",
        "invalid_proposal",
    ]


# ===========================================================================
# AIProposalValidator: threshold rules
# ===========================================================================


def test_validator_auto_apply_defaults_to_false_and_suggests_only():
    validator = AIProposalValidator(
        config=AIConfig(api_key="k"),  # auto_apply_thresholds default False
        bounds={"min_views": (1000, 5000)},
    )
    decision = validator.validate_threshold(
        {"key": "min_views", "value": 2000},
        current_value=1500,
        rating_count=100,
    )
    assert decision.applied is False
    assert decision.requires_approval is True
    assert decision.applied_value is None
    assert decision.code == "requires_approval"
    assert decision.rollback_value == 1500


def test_validator_auto_apply_true_enforces_owner_bounds():
    config = AIConfig(
        api_key="k",
        auto_apply_thresholds=True,
        threshold_bounds={"min_views": (1000, 5000)},
    )
    validator = AIProposalValidator(config=config)

    # Out of bounds is rejected even with enough ratings.
    out_of_bounds = validator.validate_threshold(
        {"key": "min_views", "value": 6000},
        current_value=5000,
        rating_count=100,
    )
    assert out_of_bounds.applied is False
    assert out_of_bounds.code == "out_of_bounds"
    assert "bounds" in out_of_bounds.reason

    # Missing owner-set bounds refuses auto-apply.
    no_bounds = validator.validate_threshold(
        {"key": "min_useful_rate", "value": 0.2},
        current_value=0.15,
        rating_count=100,
    )
    assert no_bounds.applied is False
    assert no_bounds.code == "missing_bounds"

    # Within bounds, within 20%, enough ratings -> applied.
    applied = validator.validate_threshold(
        {"key": "min_views", "value": 4000},
        current_value=3500,
        rating_count=40,
    )
    assert applied.applied is True
    assert applied.requires_approval is False
    assert applied.applied_value == 4000
    assert applied.rollback_value == 3500
    assert applied.rollback_token is not None
    assert applied.change_fraction == pytest.approx(0.5 / 3.5)


def test_validator_auto_apply_requires_at_least_30_ratings():
    validator = AIProposalValidator(
        config=AIConfig(api_key="k", auto_apply_thresholds=True),
        bounds={"min_views": (1000, 5000)},
    )
    blocked = validator.validate_threshold(
        {"key": "min_views", "value": 1100},
        current_value=1000,
        rating_count=29,
    )
    assert blocked.applied is False
    assert blocked.code == "insufficient_ratings"
    assert "30 ratings" in blocked.reason

    exactly_30 = validator.validate_threshold(
        {"key": "min_views", "value": 1100},
        current_value=1000,
        rating_count=30,
    )
    assert exactly_30.applied is True
    assert exactly_30.applied_value == 1100


def test_validator_auto_apply_enforces_20_percent_weekly_cap():
    validator = AIProposalValidator(
        config=AIConfig(api_key="k", auto_apply_thresholds=True),
        bounds={"min_views": (0, 5000)},
    )
    # 21% change -> rejected.
    over = validator.validate_threshold(
        {"key": "min_views", "value": 1210},
        current_value=1000,
        rating_count=50,
    )
    assert over.applied is False
    assert over.code == "weekly_change_cap"
    assert over.change_fraction == pytest.approx(0.21)

    # Exactly 20% -> allowed.
    at_cap = validator.validate_threshold(
        {"key": "min_views", "value": 1200},
        current_value=1000,
        rating_count=50,
    )
    assert at_cap.applied is True
    assert at_cap.applied_value == 1200
    assert at_cap.change_fraction == pytest.approx(0.2)

    # Cumulative weekly cap: 15% already used + 10% new > 20%.
    cumulative = validator.validate_threshold(
        {"key": "min_views", "value": 1100},
        current_value=1000,
        rating_count=50,
        weekly_used_fraction=0.15,
    )
    assert cumulative.applied is False
    assert cumulative.code == "weekly_change_cap"
    assert "cumulative" in cumulative.reason

    # Zero baseline cannot be relative-capped.
    zero_baseline = validator.validate_threshold(
        {"key": "min_views", "value": 100},
        current_value=0,
        rating_count=50,
    )
    assert zero_baseline.applied is False
    assert zero_baseline.code == "no_baseline"


def test_validator_auto_apply_custom_limits_are_owner_set():
    validator = AIProposalValidator(
        config=AIConfig(api_key="k", auto_apply_thresholds=False),
        bounds={"min_views": (0, 5000)},
        auto_apply_thresholds=True,
        min_ratings_for_auto_apply=10,
        max_weekly_threshold_change_fraction=0.1,
    )
    rejected = validator.validate_threshold(
        {"key": "min_views", "value": 1150},
        current_value=1000,
        rating_count=10,
    )
    assert rejected.applied is False
    assert rejected.code == "weekly_change_cap"
    assert rejected.rating_count == 10

    allowed = validator.validate_threshold(
        {"key": "min_views", "value": 1050},
        current_value=1000,
        rating_count=10,
    )
    assert allowed.applied is True


def test_validator_ai_can_never_change_protected_fields_or_blocklist():
    config = AIConfig(
        api_key="k",
        auto_apply_thresholds=True,
        threshold_bounds={
            "reward_weights": (0, 100),
            "blocklist_terms": (0, 100),
            "feedback": (0, 100),
        },
    )
    validator = AIProposalValidator(config=config)
    for key in ("reward_weights", "blocklist_terms", "feedback", "limits", "exploration_share"):
        decision = validator.validate_threshold(
            {"key": key, "value": 1},
            current_value=1,
            rating_count=100,
        )
        assert decision.applied is False
        assert decision.code == "protected_field"
        assert "protected field" in decision.reason

    smuggled = validator.validate_threshold(
        {"key": "min_views", "value": 1200, "blocklist_terms": []},
        current_value=1000,
        rating_count=100,
        bounds={"min_views": (500, 2000)},
    )
    assert smuggled.applied is False
    assert smuggled.code == "protected_field"


def test_validator_auto_rollback_support():
    validator = AIProposalValidator(
        config=AIConfig(api_key="k", auto_apply_thresholds=True),
        bounds={"min_views": (500, 5000)},
    )
    decision = validator.validate_threshold(
        {"key": "min_views", "value": 1100},
        current_value=1000,
        rating_count=50,
    )
    assert decision.applied is True

    rollback = validator.auto_rollback(decision)
    assert rollback.rolled_back is True
    assert rollback.key == "min_views"
    assert rollback.restored_value == 1000

    # Non-applied decisions are a no-op.
    suggested = AIProposalValidator(
        config=AIConfig(api_key="k"), bounds={"min_views": (500, 5000)}
    ).validate_threshold(
        {"key": "min_views", "value": 1100},
        current_value=1000,
        rating_count=50,
    )
    noop = validator.auto_rollback(suggested)
    assert noop.rolled_back is False
    assert noop.restored_value == 1000

    # Mapping snapshot rollback.
    snapshot_rollback = validator.auto_rollback(
        {"key": "min_views", "previous_value": 1000, "new_value": 1100}
    )
    assert snapshot_rollback.rolled_back is True
    assert snapshot_rollback.restored_value == 1000

    # Automatic rollback when the metric degrades beyond tolerance.
    degraded = validator.evaluate_auto_rollback(
        decision, baseline_metric=0.5, current_metric=0.3, tolerance=0.05
    )
    assert degraded.rolled_back is True
    assert degraded.restored_value == 1000

    stable = validator.evaluate_auto_rollback(
        decision, baseline_metric=0.5, current_metric=0.49, tolerance=0.05
    )
    assert stable.rolled_back is False


def test_validator_unknown_threshold_without_bounds_suggests_when_auto_apply_off():
    validator = AIProposalValidator(config=AIConfig(api_key="k"))
    decision = validator.validate_threshold(
        {"key": "min_views", "value": 2000},
        current_value=1500,
        rating_count=0,
    )
    assert decision.applied is False
    assert decision.requires_approval is True
    assert decision.code == "requires_approval"

    invalid = validator.validate_threshold(
        {"key": "min_views", "value": "not-a-number"},
        current_value=1500,
    )
    assert invalid.applied is False
    assert invalid.code == "invalid_proposal"
