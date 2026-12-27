"""Optional AI tasks with Pydantic-validated JSON and non-AI fallbacks.

Each public task calls Gemini only when a configured :class:`GeminiClient`
is supplied (batching inputs by ``config.batch_size``).  Any failure --
missing API key, disabled AI, HTTP error, timeout, malformed JSON, or a
schema validation error -- produces a deterministic, non-AI result that
still passes through the strict :class:`AIProposalValidator`.

The AI is never used as a fact-checker or as a viral-score predictor, and
it can never change rewards, feedback, the blocklist, or validation limits.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator

from youtube_radar.ai.client import GeminiClient
from youtube_radar.ai.validator import (
    AIProposalValidator,
    KeywordProposal,
    KeywordValidationResult,
    contains_blocked_term,
    normalise_text,
)

logger = logging.getLogger(__name__)

__all__ = [
    "IdeaCard",
    "RelevanceResult",
    "TopicGroup",
    "check_relevance",
    "generate_idea_card",
    "group_topics",
    "propose_and_register_explore_keywords",
    "propose_keywords",
]

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)

_SYSTEM_SAFETY = (
    "Never change or propose changes to rewards, feedback, the blocklist, "
    "or validation limits. Do not fact-check claims and do not predict "
    "viral scores or view performance. Reply with strict JSON only."
)

# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


def _as_mapping(item: Any) -> dict[str, Any]:
    """Normalise a Video / dict / string / duck-typed object to a dict."""

    if isinstance(item, Mapping):
        return dict(item)
    if isinstance(item, str):
        return {"title": item}
    if hasattr(item, "model_dump"):
        try:
            data = item.model_dump()
            if isinstance(data, dict):
                return data
        except Exception:  # pragma: no cover - defensive
            pass
    fields = (
        "video_id",
        "id",
        "title",
        "description",
        "channel_title",
        "finding_keyword",
        "topic",
        "published_at",
        "view_count",
        "views",
        "url",
        "tags",
    )
    result: dict[str, Any] = {}
    for name in fields:
        value = getattr(item, name, None)
        if value is not None:
            result[name] = value
    return result


def _entry_id(entry: Mapping[str, Any], index: int) -> str:
    raw = entry.get("video_id") or entry.get("id")
    if raw is None or not str(raw).strip():
        return f"item-{index}"
    return str(raw).strip()


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _batched(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    step = max(1, int(size))
    for start in range(0, len(items), step):
        yield items[start : start + step]


def _client_available(client: Any) -> bool:
    if client is None:
        return False
    available = getattr(client, "available", None)
    if isinstance(available, bool):
        return available
    config = getattr(client, "config", None)
    is_configured = getattr(config, "is_configured", None)
    if isinstance(is_configured, bool):
        return is_configured
    return callable(getattr(client, "generate_json", None))


def _client_batch_size(client: Any, override: Optional[int]) -> int:
    if override is not None and int(override) > 0:
        return int(override)
    config = getattr(client, "config", None)
    size = getattr(config, "batch_size", None)
    if isinstance(size, int) and size > 0:
        return size
    return 10


def _ask_json(
    client: Any,
    prompt: str,
    system_instruction: str,
) -> Any:
    """Call the client's safe JSON method; never raise."""

    if not _client_available(client):
        return None
    generator = getattr(client, "generate_json", None)
    if not callable(generator):
        return None
    try:
        return generator(prompt, system_instruction=system_instruction)
    except Exception as exc:  # noqa: BLE001 - fallback must never break
        logger.warning("AI task call failed; using fallback: %s", exc)
        return None


def _validate_payload(data: Any, model_cls: type[BaseModel], list_field: str) -> Any:
    """Validate an AI payload strictly; raises on malformed schema."""

    if data is None:
        raise ValueError("no AI payload")
    if isinstance(data, list):
        data = {list_field: data}
    return model_cls.model_validate(data)


def _dump_for_prompt(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


# ---------------------------------------------------------------------------
# Pydantic payload / result models
# ---------------------------------------------------------------------------


class _KeywordBatchPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    keywords: list[KeywordProposal]


class _RelevanceItemPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    video_id: str = Field(min_length=1)
    relevant: bool
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    reason: str = ""

    @field_validator("video_id", mode="before")
    @classmethod
    def _clean_video_id(cls, value: Any) -> str:
        return str(value or "").strip()

    @field_validator("reason", mode="before")
    @classmethod
    def _clean_reason(cls, value: Any) -> str:
        return _clean_text(value)

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp_confidence(cls, value: Any) -> Any:
        # Malformed non-numeric values fail validation -> fallback.
        return value


class _RelevanceBatchPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    results: list[_RelevanceItemPayload] = Field(min_length=1)


class RelevanceResult(BaseModel):
    """Relevance decision for one video (AI or deterministic fallback)."""

    model_config = ConfigDict(extra="ignore")

    video_id: str
    title: Optional[str] = None
    relevant: bool
    confidence: float
    reason: str = ""
    used_fallback: bool = False


class _TopicGroupPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    topic: str = Field(min_length=1)
    video_ids: list[str] = Field(default_factory=list)
    summary: str = ""

    @field_validator("topic", mode="before")
    @classmethod
    def _clean_topic(cls, value: Any) -> str:
        cleaned = _clean_text(value)
        if not cleaned:
            raise ValueError("topic must not be blank")
        return cleaned

    @field_validator("video_ids", mode="before")
    @classmethod
    def _clean_video_ids(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, (list, tuple, set)):
            raise ValueError("video_ids must be a list")
        cleaned: list[str] = []
        for item in value:
            text = str(item or "").strip()
            if text and text not in cleaned:
                cleaned.append(text)
        return cleaned

    @field_validator("summary", mode="before")
    @classmethod
    def _clean_summary(cls, value: Any) -> str:
        return _clean_text(value)


class _TopicBatchPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    topics: list[_TopicGroupPayload] = Field(min_length=1)


class TopicGroup(BaseModel):
    """A topic cluster of videos (AI or deterministic fallback)."""

    model_config = ConfigDict(extra="ignore")

    topic: str
    video_ids: list[str] = Field(default_factory=list)
    summary: str = ""
    used_fallback: bool = False


class _IdeaCardPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str = Field(min_length=1)
    hook: str = Field(min_length=1)
    angle: str = Field(min_length=1)
    key_points: list[str] = Field(min_length=1)
    summary: Optional[str] = None

    @field_validator("title", "hook", "angle", mode="before")
    @classmethod
    def _clean_required_text(cls, value: Any) -> str:
        cleaned = _clean_text(value)
        if not cleaned:
            raise ValueError("field must not be blank")
        return cleaned

    @field_validator("key_points", mode="before")
    @classmethod
    def _clean_key_points(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, (list, tuple)):
            raise ValueError("key_points must be a list of strings")
        cleaned = [_clean_text(item) for item in value]
        cleaned = [item for item in cleaned if item]
        if not cleaned:
            raise ValueError("key_points must contain at least one item")
        return cleaned

    @field_validator("summary", mode="before")
    @classmethod
    def _clean_summary(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        cleaned = _clean_text(value)
        return cleaned or None


class IdeaCard(BaseModel):
    """An idea card for the owner's own take on a video/topic."""

    model_config = ConfigDict(extra="ignore")

    title: str
    hook: str
    angle: str
    key_points: list[str] = Field(default_factory=list)
    summary: Optional[str] = None
    source_video_id: Optional[str] = None
    source_title: Optional[str] = None
    niche: Optional[str] = None
    used_fallback: bool = False


# ---------------------------------------------------------------------------
# 1. propose_keywords
# ---------------------------------------------------------------------------


def _prepare_existing(
    existing_keywords: Iterable[Any], seed_keywords: Iterable[Any]
) -> list[Any]:
    """Merge seeds into existing keywords, preserving their seed hop (0)."""

    seeds = [_clean_text(seed) for seed in (seed_keywords or ())]
    seeds = [seed for seed in seeds if seed]
    seed_by_norm = {normalise_text(seed): seed for seed in seeds}

    existing: list[Any] = []
    known: set[str] = set()
    for keyword in existing_keywords or ():
        if isinstance(keyword, str):
            term = keyword.strip()
            if not term:
                continue
            normalised = normalise_text(term)
            if normalised in seed_by_norm:
                existing.append(
                    {
                        "term": seed_by_norm[normalised],
                        "origin": "seed",
                        "kind": "seed",
                        "hop": 0,
                    }
                )
            else:
                existing.append(
                    {"term": term, "origin": "algorithm", "hop": 1}
                )
            known.add(normalised)
            continue

        if isinstance(keyword, Mapping):
            term = str(
                keyword.get("term") or keyword.get("keyword") or ""
            ).strip()
            if not term:
                continue
            normalized = normalise_text(term)
            if (
                normalized in seed_by_norm
                and str(keyword.get("origin", "")).lower() != "seed"
            ):
                existing.append(
                    {
                        "term": seed_by_norm[normalized],
                        "origin": "seed",
                        "kind": "seed",
                        "hop": 0,
                    }
                )
            else:
                existing.append(keyword)
            known.add(normalized)
            continue

        term = str(
            getattr(keyword, "term", None)
            or getattr(keyword, "keyword", "")
            or ""
        ).strip()
        if not term:
            continue
        existing.append(keyword)
        known.add(normalise_text(term))

    for seed in seeds:
        normalised = normalise_text(seed)
        if normalised in known:
            continue
        existing.append(
            {
                "term": seed,
                "origin": "seed",
                "kind": "seed",
                "hop": 0,
            }
        )
        known.add(normalised)
    return existing


def _winner_topics(winners: Iterable[Any]) -> list[str]:
    """Extract topics (not exact winning titles) from winners."""

    topics: list[str] = []
    seen: set[str] = set()
    for winner in winners or ():
        entry = _as_mapping(winner)
        raw = entry.get("finding_keyword") or entry.get("topic")
        topic = _clean_text(raw)
        if not topic:
            continue
        normalised = normalise_text(topic)
        if normalised and normalised not in seen:
            seen.add(normalised)
            topics.append(topic)
    return topics


def _winner_titles_and_tags(
    winners: Iterable[Any],
) -> tuple[list[str], list[str]]:
    """Extract winning titles and tags as lateral-inspiration material."""

    titles: list[str] = []
    tags: list[str] = []
    seen_titles: set[str] = set()
    seen_tags: set[str] = set()
    for winner in winners or ():
        entry = _as_mapping(winner)
        title = _clean_text(entry.get("title"))
        if title:
            key = normalise_text(title)
            if key and key not in seen_titles:
                seen_titles.add(key)
                titles.append(title)
        raw_tags = entry.get("tags")
        if raw_tags is None:
            continue
        if isinstance(raw_tags, str):
            tag_items: Iterable[Any] = re.split(r"[,\n]", raw_tags)
        elif isinstance(raw_tags, (list, tuple, set)):
            tag_items = raw_tags
        else:
            tag_items = [raw_tags]
        for raw_tag in tag_items:
            tag = _clean_text(raw_tag)
            if not tag:
                continue
            key = normalise_text(tag)
            if key and key not in seen_tags:
                seen_tags.add(key)
                tags.append(tag)
    return titles, tags


def propose_keywords(
    niche: str,
    *,
    seed_keywords: Iterable[Any] = (),
    existing_keywords: Iterable[Any] = (),
    blocklist_terms: Iterable[Any] = (),
    winners: Iterable[Any] = (),
    templates: Iterable[str] = (),
    fallback_terms: Iterable[str] = (),
    client: Optional[GeminiClient] = None,
    validator: Optional[AIProposalValidator] = None,
    exploration_budget: Optional[int] = None,
    max_proposals: Optional[int] = None,
) -> KeywordValidationResult:
    """Propose new exploration keywords for a niche.

    The AI's JSON is Pydantic-validated and then filtered by
    :class:`AIProposalValidator`: blocklist terms, duplicates, non-llm
    origins, hop-limit violations, and the exploration budget all reject
    proposals.  When Gemini is unavailable or fails, deterministic
    candidates derived from ``fallback_terms`` and winner topics are
    validated the same way.
    """

    niche_label = _clean_text(niche)
    seeds = [_clean_text(seed) for seed in (seed_keywords or ()) if _clean_text(seed)]
    templates_list = [_clean_text(t) for t in (templates or ()) if _clean_text(t)]
    blocklist = [str(term).strip() for term in (blocklist_terms or ()) if str(term).strip()]
    existing = _prepare_existing(existing_keywords, seeds)
    topics = _winner_topics(winners)
    winning_titles, winning_tags = _winner_titles_and_tags(winners)

    validator_obj = validator or AIProposalValidator(
        config=getattr(client, "config", None),
        blocklist_terms=blocklist,
        existing_keywords=existing,
        exploration_budget=exploration_budget,
    )
    # If an explicit validator is supplied, still honour blocklist terms
    # passed to this call for safety.
    if validator is not None and blocklist:
        for term in blocklist:
            if term not in validator_obj.blocklist_terms:
                validator_obj.blocklist_terms.append(term)

    limit = max_proposals
    if limit is None and exploration_budget is not None:
        limit = max(0, int(exploration_budget))

    used_ai = False
    if _client_available(client):
        prompt_config = {
            "niche": niche_label,
            "seed_keywords": seeds,
            "existing_keywords": [
                k
                if isinstance(k, str)
                else str(k.get("term") if isinstance(k, Mapping) else getattr(k, "term", ""))
                for k in existing
            ],
            "blocklist_terms": blocklist,
            "winner_topics": topics,
            "winning_titles": winning_titles,
            "winning_tags": winning_tags,
            "lateral_curiosity_examples": [
                "physics paradoxes",
                "cosmic origins",
                "Earth and water mysteries",
                "deep time",
                "3-body dynamics",
            ],
            "templates": templates_list,
            "max_proposals": limit,
        }
        prompt = (
            "Propose new discovery keywords for this YouTube niche, valuing "
            "lateral curiosity expansion. Think laterally and follow adjacent "
            "curiosity topics inspired by the winning titles and tags -- for "
            "example physics paradoxes, cosmic origins, Earth and water "
            "mysteries, deep time, and 3-body dynamics -- NOT just repeating "
            "NASA/ESA news or existing keywords. New keywords must explore "
            "fresh adjacent angles rather than repeat existing keywords, must "
            "not contain blocklist terms, and should be plain search phrases "
            "(not exact winning video titles). Return JSON of the form "
            '{"keywords": [{"term": "...", "rationale": "...", '
            '"parent_term": null, "confidence": 0.0}]}.\n\n'
            f"INPUT:\n{_dump_for_prompt(prompt_config)}"
        )
        data = _ask_json(client, prompt, _SYSTEM_SAFETY)
        if data is not None:
            try:
                payload = _validate_payload(
                    data, _KeywordBatchPayload, "keywords"
                )
            except Exception as exc:  # noqa: BLE001 - schema error -> fallback
                logger.warning("keyword proposal schema error; using fallback: %s", exc)
            else:
                used_ai = True
                result = validator_obj.validate_keywords(
                    payload.keywords,
                    existing_keywords=existing,
                    exploration_budget=exploration_budget,
                    max_proposals=limit,
                )
                result.used_fallback = False
                return result

    # Deterministic non-AI fallback: winner topics and caller suggestions.
    candidates: list[str] = []
    seen: set[str] = set()
    for raw in list(fallback_terms or ()) + topics:
        term = _clean_text(raw)
        if not term:
            continue
        normalised = normalise_text(term)
        if normalised and normalised not in seen:
            seen.add(normalised)
            candidates.append(term)

    proposals = [
        KeywordProposal(
            term=term,
            rationale="deterministic non-AI fallback",
            hop=1,
            origin="llm",
            kind="explore",
        )
        for term in candidates
    ]
    result = validator_obj.validate_keywords(
        proposals,
        existing_keywords=existing,
        exploration_budget=exploration_budget,
        max_proposals=limit,
    )
    result.used_fallback = not used_ai
    return result


# ---------------------------------------------------------------------------
# 1b. propose_and_register_explore_keywords
# ---------------------------------------------------------------------------

#: Deterministic lateral-curiosity fallback terms used when Gemini is absent.
_LATERAL_FALLBACK_TERMS = (
    "physics paradoxes",
    "cosmic origins",
    "Earth and water mysteries",
    "deep time",
    "three body problem dynamics",
)
_RECENT_VIDEO_LIMIT = 25
_POSITIVE_FEEDBACK_ACTIONS = frozenset(
    {"like", "liked", "thumbs_up", "thumbsup", "thumbs up", "👍", "made", "made_this", "made this", "i made this", "i_made_this", "🛠"}
)


def _repo_db(repo: Any) -> Any:
    """Best-effort access to the underlying Mongo database for feedback."""

    # Check raw Database-compatible objects first: attribute access on a
    # Database returns Collections rather than raising AttributeError.
    if hasattr(repo, "list_collection_names"):
        return repo
    db = getattr(repo, "db", None)
    if db is not None and hasattr(db, "list_collection_names"):
        return db
    return None


def _repo_list_keywords(repo: Any, niche: str) -> list[Any]:
    lister = getattr(repo, "list_keywords", None)
    if callable(lister):
        try:
            return list(lister(niche=niche) or [])
        except TypeError:
            try:
                return list(lister() or [])
            except Exception:  # pragma: no cover - defensive
                return []
        except Exception:  # pragma: no cover - defensive
            return []
    db = _repo_db(repo)
    if db is not None:
        try:
            docs = list(db.keywords.find({"niche": niche}))
        except Exception:  # pragma: no cover - defensive
            return []
        return [dict(doc) for doc in docs]
    return []


def _positive_feedback_video_ids(repo: Any, niche: str) -> list[str]:
    """Return video ids with positive (like/made) feedback for the niche."""

    db = _repo_db(repo)
    if db is None:
        return []
    try:
        docs = list(db.feedback.find({}))
    except Exception:
        return []
    video_ids: list[str] = []
    seen: set[str] = set()
    for doc in docs:
        action = None
        if isinstance(doc, Mapping):
            action = doc.get("action") or doc.get("feedback") or doc.get("reaction")
        else:
            action = (
                getattr(doc, "action", None)
                or getattr(doc, "feedback", None)
                or getattr(doc, "reaction", None)
            )
        if str(action or "").strip().lower() not in _POSITIVE_FEEDBACK_ACTIONS:
            continue
        doc_niche = doc.get("niche") if isinstance(doc, Mapping) else getattr(doc, "niche", None)
        if doc_niche not in (None, "") and str(doc_niche) != niche:
            continue
        video_id = doc.get("video_id") if isinstance(doc, Mapping) else getattr(doc, "video_id", None)
        if video_id is None:
            continue
        text = str(video_id).strip()
        if text and text not in seen:
            seen.add(text)
            video_ids.append(text)
    return video_ids


def _recent_curiosity_videos(repo: Any, niche: str) -> list[dict[str, Any]]:
    """Collect recent alerted or positively-rated videos for a niche."""

    entries: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(video: Any) -> None:
        entry = _as_mapping(video)
        video_id = str(entry.get("video_id") or entry.get("id") or "").strip()
        if not video_id or video_id in seen:
            return
        entry_niche = entry.get("niche")
        if entry_niche not in (None, "") and str(entry_niche) != niche:
            return
        seen.add(video_id)
        entries.append(entry)

    lister = getattr(repo, "list_videos", None)
    if callable(lister):
        try:
            alerted = list(
                lister(niche=niche, status="alerted", limit=_RECENT_VIDEO_LIMIT) or []
            )
        except TypeError:
            alerted = []
        except Exception:  # pragma: no cover - defensive
            alerted = []
        for video in alerted:
            _add(video)
    else:
        db = _repo_db(repo)
        if db is not None:
            try:
                docs = (
                    db.videos.find({"niche": niche, "status": "alerted"})
                    .sort([("published_at", -1), ("first_seen_at", -1)])
                    .limit(_RECENT_VIDEO_LIMIT)
                )
                for doc in docs:
                    _add(doc)
            except Exception:  # pragma: no cover - defensive
                pass

    getter = getattr(repo, "get_video", None)
    db = _repo_db(repo)
    for video_id in _positive_feedback_video_ids(repo, niche):
        if video_id in seen:
            continue
        video: Any = None
        if callable(getter):
            try:
                video = getter(video_id)
            except Exception:  # pragma: no cover - defensive
                video = None
        if video is None and db is not None:
            try:
                video = db.videos.find_one({"video_id": video_id})
            except Exception:  # pragma: no cover - defensive
                video = None
        if video is not None:
            _add(video)
    return entries


def _default_blocklist_terms(niche: str) -> list[str]:
    """Best-effort blocklist from config/niches.yaml for a niche."""

    try:
        from youtube_radar.config import load_config

        app_config = load_config()
        niche_cfg = app_config.niches.get(niche)
        if niche_cfg is not None:
            return list(niche_cfg.blocklist_terms)
    except Exception:  # pragma: no cover - config is optional here
        pass
    return []


def _persist_keyword(repo: Any, payload: dict[str, Any]) -> None:
    upsert = getattr(repo, "upsert_keyword", None)
    if callable(upsert):
        upsert(payload)
        return
    db = _repo_db(repo)
    if db is not None:
        db.keywords.update_one(
            {"niche": payload["niche"], "term": payload["term"]},
            {"$set": payload},
            upsert=True,
        )


def propose_and_register_explore_keywords(
    repo: Any,
    *,
    niche: str,
    client: Optional[GeminiClient] = None,
    blocklist_terms: Optional[Iterable[Any]] = None,
    max_new: int = 5,
) -> list[str]:
    """Propose lateral exploration keywords and register the valid ones.

    Reads recent alerted and positively-rated videos for ``niche`` from
    ``repo`` (their titles and tags seed lateral curiosity inspiration) plus
    the niche's existing keywords, asks :func:`propose_keywords` for fresh
    adjacent angles, and persists only proposals accepted by
    :class:`AIProposalValidator` with ``origin='llm'``, ``hop=1`` and
    ``active=True``.  Returns the newly registered terms.
    """

    niche_label = _clean_text(niche)
    if not niche_label:
        return []
    try:
        limit = max(0, int(max_new))
    except (TypeError, ValueError):
        limit = 0
    if limit == 0:
        return []

    existing_keywords = _repo_list_keywords(repo, niche_label)
    existing_terms: set[str] = set()
    for keyword in existing_keywords:
        if isinstance(keyword, str):
            raw_term = keyword
        elif isinstance(keyword, Mapping):
            raw_term = str(keyword.get("term") or keyword.get("keyword") or "")
        else:
            raw_term = str(
                getattr(keyword, "term", None)
                or getattr(keyword, "keyword", None)
                or ""
            )
        normalised = normalise_text(raw_term)
        if normalised:
            existing_terms.add(normalised)

    videos = _recent_curiosity_videos(repo, niche_label)
    winners: list[dict[str, Any]] = []
    for video in videos:
        item: dict[str, Any] = {}
        for field_name in ("video_id", "title", "tags", "finding_keyword", "topic"):
            if video.get(field_name) is not None:
                item[field_name] = video[field_name]
        if item:
            winners.append(item)

    if blocklist_terms is None:
        blocklist = _default_blocklist_terms(niche_label)
    else:
        blocklist = [
            str(term).strip()
            for term in (blocklist_terms or ())
            if str(term).strip()
        ]

    result = propose_keywords(
        niche_label,
        existing_keywords=existing_keywords,
        blocklist_terms=blocklist,
        winners=winners,
        fallback_terms=_LATERAL_FALLBACK_TERMS,
        client=client,
        exploration_budget=limit,
        max_proposals=limit,
    )

    registered: list[str] = []
    seen_new: set[str] = set(existing_terms)
    for proposal in result.accepted:
        term = _clean_text(proposal.term)
        if not term:
            continue
        normalised = normalise_text(term)
        if not normalised or normalised in seen_new:
            continue
        payload: dict[str, Any] = {
            "niche": niche_label,
            "term": term,
            "origin": "llm",
            "kind": "explore",
            "hop": 1,
            "active": True,
        }
        if proposal.parent_term:
            payload["parent_term"] = proposal.parent_term
        if proposal.rationale:
            payload["rationale"] = proposal.rationale
        _persist_keyword(repo, payload)
        seen_new.add(normalised)
        registered.append(term)
    return registered


# ---------------------------------------------------------------------------
# 2. check_relevance
# ---------------------------------------------------------------------------


def _relevance_fallback(
    entry: Mapping[str, Any],
    *,
    video_id: str,
    seed_keywords: Sequence[str],
    blocklist_terms: Sequence[str],
) -> RelevanceResult:
    title = _clean_text(entry.get("title"))
    haystack = " ".join(
        part
        for part in (
            title,
            _clean_text(entry.get("description")),
            _clean_text(entry.get("finding_keyword")),
            _clean_text(entry.get("topic")),
        )
        if part
    )
    blocked = contains_blocked_term(haystack, blocklist_terms)
    if blocked is not None:
        return RelevanceResult(
            video_id=video_id,
            title=title or None,
            relevant=False,
            confidence=0.0,
            reason=f"heuristic fallback: blocklisted term {blocked!r}",
            used_fallback=True,
        )

    normalised = normalise_text(haystack)
    matched_seed: Optional[str] = None
    for seed in seed_keywords:
        needle = normalise_text(seed)
        if needle and re.search(
            rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", normalised
        ):
            matched_seed = seed
            break
    if matched_seed is not None:
        return RelevanceResult(
            video_id=video_id,
            title=title or None,
            relevant=True,
            confidence=0.65,
            reason=f"heuristic fallback: matched seed keyword {matched_seed!r}",
            used_fallback=True,
        )
    return RelevanceResult(
        video_id=video_id,
        title=title or None,
        relevant=True,
        confidence=0.4,
        reason="heuristic fallback: no blocklist term matched",
        used_fallback=True,
    )


def check_relevance(
    items: Iterable[Any],
    *,
    niche: str = "",
    niche_description: Optional[str] = None,
    seed_keywords: Iterable[Any] = (),
    blocklist_terms: Iterable[Any] = (),
    client: Optional[GeminiClient] = None,
    batch_size: Optional[int] = None,
) -> list[RelevanceResult]:
    """Score whether videos fit a niche.

    This is a relevance/topic-fit check only -- never a fact-check and
    never a viral-score prediction.  Gemini requests are batched by
    ``config.batch_size``; any failure falls back deterministically and
    blocklisted items are always forced to irrelevant.
    """

    raw_items = list(items or ())
    if not raw_items:
        return []

    niche_label = _clean_text(niche)
    seeds = [_clean_text(s) for s in (seed_keywords or ()) if _clean_text(s)]
    blocklist = [str(term).strip() for term in (blocklist_terms or ()) if str(term).strip()]

    entries: list[tuple[str, dict[str, Any]]] = []
    for index, item in enumerate(raw_items):
        entry = _as_mapping(item)
        entries.append((_entry_id(entry, index), entry))

    size = _client_batch_size(client, batch_size)
    results: list[RelevanceResult] = []

    for chunk in _batched(entries, size):
        chunk_ids = [video_id for video_id, _ in chunk]
        ai_results: dict[str, _RelevanceItemPayload] = {}

        if _client_available(client):
            ai_items = [
                {
                    "video_id": video_id,
                    "title": _clean_text(entry.get("title")),
                    "description": _clean_text(entry.get("description")),
                    "finding_keyword": _clean_text(entry.get("finding_keyword")),
                    "channel_title": _clean_text(entry.get("channel_title")),
                }
                for video_id, entry in chunk
            ]
            prompt = (
                "Judge whether each video fits the niche topic. This is a "
                "topic-fit check only; do not fact-check claims and do not "
                "predict virality or view performance. Return JSON of the form "
                '{"results": [{"video_id": "...", "relevant": true, '
                '"confidence": 0.0, "reason": "..."}]}.\n\n'
                f"INPUT:\n{_dump_for_prompt({'niche': niche_label, 'niche_description': _clean_text(niche_description), 'seed_keywords': seeds, 'blocklist_terms': blocklist, 'videos': ai_items})}"
            )
            data = _ask_json(
                client,
                prompt,
                "You triage YouTube videos for a niche radar. " + _SYSTEM_SAFETY,
            )
            if data is not None:
                try:
                    payload = _validate_payload(
                        data, _RelevanceBatchPayload, "results"
                    )
                except Exception as exc:  # noqa: BLE001 - schema error -> fallback
                    logger.warning("relevance schema error; using fallback: %s", exc)
                else:
                    for item in payload.results:
                        if item.video_id in chunk_ids:
                            ai_results[item.video_id] = item

        chunk_results: list[RelevanceResult] = []
        for video_id, entry in chunk:
            title = _clean_text(entry.get("title")) or None
            haystack = " ".join(
                part
                for part in (
                    _clean_text(entry.get("title")),
                    _clean_text(entry.get("description")),
                    _clean_text(entry.get("finding_keyword")),
                    _clean_text(entry.get("topic")),
                )
                if part
            )
            blocked = contains_blocked_term(haystack, blocklist)
            ai_item = ai_results.get(video_id)
            if blocked is not None:
                # Blocklist protection: AI can never override the blocklist.
                chunk_results.append(
                    RelevanceResult(
                        video_id=video_id,
                        title=title,
                        relevant=False,
                        confidence=0.0,
                        reason=f"blocklisted term {blocked!r} (rule-enforced)",
                        used_fallback=True,
                    )
                )
            elif ai_item is not None:
                chunk_results.append(
                    RelevanceResult(
                        video_id=video_id,
                        title=title,
                        relevant=ai_item.relevant,
                        confidence=float(ai_item.confidence),
                        reason=ai_item.reason or "AI relevance check",
                        used_fallback=False,
                    )
                )
            else:
                chunk_results.append(
                    _relevance_fallback(
                        entry,
                        video_id=video_id,
                        seed_keywords=seeds,
                        blocklist_terms=blocklist,
                    )
                )
        results.extend(chunk_results)

    return results


# ---------------------------------------------------------------------------
# 3. group_topics
# ---------------------------------------------------------------------------


def _topic_key(entry: Mapping[str, Any]) -> tuple[str, str]:
    """Deterministic fallback grouping key + display label."""

    explicit = _clean_text(entry.get("finding_keyword")) or _clean_text(
        entry.get("topic")
    )
    if explicit:
        return normalise_text(explicit), explicit

    title = _clean_text(entry.get("title"))
    tokens = [
        token
        for token in re.findall(r"[a-zA-Z0-9']+", title.lower())
        if token and token not in _STOPWORDS and len(token) > 1
    ]
    if not tokens:
        return "uncategorized", "Uncategorized"
    selected = tokens[:2]
    return " ".join(selected), " ".join(selected).title()


def _fallback_groups(
    entries: Sequence[tuple[str, Mapping[str, Any]]],
) -> list[TopicGroup]:
    grouped: dict[str, tuple[str, list[str]]] = {}
    order: list[str] = []
    for video_id, entry in entries:
        key, label = _topic_key(entry)
        if key not in grouped:
            grouped[key] = (label, [])
            order.append(key)
        label_map, ids = grouped[key]
        if video_id not in ids:
            ids.append(video_id)
    groups = [
        TopicGroup(
            topic=grouped[key][0],
            video_ids=grouped[key][1],
            summary=(
                f"Deterministic fallback group of {len(grouped[key][1])} "
                "video(s) sharing a topic"
            ),
            used_fallback=True,
        )
        for key in order
    ]
    groups.sort(key=lambda group: (-len(group.video_ids), group.topic.lower()))
    return groups


def group_topics(
    items: Iterable[Any],
    *,
    niche: str = "",
    client: Optional[GeminiClient] = None,
    batch_size: Optional[int] = None,
    max_groups: Optional[int] = None,
) -> list[TopicGroup]:
    """Group videos into topic clusters.

    Gemini groups each batch by ``config.batch_size``; any failure falls
    back to deterministic grouping by ``finding_keyword`` / shared title
    tokens.  Items the AI leaves out are grouped deterministically so no
    video is dropped.
    """

    raw_items = list(items or ())
    if not raw_items:
        return []

    niche_label = _clean_text(niche)
    entries: list[tuple[str, dict[str, Any]]] = []
    for index, item in enumerate(raw_items):
        entry = _as_mapping(item)
        entries.append((_entry_id(entry, index), entry))

    size = _client_batch_size(client, batch_size)
    merged: dict[str, TopicGroup] = {}
    merged_order: list[str] = []

    for chunk in _batched(entries, size):
        chunk_ids = [video_id for video_id, _ in chunk]
        chunk_id_set = set(chunk_ids)
        ai_groups: list[TopicGroup] = []
        covered: set[str] = set()

        if _client_available(client):
            ai_items = [
                {
                    "video_id": video_id,
                    "title": _clean_text(entry.get("title")),
                    "finding_keyword": _clean_text(entry.get("finding_keyword")),
                }
                for video_id, entry in chunk
            ]
            prompt = (
                "Group these videos into topic clusters. Use the shared topic, "
                "not exact titles. Return JSON of the form "
                '{"topics": [{"topic": "...", "video_ids": ["..."], '
                '"summary": "..."}]}.\n\n'
                f"INPUT:\n{_dump_for_prompt({'niche': niche_label, 'videos': ai_items})}"
            )
            data = _ask_json(
                client,
                prompt,
                "You group YouTube videos by shared topic. " + _SYSTEM_SAFETY,
            )
            if data is not None:
                try:
                    payload = _validate_payload(data, _TopicBatchPayload, "topics")
                except Exception as exc:  # noqa: BLE001 - schema error -> fallback
                    logger.warning("topic grouping schema error; using fallback: %s", exc)
                else:
                    for group in payload.topics:
                        valid_ids = [
                            video_id
                            for video_id in group.video_ids
                            if video_id in chunk_id_set and video_id not in covered
                        ]
                        if not valid_ids:
                            continue
                        covered.update(valid_ids)
                        ai_groups.append(
                            TopicGroup(
                                topic=_clean_text(group.topic),
                                video_ids=valid_ids,
                                summary=_clean_text(group.summary),
                                used_fallback=False,
                            )
                        )

        chunk_groups = ai_groups
        uncovered = [
            (video_id, entry)
            for video_id, entry in chunk
            if video_id not in covered
        ]
        if uncovered:
            chunk_groups.extend(_fallback_groups(uncovered))

        for group in chunk_groups:
            key = normalise_text(group.topic) or "uncategorized"
            if key in merged:
                existing = merged[key]
                for video_id in group.video_ids:
                    if video_id not in existing.video_ids:
                        existing.video_ids.append(video_id)
                if group.used_fallback and not existing.summary:
                    existing.summary = group.summary
            else:
                merged[key] = group.model_copy(deep=True)
                merged_order.append(key)

    groups = [merged[key] for key in merged_order]
    groups.sort(key=lambda group: (-len(group.video_ids), group.topic.lower()))

    if max_groups is not None and max_groups > 0 and len(groups) > max_groups:
        kept = groups[: max_groups - 1]
        rest = groups[max_groups - 1 :]
        overflow_ids: list[str] = []
        for group in rest:
            for video_id in group.video_ids:
                if video_id not in overflow_ids:
                    overflow_ids.append(video_id)
        kept.append(
            TopicGroup(
                topic="Other topics",
                video_ids=overflow_ids,
                summary="Additional topics beyond the grouping limit",
                used_fallback=True,
            )
        )
        groups = kept

    return groups


# ---------------------------------------------------------------------------
# 4. generate_idea_card
# ---------------------------------------------------------------------------


def _idea_card_fallback(
    entry: Mapping[str, Any],
    *,
    niche: str,
    source_video_id: Optional[str],
    source_title: Optional[str],
) -> IdeaCard:
    channel = _clean_text(entry.get("channel_title"))
    finding_keyword = _clean_text(entry.get("finding_keyword"))
    niche_label = _clean_text(niche)
    topic = source_title or finding_keyword or niche_label or "this topic"
    title = f"My take on: {topic}" if source_title else f"Idea for {niche_label or topic}"
    hook = (
        f"Open with the question behind \"{topic}\" and explain why it "
        "matters to viewers right now."
    )
    angle = (
        f"Break down the core idea behind \"{topic}\" and connect it to "
        f"{niche_label or 'the niche'} in a way the source video did not cover."
    )
    key_points: list[str] = []
    if source_title:
        key_points.append(f"Source video: {source_title}")
    if channel:
        key_points.append(f"Reference channel: {channel}")
    if finding_keyword:
        key_points.append(f"Discovery keyword: {finding_keyword}")
    key_points.append(
        f"Add original context and a clear takeaway for {niche_label or 'the audience'}."
    )
    summary = (
        f"Deterministic non-AI idea card for {niche_label or 'this niche'}."
    )
    return IdeaCard(
        title=title,
        hook=hook,
        angle=angle,
        key_points=key_points,
        summary=summary,
        source_video_id=source_video_id,
        source_title=source_title,
        niche=niche_label or None,
        used_fallback=True,
    )


def generate_idea_card(
    subject: Any,
    *,
    niche: str = "",
    related_videos: Iterable[Any] = (),
    client: Optional[GeminiClient] = None,
) -> IdeaCard:
    """Write an idea card for the owner's own take on a video/topic.

    Gemini may draft the card from Pydantic-validated JSON; on any failure
    a deterministic non-AI card is built from the subject's title, channel
    and finding keyword.  The AI is never asked to fact-check or predict a
    viral score.
    """

    entry = _as_mapping(subject)
    source_title = _clean_text(entry.get("title")) or None
    if source_title is None and isinstance(subject, str):
        source_title = _clean_text(subject) or None
    source_video_id_raw = entry.get("video_id") or entry.get("id")
    source_video_id = (
        str(source_video_id_raw).strip() if source_video_id_raw else None
    )
    niche_label = _clean_text(niche)

    related: list[dict[str, Any]] = []
    for related_item in related_videos or ():
        related_entry = _as_mapping(related_item)
        related.append(
            {
                "video_id": _entry_id(related_entry, len(related)),
                "title": _clean_text(related_entry.get("title")),
                "finding_keyword": _clean_text(related_entry.get("finding_keyword")),
            }
        )

    if _client_available(client):
        subject_info = {
            "video_id": source_video_id,
            "title": source_title,
            "channel_title": _clean_text(entry.get("channel_title")),
            "finding_keyword": _clean_text(entry.get("finding_keyword")),
            "url": _clean_text(entry.get("url")),
        }
        prompt = (
            "Write an idea card for the owner's own YouTube take inspired by "
            "this video. Include an original angle and useful key points. Do "
            "not fact-check and do not predict viral performance. Return JSON "
            'of the form {"title": "...", "hook": "...", "angle": "...", '
            '"key_points": ["..."], "summary": "..."}.\n\n'
            f"INPUT:\n{_dump_for_prompt({'niche': niche_label, 'subject': subject_info, 'related_videos': related})}"
        )
        data = _ask_json(
            client,
            prompt,
            "You draft YouTube idea cards. " + _SYSTEM_SAFETY,
        )
        if data is not None:
            try:
                payload = _IdeaCardPayload.model_validate(data)
            except Exception as exc:  # noqa: BLE001 - schema error -> fallback
                logger.warning("idea card schema error; using fallback: %s", exc)
            else:
                return IdeaCard(
                    title=payload.title,
                    hook=payload.hook,
                    angle=payload.angle,
                    key_points=list(payload.key_points),
                    summary=payload.summary,
                    source_video_id=source_video_id,
                    source_title=source_title,
                    niche=niche_label or None,
                    used_fallback=False,
                )

    return _idea_card_fallback(
        entry,
        niche=niche_label,
        source_video_id=source_video_id,
        source_title=source_title,
    )
