"""YouTube autocomplete experiments for expanding niche templates.

Section 11 lists "autocomplete experiments" as a Phase 5 item.  The idea is
to turn the niche templates from Section 4 (for example
``what if you fell into [object]``) into concrete ``explore`` keyword
candidates using YouTube's public autocomplete suggestions.

The client is a thin ``httpx`` wrapper with injectable ``transport`` (so tests
use ``httpx.MockTransport``) and supports both sync and async usage.  Every
candidate is validated through :class:`AIProposalValidator`, so suggestions
stay ``origin="llm"`` / ``kind="explore"``, respect the exploration budget,
hop cap, blocklist and deduplication, and never fail hard when the network
is unavailable.
"""

from __future__ import annotations

import itertools
import json
import logging
import re
import time
from typing import Any, Iterable, Mapping, Optional, Sequence

import httpx

from youtube_radar.ai.validator import (
    DEFAULT_MAX_HOPS,
    AIProposalValidator,
    KeywordProposal,
)

logger = logging.getLogger(__name__)

DEFAULT_AUTOCOMPLETE_URL = "https://suggestqueries.google.com/complete/search"
DEFAULT_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_SUGGESTIONS = 10
DEFAULT_MAX_QUERIES_PER_TEMPLATE = 10
DEFAULT_MAX_RETRIES = 1
DEFAULT_RETRY_BACKOFF_SECONDS = 0.1

_PLACEHOLDER_RE = re.compile(r"\[([^\[\]]+)\]|\{([^{}]+)\}")
_WHITESPACE_RE = re.compile(r"\s+")

__all__ = [
    "AutocompleteError",
    "DEFAULT_AUTOCOMPLETE_URL",
    "DEFAULT_MAX_SUGGESTIONS",
    "DEFAULT_MAX_QUERIES_PER_TEMPLATE",
    "YouTubeAutocompleteClient",
    "expand_templates_with_autocomplete",
    "parse_autocomplete_response",
]


class AutocompleteError(RuntimeError):
    """Raised when the autocomplete endpoint fails or returns garbage."""


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


def _extract_suggestions(node: Any) -> list[str]:
    suggestions: list[str] = []
    if isinstance(node, str):
        cleaned = _WHITESPACE_RE.sub(" ", node).strip()
        if cleaned:
            suggestions.append(cleaned)
        return suggestions
    if isinstance(node, Mapping):
        for key in ("suggestions", "results", "queries", "items"):
            value = node.get(key)
            if value is not None:
                suggestions.extend(_extract_suggestions(value))
                return suggestions
        # A suggestion object such as {"suggestion": "..."} or {"query": ...}.
        for key in ("suggestion", "query", "term", "text"):
            value = node.get(key)
            if isinstance(value, str) and value.strip():
                suggestions.append(_WHITESPACE_RE.sub(" ", value).strip())
                return suggestions
        return suggestions
    if isinstance(node, (list, tuple)):
        for item in node:
            if isinstance(item, str):
                suggestions.extend(_extract_suggestions(item))
            elif isinstance(item, (list, tuple)) and item:
                # Standard shape: ["suggestion text", 0, [metadata...]]
                first = item[0]
                if isinstance(first, str):
                    suggestions.extend(_extract_suggestions(first))
                elif isinstance(first, Mapping):
                    suggestions.extend(_extract_suggestions(first))
            elif isinstance(item, Mapping):
                suggestions.extend(_extract_suggestions(item))
        return suggestions
    return suggestions


def _dedupe_suggestions(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        text = _WHITESPACE_RE.sub(" ", str(item)).strip()
        if not text:
            continue
        marker = text.lower()
        if marker in seen:
            continue
        seen.add(marker)
        result.append(text)
    return result


def parse_autocomplete_response(body: Any) -> list[str]:
    """Parse YouTube autocomplete JSON or JSONP into a list of suggestions.

    Handles the ``client=firefox`` JSON array shape
    ``["query", [["suggestion", 0], ...]]`` as well as the
    ``window.google.ac.h(["query", [...], {...}])`` JSONP shape returned by
    ``client=youtube``.  Raises :class:`AutocompleteError` on unparseable
    payloads.
    """

    if isinstance(body, (bytes, bytearray)):
        try:
            text = body.decode("utf-8", errors="replace")
        except Exception as exc:  # pragma: no cover - defensive
            raise AutocompleteError(f"could not decode autocomplete body: {exc}") from exc
    elif isinstance(body, str):
        text = body
    else:
        return _dedupe_suggestions(_extract_suggestions(body))

    candidate = text.lstrip("\ufeff").strip()
    if not candidate:
        return []

    data: Any = None
    try:
        data = json.loads(candidate)
    except (ValueError, TypeError):
        # JSONP: window.google.ac.h([...]);  or  google.ac.h([...]);
        start = candidate.find("[")
        end = candidate.rfind("]")
        if start < 0 or end <= start:
            raise AutocompleteError(
                "autocomplete response was not JSON or JSONP"
            )
        payload = candidate[start : end + 1]
        try:
            data = json.loads(payload)
        except (ValueError, TypeError) as exc:
            raise AutocompleteError(
                f"autocomplete response contained invalid JSON: {exc}"
            ) from exc

    if isinstance(data, Mapping):
        # Wrapped shape: {"query": ..., "suggestions": [...]}
        return _dedupe_suggestions(_extract_suggestions(data))
    if isinstance(data, (list, tuple)):
        if len(data) >= 2:
            # data[0] is the echoed query; data[1] holds the suggestions.
            suggestions = _extract_suggestions(data[1])
            # Some endpoints nest results directly in data.
            if not suggestions and len(data) > 2:
                suggestions = _extract_suggestions(data[2])
            return _dedupe_suggestions(suggestions)
        return _dedupe_suggestions(_extract_suggestions(data))
    return []


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class YouTubeAutocompleteClient:
    """Sync/async client for YouTube's autocomplete endpoint.

    ``transport`` (an ``httpx.BaseTransport`` / ``httpx.AsyncBaseTransport``,
    e.g. ``httpx.MockTransport``) is injected into both the sync and async
    clients so tests never touch the network.  ``client`` / ``async_client``
    allow passing pre-built ``httpx`` clients instead.
    """

    def __init__(
        self,
        *,
        transport: Optional[httpx.BaseTransport] = None,
        async_transport: Optional[httpx.AsyncBaseTransport] = None,
        client: Optional[httpx.Client] = None,
        async_client: Optional[httpx.AsyncClient] = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        language: str = "en",
        region_code: str = "US",
        base_url: str = DEFAULT_AUTOCOMPLETE_URL,
        client_name: str = "youtube",
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
        headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        self.transport = transport
        self.async_transport = async_transport if async_transport is not None else transport
        self._client = client
        self._async_client = async_client
        self._owns_client = client is None
        self._owns_async_client = async_client is None
        self.timeout = float(timeout)
        self.language = str(language or "en").strip() or "en"
        self.region_code = str(region_code or "US").strip() or "US"
        self.base_url = str(
            base_url or DEFAULT_AUTOCOMPLETE_URL
        ).strip() or DEFAULT_AUTOCOMPLETE_URL
        self.client_name = str(client_name or "youtube").strip() or "youtube"
        self.max_retries = int(max_retries)
        self.retry_backoff_seconds = float(retry_backoff_seconds)
        self.headers = dict(headers or {})

    # -- lifecycle ------------------------------------------------------- #
    @property
    def endpoint(self) -> str:
        return self.base_url

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                timeout=self.timeout,
                transport=self.transport,
                headers=self.headers or None,
            )
            self._owns_client = True
        return self._client

    def _get_async_client(self) -> httpx.AsyncClient:
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(
                timeout=self.timeout,
                transport=self.async_transport,
                headers=self.headers or None,
            )
            self._owns_async_client = True
        return self._async_client

    def close(self) -> None:
        if self._client is not None and self._owns_client:
            self._client.close()
        self._client = None

    async def aclose(self) -> None:
        if self._async_client is not None and self._owns_async_client:
            await self._async_client.aclose()
        self._async_client = None

    def __enter__(self) -> "YouTubeAutocompleteClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    async def __aenter__(self) -> "YouTubeAutocompleteClient":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    # -- request building ------------------------------------------------ #
    def _build_params(
        self,
        query: str,
        *,
        language: Optional[str] = None,
        region_code: Optional[str] = None,
    ) -> dict[str, str]:
        return {
            "client": self.client_name,
            "ds": "yt",
            "hl": str(language or self.language),
            "gl": str(region_code or self.region_code),
            "q": query,
        }

    def _parse(self, response: httpx.Response) -> list[str]:
        try:
            body: Any = response.text
        except Exception:  # pragma: no cover - defensive
            body = response.content
        return parse_autocomplete_response(body)

    # -- sync ------------------------------------------------------------ #
    def suggest(
        self,
        query: str,
        *,
        language: Optional[str] = None,
        region_code: Optional[str] = None,
        max_suggestions: Optional[int] = None,
    ) -> list[str]:
        """Return autocomplete suggestions for ``query`` (sync)."""

        cleaned = _WHITESPACE_RE.sub(" ", str(query or "")).strip()
        if not cleaned:
            return []
        params = self._build_params(
            cleaned, language=language, region_code=region_code
        )
        attempts = self.max_retries + 1
        last_error: Optional[AutocompleteError] = None
        for attempt in range(attempts):
            try:
                response = self._get_client().get(self.endpoint, params=params)
            except httpx.TimeoutException as exc:
                last_error = AutocompleteError(f"autocomplete request timed out: {exc}")
            except httpx.HTTPError as exc:
                last_error = AutocompleteError(f"autocomplete transport error: {exc}")
            else:
                if response.status_code >= 400:
                    error = AutocompleteError(
                        f"autocomplete HTTP {response.status_code}: "
                        f"{response.text[:200]}"
                    )
                    if response.status_code == 429 or response.status_code >= 500:
                        last_error = error
                    else:
                        raise error
                else:
                    suggestions = self._parse(response)
                    if max_suggestions is not None:
                        suggestions = suggestions[: max(0, int(max_suggestions))]
                    return suggestions
            if attempt < attempts - 1:
                backoff = self.retry_backoff_seconds * (2 ** attempt)
                if backoff > 0:
                    time.sleep(backoff)
        assert last_error is not None
        raise last_error

    def suggest_many(
        self,
        queries: Sequence[str],
        *,
        language: Optional[str] = None,
        region_code: Optional[str] = None,
        max_suggestions: Optional[int] = None,
        dedupe: bool = True,
    ) -> list[str]:
        collected: list[str] = []
        for query in queries or ():
            collected.extend(
                self.suggest(
                    query,
                    language=language,
                    region_code=region_code,
                    max_suggestions=max_suggestions,
                )
            )
        return _dedupe_suggestions(collected) if dedupe else collected

    # -- async ----------------------------------------------------------- #
    async def asuggest(
        self,
        query: str,
        *,
        language: Optional[str] = None,
        region_code: Optional[str] = None,
        max_suggestions: Optional[int] = None,
    ) -> list[str]:
        """Return autocomplete suggestions for ``query`` (async)."""

        import asyncio

        cleaned = _WHITESPACE_RE.sub(" ", str(query or "")).strip()
        if not cleaned:
            return []
        params = self._build_params(
            cleaned, language=language, region_code=region_code
        )
        attempts = self.max_retries + 1
        last_error: Optional[AutocompleteError] = None
        for attempt in range(attempts):
            try:
                response = await self._get_async_client().get(
                    self.endpoint, params=params
                )
            except httpx.TimeoutException as exc:
                last_error = AutocompleteError(f"autocomplete request timed out: {exc}")
            except httpx.HTTPError as exc:
                last_error = AutocompleteError(f"autocomplete transport error: {exc}")
            else:
                if response.status_code >= 400:
                    error = AutocompleteError(
                        f"autocomplete HTTP {response.status_code}: "
                        f"{response.text[:200]}"
                    )
                    if response.status_code == 429 or response.status_code >= 500:
                        last_error = error
                    else:
                        raise error
                else:
                    suggestions = self._parse(response)
                    if max_suggestions is not None:
                        suggestions = suggestions[: max(0, int(max_suggestions))]
                    return suggestions
            if attempt < attempts - 1:
                backoff = self.retry_backoff_seconds * (2 ** attempt)
                if backoff > 0:
                    await asyncio.sleep(backoff)
        assert last_error is not None
        raise last_error

    async def asuggest_many(
        self,
        queries: Sequence[str],
        *,
        language: Optional[str] = None,
        region_code: Optional[str] = None,
        max_suggestions: Optional[int] = None,
        dedupe: bool = True,
    ) -> list[str]:
        collected: list[str] = []
        for query in queries or ():
            collected.extend(
                await self.asuggest(
                    query,
                    language=language,
                    region_code=region_code,
                    max_suggestions=max_suggestions,
                )
            )
        return _dedupe_suggestions(collected) if dedupe else collected


# ---------------------------------------------------------------------------
# Template expansion
# ---------------------------------------------------------------------------


def _template_placeholders(template: str) -> list[str]:
    names: list[str] = []
    for match in _PLACEHOLDER_RE.finditer(template):
        name = (match.group(1) or match.group(2) or "").strip()
        if name and name.lower() not in {n.lower() for n in names}:
            names.append(name)
    return names


def _clean_query(text: str) -> str:
    query = _WHITESPACE_RE.sub(" ", str(text)).strip()
    # Drop trailing dangling prepositions left after stripping a placeholder.
    return query.strip(" -:,")


def _substitute(template: str, mapping: Mapping[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        name = (match.group(1) or match.group(2) or "").strip()
        return mapping.get(name.lower(), "")

    return _clean_query(_PLACEHOLDER_RE.sub(replace, template))


def _expand_template_queries(
    template: str,
    *,
    placeholders: Optional[Mapping[str, Iterable[str]]],
    values: Optional[Iterable[str]],
    max_queries: int,
) -> list[str]:
    """Build the autocomplete queries for one template."""

    cleaned_template = _clean_query(template)
    names = _template_placeholders(cleaned_template)
    if not names:
        return [cleaned_template] if cleaned_template else []

    lookup: dict[str, list[str]] = {}
    if placeholders:
        for name, raw in placeholders.items():
            if isinstance(raw, str):
                items = [raw]
            else:
                items = [str(item) for item in (raw or ())]
            cleaned_items = [
                _WHITESPACE_RE.sub(" ", item).strip()
                for item in items
                if str(item).strip()
            ]
            if cleaned_items:
                lookup[str(name).strip().lower()] = cleaned_items
    default_values: list[str] = []
    if values is not None:
        if isinstance(values, str):
            values = [values]
        default_values = [
            _WHITESPACE_RE.sub(" ", str(item)).strip()
            for item in values
            if str(item).strip()
        ]

    value_lists: list[list[str]] = []
    for name in names:
        candidates = lookup.get(name.lower())
        if not candidates:
            candidates = default_values or [""]
        value_lists.append(candidates)

    queries: list[str] = []
    seen: set[str] = set()
    for combination in itertools.product(*value_lists):
        mapping = {
            name.lower(): (value or "")
            for name, value in zip(names, combination)
        }
        query = _substitute(cleaned_template, mapping)
        if not query:
            continue
        marker = query.lower()
        if marker in seen:
            continue
        seen.add(marker)
        queries.append(query)
        if len(queries) >= max(1, int(max_queries)):
            break
    if not queries:
        stripped = _substitute(
            cleaned_template, {name.lower(): "" for name in names}
        )
        if stripped:
            queries.append(stripped)
    return queries


def expand_templates_with_autocomplete(
    templates: Iterable[str],
    client: Optional[YouTubeAutocompleteClient] = None,
    *,
    transport: Optional[httpx.BaseTransport] = None,
    placeholders: Optional[Mapping[str, Iterable[str]]] = None,
    values: Optional[Iterable[str]] = None,
    language: Optional[str] = None,
    region_code: Optional[str] = None,
    max_suggestions_per_query: int = DEFAULT_MAX_SUGGESTIONS,
    max_queries_per_template: int = DEFAULT_MAX_QUERIES_PER_TEMPLATE,
    max_candidates: Optional[int] = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
    existing_keywords: Iterable[Any] = (),
    blocklist_terms: Iterable[Any] = (),
    exploration_budget: Optional[int] = None,
    validator: Optional[AIProposalValidator] = None,
    max_hops: int = DEFAULT_MAX_HOPS,
    niche: Optional[str] = None,
    raise_on_error: bool = False,
) -> list[KeywordProposal]:
    """Expand niche templates into validated ``explore`` keyword candidates.

    Each template placeholder (``[object]`` / ``{object}``) is filled from
    ``placeholders`` or ``values``; with no fill values the stripped template
    is used as an autocomplete prefix (for example
    ``what if you fell into`` -> ``what if you fell into a black hole``).
    Suggestions are deduplicated and validated through
    :class:`AIProposalValidator` (origin ``llm``, kind ``explore``,
    exploration budget, blocklist, hop limit) so only candidates that may be
    added as exploration keywords are returned.

    Network failures are reported per query and skipped unless
    ``raise_on_error=True`` -- autocomplete is an experiment, never a hard
    dependency.
    """

    if isinstance(templates, str):
        template_list = [templates]
    else:
        template_list = [str(t) for t in (templates or ()) if str(t).strip()]
    if not template_list:
        return []

    owns_client = client is None
    if client is None:
        client = YouTubeAutocompleteClient(
            transport=transport,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
        )

    existing_list = list(existing_keywords or ())
    if validator is None:
        budget = exploration_budget
        if budget is None and not existing_list:
            budget = max_candidates if max_candidates is not None else 10
        validator = AIProposalValidator(
            existing_keywords=existing_list,
            blocklist_terms=blocklist_terms,
            exploration_budget=budget,
            max_hops=max_hops,
        )

    candidate_mappings: list[dict[str, Any]] = []
    seen_terms: set[str] = set()
    try:
        for template in template_list:
            queries = _expand_template_queries(
                template,
                placeholders=placeholders,
                values=values,
                max_queries=max_queries_per_template,
            )
            for query in queries:
                try:
                    suggestions = client.suggest(
                        query,
                        language=language,
                        region_code=region_code,
                        max_suggestions=max_suggestions_per_query,
                    )
                except Exception as exc:  # noqa: BLE001 - experiments must not break
                    if raise_on_error:
                        raise
                    logger.warning(
                        "autocomplete failed for query %r; skipping: %s",
                        query,
                        exc,
                    )
                    continue
                for suggestion in suggestions or ():
                    term = _WHITESPACE_RE.sub(" ", str(suggestion)).strip()
                    if not term:
                        continue
                    marker = term.lower()
                    if marker in seen_terms:
                        continue
                    seen_terms.add(marker)
                    candidate_mappings.append(
                        {
                            "term": term,
                            "origin": "llm",
                            "kind": "explore",
                            "hop": 1,
                            "parent_term": None,
                            "rationale": (
                                f"autocomplete suggestion for template "
                                f"{template!r} (query={query!r})"
                            ),
                            "confidence": 0.6 if query.lower() in term.lower() else 0.4,
                        }
                    )
    finally:
        if owns_client:
            client.close()

    if not candidate_mappings:
        return []

    validation_kwargs: dict[str, Any] = {}
    if existing_list:
        validation_kwargs["existing_keywords"] = existing_list
    if max_candidates is not None:
        validation_kwargs["max_proposals"] = int(max_candidates)
    result = validator.validate_keywords(candidate_mappings, **validation_kwargs)
    return list(result.accepted)
