"""Optional Gemini client and configuration for YouTube Radar.

Gemini is a strictly optional add-on: every caller in :mod:`youtube_radar.ai`
must keep working when no API key is configured, the AI layer is disabled,
or a request fails (HTTP error, timeout, malformed JSON, schema error).
The client therefore exposes a *safe* :meth:`GeminiClient.generate_json`
that returns ``None`` on any failure instead of propagating exceptions, plus
a lower-level :meth:`GeminiClient.generate_content` that raises
:class:`GeminiError` cleanly.

Only ``generateContent`` with JSON mode is used.  The model name comes from
``AIConfig.model`` (e.g. ``"gemini-2.5-flash"``).  The AI is never allowed
to change rewards, feedback, the blocklist, or validation limits; see
:mod:`youtube_radar.ai.validator`.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Mapping, Optional, Sequence

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-flash-lite-latest"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_TIMEOUT_SECONDS = 20.0
DEFAULT_BATCH_SIZE = 10
DEFAULT_MAX_OUTPUT_TOKENS = 2048
DEFAULT_MAX_RETRIES = 1
DEFAULT_RETRY_BACKOFF_SECONDS = 0.1

__all__ = [
    "AINotConfiguredError",
    "AIResponseError",
    "AIConfig",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_GEMINI_BASE_URL",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "DEFAULT_TIMEOUT_SECONDS",
    "GeminiClient",
    "GeminiError",
    "parse_json_text",
]


class GeminiError(RuntimeError):
    """Base error raised by the low-level Gemini client."""


class AINotConfiguredError(GeminiError):
    """Raised when AI is disabled or no API key is configured."""


class AIResponseError(GeminiError):
    """Raised when Gemini returns an HTTP, transport, or protocol error."""


def _normalise_bounds(value: Any) -> tuple[float, float]:
    """Normalise an owner-set threshold bound to a ``(min, max)`` tuple."""

    if isinstance(value, Mapping):
        low = value.get("min", value.get("min_value", value.get("lower")))
        high = value.get("max", value.get("max_value", value.get("upper")))
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        low, high = value
    else:  # pragma: no cover - defensive
        raise ValueError(f"invalid threshold bounds: {value!r}")

    if low is None or high is None:
        raise ValueError(f"threshold bounds need both min and max: {value!r}")
    low_f = float(low)
    high_f = float(high)
    if low_f > high_f:
        raise ValueError(f"threshold bounds min ({low_f}) > max ({high_f})")
    return (low_f, high_f)


class AIConfig(BaseModel):
    """Configuration for the optional Gemini layer.

    ``auto_apply_thresholds`` defaults to ``False``: the AI only suggests
    threshold changes and the owner approves them.  When set to ``True``,
    :class:`~youtube_radar.ai.validator.AIProposalValidator` enforces the
    owner-set ``threshold_bounds``, the 20% per-week change cap, and the
    minimum-rating gate before anything is applied.
    """

    model_config = ConfigDict(extra="ignore")

    enabled: bool = True
    model: str = DEFAULT_GEMINI_MODEL
    api_key: str = ""
    base_url: str = DEFAULT_GEMINI_BASE_URL
    timeout_seconds: float = Field(default=DEFAULT_TIMEOUT_SECONDS, gt=0)
    max_retries: int = Field(default=DEFAULT_MAX_RETRIES, ge=0)
    retry_backoff_seconds: float = Field(
        default=DEFAULT_RETRY_BACKOFF_SECONDS, ge=0
    )
    batch_size: int = Field(default=DEFAULT_BATCH_SIZE, ge=1)
    temperature: float = Field(default=0.2, ge=0, le=2)
    max_output_tokens: Optional[int] = Field(
        default=DEFAULT_MAX_OUTPUT_TOKENS, gt=0
    )

    # -- Threshold auto-apply policy (owner-controlled limits) ---------- #
    auto_apply_thresholds: bool = False
    exploration_share: float = Field(default=0.1, ge=0, le=1)
    min_ratings_for_auto_apply: int = Field(default=30, ge=0)
    max_weekly_threshold_change_fraction: float = Field(
        default=0.2, gt=0, le=1
    )
    threshold_bounds: dict[str, tuple[float, float]] = Field(
        default_factory=dict
    )

    @field_validator("api_key", mode="before")
    @classmethod
    def _clean_api_key(cls, value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip()

    @field_validator("model", mode="before")
    @classmethod
    def _clean_model(cls, value: Any) -> str:
        if value is None:
            return DEFAULT_GEMINI_MODEL
        cleaned = str(value).strip()
        return cleaned or DEFAULT_GEMINI_MODEL

    @field_validator("base_url", mode="before")
    @classmethod
    def _clean_base_url(cls, value: Any) -> str:
        if value is None:
            return DEFAULT_GEMINI_BASE_URL
        cleaned = str(value).strip().rstrip("/")
        return cleaned or DEFAULT_GEMINI_BASE_URL

    @field_validator("threshold_bounds", mode="before")
    @classmethod
    def _clean_bounds(cls, value: Any) -> dict[str, tuple[float, float]]:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError("threshold_bounds must be a mapping of key -> (min, max)")
        return {str(key): _normalise_bounds(bounds) for key, bounds in value.items()}

    # -- Convenience ----------------------------------------------------- #
    @property
    def is_configured(self) -> bool:
        """Whether AI is enabled and has a non-empty API key."""

        return bool(self.enabled and self.api_key and self.model)

    @property
    def is_available(self) -> bool:
        """Alias for :attr:`is_configured`."""

        return self.is_configured

    @classmethod
    def from_settings(cls, settings: Any = None, **overrides: Any) -> "AIConfig":
        """Build a config from app ``Settings`` (uses ``gemini_api_key``)."""

        api_key = ""
        if settings is not None:
            api_key = str(getattr(settings, "gemini_api_key", "") or "").strip()
        values: dict[str, Any] = {"api_key": api_key}
        values.update(overrides)
        return cls(**values)


_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def parse_json_text(text: str) -> Any:
    """Parse JSON returned by the model.

    Handles plain JSON as well as JSON wrapped in markdown code fences.
    Raises ``ValueError`` if the text is not valid JSON; callers translate
    that into the non-AI fallback path.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty model response")
    candidate = text.strip()
    fence = _FENCE_RE.search(candidate)
    if fence:
        candidate = fence.group(1).strip()

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    # Fallback: locate the outermost JSON object/array inside extra prose.
    starts = [idx for idx in (candidate.find("{"), candidate.find("[")) if idx >= 0]
    if not starts:
        raise ValueError("model response did not contain JSON")
    start = min(starts)
    opener = candidate[start]
    closer = "}" if opener == "{" else "]"
    end = candidate.rfind(closer)
    if end <= start:
        raise ValueError("model response contained incomplete JSON")
    try:
        return json.loads(candidate[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in model response: {exc}") from exc


class GeminiClient:
    """Minimal sync ``httpx`` wrapper around Gemini ``generateContent``.

    The client accepts an injectable ``transport`` (for example
    ``httpx.MockTransport`` in tests) or a pre-built ``httpx.Client``.
    ``generate_content`` raises :class:`GeminiError` subclasses cleanly;
    :meth:`generate_json` never raises and returns ``None`` on any failure
    so callers always fall back to deterministic non-AI behaviour.
    """

    def __init__(
        self,
        config: Optional[AIConfig] = None,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        transport: Optional[httpx.BaseTransport] = None,
        client: Optional[httpx.Client] = None,
        timeout: Optional[float] = None,
    ) -> None:
        resolved = config or AIConfig()
        updates: dict[str, Any] = {}
        if api_key is not None:
            updates["api_key"] = api_key
        if model is not None:
            updates["model"] = model
        if timeout is not None:
            updates["timeout_seconds"] = timeout
        if updates:
            resolved = resolved.model_copy(update=updates)
        self.config = resolved
        self._transport = transport
        self._client = client
        self._owns_client = client is None

    # -- lifecycle ------------------------------------------------------- #
    @property
    def available(self) -> bool:
        return self.config.is_configured

    @property
    def endpoint(self) -> str:
        return f"{self.config.base_url.rstrip('/')}/models/{self.config.model}:generateContent"

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                timeout=self.config.timeout_seconds,
                transport=self._transport,
            )
            self._owns_client = True
        return self._client

    def close(self) -> None:
        if self._client is not None and self._owns_client:
            self._client.close()
            self._client = None

    def __enter__(self) -> "GeminiClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- request building ------------------------------------------------ #
    def _build_payload(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        json_mode: bool = True,
        temperature: Optional[float] = None,
        response_schema: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        generation_config: dict[str, Any] = {
            "temperature": (
                self.config.temperature if temperature is None else float(temperature)
            ),
        }
        if self.config.max_output_tokens is not None:
            generation_config["maxOutputTokens"] = self.config.max_output_tokens
        if json_mode:
            generation_config["responseMimeType"] = "application/json"
        if response_schema is not None:
            generation_config["responseSchema"] = dict(response_schema)

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": generation_config,
        }
        if system_instruction:
            payload["systemInstruction"] = {
                "parts": [{"text": system_instruction}]
            }
        return payload

    @staticmethod
    def _extract_text(data: Any) -> str:
        if not isinstance(data, Mapping):
            raise AIResponseError("Gemini response was not a JSON object")
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            feedback = data.get("promptFeedback") or {}
            block_reason = (
                feedback.get("blockReason") if isinstance(feedback, Mapping) else None
            )
            if block_reason:
                raise AIResponseError(f"Gemini blocked prompt: {block_reason}")
            raise AIResponseError("Gemini response contained no candidates")

        first = candidates[0]
        if not isinstance(first, Mapping):
            raise AIResponseError("Gemini candidate was malformed")
        finish_reason = first.get("finishReason")
        content = first.get("content")
        parts = content.get("parts") if isinstance(content, Mapping) else None
        if not isinstance(parts, list) or not parts:
            raise AIResponseError(
                f"Gemini candidate contained no content (finishReason={finish_reason!r})"
            )
        texts = [
            str(part.get("text", ""))
            for part in parts
            if isinstance(part, Mapping) and part.get("text") is not None
        ]
        text = "".join(texts).strip()
        if not text:
            raise AIResponseError("Gemini response text was empty")
        return text

    # -- low-level request ----------------------------------------------- #
    def generate_content(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        json_mode: bool = True,
        temperature: Optional[float] = None,
        response_schema: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Call ``generateContent`` and return the text; raise on failure."""

        if not self.available:
            raise AINotConfiguredError(
                "Gemini is disabled or no API key is configured"
            )

        payload = self._build_payload(
            prompt,
            system_instruction=system_instruction,
            json_mode=json_mode,
            temperature=temperature,
            response_schema=response_schema,
        )
        headers = {
            "x-goog-api-key": self.config.api_key,
            "Content-Type": "application/json",
        }
        url = self.endpoint
        attempts = self.config.max_retries + 1
        last_error: Optional[GeminiError] = None

        for attempt in range(attempts):
            try:
                response = self._get_client().post(url, json=payload, headers=headers)
            except httpx.TimeoutException as exc:
                last_error = AIResponseError(f"Gemini request timed out: {exc}")
            except httpx.HTTPError as exc:
                last_error = AIResponseError(f"Gemini transport error: {exc}")
            else:
                if response.status_code >= 400:
                    snippet = response.text[:300]
                    error = AIResponseError(
                        f"Gemini HTTP {response.status_code}: {snippet}"
                    )
                    if response.status_code == 429 or response.status_code >= 500:
                        last_error = error
                    else:
                        raise error
                else:
                    try:
                        data = response.json()
                    except ValueError as exc:
                        raise AIResponseError(
                            f"Gemini returned non-JSON HTTP body: {exc}"
                        ) from exc
                    return self._extract_text(data)

            if attempt < attempts - 1:
                backoff = self.config.retry_backoff_seconds * (2 ** attempt)
                if backoff > 0:
                    time.sleep(backoff)
                logger.debug(
                    "retrying Gemini request (attempt %s/%s): %s",
                    attempt + 1,
                    attempts,
                    last_error,
                )

        assert last_error is not None
        raise last_error

    # -- safe helpers ---------------------------------------------------- #
    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        response_schema: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        """Return parsed JSON from Gemini, or ``None`` on *any* failure.

        Never raises: missing key, disabled client, HTTP errors, timeouts,
        malformed JSON and empty responses all return ``None`` so the caller
        can fall back to deterministic non-AI behaviour.
        """

        if not self.available:
            logger.debug("Gemini not configured; skipping AI call")
            return None
        try:
            text = self.generate_content(
                prompt,
                system_instruction=system_instruction,
                json_mode=True,
                temperature=temperature,
                response_schema=response_schema,
            )
        except Exception as exc:  # noqa: BLE001 - fallback must never break
            logger.warning("Gemini request failed; using non-AI fallback: %s", exc)
            return None
        try:
            return parse_json_text(text)
        except Exception as exc:  # noqa: BLE001 - malformed JSON -> fallback
            logger.warning("Gemini returned malformed JSON; using fallback: %s", exc)
            return None

    def generate_json_batch(
        self,
        prompts: Sequence[str],
        *,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> list[Any]:
        """Run several prompts, returning ``None`` for each failed one."""

        return [
            self.generate_json(
                prompt,
                system_instruction=system_instruction,
                temperature=temperature,
            )
            for prompt in prompts
        ]
