"""Circuit breaker and empty-result anomaly tracking per provider/endpoint."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Callable, Optional

from .models import ensure_utc, utcnow

logger = logging.getLogger(__name__)

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"

Clock = Callable[[], datetime]


class CircuitBreaker:
    """In-memory circuit breaker keyed by ``(provider, endpoint)``.

    * Closed: requests are allowed and consecutive failures are counted.
    * Open: after ``failure_threshold`` consecutive failures requests are
      blocked until ``cooldown_seconds`` have elapsed.
    * Half-open: after the cooldown one probe is allowed; success closes the
      breaker, failure re-opens it for another cooldown.

    The breaker also tracks unusual empty results: ``empty_result_threshold``
    empty results within ``empty_result_window_seconds`` flags an anomaly.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        cooldown_seconds: float = 300.0,
        empty_result_threshold: int = 3,
        empty_result_window_seconds: float = 3600.0,
        clock: Optional[Clock] = None,
    ):
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be non-negative")
        if empty_result_threshold < 1:
            raise ValueError("empty_result_threshold must be >= 1")
        if empty_result_window_seconds < 0:
            raise ValueError(
                "empty_result_window_seconds must be non-negative"
            )
        self.failure_threshold = int(failure_threshold)
        self.cooldown_seconds = float(cooldown_seconds)
        self.empty_result_threshold = int(empty_result_threshold)
        self.empty_result_window_seconds = float(
            empty_result_window_seconds
        )
        self._clock: Clock = clock or utcnow
        self._states: dict[tuple[str, str], dict[str, Any]] = {}
        self._empty_results: dict[tuple[str, str], list[datetime]] = {}
        self._empty_contexts: dict[tuple[str, str], Any] = {}
        self._anomalies: list[dict[str, Any]] = []

    # -- helpers ---------------------------------------------------------

    def _now(self, now: Optional[datetime] = None) -> datetime:
        current = ensure_utc(now) if now is not None else ensure_utc(self._clock())
        if current is None:
            current = utcnow()
        return current

    @staticmethod
    def _key(provider: str, endpoint: Optional[str]) -> tuple[str, str]:
        if not provider:
            raise ValueError("provider must be non-empty")
        return (provider, endpoint or "default")

    def _state(self, key: tuple[str, str], now: datetime) -> dict[str, Any]:
        state = self._states.get(key)
        if state is None:
            state = {
                "provider": key[0],
                "endpoint": key[1],
                "state": CLOSED,
                "consecutive_failures": 0,
                "opened_at": None,
                "half_open_at": None,
                "last_failure_at": None,
                "last_success_at": None,
                "updated_at": now,
            }
            self._states[key] = state
        return state

    def _refresh(self, key: tuple[str, str], now: datetime) -> dict[str, Any]:
        state = self._state(key, now)
        if state["state"] == OPEN and state["opened_at"] is not None:
            elapsed = (now - state["opened_at"]).total_seconds()
            if elapsed >= self.cooldown_seconds:
                state["state"] = HALF_OPEN
                state["half_open_at"] = now
                state["updated_at"] = now
        return state

    # -- breaker API -----------------------------------------------------

    def state(
        self,
        provider: str,
        endpoint: str = "default",
        *,
        now: Optional[datetime] = None,
    ) -> str:
        """Return the current effective state (transitions open -> half-open)."""

        key = self._key(provider, endpoint)
        current = self._now(now)
        return self._refresh(key, current)["state"]

    def allow_request(
        self,
        provider: str,
        endpoint: str = "default",
        *,
        now: Optional[datetime] = None,
    ) -> bool:
        """Return ``True`` when the provider/endpoint may be called."""

        key = self._key(provider, endpoint)
        current = self._now(now)
        return self._refresh(key, current)["state"] != OPEN

    def record_success(
        self,
        provider: str,
        endpoint: str = "default",
        *,
        now: Optional[datetime] = None,
    ) -> str:
        """Record a successful call: reset failures and close the breaker."""

        key = self._key(provider, endpoint)
        current = self._now(now)
        state = self._state(key, current)
        state["state"] = CLOSED
        state["consecutive_failures"] = 0
        state["opened_at"] = None
        state["half_open_at"] = None
        state["last_success_at"] = current
        state["updated_at"] = current
        return CLOSED

    def record_failure(
        self,
        provider: str,
        endpoint: str = "default",
        *,
        now: Optional[datetime] = None,
    ) -> str:
        """Record a failed call, opening the breaker at the threshold."""

        key = self._key(provider, endpoint)
        current = self._now(now)
        state = self._refresh(key, current)

        state["consecutive_failures"] += 1
        state["last_failure_at"] = current
        state["updated_at"] = current

        if state["state"] == HALF_OPEN:
            # A failed probe immediately re-opens the breaker.
            state["state"] = OPEN
            state["opened_at"] = current
            state["half_open_at"] = None
        elif state["state"] == CLOSED:
            if state["consecutive_failures"] >= self.failure_threshold:
                state["state"] = OPEN
                state["opened_at"] = current
        # If already OPEN (cooldown not elapsed), keep the original opened_at
        # so failures do not extend the cooldown indefinitely.
        return state["state"]

    def consecutive_failures(
        self, provider: str, endpoint: str = "default"
    ) -> int:
        key = self._key(provider, endpoint)
        return int(
            self._states.get(key, {}).get("consecutive_failures", 0)
        )

    def failures(
        self, provider: str, endpoint: str = "default"
    ) -> int:
        """Alias for :meth:`consecutive_failures`."""

        return self.consecutive_failures(provider, endpoint)

    def is_open(
        self,
        provider: str,
        endpoint: str = "default",
        *,
        now: Optional[datetime] = None,
    ) -> bool:
        return (
            self.state(provider, endpoint, now=now) == OPEN
        )

    def is_closed(
        self,
        provider: str,
        endpoint: str = "default",
        *,
        now: Optional[datetime] = None,
    ) -> bool:
        return (
            self.state(provider, endpoint, now=now) == CLOSED
        )

    def snapshot(
        self,
        provider: str,
        endpoint: str = "default",
        *,
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        key = self._key(provider, endpoint)
        current = self._now(now)
        state = self._refresh(key, current)
        return dict(state)

    def reset(
        self,
        provider: Optional[str] = None,
        endpoint: Optional[str] = None,
    ) -> None:
        """Reset breaker and empty-result state for one or all keys."""

        if provider is None:
            self._states.clear()
            self._empty_results.clear()
            self._empty_contexts.clear()
            return
        keys = [
            key
            for key in set(self._states) | set(self._empty_results)
            if key[0] == provider
            and (endpoint is None or key[1] == endpoint)
        ]
        for key in keys:
            self._states.pop(key, None)
            self._empty_results.pop(key, None)
            self._empty_contexts.pop(key, None)

    # -- empty-result anomaly tracking -----------------------------------

    def record_empty_result(
        self,
        provider: str,
        context: Any = None,
        *,
        endpoint: str = "default",
        now: Optional[datetime] = None,
    ) -> bool:
        """Record an empty result and return ``True`` if it is anomalous.

        An anomaly is flagged when at least ``empty_result_threshold`` empty
        results occur within ``empty_result_window_seconds``.
        """

        key = self._key(provider, endpoint)
        current = self._now(now)
        window_start = current - timedelta(
            seconds=self.empty_result_window_seconds
        )
        timestamps = self._empty_results.setdefault(key, [])
        timestamps.append(current)
        # Keep only timestamps inside the current window.
        self._empty_results[key] = [
            ts for ts in timestamps if ts >= window_start
        ]
        self._empty_contexts[key] = context

        count = len(self._empty_results[key])
        if count >= self.empty_result_threshold:
            anomaly = {
                "provider": provider,
                "endpoint": key[1],
                "context": context,
                "count": count,
                "window_seconds": self.empty_result_window_seconds,
                "flagged_at": current,
            }
            self._anomalies.append(anomaly)
            logger.warning(
                "unusual empty results for provider=%s endpoint=%s "
                "count=%s window=%ss context=%r",
                provider,
                key[1],
                count,
                self.empty_result_window_seconds,
                context,
            )
            return True
        return False

    def record_non_empty_result(
        self,
        provider: str,
        endpoint: str = "default",
    ) -> None:
        """Clear the empty-result streak after a non-empty response."""

        key = self._key(provider, endpoint)
        self._empty_results.pop(key, None)
        self._empty_contexts.pop(key, None)

    def observe_results(
        self,
        provider: str,
        results: Any,
        context: Any = None,
        *,
        endpoint: str = "default",
        now: Optional[datetime] = None,
    ) -> bool:
        """Convenience helper: flag empty results, clear state otherwise."""

        try:
            is_empty = results is None or len(results) == 0
        except TypeError:
            is_empty = not bool(results)
        if is_empty:
            return self.record_empty_result(
                provider, context, endpoint=endpoint, now=now
            )
        self.record_non_empty_result(provider, endpoint)
        return False

    def empty_result_count(
        self,
        provider: str,
        endpoint: str = "default",
        *,
        now: Optional[datetime] = None,
    ) -> int:
        key = self._key(provider, endpoint)
        current = self._now(now)
        window_start = current - timedelta(
            seconds=self.empty_result_window_seconds
        )
        timestamps = self._empty_results.get(key, [])
        return len([ts for ts in timestamps if ts >= window_start])

    def is_empty_result_flagged(
        self,
        provider: str,
        endpoint: str = "default",
        *,
        now: Optional[datetime] = None,
    ) -> bool:
        return (
            self.empty_result_count(provider, endpoint, now=now)
            >= self.empty_result_threshold
        )

    @property
    def anomalies(self) -> list[dict[str, Any]]:
        """All empty-result anomalies flagged so far (copy)."""

        return [dict(item) for item in self._anomalies]


__all__ = [
    "CLOSED",
    "HALF_OPEN",
    "OPEN",
    "CircuitBreaker",
]
