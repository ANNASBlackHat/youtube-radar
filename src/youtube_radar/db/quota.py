"""MongoDB-backed quota ledger for YouTube and Monid API usage."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable, Optional

from pymongo.collection import Collection

from .models import QuotaEntry, ensure_utc, utcnow

#: Daily/hourly limits from the handover spec.
QUOTA_LIMITS: dict[str, dict[str, int]] = {
    "youtube_search": {"day": 100},
    "youtube_batch_stats": {"day": 10_000},
    "youtube_other": {"day": 10_000},
    "monid": {"hour": 50, "day": 200},
}

Clock = Callable[[], datetime]


class UnknownProviderError(ValueError):
    """Raised when a provider has no configured quota limits."""


class QuotaExceededError(RuntimeError):
    """Raised when consuming quota would exceed a provider's limit."""

    def __init__(self, provider: str, cost: int, remaining: int):
        self.provider = provider
        self.cost = cost
        self.remaining = remaining
        super().__init__(
            f"quota exceeded for {provider!r}: requested {cost}, "
            f"remaining {remaining}"
        )


def _day_start(now: datetime) -> datetime:
    return now.astimezone(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    )


def _hour_start(now: datetime) -> datetime:
    return now.astimezone(timezone.utc).replace(
        minute=0, second=0, microsecond=0
    )


_WINDOW_START = {"day": _day_start, "hour": _hour_start}


class QuotaLedger:
    """Tracks API consumption per provider and rolling fixed window.

    Usage documents live in the ``quota_ledger`` collection with a unique key
    of ``(provider, window, window_start)``.  For testing, either a Mongo
    database or a collection can be injected::

        ledger = QuotaLedger(db)
        ledger = QuotaLedger(collection=db.quota_ledger)
    """

    def __init__(
        self,
        collection: Any = None,
        *,
        db: Any = None,
        clock: Optional[Clock] = None,
    ):
        # ``clock`` is keyword-only to avoid ambiguity with a db/collection
        # positional argument; pass ``clock=...`` in tests.
        if collection is None and db is not None:
            collection = db["quota_ledger"]
        if collection is None:
            raise ValueError("QuotaLedger requires a db or collection")
        # Allow passing a Database as the first positional argument.  Both
        # pymongo and mongomock database handles resolve unknown attributes
        # to collections, so detect the handle by its class rather than with
        # hasattr().
        cls = type(collection)
        looks_like_database = (
            cls.__name__.lower() == "database"
            or "database" in cls.__module__.lower()
        )
        if looks_like_database:
            collection = collection["quota_ledger"]
        cls = type(collection)
        looks_like_collection = (
            cls.__name__.lower() == "collection"
            or "collection" in cls.__module__.lower()
        )
        if not looks_like_collection:
            raise TypeError(
                "collection must be a pymongo/mongomock collection"
            )
        self.collection: Collection = collection
        self._clock: Clock = clock or utcnow

    # -- helpers ---------------------------------------------------------

    def _now(self, now: Optional[datetime] = None) -> datetime:
        current = ensure_utc(now) if now is not None else ensure_utc(self._clock())
        if current is None:
            current = utcnow()
        return current

    def _limits(self, provider: str) -> dict[str, int]:
        try:
            limits = QUOTA_LIMITS[provider]
        except KeyError as exc:
            raise UnknownProviderError(
                f"unknown quota provider: {provider!r}"
            ) from exc
        return limits

    def _window_start(self, window: str, now: datetime) -> datetime:
        return _WINDOW_START[window](now)

    def _used(
        self, provider: str, window: str, window_start: datetime
    ) -> int:
        doc = self.collection.find_one(
            {
                "provider": provider,
                "window": window,
                "window_start": window_start,
            }
        )
        if not doc:
            return 0
        return int(doc.get("used") or 0)

    # -- public API ------------------------------------------------------

    def remaining(
        self, provider: str, *, now: Optional[datetime] = None
    ) -> int:
        """Return the smallest remaining allowance across provider windows."""

        limits = self._limits(provider)
        current = self._now(now)
        remaining_values = []
        for window, limit in limits.items():
            start = self._window_start(window, current)
            used = self._used(provider, window, start)
            remaining_values.append(max(0, int(limit) - used))
        return min(remaining_values) if remaining_values else 0

    def can_consume(
        self,
        provider: str,
        cost: int = 1,
        *,
        now: Optional[datetime] = None,
    ) -> bool:
        """Return ``True`` if ``cost`` units fit in every window."""

        if cost < 0:
            raise ValueError("cost must be non-negative")
        limits = self._limits(provider)
        current = self._now(now)
        for window, limit in limits.items():
            start = self._window_start(window, current)
            used = self._used(provider, window, start)
            if used + int(cost) > int(limit):
                return False
        return True

    def consume(
        self,
        provider: str,
        cost: int = 1,
        *,
        now: Optional[datetime] = None,
    ) -> None:
        """Record consumption or raise :class:`QuotaExceededError`."""

        if cost < 0:
            raise ValueError("cost must be non-negative")
        limits = self._limits(provider)
        current = self._now(now)

        if not self.can_consume(provider, cost, now=current):
            raise QuotaExceededError(
                provider, int(cost), self.remaining(provider, now=current)
            )

        for window, limit in limits.items():
            start = self._window_start(window, current)
            self.collection.update_one(
                {
                    "provider": provider,
                    "window": window,
                    "window_start": start,
                },
                {
                    "$inc": {"used": int(cost)},
                    "$set": {"limit": int(limit), "updated_at": current},
                    "$setOnInsert": {
                        "provider": provider,
                        "window": window,
                        "window_start": start,
                    },
                },
                upsert=True,
            )

    def usage(
        self, provider: str, *, now: Optional[datetime] = None
    ) -> dict[str, dict[str, Any]]:
        """Return detailed per-window usage for ``provider``."""

        limits = self._limits(provider)
        current = self._now(now)
        result: dict[str, dict[str, Any]] = {}
        for window, limit in limits.items():
            start = self._window_start(window, current)
            used = self._used(provider, window, start)
            result[window] = {
                "used": used,
                "limit": int(limit),
                "remaining": max(0, int(limit) - used),
                "window_start": start,
            }
        return result

    def entries(
        self, provider: Optional[str] = None
    ) -> list[QuotaEntry]:
        """Return stored ledger entries as models (optionally per provider)."""

        query: dict[str, Any] = {}
        if provider is not None:
            query["provider"] = provider
        cursor = self.collection.find(query).sort(
            [("window_start", 1), ("provider", 1)]
        )
        entries = []
        for doc in cursor:
            data = dict(doc)
            data.pop("_id", None)
            entries.append(QuotaEntry.model_validate(data))
        return entries

    def reset(self, provider: Optional[str] = None) -> int:
        """Delete ledger entries (mainly for tests/administrative resets)."""

        query: dict[str, Any] = {}
        if provider is not None:
            query["provider"] = provider
        result = self.collection.delete_many(query)
        return int(result.deleted_count)


__all__ = [
    "QUOTA_LIMITS",
    "QuotaExceededError",
    "QuotaLedger",
    "UnknownProviderError",
]
