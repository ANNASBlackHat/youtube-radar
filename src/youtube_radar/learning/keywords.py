"""Keyword lifecycle management: seed protection, 2-hop cap, weekly budget.

Rules from the spec:

* ``seed`` keywords are **never** deleted.
* Derived keywords are limited to at most two hops from a seed (``hop <= 2``).
* Only a few keyword changes are allowed per week
  (``max_weekly_changes``, default 3).
* Every change is versioned in the ``config_changelog`` collection.
* Any change can be rolled back.
* Paused keywords are retried after 30 days.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Callable, Iterable, Mapping, Optional, Union

from youtube_radar.db.models import (
    ConfigChangeLog,
    Keyword,
    ensure_utc,
    utcnow,
)
from youtube_radar.db.repositories import Repository

DEFAULT_MAX_WEEKLY_CHANGES = 3
DEFAULT_MAX_HOPS = 2
DEFAULT_RETRY_AFTER_DAYS = 30

_KEY_PREFIX = "keywords."
_RETRY_REASON = "retry_paused_keyword"

__all__ = [
    "DEFAULT_MAX_HOPS",
    "DEFAULT_MAX_WEEKLY_CHANGES",
    "DEFAULT_RETRY_AFTER_DAYS",
    "HopLimitError",
    "KeywordManager",
    "SeedProtectionError",
    "WeeklyChangeLimitError",
]


class SeedProtectionError(ValueError):
    """Raised when a caller tries to delete a seed keyword."""


class HopLimitError(ValueError):
    """Raised when a derived keyword would exceed the hop limit."""


class WeeklyChangeLimitError(ValueError):
    """Raised when the weekly keyword-change budget is exhausted."""


def _kw_field(keyword: Any, name: str, default: Any = None) -> Any:
    if isinstance(keyword, Mapping):
        return keyword.get(name, default)
    return getattr(keyword, name, default)


class KeywordManager:
    """Manage keyword additions, pauses, retries and rollbacks for a niche."""

    def __init__(
        self,
        repository: Any,
        *,
        max_weekly_changes: int = DEFAULT_MAX_WEEKLY_CHANGES,
        max_hops: int = DEFAULT_MAX_HOPS,
        retry_after_days: int = DEFAULT_RETRY_AFTER_DAYS,
        changed_by: str = "keyword_manager",
        now: Union[datetime, Callable[[], datetime], None] = None,
    ) -> None:
        if repository is None:
            raise ValueError("repository is required")
        if isinstance(repository, Repository):
            self.repo = repository
        elif hasattr(repository, "db_name") or hasattr(
            repository, "list_collection_names"
        ):
            # Raw pymongo Database (or compatible test double).  Check this
            # before hasattr(list_keywords) because Databases resolve any
            # attribute to a Collection.
            self.repo = Repository(repository)
        elif callable(getattr(repository, "list_keywords", None)):
            self.repo = repository
        else:
            self.repo = Repository(repository)

        if max_weekly_changes < 0:
            raise ValueError("max_weekly_changes must be non-negative")
        if max_hops < 0:
            raise ValueError("max_hops must be non-negative")
        if retry_after_days < 0:
            raise ValueError("retry_after_days must be non-negative")

        self.max_weekly_changes = int(max_weekly_changes)
        self.max_hops = int(max_hops)
        self.retry_after_days = int(retry_after_days)
        self.changed_by = changed_by
        self._now_source = now

    # ------------------------------------------------------------------ #
    # Clock / persistence / changelog helpers
    # ------------------------------------------------------------------ #

    def _now(self, now: Optional[datetime] = None) -> datetime:
        if now is not None:
            return ensure_utc(now) or utcnow()
        source = self._now_source
        if source is None:
            return utcnow()
        if callable(source):
            return ensure_utc(source()) or utcnow()
        return ensure_utc(source) or utcnow()

    @property
    def _db(self) -> Any:
        return getattr(self.repo, "db", None)

    @staticmethod
    def _snapshot(keyword: Optional[Keyword]) -> Optional[dict[str, Any]]:
        if keyword is None:
            return None
        return keyword.to_mongo()

    @staticmethod
    def _change_key(niche: str, term: str) -> str:
        return f"{_KEY_PREFIX}{niche}.{term}"

    @staticmethod
    def _parse_change_key(key: str) -> tuple[Optional[str], Optional[str]]:
        if not key.startswith(_KEY_PREFIX):
            return None, None
        rest = key[len(_KEY_PREFIX) :]
        if "." not in rest:
            return rest or None, None
        niche, term = rest.split(".", 1)
        return niche or None, term or None

    def _persist(self, keyword: Keyword) -> Keyword:
        db = self._db
        if db is not None:
            doc = keyword.to_mongo()
            db.keywords.update_one(
                {"niche": keyword.niche, "term": keyword.term},
                {"$set": doc},
                upsert=True,
            )
            stored = db.keywords.find_one(
                {"niche": keyword.niche, "term": keyword.term}
            )
            return Keyword.from_mongo(stored)
        return self.repo.upsert_keyword(keyword)

    def _delete(self, niche: str, term: str) -> None:
        db = self._db
        if db is not None:
            db.keywords.delete_one({"niche": niche, "term": term})
            return
        existing = self.repo.get_keyword(niche, term)
        if existing is not None:
            existing.active = False
            existing.updated_at = utcnow()
            self.repo.upsert_keyword(existing)

    def _log_change(
        self,
        *,
        niche: str,
        term: str,
        old_value: Any,
        new_value: Any,
        version: int,
        now: datetime,
        reason: Optional[str] = None,
        changed_by: Optional[str] = None,
    ) -> ConfigChangeLog:
        return self.repo.add_config_change(
            ConfigChangeLog(
                key=self._change_key(niche, term),
                old_value=old_value,
                new_value=new_value,
                changed_by=changed_by or self.changed_by,
                reason=reason,
                niche=niche,
                version=version,
                changed_at=now,
            )
        )

    def _is_keyword_change(self, change: ConfigChangeLog) -> bool:
        return str(change.key).startswith(_KEY_PREFIX)

    def _counts_toward_budget(self, change: ConfigChangeLog) -> bool:
        if not self._is_keyword_change(change):
            return False
        if change.reason == _RETRY_REASON:
            return False
        # Seeding a niche is initial setup, not a weekly derived-keyword change.
        new_value = change.new_value
        if (
            change.old_value is None
            and isinstance(new_value, Mapping)
            and str(new_value.get("origin", "")).lower() == "seed"
        ):
            return False
        return True

    def weekly_change_count(
        self, niche: Optional[str] = None, *, now: Optional[datetime] = None
    ) -> int:
        """Number of keyword changes in the rolling 7-day window."""

        current = self._now(now)
        cutoff = current - timedelta(days=7)
        changes = self.repo.list_config_changes(niche=niche)
        count = 0
        for change in changes:
            if not self._counts_toward_budget(change):
                continue
            changed_at = ensure_utc(change.changed_at)
            if changed_at is not None and changed_at >= cutoff:
                count += 1
        return count

    def _check_weekly_budget(
        self, niche: str, now: datetime, *, bypass: bool = False
    ) -> None:
        if bypass or self.max_weekly_changes < 0:
            return
        if self.weekly_change_count(niche, now=now) >= self.max_weekly_changes:
            raise WeeklyChangeLimitError(
                f"weekly keyword change limit reached for niche {niche!r} "
                f"({self.max_weekly_changes} per 7 days)"
            )

    # ------------------------------------------------------------------ #
    # Hop helpers
    # ------------------------------------------------------------------ #

    def _hop_of(self, keyword: Any) -> int:
        raw = _kw_field(keyword, "hop", None)
        if raw is not None:
            return int(raw)
        origin = str(_kw_field(keyword, "origin", "") or "").lower()
        return 0 if origin == "seed" else 1

    # ------------------------------------------------------------------ #
    # Create / remove / pause / retry
    # ------------------------------------------------------------------ #

    def add_keyword(
        self,
        niche: str,
        term: str,
        *,
        origin: str = "algorithm",
        kind: Optional[str] = None,
        parent: Optional[str] = None,
        hop: Optional[int] = None,
        reason: Optional[str] = None,
        changed_by: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Keyword:
        """Add a keyword, enforcing seed / hop / weekly-budget rules."""

        current = self._now(now)
        niche = str(niche).strip()
        term = str(term).strip()
        if not niche or not term:
            raise ValueError("niche and term must be non-empty strings")

        existing = self.repo.get_keyword(niche, term)
        if existing is not None:
            if (
                str(existing.origin).lower() == "seed"
                and str(origin).lower() == "seed"
            ):
                return existing
            raise ValueError(
                f"keyword {term!r} already exists in niche {niche!r}"
            )

        origin_norm = str(origin).strip().lower()
        if origin_norm == "seed":
            resolved_hop = 0
        else:
            if parent is not None:
                parent_term = (
                    _kw_field(parent, "term", None)
                    if not isinstance(parent, str)
                    else parent
                )
                parent_term = str(parent_term) if parent_term is not None else None
                if not parent_term:
                    raise ValueError("parent keyword term must be non-empty")
                parent_keyword = self.repo.get_keyword(niche, parent_term)
                if parent_keyword is None:
                    raise ValueError(
                        f"parent keyword {parent!r} not found in niche {niche!r}"
                    )
                computed_hop = self._hop_of(parent_keyword) + 1
                resolved_hop = (
                    int(hop) if hop is not None else computed_hop
                )
            elif hop is not None:
                resolved_hop = int(hop)
            else:
                resolved_hop = 1

        if resolved_hop < 0:
            raise ValueError("hop must be non-negative")
        if resolved_hop > self.max_hops:
            raise HopLimitError(
                f"keyword {term!r} would be at hop {resolved_hop}; "
                f"maximum is {self.max_hops}"
            )

        if origin_norm != "seed":
            self._check_weekly_budget(niche, current)

        if kind is None:
            if origin_norm == "seed":
                kind = "seed"
            elif origin_norm == "llm":
                kind = "explore"
            else:
                kind = "trending"

        parent_label: Optional[str] = None
        if parent is not None:
            parent_label = (
                parent if isinstance(parent, str) else _kw_field(parent, "term", None)
            )
            parent_label = str(parent_label) if parent_label is not None else None

        keyword = Keyword(
            niche=niche,
            term=term,
            origin=origin_norm,
            kind=kind,
            active=True,
            version=1,
            created_at=current,
            updated_at=current,
            hop=resolved_hop,
            parent_term=parent_label,
        )
        stored = self._persist(keyword)
        self._log_change(
            niche=niche,
            term=term,
            old_value=None,
            new_value=self._snapshot(stored),
            version=stored.version,
            now=current,
            reason=reason or "add_keyword",
            changed_by=changed_by,
        )
        return stored

    def ensure_seed_keywords(
        self,
        niche: str,
        terms: Iterable[str],
        *,
        now: Optional[datetime] = None,
    ) -> list[Keyword]:
        """Idempotently add hand-written seed keywords (no weekly budget use)."""

        current = self._now(now)
        result: list[Keyword] = []
        for term in terms:
            cleaned = str(term).strip()
            if not cleaned:
                continue
            existing = self.repo.get_keyword(niche, cleaned)
            if existing is not None:
                result.append(existing)
                continue
            result.append(
                self.add_keyword(
                    niche,
                    cleaned,
                    origin="seed",
                    kind="seed",
                    hop=0,
                    now=current,
                )
            )
        return result

    def remove_keyword(
        self,
        niche: str,
        term: str,
        *,
        reason: Optional[str] = None,
        changed_by: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Optional[Keyword]:
        """Deactivate a derived keyword.  Seed keywords can never be removed."""

        current = self._now(now)
        keyword = self.repo.get_keyword(niche, term)
        if keyword is None:
            return None
        if str(keyword.origin).lower() == "seed" or str(
            keyword.kind or ""
        ).lower() == "seed":
            raise SeedProtectionError(
                f"seed keyword {term!r} in niche {niche!r} cannot be deleted"
            )
        if not keyword.active and keyword.paused_until is None:
            return keyword

        self._check_weekly_budget(niche, current)
        old_snapshot = self._snapshot(keyword)
        keyword.active = False
        keyword.paused_until = None
        keyword.version = int(keyword.version) + 1
        keyword.updated_at = current
        stored = self._persist(keyword)
        self._log_change(
            niche=niche,
            term=term,
            old_value=old_snapshot,
            new_value=self._snapshot(stored),
            version=stored.version,
            now=current,
            reason=reason or "remove_keyword",
            changed_by=changed_by,
        )
        return stored

    # Common aliases for callers that think in terms of delete/deactivate.
    def delete_keyword(
        self,
        niche: str,
        term: str,
        *,
        reason: Optional[str] = None,
        changed_by: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Optional[Keyword]:
        return self.remove_keyword(
            niche,
            term,
            reason=reason,
            changed_by=changed_by,
            now=now,
        )

    def deactivate_keyword(
        self,
        niche: str,
        term: str,
        *,
        reason: Optional[str] = None,
        changed_by: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Optional[Keyword]:
        return self.remove_keyword(
            niche,
            term,
            reason=reason,
            changed_by=changed_by,
            now=now,
        )

    def pause_keyword(
        self,
        niche: str,
        term: str,
        *,
        days: Optional[int] = None,
        retry_after_days: Optional[int] = None,
        reason: Optional[str] = None,
        changed_by: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Optional[Keyword]:
        """Pause a keyword until ``now + days`` (default 30 days)."""

        current = self._now(now)
        keyword = self.repo.get_keyword(niche, term)
        if keyword is None:
            return None

        wait_days = (
            retry_after_days
            if retry_after_days is not None
            else (days if days is not None else self.retry_after_days)
        )
        if wait_days < 0:
            raise ValueError("pause days must be non-negative")

        self._check_weekly_budget(niche, current)
        old_snapshot = self._snapshot(keyword)
        keyword.active = False
        keyword.paused_until = current + timedelta(days=int(wait_days))
        keyword.version = int(keyword.version) + 1
        keyword.updated_at = current
        stored = self._persist(keyword)
        self._log_change(
            niche=niche,
            term=term,
            old_value=old_snapshot,
            new_value=self._snapshot(stored),
            version=stored.version,
            now=current,
            reason=reason or "pause_keyword",
            changed_by=changed_by,
        )
        return stored

    def retry_paused_keywords(
        self,
        *,
        niche: Optional[str] = None,
        retry_after_days: Optional[int] = None,
        now: Optional[datetime] = None,
    ) -> list[Keyword]:
        """Reactivate paused keywords whose retry window has elapsed."""

        current = self._now(now)
        wait_days = (
            int(retry_after_days)
            if retry_after_days is not None
            else self.retry_after_days
        )
        keywords = self.repo.list_keywords(niche=niche)
        retried: list[Keyword] = []
        for keyword in keywords:
            if keyword.active:
                continue
            due = False
            if keyword.paused_until is not None:
                paused_until = ensure_utc(keyword.paused_until)
                due = paused_until is not None and paused_until <= current
            else:
                stamp = ensure_utc(
                    keyword.updated_at or keyword.created_at
                )
                due = (
                    stamp is not None
                    and stamp + timedelta(days=wait_days) <= current
                )
            if not due:
                continue

            old_snapshot = self._snapshot(keyword)
            keyword.active = True
            keyword.paused_until = None
            keyword.version = int(keyword.version) + 1
            keyword.updated_at = current
            stored = self._persist(keyword)
            self._log_change(
                niche=keyword.niche,
                term=keyword.term,
                old_value=old_snapshot,
                new_value=self._snapshot(stored),
                version=stored.version,
                now=current,
                reason=_RETRY_REASON,
                changed_by=self.changed_by,
            )
            retried.append(stored)
        return retried

    # Alias for readability.
    def retry_paused(
        self,
        *,
        niche: Optional[str] = None,
        retry_after_days: Optional[int] = None,
        now: Optional[datetime] = None,
    ) -> list[Keyword]:
        return self.retry_paused_keywords(
            niche=niche,
            retry_after_days=retry_after_days,
            now=now,
        )

    # ------------------------------------------------------------------ #
    # Rollback
    # ------------------------------------------------------------------ #

    def _find_change(
        self,
        *,
        niche: Optional[str],
        term: Optional[str],
        version: Optional[int],
        change_id: Any = None,
    ) -> ConfigChangeLog:
        if change_id is not None and self._db is not None:
            try:
                from bson import ObjectId

                doc = self._db.config_changelog.find_one(
                    {"_id": ObjectId(str(change_id))}
                )
                if doc is not None:
                    return ConfigChangeLog.from_mongo(doc)
            except Exception:
                pass

        changes = self.repo.list_config_changes(niche=niche)
        candidates: list[ConfigChangeLog] = []
        for change in changes:
            if not self._is_keyword_change(change):
                continue
            change_niche, change_term = self._parse_change_key(change.key)
            if niche is not None and change.niche not in (None, niche):
                if change_niche != niche:
                    continue
            if term is not None and change_term != term:
                continue
            if version is not None and change.version != version:
                continue
            candidates.append(change)
        if not candidates:
            raise ValueError(
                f"no keyword change found for niche={niche!r} "
                f"term={term!r} version={version!r}"
            )
        candidates.sort(
            key=lambda c: (
                ensure_utc(c.changed_at) or utcnow(),
                int(c.version or 0),
            ),
            reverse=True,
        )
        return candidates[0]

    def rollback_keyword_change(
        self,
        change_or_niche: Any = None,
        term: Optional[str] = None,
        version: Optional[int] = None,
        *,
        change: Any = None,
        change_id: Any = None,
        niche: Optional[str] = None,
        reason: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Optional[Keyword]:
        """Roll back a keyword change to its previous state.

        Accepts either a :class:`ConfigChangeLog` / change mapping, or
        ``(niche, term[, version])``.  Without ``version`` the latest change
        for the keyword is reverted.  Rolling back an addition deletes the
        derived keyword (seeds are protected).  Rolling back any other change
        restores the previous field values and records a new version.
        """

        current = self._now(now)
        target: Optional[ConfigChangeLog] = None
        target_term: Optional[str] = term

        if change is not None:
            target = (
                change
                if isinstance(change, ConfigChangeLog)
                else ConfigChangeLog.model_validate(change)
            )
        elif isinstance(change_or_niche, ConfigChangeLog):
            target = change_or_niche
        elif isinstance(change_or_niche, Mapping) and (
            "key" in change_or_niche
            and (
                "old_value" in change_or_niche
                or "new_value" in change_or_niche
            )
        ):
            target = ConfigChangeLog.model_validate(change_or_niche)
        else:
            if isinstance(change_or_niche, str):
                niche = niche or change_or_niche
            elif change_or_niche is not None and version is None:
                # Allow rollback_keyword_change(version, ...)? Uncommon; treat
                # numeric first argument as a version when no niche given.
                if isinstance(change_or_niche, int):
                    version = change_or_niche

        if target is None:
            target = self._find_change(
                niche=niche,
                term=target_term,
                version=version,
                change_id=change_id,
            )
        else:
            parsed_niche, parsed_term = self._parse_change_key(target.key)
            niche = niche or target.niche or parsed_niche
            if target_term is None:
                target_term = parsed_term
            if isinstance(target.old_value, Mapping):
                target_term = target_term or target.old_value.get("term")
            if isinstance(target.new_value, Mapping):
                target_term = target_term or target.new_value.get("term")

        if niche is None or target_term is None:
            raise ValueError("could not determine niche/term for rollback")

        old_value = target.old_value
        existing = self.repo.get_keyword(niche, target_term)
        old_snapshot = self._snapshot(existing)
        rollback_reason = reason or f"rollback to version {target.version}"

        # Rolling back an addition: remove the derived keyword entirely.
        if old_value is None:
            if existing is not None and (
                str(existing.origin).lower() == "seed"
                or str(existing.kind or "").lower() == "seed"
            ):
                raise SeedProtectionError(
                    f"seed keyword {target_term!r} cannot be deleted by rollback"
                )
            next_version = (
                int(existing.version) + 1 if existing is not None else 1
            )
            self._delete(niche, target_term)
            self._log_change(
                niche=niche,
                term=target_term,
                old_value=old_snapshot,
                new_value=None,
                version=next_version,
                now=current,
                reason=rollback_reason,
                changed_by=self.changed_by,
            )
            return None

        if not isinstance(old_value, Mapping):
            raise ValueError(
                f"cannot restore keyword from old_value {old_value!r}"
            )

        restored_data = dict(old_value)
        restored_data.pop("_id", None)
        restored_data["niche"] = niche
        restored_data["term"] = target_term
        base_version = (
            int(existing.version)
            if existing is not None
            else int(restored_data.get("version", 1))
        )
        restored_data["version"] = base_version + 1
        restored_data["updated_at"] = current
        restored = Keyword.model_validate(restored_data)
        stored = self._persist(restored)
        self._log_change(
            niche=niche,
            term=target_term,
            old_value=old_snapshot,
            new_value=self._snapshot(stored),
            version=stored.version,
            now=current,
            reason=rollback_reason,
            changed_by=self.changed_by,
        )
        return stored
