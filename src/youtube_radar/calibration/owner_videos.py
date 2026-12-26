"""Track the owner's own channel videos and their view snapshots.

Phase 5 of the handover spec adds "tracking the owner's own videos".  The
sync pulls the owner channel's uploads through any adapter implementing the
``watch_channel`` capability (async or sync, e.g. ``YouTubeAPIAdapter`` or a
fake in tests), stores/refreshes the video metadata in ``videos`` (and an
``owner_videos`` marker collection), and saves point-in-time ``snapshots``
tagged with their source.

Missing statistics stay ``None`` -- never ``0`` -- and YouTube API stats are
given the standard 30-day expiry fields.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping, Optional

from youtube_radar.db.models import (
    API_DATA_TTL_DAYS,
    Snapshot,
    Video,
    ensure_utc,
    utcnow,
)
from youtube_radar.db.repositories import Repository

logger = logging.getLogger(__name__)

DEFAULT_OWNER_VIDEO_SOURCE = "owner_channel"

__all__ = [
    "DEFAULT_OWNER_VIDEO_SOURCE",
    "OwnerVideoSyncResult",
    "async_sync_owner_videos",
    "list_owner_videos",
    "sync_owner_videos",
]


@dataclass
class OwnerVideoSyncResult:
    """Summary of one owner-channel sync pass."""

    owner_channel_id: str
    niche: Optional[str] = None
    fetched: int = 0
    created: int = 0
    updated: int = 0
    snapshots_saved: int = 0
    source: str = DEFAULT_OWNER_VIDEO_SOURCE
    video_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "owner_channel_id": self.owner_channel_id,
            "niche": self.niche,
            "fetched": self.fetched,
            "created": self.created,
            "updated": self.updated,
            "snapshots_saved": self.snapshots_saved,
            "source": self.source,
            "video_ids": list(self.video_ids),
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    if obj is None:
        return default
    for name in names:
        if isinstance(obj, Mapping):
            if name in obj and obj[name] is not None:
                return obj[name]
        else:
            value = getattr(obj, name, None)
            if value is not None:
                return value
    return default


def _as_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_datetime(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    normalised = ensure_utc(value)
    return normalised if isinstance(normalised, datetime) else None


def _db_of(repo: Any) -> Any:
    if repo is None:
        return None
    # Check for a raw pymongo/mongomock Database first: attribute lookup of
    # an unknown name on a Database returns a Collection, not None.
    if hasattr(repo, "list_collection_names") or hasattr(repo, "db_name"):
        return repo
    db = getattr(repo, "db", None)
    if db is not None and (
        hasattr(db, "list_collection_names") or hasattr(db, "db_name")
    ):
        return db
    return None


def _repo_of(repo: Any) -> Any:
    if repo is None:
        return None
    if isinstance(repo, Repository):
        return repo
    # Check raw pymongo/mongomock Databases first: any attribute lookup on a
    # Database returns a Collection (which is technically callable).
    if hasattr(repo, "list_collection_names") or hasattr(repo, "db_name"):
        return Repository(repo)
    if callable(getattr(repo, "upsert_video_if_new", None)) and callable(
        getattr(repo, "save_snapshot", None)
    ):
        return repo
    return repo


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


async def _call_adapter(method: Any, *args: Any, **kwargs: Any) -> Any:
    return await _maybe_await(method(*args, **kwargs))


def _adapter_source(adapter: Any, fallback: str) -> str:
    capabilities = getattr(adapter, "capabilities", None)
    if capabilities is not None:
        name = _get(capabilities, "source_name", "name")
        if name and str(name).strip():
            return str(name).strip()
    for attr in ("source_name", "name"):
        name = getattr(adapter, attr, None)
        if isinstance(name, str) and name.strip():
            return name.strip()
    return fallback


async def _fetch_owner_videos(
    adapter: Any, owner_channel_id: str, limit: int
) -> list[Any]:
    method = None
    for name in (
        "watch_channel",
        "list_channel_videos",
        "channel_videos",
        "get_channel_videos",
    ):
        candidate = getattr(adapter, name, None)
        if callable(candidate):
            method = candidate
            break
    if method is None:
        raise ValueError(
            "adapter does not support channel video listing "
            "(expected watch_channel)"
        )

    try:
        signature = inspect.signature(method)
        accepts_limit = (
            "limit" in signature.parameters
            or any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in signature.parameters.values()
            )
        )
    except (TypeError, ValueError):
        accepts_limit = True

    if accepts_limit:
        raw = await _call_adapter(method, owner_channel_id, limit=limit)
    else:
        raw = await _call_adapter(method, owner_channel_id)
    if raw is None:
        return []
    if isinstance(raw, Mapping):
        return list(raw.values())
    return list(raw)


async def _fetch_stats_map(
    adapter: Any, video_ids: list[str]
) -> dict[str, Any]:
    if not video_ids:
        return {}
    batch = None
    for name in ("batch_get_stats", "batch_fetch_stats"):
        candidate = getattr(adapter, name, None)
        if callable(candidate):
            batch = candidate
            break
    result_map: dict[str, Any] = {}
    if batch is not None:
        try:
            raw = await _call_adapter(batch, video_ids)
        except Exception as exc:  # noqa: BLE001 - snapshot sync must not break
            logger.warning("owner video batch_get_stats failed: %s", exc)
            raw = None
        if isinstance(raw, Mapping):
            result_map.update(raw)
        elif isinstance(raw, (list, tuple)):
            for item in raw:
                vid = _get(item, "video_id", "id")
                if vid:
                    result_map[str(vid)] = item
        return result_map

    # Optional per-video fallback (e.g. adapters exposing fetch_stats only).
    per_video = None
    for name in ("fetch_stats", "get_video_stats"):
        candidate = getattr(adapter, name, None)
        if callable(candidate):
            per_video = candidate
            break
    if per_video is not None:
        for vid in video_ids:
            try:
                item = await _call_adapter(per_video, vid)
            except Exception as exc:  # noqa: BLE001
                logger.warning("owner video stats fetch failed for %s: %s", vid, exc)
                continue
            if item is not None:
                result_map[str(vid)] = item
    return result_map


def _extract_video_fields(
    item: Any,
    *,
    owner_channel_id: str,
    default_source: str,
    niche: Optional[str],
) -> Optional[dict[str, Any]]:
    video_id = _get(item, "video_id", "videoId", "id")
    if video_id is None or not str(video_id).strip():
        return None
    video_id = str(video_id).strip()
    fields: dict[str, Any] = {
        "video_id": video_id,
        "title": _get(item, "title"),
        "description": _get(item, "description"),
        "channel_id": _get(item, "channel_id", "channelId") or owner_channel_id,
        "channel_title": _get(item, "channel_title", "channelTitle"),
        "published_at": _as_datetime(_get(item, "published_at", "publishedAt")),
        "duration_seconds": _as_int(
            _get(item, "duration_seconds", "duration", "durationSeconds")
        ),
        "thumbnail_url": _get(item, "thumbnail_url", "thumbnailUrl"),
        "url": _get(item, "url") or f"https://www.youtube.com/watch?v={video_id}",
        "view_count": _as_int(_get(item, "view_count", "views", "viewCount")),
        "like_count": _as_int(_get(item, "like_count", "likes", "likeCount")),
        "comment_count": _as_int(
            _get(item, "comment_count", "comments", "commentCount")
        ),
        "source": _get(item, "source") or default_source,
        "niche": _get(item, "niche") or niche,
        "owner_channel_id": owner_channel_id,
        "is_owner_video": True,
    }
    # Drop None values so missing source data stays absent (never 0).
    return {key: value for key, value in fields.items() if value is not None}


def _extract_snapshot_fields(
    item: Any,
    *,
    video_id: str,
    default_source: str,
) -> Optional[dict[str, Any]]:
    if item is None:
        return None
    source = _get(item, "source") or default_source
    fetched_at = _as_datetime(
        _get(item, "fetched_at", "captured_at", "timestamp", "recorded_at")
    )
    view_count = _as_int(_get(item, "view_count", "views", "viewCount"))
    like_count = _as_int(_get(item, "like_count", "likes", "likeCount"))
    comment_count = _as_int(
        _get(item, "comment_count", "comments", "commentCount")
    )
    if view_count is None and like_count is None and comment_count is None:
        return None
    raw = _get(item, "raw")
    if raw is None:
        extra = _get(item, "extra")
        if isinstance(extra, Mapping) and extra:
            raw = dict(extra)
    snapshot: dict[str, Any] = {
        "video_id": str(_get(item, "video_id", "id") or video_id),
        "source": str(source),
        "view_count": view_count,
        "like_count": like_count,
        "comment_count": comment_count,
        "raw": raw,
    }
    if fetched_at is not None:
        snapshot["fetched_at"] = fetched_at
    return {
        key: value for key, value in snapshot.items() if value is not None
    }


def _snapshot_duplicate(
    repo_obj: Any, snapshot: Snapshot
) -> bool:
    try:
        latest = repo_obj.get_latest_snapshot(snapshot.video_id, source=snapshot.source)
    except Exception:  # pragma: no cover - defensive
        return False
    if latest is None:
        return False
    return (
        latest.fetched_at == snapshot.fetched_at
        and latest.view_count == snapshot.view_count
        and latest.like_count == snapshot.like_count
        and latest.comment_count == snapshot.comment_count
    )


# ---------------------------------------------------------------------------
# Sync
# ---------------------------------------------------------------------------


async def async_sync_owner_videos(
    repo: Any,
    owner_channel_id: str,
    adapter: Any,
    niche: Optional[str] = None,
    *,
    limit: int = 50,
    snapshot: bool = True,
    status: str = "tracking",
    source: Optional[str] = None,
    now: Optional[datetime] = None,
) -> OwnerVideoSyncResult:
    """Fetch and store the owner channel's videos and snapshots."""

    if repo is None:
        raise ValueError("repository is required")
    if adapter is None:
        raise ValueError("adapter is required")
    if not isinstance(owner_channel_id, str) or not owner_channel_id.strip():
        raise ValueError("owner_channel_id must be a non-empty string")
    owner_channel_id = owner_channel_id.strip()
    if limit <= 0:
        raise ValueError("limit must be positive")

    repo_obj = _repo_of(repo)
    if repo_obj is None:
        raise ValueError("repository is required")
    db = _db_of(repo) or _db_of(repo_obj)

    current_time = ensure_utc(now) or utcnow()
    default_source = (
        str(source).strip() if source and str(source).strip() else None
    ) or _adapter_source(adapter, DEFAULT_OWNER_VIDEO_SOURCE)

    raw_videos = await _fetch_owner_videos(adapter, owner_channel_id, limit)
    result = OwnerVideoSyncResult(
        owner_channel_id=owner_channel_id,
        niche=niche,
        fetched=len(raw_videos),
        source=default_source,
    )

    extracted: list[dict[str, Any]] = []
    for item in raw_videos:
        fields = _extract_video_fields(
            item,
            owner_channel_id=owner_channel_id,
            default_source=default_source,
            niche=niche,
        )
        if fields is None:
            continue
        extracted.append(fields)
        result.video_ids.append(fields["video_id"])

    stats_map: dict[str, Any] = {}
    if snapshot and extracted:
        stats_map = await _fetch_stats_map(
            adapter, [fields["video_id"] for fields in extracted]
        )

    for fields in extracted:
        video_id = fields["video_id"]
        stats_item = stats_map.get(video_id)
        snapshot_fields = None
        if snapshot:
            snapshot_fields = _extract_snapshot_fields(
                stats_item,
                video_id=video_id,
                default_source=default_source,
            )
            if snapshot_fields is None:
                # Fall back to the stats embedded in the video metadata.
                snapshot_fields = _extract_snapshot_fields(
                    {
                        "video_id": video_id,
                        "source": default_source,
                        "view_count": fields.get("view_count"),
                        "like_count": fields.get("like_count"),
                        "comment_count": fields.get("comment_count"),
                    },
                    video_id=video_id,
                    default_source=default_source,
                )

        video_fields = dict(fields)
        if snapshot_fields is not None:
            # Snapshot stats are the freshest reading; mirror them on video.
            for stat_key in ("view_count", "like_count", "comment_count"):
                if snapshot_fields.get(stat_key) is not None:
                    video_fields[stat_key] = snapshot_fields[stat_key]
            video_fields["last_snapshot_at"] = current_time
            video_fields["api_stats_source"] = snapshot_fields.get(
                "source", default_source
            )
            video_fields["api_stats_fetched_at"] = current_time
            video_fields["api_stats_expires_at"] = current_time + timedelta(
                days=API_DATA_TTL_DAYS
            )

        created = False
        if db is not None:
            existing = db.videos.find_one({"video_id": video_id})
            created = existing is None
            update_fields = dict(video_fields)
            update_fields.pop("video_id", None)
            update_fields["updated_at"] = current_time
            insert_fields = {
                "status": status,
                "first_seen_at": current_time,
                "created_at": current_time,
            }
            # $setOnInsert must not repeat any path present in $set.
            insert_fields = {
                key: value
                for key, value in insert_fields.items()
                if key not in update_fields
            }
            try:
                db.videos.update_one(
                    {"video_id": video_id},
                    {
                        "$set": update_fields,
                        "$setOnInsert": insert_fields,
                    },
                    upsert=True,
                )
            except Exception:
                # A unique index/duplicate race; retry as a plain update.
                db.videos.update_one(
                    {"video_id": video_id}, {"$set": update_fields}
                )

            # Upsert the owner_videos marker collection for easy listing.
            owner_doc_update = {
                "video_id": video_id,
                "owner_channel_id": owner_channel_id,
                "is_owner_video": True,
                "source": video_fields.get("source", default_source),
                "last_synced_at": current_time,
            }
            for key in (
                "title",
                "channel_id",
                "channel_title",
                "published_at",
                "url",
                "thumbnail_url",
                "duration_seconds",
                "niche",
            ):
                value = video_fields.get(key)
                if value is not None:
                    owner_doc_update[key] = value
            try:
                db.owner_videos.update_one(
                    {"video_id": video_id},
                    {
                        "$set": owner_doc_update,
                        "$setOnInsert": {
                            "first_synced_at": current_time,
                            "created_at": current_time,
                        },
                    },
                    upsert=True,
                )
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("owner_videos upsert failed for %s: %s", video_id, exc)
        else:
            model = Video.model_validate(
                {
                    **video_fields,
                    "status": status,
                    "first_seen_at": current_time,
                    "created_at": current_time,
                }
            )
            upsert = getattr(repo_obj, "upsert_video_if_new", None)
            if callable(upsert):
                _, created = upsert(model)
            elif callable(getattr(repo_obj, "upsert_video", None)):
                repo_obj.upsert_video(model)

        if created:
            result.created += 1
        else:
            result.updated += 1

        if snapshot and snapshot_fields is not None:
            try:
                snapshot_model = Snapshot.model_validate(snapshot_fields)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "invalid owner snapshot for %s: %s", video_id, exc
                )
                snapshot_model = None
            if snapshot_model is not None and not _snapshot_duplicate(
                repo_obj, snapshot_model
            ):
                save = getattr(repo_obj, "save_snapshot", None)
                if callable(save):
                    save(snapshot_model)
                elif db is not None:
                    doc = snapshot_model.to_mongo()
                    doc.pop("_id", None)
                    db.snapshots.insert_one(doc)
                result.snapshots_saved += 1

    return result


def sync_owner_videos(
    repo: Any,
    owner_channel_id: str,
    adapter: Any,
    niche: Optional[str] = None,
    **kwargs: Any,
) -> OwnerVideoSyncResult:
    """Synchronous wrapper around :func:`async_sync_owner_videos`.

    Works with both async adapters (the standard ``SourceAdapter`` protocol)
    and simple synchronous fakes used in tests.  Must not be called from a
    running event loop; use :func:`async_sync_owner_videos` there.
    """

    coro = async_sync_owner_videos(
        repo, owner_channel_id, adapter, niche, **kwargs
    )
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    coro.close()
    raise RuntimeError(
        "sync_owner_videos cannot run inside an event loop; "
        "use await async_sync_owner_videos(...)"
    )


def list_owner_videos(
    repo: Any,
    *,
    owner_channel_id: Optional[str] = None,
    niche: Optional[str] = None,
    limit: Optional[int] = None,
) -> list[dict[str, Any]]:
    """List tracked owner-video marker documents."""

    db = _db_of(repo) or _db_of(_repo_of(repo))
    if db is None:
        return []
    query: dict[str, Any] = {}
    if owner_channel_id is not None:
        query["owner_channel_id"] = owner_channel_id
    if niche is not None:
        query["niche"] = niche
    cursor = db.owner_videos.find(query).sort([("published_at", -1)])
    if limit is not None:
        cursor = cursor.limit(int(limit))
    documents: list[dict[str, Any]] = []
    for doc in cursor:
        item = dict(doc)
        item.pop("_id", None)
        documents.append(item)
    return documents
