"""CLI / Colab entrypoint for the discovery & snapshot pipeline.

Usage::

    python -m youtube_radar.pipeline.runner --mode discover --niche space_science
    python -m youtube_radar.pipeline.runner --mode snapshot --niche space_science
    python -m youtube_radar.pipeline.runner --mode all      --niche space_science

The runner wires adapters + storage + quota ledger + circuit breaker. The
default implementations in this module are in-memory stand-ins; the merged
``db/`` layer can supply production ones through the same constructor
injection (see :class:`Runner`).
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as _dt
import json
import logging
from typing import Any

from youtube_radar.pipeline.discover import run_discovery
from youtube_radar.pipeline.protocols import (
    CircuitBreaker,
    NicheConfig,
    QuotaLedger,
    VideoStore,
)
from youtube_radar.pipeline.snapshot import run_snapshot
from youtube_radar.sources.base import NormalizedSnapshot, NormalizedVideo, SearchQuery
from youtube_radar.sources.rss import RSSAdapter
from youtube_radar.sources.youtube_api import YouTubeAPIAdapter

log = logging.getLogger(__name__)

# --------------------------------------------------------------------- #
# Default in-memory implementations of the pipeline Protocols.
# Production: swap these for db/ backends (owner's parallel worker).
# --------------------------------------------------------------------- #


class InMemoryVideoStore:
    """Minimal :class:`VideoStore` stand-in with a status filter."""

    def __init__(self) -> None:
        self._videos: dict[str, NormalizedVideo] = {}
        self._statuses: dict[str, str] = {}
        self._snapshots: list[NormalizedSnapshot] = []

    def save_video(self, video: NormalizedVideo) -> None:
        self._videos[video.video_id] = video
        self._statuses.setdefault(video.video_id, "tracking")

    def save_snapshot(self, snapshot: NormalizedSnapshot) -> None:
        self._snapshots.append(snapshot)

    def known_video_ids(self) -> set[str]:
        return set(self._videos)

    def load_tracked_videos(
        self, max_age: _dt.timedelta, now: _dt.datetime | None = None
    ) -> list[NormalizedVideo]:
        now = now or _dt.datetime.now(_dt.timezone.utc)
        cutoff = now - max_age
        out = []
        for vid, video in self._videos.items():
            if self._statuses.get(vid) != "tracking":
                continue
            if video.published_at is None:
                continue
            if video.published_at >= cutoff:
                out.append(video)
        return out


class InMemoryQuotaLedger:
    """Simple per-period quota ledger; ``available`` decrements on record."""

    def __init__(self, period_quota: int = 60000) -> None:
        self._remaining = period_quota

    def check_available(self, cost: int = 1) -> bool:
        return self._remaining >= cost

    def record(self, cost: int) -> None:
        self._remaining -= cost


class InMemoryCircuitBreaker:
    """Trips after ``fail_threshold`` consecutive failures."""

    def __init__(self, fail_threshold: int = 3) -> None:
        self._fails = 0
        self._threshold = fail_threshold

    def record_success(self) -> None:
        self._fails = 0

    def record_failure(self) -> None:
        self._fails += 1

    @property
    def open(self) -> bool:
        return self._fails >= self._threshold


# --------------------------------------------------------------------- #
# Niche configuration
# --------------------------------------------------------------------- #

DEFAULT_NICHES: dict[str, NicheConfig] = {
    "space_science": NicheConfig(
        niche="space_science",
        keywords=["space documentary", "NASA documentary", "telescope"],
        watched_channels=[],
    ),
}


def load_niche(niche: str) -> NicheConfig:
    try:
        from youtube_radar.config import load_config

        app_cfg = load_config()
        if niche in app_cfg.niches:
            nc = app_cfg.niches[niche]
            return NicheConfig(
                niche=niche,
                keywords=list(nc.seed_keywords),
                watched_channels=[],
                snapshot_window_hours=nc.discovery.snapshot_max_age_hours,
                search_window_hours=nc.discovery.published_after_hours,
                search_orders=["date", "viewCount"],
            )
    except Exception:
        pass
    if niche in DEFAULT_NICHES:
        return DEFAULT_NICHES[niche]
    return NicheConfig(niche=niche, keywords=[niche.replace("_", " ")])


# --------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------- #


class Runner:
    """Wires an adapter + storage + quota + breaker and runs the pipeline.

    Adapters, storage, quota, and breaker are all injectable; the runner
    itself is transport-agnostic so it can be driven from a CLI or Colab.
    """

    def __init__(
        self,
        *,
        adapter: Any,
        store: VideoStore | None = None,
        quota: QuotaLedger | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.adapter = adapter
        self.store: VideoStore = store or InMemoryVideoStore()
        self.quota: QuotaLedger = quota or InMemoryQuotaLedger()
        self.breaker: CircuitBreaker = breaker or InMemoryCircuitBreaker()

    async def discover(self, config: NicheConfig) -> Any:
        return await run_discovery(
            adapter=self.adapter,
            config=config,
            store=self.store,
            quota=self.quota,
            breaker=self.breaker,
        )

    async def snapshot(self, config: NicheConfig) -> Any:
        return await run_snapshot(
            adapter=self.adapter,
            config=config,
            store=self.store,
        )

    async def run(self, mode: str, config: NicheConfig) -> dict[str, Any]:
        if mode == "discover":
            result = await self.discover(config)
            return {"mode": mode, "result": result.to_dict()}
        if mode == "snapshot":
            result = await self.snapshot(config)
            return {"mode": mode, "result": result.to_dict()}
        if mode == "all":
            d = await self.discover(config)
            s = await self.snapshot(config)
            return {
                "mode": "all",
                "discover": d.to_dict(),
                "snapshot": s.to_dict(),
            }
        raise ValueError(f"unknown mode {mode!r}")


# --------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------- #


def _build_adapter(args: argparse.Namespace) -> Any:
    if args.source == "rss":
        return RSSAdapter()
    return YouTubeAPIAdapter(args.api_key)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="youtube_radar.pipeline.runner")
    parser.add_argument(
        "--mode",
        choices=[
            "discover",
            "snapshot",
            "all",
            "evaluate",
            "watch",
            "learn",
            "metrics",
            "enrich",
            "idea-cards",
            "topics",
            "signals",
            "sync-channels",
            "cycle",
        ],
        required=True,
    )
    parser.add_argument("--niche", required=True)
    parser.add_argument(
        "--source",
        choices=["youtube_api", "rss"],
        default="youtube_api",
    )
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--storage",
        choices=["auto", "mongo", "memory"],
        default="auto",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args(argv)

    logging.basicConfig(level=args.log_level.upper())

    from youtube_radar.config import load_settings

    settings = load_settings()
    if args.api_key is None and settings.youtube_api_key:
        args.api_key = settings.youtube_api_key

    config = load_niche(args.niche)
    adapter = _build_adapter(args)

    use_mongo = args.storage == "mongo" or (
        args.storage == "auto" and bool(settings.mongodb_uri)
    )
    if use_mongo:
        if not settings.mongodb_uri:
            raise SystemExit("MONGODB_URI is required when --storage mongo is selected")
        from youtube_radar.db.circuit_breaker import CircuitBreaker as DBCircuitBreaker
        from youtube_radar.db.client import ensure_indexes, get_database
        from youtube_radar.db.quota import QuotaLedger as DBQuotaLedger
        from youtube_radar.db.repositories import Repository
        from youtube_radar.pipeline.mongo_backend import (
            MongoVideoStore,
            ProviderBreakerAdapter,
            ProviderQuotaAdapter,
        )

        db = get_database(settings.mongodb_uri, settings.mongodb_db_name)
        ensure_indexes(db)
        repo = Repository(db)
        store: VideoStore = MongoVideoStore(repo, niche=args.niche, source=args.source)
        quota: QuotaLedger = ProviderQuotaAdapter(
            DBQuotaLedger(db), provider="youtube_search", cost_override=1
        )
        breaker: CircuitBreaker = ProviderBreakerAdapter(DBCircuitBreaker(), provider=args.source)
    else:
        store = InMemoryVideoStore()
        quota = InMemoryQuotaLedger()
        breaker = InMemoryCircuitBreaker()

    runner = Runner(
        adapter=adapter,
        store=store,
        quota=quota,
        breaker=breaker,
    )

    if args.mode == "evaluate":
        if not use_mongo:
            raise SystemExit("--mode evaluate requires MongoDB (--storage mongo / MONGODB_URI)")
        from youtube_radar.config import load_config
        from youtube_radar.pipeline.evaluate import evaluate_and_alert
        from youtube_radar.telegram.bot import TelegramBot, TelegramClient
        from youtube_radar.telegram.callbacks import MongoFeedbackStore

        app_cfg = load_config()
        niche_cfg = app_cfg.niches.get(args.niche)
        bot = None
        if settings.telegram_token and settings.telegram_chat_id:
            bot = TelegramBot(
                token=settings.telegram_token,
                chat_id=settings.telegram_chat_id,
                store=MongoFeedbackStore(db),
            )
        eval_res = evaluate_and_alert(
            repo,
            niche=args.niche,
            bot=bot,
            filters_config=niche_cfg.filters if niche_cfg else None,
            blocklist_terms=niche_cfg.blocklist_terms if niche_cfg else None,
            max_age_hours=config.snapshot_window_hours,
        )
        out = {"mode": "evaluate", "result": eval_res.to_dict()}
        if args.as_json:
            print(json.dumps(out, default=str))
        else:
            for key, value in out.items():
                print(f"{key}: {value}")
        return 0

    if args.mode == "watch":
        if not use_mongo:
            raise SystemExit("--mode watch requires MongoDB (--storage mongo / MONGODB_URI)")
        from dataclasses import asdict
        from youtube_radar.channels.watcher import poll_watched_channels

        rss_adapter = RSSAdapter()
        api_adapter = YouTubeAPIAdapter(args.api_key) if args.api_key else None

        async def _watch() -> Any:
            try:
                return await poll_watched_channels(
                    repo,
                    rss_adapter,
                    api_adapter=api_adapter,
                    niche=args.niche,
                )
            finally:
                for client in (rss_adapter, api_adapter):
                    if client is not None and hasattr(client, "aclose"):
                        await client.aclose()

        watch_res = asyncio.run(_watch())
        out = {"mode": "watch", "result": asdict(watch_res)}
        print(json.dumps(out, default=str) if args.as_json else f"watch: {out['result']}")
        return 0

    if args.mode == "learn":
        if not use_mongo:
            raise SystemExit("--mode learn requires MongoDB (--storage mongo / MONGODB_URI)")
        from youtube_radar.learning.rewards import evaluate_pending_rewards

        updated = evaluate_pending_rewards(repo, keyword_repo=repo)
        out = {"mode": "learn", "result": {"updated_keywords": len(updated)}}
        print(json.dumps(out, default=str) if args.as_json else f"learn: {out['result']}")
        return 0

    if args.mode == "metrics":
        if not use_mongo:
            raise SystemExit("--mode metrics requires MongoDB (--storage mongo / MONGODB_URI)")
        from dataclasses import asdict
        from youtube_radar.metrics.weekly import compute_weekly_metrics, format_weekly_metrics_message

        report = compute_weekly_metrics(db, niche=args.niche)
        if args.as_json:
            print(json.dumps({"mode": "metrics", "result": asdict(report)}, default=str))
        else:
            print(format_weekly_metrics_message(report))
        return 0

    if args.mode == "enrich":
        if not use_mongo:
            raise SystemExit("--mode enrich requires MongoDB (--storage mongo / MONGODB_URI)")
        from dataclasses import asdict
        from youtube_radar.sources.enrichment import EnrichmentService
        from youtube_radar.sources.monid import MonidAdapter
        from youtube_radar.sources.ytdlp import YtDlpAdapter

        monid = (
            MonidAdapter(
                api_key=settings.monid_api_key,
                quota=DBQuotaLedger(db),
                breaker=DBCircuitBreaker(),
            )
            if settings.monid_api_key
            else None
        )
        svc = EnrichmentService(monid=monid, ytdlp=YtDlpAdapter())
        alerted = repo.list_videos(niche=args.niche, status="alerted", limit=10)

        async def _enrich() -> list[dict[str, Any]]:
            results: list[dict[str, Any]] = []
            try:
                for v in alerted:
                    t = await svc.fetch_transcript(v.video_id)
                    results.append(
                        {
                            "video_id": v.video_id,
                            "transcript_source": t.source if t else None,
                            "has_transcript": bool(t and t.text),
                        }
                    )
                return results
            finally:
                if monid is not None and hasattr(monid, "aclose"):
                    await monid.aclose()

        enriched = asyncio.run(_enrich())
        out = {"mode": "enrich", "result": {"count": len(enriched), "items": enriched}}
        print(json.dumps(out, default=str) if args.as_json else f"enrich: {out['result']}")
        return 0

    if args.mode == "idea-cards":
        if not use_mongo:
            raise SystemExit("--mode idea-cards requires MongoDB (--storage mongo / MONGODB_URI)")
        from youtube_radar.ai.client import AIConfig, GeminiClient
        from youtube_radar.ai.tasks import generate_idea_card

        ai_client = (
            GeminiClient(AIConfig(api_key=settings.gemini_api_key, model=settings.gemini_model))
            if settings.gemini_api_key
            else None
        )
        alerted = repo.list_videos(niche=args.niche, status="alerted", limit=10)
        cards = [generate_idea_card(v, client=ai_client).model_dump() for v in alerted]
        out = {"mode": "idea-cards", "result": {"count": len(cards), "cards": cards}}
        print(json.dumps(out, default=str) if args.as_json else f"idea-cards: {out['result']}")
        return 0

    if args.mode == "topics":
        if not use_mongo:
            raise SystemExit("--mode topics requires MongoDB (--storage mongo / MONGODB_URI)")
        from dataclasses import asdict
        from youtube_radar.topics.detector import detect_rising_topics

        videos = repo.list_tracking_videos(max_age_hours=48, niche=args.niche)
        channels = {c.channel_id: c for c in repo.list_channels()}
        alerts = detect_rising_topics(videos, channels, niche=args.niche)
        out = {
            "mode": "topics",
            "result": {"count": len(alerts), "alerts": [asdict(a) for a in alerts]},
        }
        print(json.dumps(out, default=str) if args.as_json else f"topics: {out['result']}")
        return 0

    if args.mode == "signals":
        from youtube_radar.config import load_config
        from youtube_radar.signals.extractor import extract_signal_keywords
        from youtube_radar.signals.feeds import OutsideSignalFetcher

        app_cfg = load_config()
        niche_cfg = app_cfg.niches.get(args.niche)
        fetcher = OutsideSignalFetcher()

        async def _signals() -> list[Any]:
            try:
                return await fetcher.fetch_all()
            finally:
                if hasattr(fetcher, "aclose"):
                    await fetcher.aclose()

        items = asyncio.run(_signals())
        kws = extract_signal_keywords(
            items,
            blocklist_terms=niche_cfg.blocklist_terms if niche_cfg else None,
        )
        out = {
            "mode": "signals",
            "result": {"items_fetched": len(items), "keywords": kws},
        }
        print(json.dumps(out, default=str) if args.as_json else f"signals: {out['result']}")
        return 0

    if args.mode == "sync-channels":
        if not use_mongo:
            raise SystemExit("--mode sync-channels requires MongoDB (--storage mongo / MONGODB_URI)")
        from youtube_radar.pipeline.channels_sync import sync_channels_for_videos

        rss_adapter = RSSAdapter()

        async def _sync_ch() -> Any:
            try:
                return await sync_channels_for_videos(
                    repo,
                    niche=args.niche,
                    api_adapter=adapter,
                    rss_adapter=rss_adapter,
                    quota_ledger=DBQuotaLedger(db),
                    breaker=DBCircuitBreaker(),
                )
            finally:
                for client in (adapter, rss_adapter):
                    if hasattr(client, "aclose"):
                        await client.aclose()

        sync_res = asyncio.run(_sync_ch())
        out = {"mode": "sync-channels", "result": sync_res.to_dict()}
        print(json.dumps(out, default=str) if args.as_json else f"sync-channels: {out['result']}")
        return 0

    if args.mode == "cycle":
        if not use_mongo:
            raise SystemExit("--mode cycle requires MongoDB (--storage mongo / MONGODB_URI)")
        from dataclasses import asdict
        from youtube_radar.ai.client import AIConfig, GeminiClient
        from youtube_radar.ai.tasks import propose_and_register_explore_keywords
        from youtube_radar.channels.watcher import poll_watched_channels
        from youtube_radar.config import load_config
        from youtube_radar.learning.bandit import pick_keywords
        from youtube_radar.learning.keywords import KeywordManager
        from youtube_radar.learning.rewards import evaluate_pending_rewards
        from youtube_radar.pipeline.channels_sync import sync_channels_for_videos
        from youtube_radar.pipeline.evaluate import evaluate_and_alert
        from youtube_radar.pipeline.relevance import run_relevance_check
        from youtube_radar.telegram.bot import TelegramBot
        from youtube_radar.telegram.callbacks import MongoFeedbackStore
        from youtube_radar.topics.detector import detect_rising_topics

        app_cfg = load_config()
        niche_cfg = app_cfg.niches.get(args.niche)
        started_at = _dt.datetime.now(_dt.timezone.utc)
        niche_doc = db.niches.find_one({"key": args.niche})
        if niche_cfg is not None and niche_doc is None:
            niche_doc = {
                "key": args.niche,
                "name": niche_cfg.name or args.niche.replace("_", " ").title(),
                "sentence": f"Rising long-form English videos about {niche_cfg.name or args.niche.replace('_', ' ')}",
                "description_version": 1,
                "language": niche_cfg.language,
                "format": niche_cfg.format,
                "seed_keywords": list(niche_cfg.seed_keywords),
                "templates": list(niche_cfg.templates),
                "blocklist_terms": list(niche_cfg.blocklist_terms),
                "discovery": niche_cfg.discovery.model_dump(),
                "filters": niche_cfg.filters.model_dump(),
                "exploration_share": 0.10,
                "timezone": "Asia/Jakarta",
                "provider_order": ["youtube_api", "rss", "monid"],
                "updated_at": started_at,
            }
            db.niches.insert_one(dict(niche_doc))
        niche_sentence = (
            (niche_doc or {}).get("sentence")
            or (niche_doc or {}).get("description")
            or None
        )
        description_version = int((niche_doc or {}).get("description_version") or 1)
        effective_seeds = list((niche_doc or {}).get("seed_keywords") or config.keywords)
        effective_blocklist = list(
            (niche_doc or {}).get("blocklist_terms")
            or (niche_cfg.blocklist_terms if niche_cfg else [])
        )
        bot = None
        callbacks_drained = 0
        if settings.telegram_token and settings.telegram_chat_id:
            bot = TelegramBot(
                token=settings.telegram_token,
                chat_id=settings.telegram_chat_id,
                store=MongoFeedbackStore(db),
            )
            if not settings.telegram_use_webhook:
                callbacks_drained = bot.drain_updates()

        # Ensure seeds exist and pick keywords via Thompson sampling bandit.
        kw_mgr = KeywordManager(repo)
        kw_mgr.ensure_seed_keywords(args.niche, config.keywords)
        active_kws = [k for k in repo.list_keywords(niche=args.niche) if k.active]
        if active_kws:
            picked = pick_keywords(active_kws, min(len(active_kws), max(7, len(config.keywords))))
            config.keywords = [k.term for k in picked]

        rss_adapter = RSSAdapter()

        async def _run_ingest_watch_and_channels() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            try:
                watch_res = await poll_watched_channels(
                    repo,
                    rss_adapter,
                    api_adapter=adapter if hasattr(adapter, "watch_channel") else None,
                    niche=args.niche,
                )
                ingest = await runner.run("all", config)
                ch_sync = await sync_channels_for_videos(
                    repo,
                    niche=args.niche,
                    api_adapter=adapter,
                    rss_adapter=rss_adapter,
                    quota_ledger=DBQuotaLedger(db),
                    breaker=DBCircuitBreaker(),
                )
                return asdict(watch_res), ingest, ch_sync.to_dict()
            finally:
                for client in (adapter, rss_adapter):
                    if hasattr(client, "aclose"):
                        await client.aclose()

        watch_out, ingest_out, channel_sync_out = asyncio.run(_run_ingest_watch_and_channels())
        ai_client = (
            GeminiClient(AIConfig(api_key=settings.gemini_api_key, model=settings.gemini_model))
            if settings.gemini_api_key
            else None
        )
        relevance_res = run_relevance_check(
            repo,
            niche=args.niche,
            niche_description=niche_sentence,
            description_version=description_version,
            seed_keywords=effective_seeds,
            blocklist_terms=effective_blocklist,
            client=ai_client,
            max_age_hours=config.snapshot_window_hours,
        )
        eval_res = evaluate_and_alert(
            repo,
            niche=args.niche,
            bot=bot,
            filters_config=niche_cfg.filters if niche_cfg else None,
            blocklist_terms=effective_blocklist,
            max_age_hours=config.snapshot_window_hours,
        )
        videos = repo.list_tracking_videos(max_age_hours=48, niche=args.niche)
        channels = {c.channel_id: c for c in repo.list_channels()}
        topic_alerts = detect_rising_topics(videos, channels, niche=args.niche)
        updated_keywords = evaluate_pending_rewards(repo, keyword_repo=repo)

        new_explore_kws = propose_and_register_explore_keywords(
            repo,
            niche=args.niche,
            client=ai_client,
            blocklist_terms=effective_blocklist,
        )
        out = {
            "mode": "cycle",
            "result": {
                "callbacks_drained": callbacks_drained,
                "watch": watch_out,
                "discover": ingest_out["discover"],
                "snapshot": ingest_out["snapshot"],
                "sync_channels": channel_sync_out,
                "relevance": relevance_res.to_dict(),
                "evaluate": eval_res.to_dict(),
                "topics": {"count": len(topic_alerts), "alerts": [asdict(a) for a in topic_alerts]},
                "learn": {"updated_keywords": len(updated_keywords)},
                "explore_keywords_added": new_explore_kws,
            },
        }
        finished_at = _dt.datetime.now(_dt.timezone.utc)
        db.run_logs.insert_one(
            {
                "mode": "cycle",
                "niche": args.niche,
                "started_at": started_at,
                "finished_at": finished_at,
                "status": "ok",
                "summary": out["result"],
                "error": None,
            }
        )
        print(json.dumps(out, default=str) if args.as_json else f"cycle: {out['result']}")
        return 0

    async def _run() -> dict[str, Any]:
        try:
            return await runner.run(args.mode, config)
        finally:
            for closer in ("aclose",):
                if hasattr(adapter, closer):
                    await getattr(adapter, closer)()

    out = asyncio.run(_run())
    if args.as_json:
        print(json.dumps(out, default=str))
    else:
        for key, value in out.items():
            print(f"{key}: {value}")
    return 0


def _cli() -> None:
    """Entry point for ``python -m youtube_radar.pipeline``."""
    raise SystemExit(main())


if __name__ == "__main__":
    _cli()
