"""Long-running Telegram bot process for YouTube Radar.

Run with::

    python -m youtube_radar.telegram.bot

Requires ``TELEGRAM_TOKEN`` and ``TELEGRAM_CHAT_ID`` in the environment
(or a ``.env`` file next to the project root).  The bot:

* polls ``getUpdates`` with a configurable timeout,
* answers every ``callback_query`` (token resolution + store side effects
  via :mod:`youtube_radar.telegram.callbacks`),
* exposes a small :class:`TelegramClient` httpx wrapper used by other
  pipeline stages to push :func:`format_alert_message` output, digests,
  silent warnings and near-miss reports to the chat.

The client supports both sync (default) and async usage.  Token/feedback
state is stored in a :class:`MongoFeedbackStore` when ``MONGODB_URI`` is
set, otherwise in an :class:`InMemoryFeedbackStore`.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
import time
from typing import Any, Optional

import httpx

from .callbacks import (
    CALLBACK_ACTIONS,
    FeedbackStore,
    InMemoryFeedbackStore,
    MongoFeedbackStore,
    build_alert_keyboard,
    handle_callback_data,
)
from .formatter import (
    AlertPayload,
    NearMissItem,
    format_alert_message,
    format_daily_digest,
    format_silent_warning,
    format_weekly_near_miss,
)

log = logging.getLogger(__name__)

TELEGRAM_API = "https://api.telegram.org"


def _make_feedback_store() -> FeedbackStore:
    """Pick a MongoDB-backed store when MONGODB_URI is available."""

    uri = os.environ.get("MONGODB_URI", "").strip()
    db_name = os.environ.get("MONGODB_DB_NAME", "youtube_radar")
    if uri:
        try:
            from pymongo import MongoClient  # type: ignore[import-not-found]

            client = MongoClient(uri)
            store = MongoFeedbackStore(client[db_name])
            log.info("feedback store: MongoDB (%s/%s)", uri, db_name)
            return store
        except Exception as exc:  # pragma: no cover - env dependent
            log.warning("could not use MongoDB feedback store (%s); using memory", exc)
    return InMemoryFeedbackStore()


class TelegramClient:
    """Thin httpx wrapper around the Telegram Bot API.

    Sync by default; pass ``async_=True`` for a coroutine-based client.
    """

    def __init__(
        self,
        token: str,
        *,
        base_url: str = TELEGRAM_API,
        timeout: float = 30.0,
        transport: Optional[httpx.BaseTransport] = None,
        async_: bool = False,
    ) -> None:
        self.token = token
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.async_ = async_
        self._transport = transport
        self._client: Optional[httpx.Client] = None
        self._aclient: Optional[httpx.AsyncClient] = None

    # -- lifecycle ------------------------------------------------------ #

    @property
    def url(self) -> str:
        return f"{self.base_url}/bot{self.token}"

    def _sync(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                timeout=self.timeout,
                transport=self._transport,
                base_url=self.url,
            )
        return self._client

    def _async(self) -> httpx.AsyncClient:
        if self._aclient is None:
            self._aclient = httpx.AsyncClient(
                timeout=self.timeout,
                transport=self._transport,
                base_url=self.url,
            )
        return self._aclient

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    async def aclose(self) -> None:
        if self._aclient is not None:
            await self._aclient.aclose()
            self._aclient = None

    # -- generic request ------------------------------------------------ #

    def _post(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        response = self._sync().post(f"/{method}", json=payload)
        response.raise_for_status()
        body = response.json()
        if not body.get("ok", False):
            raise RuntimeError(f"Telegram API error in {method}: {body}")
        return body["result"]

    async def _apost(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        response = await self._async().post(f"/{method}", json=payload)
        response.raise_for_status()
        body = response.json()
        if not body.get("ok", False):
            raise RuntimeError(f"Telegram API error in {method}: {body}")
        return body["result"]

    # -- message sending ------------------------------------------------ #

    def send_text(
        self,
        chat_id: str,
        text: str,
        *,
        reply_markup: Optional[Any] = None,
    ) -> dict[str, Any]:
        """``sendMessage`` with optional inline keyboard."""

        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": False,
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        return self._post("sendMessage", payload)

    def send_photo(
        self,
        chat_id: str,
        photo_url: str,
        caption: str = "",
        *,
        reply_markup: Optional[Any] = None,
    ) -> dict[str, Any]:
        """``sendPhoto`` (falls back to ``send_text`` on failure)."""

        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "photo": photo_url,
            "caption": caption,
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        try:
            return self._post("sendPhoto", payload)
        except Exception:
            log.warning("sendPhoto failed, falling back to text", exc_info=True)
            payload.pop("photo", None)
            payload.pop("caption", None)
            payload["text"] = caption
            return self._post("sendMessage", payload)

    def answer_callback_query(
        self, callback_query_id: str, text: str = ""
    ) -> dict[str, Any]:
        return self._post(
            "answerCallbackQuery",
            {"callback_query_id": callback_query_id, "text": text},
        )

    def get_updates(
        self,
        offset: Optional[int] = None,
        *,
        timeout: int = 0,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {"timeout": timeout, "limit": limit}
        if offset is not None:
            payload["offset"] = offset
        return self._post("getUpdates", payload)

    # -- async twins ------------------------------------------------------ #

    async def asend_text(
        self,
        chat_id: str,
        text: str,
        *,
        reply_markup: Optional[Any] = None,
    ) -> dict[str, Any]:
        return await self._apost("sendMessage", {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "reply_markup": reply_markup,
        } if reply_markup is not None else {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
        })

    async def aanswer_callback_query(
        self, callback_query_id: str, text: str = ""
    ) -> dict[str, Any]:
        return await self._apost(
            "answerCallbackQuery",
            {"callback_query_id": callback_query_id, "text": text},
        )

    async def aget_updates(
        self,
        offset: Optional[int] = None,
        *,
        timeout: int = 0,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {"timeout": timeout, "limit": limit}
        if offset is not None:
            payload["offset"] = offset
        return await self._apost("getUpdates", payload)


class TelegramBot:
    """Long-running polling bot.

    Usage::

        bot = TelegramBot(token="...", chat_id="...")
        bot.run()           # blocks until SIGINT/SIGTERM or an error
    """

    def __init__(
        self,
        token: str,
        chat_id: str,
        *,
        store: Optional[FeedbackStore] = None,
        client: Optional[TelegramClient] = None,
        poll_timeout: int = 30,
        limit: int = 100,
        base_url: str = TELEGRAM_API,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.chat_id = chat_id
        self.poll_timeout = poll_timeout
        self.limit = limit
        self.store: FeedbackStore = store or InMemoryFeedbackStore()
        self.client = client or TelegramClient(
            token, base_url=base_url, transport=transport
        )
        self._offset: Optional[int] = None
        self._stop = False

    # -- public API used by pipeline code ------------------------------- #

    def send_alert(self, payload: AlertPayload) -> dict[str, Any]:
        """Send one alert with thumbnail + inline keyboard."""

        text = format_alert_message(payload)
        keyboard = build_alert_keyboard(self.store, payload)
        reply_markup: Optional[dict[str, Any]] = (
            {"inline_keyboard": keyboard} if keyboard else None
        )
        if payload.thumbnail:
            return self.client.send_photo(
                self.chat_id, payload.thumbnail, caption=text,
                reply_markup=reply_markup,
            )
        return self.client.send_text(self.chat_id, text, reply_markup=reply_markup)

    def send_daily_digest(self, alerts: list[AlertPayload]) -> dict[str, Any]:
        return self.client.send_text(self.chat_id, format_daily_digest(alerts))

    def send_silent_warning(
        self, niche: str, provider: str, details: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        return self.client.send_text(
            self.chat_id, format_silent_warning(niche, provider, details)
        )

    def send_weekly_near_miss(
        self, near_misses: list[NearMissItem]
    ) -> dict[str, Any]:
        return self.client.send_text(
            self.chat_id, format_weekly_near_miss(near_misses)
        )

    # -- update handling ------------------------------------------------- #

    def handle_update(self, update: dict[str, Any]) -> None:
        """Process one raw update dict (``callback_query`` updates)."""

        callback = update.get("callback_query")
        if not isinstance(callback, dict):
            return
        callback_id = callback.get("callback_query_id") or callback.get("id", "")
        data = callback.get("data")
        user = callback.get("from") or {}
        confirmation = handle_callback_data(
            data,
            self.store,
            user_id=user.get("id"),
            chat_id=callback.get("chat", {}).get("id") if callback.get("chat") else None,
        )
        try:
            self.client.answer_callback_query(
                callback_id, confirmation or "✅"
            )
        except Exception:
            log.exception("failed to answer callback query %s", callback_id)

    # -- polling loop ---------------------------------------------------- #

    def _poll_once(self) -> bool:
        """One blocking getUpdates call.  Returns False to stop."""

        try:
            updates = self.client.get_updates(
                self._offset, timeout=self.poll_timeout, limit=self.limit
            )
        except httpx.HTTPError as exc:
            log.warning("getUpdates failed: %s", exc)
            time.sleep(2)
            return True

        for update in updates:
            self.handle_update(update)
            self._offset = update.get("update_id", 0) + 1
        return True

    def drain_updates(self) -> int:
        """Non-blocking drain of all pending updates (for scheduled batch runs)."""

        processed = 0
        while True:
            try:
                updates = self.client.get_updates(
                    self._offset, timeout=0, limit=self.limit
                )
            except httpx.HTTPError as exc:
                log.warning("drain_updates getUpdates failed: %s", exc)
                break
            if not updates:
                break
            for update in updates:
                self.handle_update(update)
                self._offset = update.get("update_id", 0) + 1
                processed += 1
            if len(updates) < self.limit:
                break
        if processed and self._offset is not None:
            try:
                self.client.get_updates(self._offset, timeout=0, limit=1)
            except httpx.HTTPError:
                pass
        return processed

    def run(self) -> None:
        """Block, polling getUpdates until SIGINT/SIGTERM.

        SIGINT/SIGTERM set a stop flag; the loop exits cleanly after the
        current in-flight call returns.
        """

        def _handle_signal(signum: int, frame: Any) -> None:
            log.info("received signal %s, stopping after current poll", signum)
            self._stop = True

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):  # not in main thread
                pass

        log.info(
            "starting Telegram bot (chat=%s, poll_timeout=%ss)",
            self.chat_id, self.poll_timeout,
        )
        while not self._stop:
            if not self._poll_once():
                break
        log.info("Telegram bot stopped")
        self.client.close()

    async def arun(self) -> None:
        """Async variant of :meth:`run` (for tests / asyncio contexts)."""

        log.info(
            "starting async Telegram bot (chat=%s, poll_timeout=%ss)",
            self.chat_id, self.poll_timeout,
        )
        while not self._stop:
            try:
                updates = await self.client.aget_updates(
                    self._offset, timeout=self.poll_timeout, limit=self.limit
                )
            except httpx.HTTPError as exc:
                log.warning("getUpdates failed: %s", exc)
                await asyncio.sleep(2)
                continue
            for update in updates:
                await self.ahandle_update(update)
                self._offset = update.get("update_id", 0) + 1
        log.info("async Telegram bot stopped")
        await self.client.aclose()

    async def ahandle_update(self, update: dict[str, Any]) -> None:
        callback = update.get("callback_query")
        if not isinstance(callback, dict):
            return
        callback_id = callback.get("callback_query_id") or callback.get("id", "")
        data = callback.get("data")
        user = callback.get("from") or {}
        confirmation = handle_callback_data(
            data,
            self.store,
            user_id=user.get("id"),
            chat_id=callback.get("chat", {}).get("id") if callback.get("chat") else None,
        )
        try:
            await self.client.aanswer_callback_query(callback_id, confirmation or "✅")
        except Exception:
            log.exception("failed to answer callback query %s", callback_id)


# --------------------------------------------------------------------- #
# CLI entrypoint
# --------------------------------------------------------------------- #


def _resolve_settings() -> tuple[str, str, FeedbackStore]:
    """Load token/chat/store from env or .env, raising on missing values."""

    try:
        from ..config import load_settings  # type: ignore

        settings = load_settings()
    except Exception:
        settings = None

    token = os.environ.get("TELEGRAM_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if settings is not None:
        token = token or getattr(settings, "telegram_token", "")
        chat_id = chat_id or getattr(settings, "telegram_chat_id", "")
    if not token or not chat_id:
        raise SystemExit(
            "TELEGRAM_TOKEN and TELEGRAM_CHAT_ID must be set "
            "(env vars or .env at the project root)"
        )
    return token, chat_id, _make_feedback_store()


def main() -> int:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    token, chat_id, store = _resolve_settings()
    bot = TelegramBot(token, chat_id, store=store)
    bot.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
