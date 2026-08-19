"""Kraken WebSocket v2 client for the public `book` and `trade` channels.

Kraken over Coinbase: Coinbase's `level2`/`level3`/`full` channels now require
API-key authentication (verified live, 2026-08-19); Kraken's `book` channel is
still public and additionally ships a per-update CRC32 checksum, which gives
free, protocol-level integrity checking instead of an ad hoc gap heuristic.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import websockets
from websockets.exceptions import ConnectionClosed

from feed.parsing import parse_frame

logger = logging.getLogger(__name__)

WS_URL = "wss://ws.kraken.com/v2"


@dataclass(frozen=True)
class RawMessage:
    """One WS frame, tagged with local receive time and the exact bytes."""

    recv_ts: float  # time.time() when the frame arrived, for latency accounting
    raw_text: str  # untouched frame text, for lossless recording/replay
    data: dict  # parsed payload (Decimal-preserving for book, float otherwise)


class KrakenBookClient:
    """Subscribes to `book` (+ optional `trade`) for a set of symbols and
    yields every frame as it arrives, reconnecting with backoff on drop."""

    def __init__(self, symbols: list[str], depth: int = 1000,
                 include_trades: bool = True,
                 max_backoff: float = 30.0) -> None:
        self.symbols = symbols
        self.depth = depth
        self.include_trades = include_trades
        self.max_backoff = max_backoff

    def _subscribe_messages(self) -> list[dict]:
        msgs = [{
            "method": "subscribe",
            "params": {"channel": "book", "symbol": self.symbols,
                       "depth": self.depth},
        }]
        if self.include_trades:
            msgs.append({
                "method": "subscribe",
                "params": {"channel": "trade", "symbol": self.symbols},
            })
        return msgs

    async def messages(self) -> AsyncIterator[RawMessage]:
        """Yields frames forever, transparently reconnecting on drop.

        A reconnect always re-subscribes, and Kraken sends a fresh `snapshot`
        on every subscribe (default `snapshot: true`), so a dropped
        connection self-heals into a correct book on the next message rather
        than silently drifting.
        """
        backoff = 1.0
        while True:
            try:
                async with websockets.connect(
                        WS_URL, ping_interval=20, ping_timeout=20) as ws:
                    for sub in self._subscribe_messages():
                        await ws.send(json.dumps(sub))
                    logger.info("connected, subscribed: symbols=%s depth=%d",
                                self.symbols, self.depth)
                    backoff = 1.0  # reset after a clean connect
                    async for raw_text in ws:
                        recv_ts = time.time()
                        data = parse_frame(raw_text)
                        if data.get("channel") == "error" or \
                                data.get("type") == "error":
                            logger.warning("feed error message: %s", data)
                        yield RawMessage(recv_ts=recv_ts, raw_text=raw_text,
                                          data=data)
            except (ConnectionClosed, OSError) as exc:
                logger.warning("connection dropped (%s), reconnecting in "
                                "%.1fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, self.max_backoff)
