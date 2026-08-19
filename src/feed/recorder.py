"""Persists every raw WS frame to disk so training data accumulates
independently of development time and any run can be replayed deterministically
later, live-connection or not.

    python -m feed.recorder --symbols BTC/USD ETH/USD SOL/USD --out data/raw

Frames land gzip-compressed, newline-delimited JSON, one file per UTC day,
flushed on every write. Each line is `{"recv_ts": <float>, "raw": "<original
frame text>"}` — the raw text is kept byte-for-byte (not re-serialized through
float) so a later replay can re-run the exact same checksum validation the
live client would have.

Depth defaults to 25, not the max 1000: measured live, depth=1000 for two
symbols runs ~9 GB/day, depth=25 with gzip runs roughly two orders of
magnitude smaller, and 25 levels is already far past what the order-flow-
imbalance and queue-depth features need (a handful of levels). A disk guard
stops the recorder outright if free space drops below a floor, so a multi-day
unattended run can't fill the disk to zero regardless of depth choice.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import logging
import shutil
import signal
from datetime import datetime, timezone
from pathlib import Path

from feed.kraken_client import KrakenBookClient

logger = logging.getLogger(__name__)

DEFAULT_MIN_FREE_GB = 2.0
DISK_CHECK_EVERY_N_WRITES = 500


class DiskGuardStop(Exception):
    """Raised to unwind the consumer loop when free space drops too low."""


class Recorder:
    def __init__(self, out_dir: Path, min_free_gb: float) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.min_free_bytes = min_free_gb * (1024 ** 3)
        self._file = None
        self._current_date: str | None = None
        self.count = 0

    def _path_for(self, date_str: str) -> Path:
        return self.out_dir / f"{date_str}.ndjson.gz"

    def _check_disk(self) -> None:
        free = shutil.disk_usage(self.out_dir).free
        if free < self.min_free_bytes:
            raise DiskGuardStop(
                f"free disk space {free / 1e9:.2f} GB fell below the "
                f"{self.min_free_bytes / 1e9:.2f} GB floor")

    def write(self, recv_ts: float, raw_text: str) -> None:
        if self.count % DISK_CHECK_EVERY_N_WRITES == 0:
            self._check_disk()
        date_str = datetime.fromtimestamp(recv_ts, tz=timezone.utc).strftime(
            "%Y-%m-%d")
        if date_str != self._current_date:
            if self._file is not None:
                self._file.close()
            self._file = gzip.open(self._path_for(date_str), "at")
            self._current_date = date_str
            logger.info("recording to %s", self._path_for(date_str))
        line = json.dumps({"recv_ts": recv_ts, "raw": raw_text})
        self._file.write(line + "\n")
        self._file.flush()
        self.count += 1

    def close(self) -> None:
        if self._file is not None:
            self._file.close()


async def run(symbols: list[str], depth: int, out_dir: Path,
               min_free_gb: float) -> None:
    client = KrakenBookClient(symbols=symbols, depth=depth,
                               include_trades=True)
    recorder = Recorder(out_dir, min_free_gb)
    stop = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    async def consume():
        async for msg in client.messages():
            try:
                recorder.write(msg.recv_ts, msg.raw_text)
            except DiskGuardStop as exc:
                logger.error("stopping recorder: %s", exc)
                stop.set()
                break
            if recorder.count % 1000 == 0:
                logger.info("recorded %d messages", recorder.count)
            if stop.is_set():
                break

    consumer_task = asyncio.create_task(consume())
    await stop.wait()
    consumer_task.cancel()
    recorder.close()
    logger.info("stopped, %d messages recorded total", recorder.count)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", nargs="+", default=["BTC/USD", "ETH/USD"])
    ap.add_argument("--depth", type=int, default=25,
                     choices=[10, 25, 100, 500, 1000])
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    ap.add_argument("--min-free-gb", type=float, default=DEFAULT_MIN_FREE_GB)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    asyncio.run(run(args.symbols, args.depth, args.out, args.min_free_gb))


if __name__ == "__main__":
    main()
