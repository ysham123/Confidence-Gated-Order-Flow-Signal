<p align="center">
  <img src=".github/assets/banner.svg" alt="Confidence-Gated Order Flow Signal — Selective prediction with Polars and ONNX Runtime" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-0F172A?style=flat-square&logo=python&logoColor=38BDF8" alt="Python" />
  <img src="https://img.shields.io/badge/Features-Polars-0F172A?style=flat-square&logo=polars&logoColor=38BDF8" alt="Polars" />
  <img src="https://img.shields.io/badge/Inference-ONNX_Runtime_(65µs_p50)-0F172A?style=flat-square&logo=onnx&logoColor=2DD4BF" alt="ONNX Runtime" />
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#data">Data</a> ·
  <a href="#methodology">Methodology</a> ·
  <a href="#limitations">Limitations</a>
</p>

---

A confidence-gated short-horizon order-flow signal, trained and evaluated with a leakage-safe temporal split and a measured (not estimated) inference latency budget, running live against a real cryptocurrency exchange feed.

Pure Python throughout; no C++ or Rust anywhere in this pipeline. Speed comes from tool choice (**Polars** for bulk feature computation, **ONNX Runtime** for inference), not hand-written low-level code.

## Results

### Risk-coverage: the gate works

![Risk-coverage curve](docs/risk_coverage_curve.png)

Precision climbs cleanly as the confidence gate tightens and coverage drops, at
all three horizons. Read literally: at the 100ms horizon's tightest (most
conservative) setting, the model is right on 98.0% of the 17.7% of
opportunities it's willing to call. Loosen the gate to act on nearly two-thirds
of opportunities (62.1% coverage) and precision falls to 85.4%, still
comfortably past a coin flip. That tradeoff, higher precision on fewer calls
versus lower precision on more of them, is exactly what a selective-prediction
gate is supposed to make available as a dial, not a fixed choice.

### Latency: measured, not assumed

![Latency comparison](docs/latency_comparison.png)

| Stage | p50 | p95 | p99 | max | n |
|---|---|---|---|---|---|
| Feature computation | 3.61 ms | 4.07 ms | 4.42 ms | 13.4 ms | 5,000 |
| **ONNX Runtime inference** | **65 µs** | **75 µs** | **109 µs** | 283 µs | 5,000 |
| Raw XGBoost `predict_proba` | 289 µs | 348 µs | 409 µs | 19.8 ms | 5,000 |
| End-to-end (feature + ONNX) | 3.95 ms | 4.77 ms | 5.47 ms | 16.7 ms | 5,000 |
| End-to-end (feature + raw predict) | 4.16 ms | 4.53 ms | 4.76 ms | 33.3 ms | 5,000 |

Hardware: Apple M2 Pro (10 cores, 6P+4E), 16 GB RAM, macOS 14.4.1, Python 3.13.2,
single-threaded inference. 5,000 timed runs per stage after 200 discarded
warmup iterations, `time.perf_counter_ns()`. 500ms-horizon model, 52 input
features. Full methodology in [Benchmarking](#5-onnx-export-and-latency-benchmarking).

**ONNX Runtime is ~4.4x faster than calling XGBoost's own `predict_proba`
at p50** (65µs vs 289µs), a real, measured number, not the assumed win ONNX
conversion is usually given credit for on faith. But it barely moves the
end-to-end latency, because **feature computation, not model inference, is the
bottleneck** (3.6ms vs 65-289µs): see [Limitations](#limitations) for why, and
what a genuinely low-latency deployment would need to do differently.

## Architecture

```mermaid
flowchart LR
    A["Kraken WS<br/>book + trade channels"] --> B["Order book reconstruction<br/>+ CRC32 checksum validation"]
    B --> C["100ms grid<br/>(as-of join, per symbol)"]
    C --> D["Feature engineering<br/>OFI · queue imbalance · realized vol<br/>momentum · trade intensity"]
    D --> E["XGBoost<br/>(ONNX Runtime at inference)"]
    E --> F["Calibration<br/>isotonic / Platt"]
    F --> G{"confidence ≥<br/>threshold?"}
    G -->|yes| H["Signal: up / down"]
    G -->|no| I["Abstain"]
    H --> J["Backtest:<br/>spread + fee simulation"]
```

```
src/
  feed/        Kraken WebSocket client, recorder, reconnect handling
  book/        order book reconstruction (live or recorded), checksum validation
  features/    grid resampling, feature engineering, leakage-safe targets
  model/       temporal split, training, calibration, confidence gating
  inference/   ONNX export, streaming feature recompute, latency benchmark
  backtest/    replay + execution simulation
tests/         correctness + leakage tests
data/          recorded feed captures, engineered feature parquet
models/        trained models, calibrators, ONNX exports, result JSON
docs/          the plots embedded above
```

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest                                              # 18 tests

# Record live data (Ctrl-C to stop; runs indefinitely otherwise)
python -m feed.recorder --symbols BTC/USD ETH/USD SOL/USD --depth 25 --out data/raw

# One-shot correctness + integrity check against the live feed
python -m book.validate_live --symbols BTC/USD ETH/USD --seconds 60

# Full pipeline: features -> train -> export -> benchmark -> backtest
python -m features.pipeline --raw-dir data/raw --out data/features.parquet
python -m model.train --features data/features.parquet --out-dir models
python -m inference.export_onnx --model models/xgb_500ms.json \
    --results models/results.json --horizon 500ms --out models/xgb_500ms.onnx
python -m inference.benchmark --horizon 500ms --symbol BTC/USD
python -m backtest.simulate --horizon 500ms

# Regenerate the plots above
python -m model.plots --results models/results.json --out docs/risk_coverage_curve.png
python -m inference.plots --latency models/latency_500ms.json --out docs/latency_comparison.png
```

## Data

**A live crypto feed, not static ITCH samples, as the primary source.**
NASDAQ's historical ITCH files are order-by-order (L3) and free to download,
which sounds like the easier path, but they're also static: no reconnect
logic to write, no live integrity check to run, no "does this still work
against a feed that's actually moving right now" test. A signal that only
ever sees a fixed historical file can't demonstrate any of that, and a
selective-prediction gate is specifically a claim about behavior under live,
changing conditions. Crypto's 24/7 public WebSocket feeds make the live
version of this project actually buildable in one sitting; ITCH is used here,
per the spec, only as an optional secondary check (see
[Limitations](#limitations) for why it wasn't run).

**Kraken, not Coinbase.** The original plan (and the obvious first choice for
free L2 crypto data) was Coinbase Exchange's public `level2` WebSocket channel.
Live-tested against `wss://ws-feed.exchange.coinbase.com` on 2026-08-19, it
rejected the subscription: `"level2, level3, and full channels now require
authentication."` That's a real, current API change, not a documentation gap:
verified by connecting and reading the actual error message, not by trusting
old docs. Kraken's `wss://ws.kraken.com/v2` `book` channel is still public, and
additionally ships a per-update CRC32 checksum for free protocol-level
integrity checking (see below), so it's a strict upgrade over what Coinbase
would have offered anyway.

**Level 2, not level 3.** Kraken's public feed is price-level aggregated
(quantity resting at each price), not individual order-by-order detail. Every
feature here is built from L2 state: queue sizes and their changes, not
individual order lifecycles. This is stated here explicitly rather than left
for a reader to discover as a gap.

**Symbols and depth.** BTC/USD, ETH/USD, SOL/USD, top 25 price levels per side.
Feed messages are validated with Kraken's documented CRC32 checksum algorithm
on every single update (verified byte-for-byte against Kraken's own published
worked example before it shipped; see `tests/test_order_book.py`), and any
mismatch discards that symbol's book until the next snapshot rather than
silently continuing on state that's provably wrong.

**Recording window.** This dataset is session-length, not the multi-day
capture the spec's ideal calls for: **~17.7 minutes per symbol, 31,879 total
100ms-grid rows, 0 checksum mismatches, 0 crossed books** across the whole
capture. That's a deliberate, disclosed scope decision (see
[Limitations](#limitations)); the recorder (`feed/recorder.py`) has no
time limit and gzip-compresses its output (~0.8 GB/day/symbol observed), so
pointing it at a longer window is a config change, not a rewrite.

## Methodology

### 1. Feed ingestion and order book reconstruction

The WebSocket client (`feed/kraken_client.py`) subscribes to `book` and
`trade`, reconnects with exponential backoff on any drop, and re-subscribes
on reconnect; Kraken sends a fresh `snapshot` on every subscribe, so a
dropped connection self-heals into a correct book on the next message instead
of drifting. Every raw frame is persisted byte-for-byte
(`feed/recorder.py`) before any parsing, so a run is replayable later
regardless of whether the live connection is still available.

Reconstruction (`book/order_book.py`) recomputes Kraken's CRC32 checksum
after every applied update and compares it to the feed's own value: the
exact same top-10-levels, price-then-qty, asks-then-bids algorithm Kraken
documents, unit-tested against their published worked example
(checksum `3310070434`) before it touched real data. **Live-validated**
(`book/validate_live.py`) against Kraken's independent REST `Depth`
endpoint over a 60-second run: 0 checksum mismatches and 0 crossed books
across 15,628 applied updates. A handful of REST-vs-local top-of-book
comparisons differed during fast price moves, expected noise from two
independently-polled sources a network round-trip apart, not a
reconstruction bug, and reported separately from the two invariants that
matter (checksum, crossing) rather than papered over.

### 2. Feature engineering

Everything downstream operates on a uniform 100ms grid (`features/grid.py`),
not raw event timestamps; that's what makes "mid-price 500ms from now" a
well-defined row-shift instead of a variable-lag lookup. Book state is
attached via an as-of backward join (never look past the current grid
timestamp); trades are bucketed into the same grid via an epoch-aligned exact
join (a bucket only ever contains trades that happened inside it).

Features (`features/signals.py`), each over four lookback windows (100ms,
500ms, 1s, 5s):

- **Order flow imbalance**: the Cont/Kukanov/Stoikov transition formula
  (bid/ask price-and-size change classified as new/same/pulled), applied
  once per window between grid state now and `n` steps back rather than
  summed over every individual event inside the window, a disclosed
  simplification that's far easier to get right on a resampled grid.
- **Queue imbalance**: `(bid_qty - ask_qty) / (bid_qty + ask_qty)` at best
  level and summed over the top 5 levels.
- **Depth change**: best-level queue size delta over each window.
- **Realized volatility**: `sqrt(sum(one-step log return²))` over the
  window, the standard discretized RV estimator.
- **Momentum**: simple mid-price return over the window.
- **Trade intensity**: arrival rate and net signed volume from the `trade`
  channel, bucketed the same way.

**52 input features feed the model**: the 49 above plus a one-hot symbol
indicator (pooling all three symbols into one model to maximize sample size
given the session-length recording; see [Limitations](#limitations)).
Absolute price levels (`best_bid`, `mid`, raw depth prices) are deliberately
excluded: a tree that learns to split on a raw price memorizes today's price
range and stops generalizing the moment price drifts.

**Leakage tests, not just a claim** (`tests/test_no_leakage.py`): every
feature is truncation-invariant; recomputing on a prefix of the data and
comparing to the same rows from the full run must produce bit-identical
values, because a feature that depends on the future would change when the
future is deleted. The harness is itself checked by asserting the *opposite*
for targets (they're supposed to change), and a mechanical source-grep
guards that `features/signals.py` never contains a backward-looking shift.

### 3. Target definition

Sign of the forward mid-price return at 100ms, 500ms, and 1s, on the same
grid. **A literal zero return is excluded from the label, not folded into
"down."** At 100ms spacing the best quote frequently doesn't move between
consecutive samples (92.9% of raw 500ms returns in this dataset are exactly
zero before this fix), and a naive `return > 0` label buries the real
directional signal under a dominant flat-labeled-as-down majority (the labels
were 97%/3% before this was caught; they're near 50/50 after). `target_ret`
(the raw, unfiltered return, including zeros) is kept separately for anything
that needs magnitude, like backtest PnL, where a flat period should
contribute ~0 regardless of what was predicted.

### 4. Model training and leakage-safe evaluation

**Strict chronological 60/20/20 train/val/test split**
(`model/splits.py`), cut on a **shared wall-clock boundary across all
symbols pooled together**, not per-symbol row counts; a row-count split
could put symbol A's early minutes in train while symbol B's same minutes
land in test, leaking market-wide conditions across the boundary even though
no single symbol's own rows were shuffled.

**XGBoost, not a neural net**: order-flow features are heterogeneous,
low-dimensional (52 columns), and tabular: the regime where gradient-boosted
trees consistently match or beat neural nets, train in seconds without a
GPU, and hand back feature importances for free.

**Calibration is fit on validation only** (`model/calibration.py`), never
train or test; isotonic regression when there's enough validation data to
support its unconstrained step function (≥300 rows), Platt scaling (a
2-parameter logistic fit) otherwise, since isotonic on a small validation
split can fit a step per point and produce a jagged, overfit curve.

**Confidence-gated selective prediction** (`model/gating.py`):
`confidence = |p_up - 0.5| * 2` (0 at a coin flip, 1 at certainty); the model
only emits `up`/`down` when confidence clears a threshold, else `abstain`.
Named operating points are threshold values chosen from the *validation* set's
confidence distribution to hit target coverage (conservative 10%, moderate
30%, aggressive 60%), then applied as fixed thresholds to test; coverage is
tuned on val, scored on test, never the reverse.

| Horizon | Test rows | Raw AUC | Calibration | Conservative | Moderate | Aggressive |
|---|---|---|---|---|---|---|
| 100ms | 564 | 0.837 | isotonic | 98.0% prec @ 17.7% cov | 94.0% @ 32.3% | 85.4% @ 62.1% |
| 500ms | 1,426 | 0.762 | isotonic | 93.7% prec @ 13.3% cov | 89.0% @ 27.4% | 73.9% @ 69.8% |
| 1s | 2,080 | 0.732 | isotonic | 89.8% prec @ 9.4% cov | 84.8% @ 26.5% | 75.8% @ 56.1% |

### 5. ONNX export and latency benchmarking

Only the XGBoost tree ensemble is exported to ONNX (`inference/export_onnx.py`,
via `onnxmltools`), verified to match native `predict_proba` to float32
precision (max abs diff `2.1e-7`) before being trusted for benchmarking.
Calibration stays plain Python/NumPy: it's an O(1) sigmoid-or-lookup, several
orders of magnitude cheaper than walking 300 trees, so folding it into the
ONNX graph wouldn't move the latency numbers.

The benchmark (`inference/benchmark.py`) times five stages independently
(feature computation alone, ONNX inference alone, raw-predict inference
alone, and both full end-to-end paths), over 5,000 runs each with 200 warmup
iterations discarded, using `time.perf_counter_ns()` throughout. Feature
computation recomputes the real batch feature pipeline
(`features/signals.py`, the exact code training uses, not a second
hand-optimized implementation that could drift from it) over a small rolling
buffer, which is the honest cost of the design choice in
[Limitations](#limitations).

### 6. Backtesting

The held-out test split (already the most-recent, later-in-time slice from
the chronological split) is replayed through the full gated pipeline in
time order (`backtest/simulate.py`), simulating execution on every fired
signal:

- **Fill price crosses the real recorded spread**, not mid: a long pays the
  best ask at entry and receives the best bid at exit (mirrored for shorts).
  This is the actual observed cost of demanding immediacy, taken from real
  data rather than an assumed slippage bps.
- **A flat taker fee** is added on both legs. Default **80 bps/side**:
  Kraken Pro's published lowest-volume spot taker tier, verified directly
  against `kraken.com/features/fee-schedule` (spot-crypto tab) rather than
  assumed; a first draft of this backtest used a misremembered 2.6 bps and
  was corrected before publishing.
- **Instant, complete fills** at the quoted top-of-book price: no queue
  position, no partial fills, no execution latency (Phase 4 measured
  feature+inference latency in the low-single-digit milliseconds; that's
  folded in here as zero).

| Horizon | Op. point | Trades | Precision | Mean net return/trade | Win rate (net) |
|---|---|---|---|---|---|
| 500ms | conservative | 190 | 93.7% | **-159.1 bps** | 0.0% |
| 500ms | moderate | 391 | 89.0% | **-159.6 bps** | 0.0% |
| 500ms | aggressive | 995 | 73.9% | **-160.0 bps** | 0.0% |

At every horizon and every operating point, **net-of-fee win rate is 0%**:
even at 98% directional precision, the round-trip fee (160 bps) dwarfs the
typical target move (sub-2 bps at these horizons). Stripping the fee out
entirely (`--fee-bps 0`, isolating the spread-crossing cost alone) tells a
very different story for the 500ms model:

| Op. point | Trades | Precision | Mean gross return/trade | Win rate (gross of fees) |
|---|---|---|---|---|
| conservative | 190 | 93.7% | **+0.89 bps** | 75.8% |
| moderate | 391 | 89.0% | **+0.42 bps** | 64.5% |
| aggressive | 995 | 73.9% | -0.04 bps | 45.3% |

So the directional edge is real and survives the spread at the tighter
operating points; it just doesn't survive Kraken's lowest-tier taker fee.
That's the honest headline result, not a footnote: **precision is not the
same thing as profitability**, and a signal this short-horizon needs either
a much higher-volume fee tier, a maker/rebate execution style instead of
crossing the spread, or a longer horizon where the edge outgrows the cost.

## Limitations

- **Level 2, not level 3.** Every feature is built from price-aggregated
  book state, not individual order lifecycles. No queue-position-within-level
  modeling is possible from this feed.
- **Session-length dataset (~17.7 min/symbol), not the multi-day capture
  the spec's ideal calls for.** All numbers above should be read as "this
  approach works, measured honestly on the data available in one session,"
  not "this is what performance looks like across market regimes, day/night
  cycles, or news events." The recorder has no built-in time limit;
  extending the window is a config change, and re-running
  `features.pipeline` / `model.train` / `backtest.simulate` against more
  data is the natural next step, not a redesign.
- **Feature computation dominates end-to-end latency** (3.6ms vs 65-289µs
  for inference) because it re-runs the batch Polars pipeline on every call
  rather than maintaining incrementally-updated rolling state. That's an
  honest cost of reusing the exact tested feature code instead of a second,
  hand-optimized streaming implementation that could silently drift from it.
  A genuinely latency-sensitive deployment would need an incremental feature
  engine, a real follow-on, not something this benchmark hides.
- **Symbols are pooled into one model** with un-normalized native-unit
  quantity features (OFI, depth qty, trade volume aren't converted to a
  common USD-notional scale), a real approximation made to maximize sample
  size against a small dataset; the one-hot symbol feature lets tree splits
  partially compensate, which a linear model could not do.
- **Simplified execution model**: instant fills at quoted top-of-book, no
  partial fills, no queue position, no execution latency, no modeling of
  adverse selection beyond what the confidence gate itself provides (i.e.
  none; the gate reasons about calibrated prediction confidence, not about
  whether the market has already moved by the time an order would land).
- **No ITCH cross-validation was performed.** The spec named NASDAQ's
  historical ITCH 5.0 samples as an optional, non-blocking secondary check
  that the reconstruction/feature approach generalizes to order-by-order
  equities data. It wasn't run, noted here rather than left for a reader to assume.

## Requirements

Python 3.11+. `pip install -r requirements.txt`. See `requirements.txt` for
exact pinned lower bounds (websockets, polars, numpy, xgboost, scikit-learn,
onnx/onnxmltools/onnxruntime, matplotlib, pyarrow, pytest).
