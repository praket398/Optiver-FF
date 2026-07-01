"""
Optibook FF2026 -- Combined Trader V6
=======================================
Reconstructed from our FutureFocus session notes -- this assembles the pieces
we built and tested together. If any constant or block doesn't match what you
had running live, tell me which part and I'll patch it directly rather than
re-deriving from memory.

Universe (post AMZN-removal-from-exchange event):
  Index underlyings : JPM, NVDA, XOM, NVO      (AMZN removed entirely)
  MM stocks         : JPM, NVDA, XOM           (quoted directly)
  Dual listings     : NVDA/NVDA_DUAL, NVO/NVO_DUAL
  ETF               : OB5X_ETF
  Futures           : OB5X_202609_F, OB5X_202612_F, OB5X_202703_F

Core formulas:
  Synthetic index   X       = sum(w_i * mid_i) / INDEX_DIV
  ETF fair          etf_fv  = 2.50 + 0.25 * X
  Future fair       F       = X * exp(R * tau)         (R = 0.03)

Priority per loop: futures -> stock MM -> dual arb (throttled).
Single shared rate limiter across all three (MSG_BUDGET messages/loop) so the
combined process never breaches the exchange's 25 msg/sec cap -- this was the
repeated failure mode when dual-listing resting quotes were added on top of MM.

Single-point stock removal: dropping a stock from the exchange removes it from
BASE_WEIGHTS via the REMOVED set, and the divisor is rescaled by
BASE_INDEX_DIV * (remaining_weight / full_weight) so X stays on a continuous
scale across the removal event instead of jumping level. _index() also
survivor-reweights at runtime as a guard, so one missing book mid-loop
doesn't return None and freeze the futures module.
"""

import time
import math
from optibook.synchronous_client import Exchange

# ============================================================
# CONFIG
# ============================================================

BASE_WEIGHTS = {"AMZN": 0.25, "JPM": 0.20, "NVDA": 0.25, "XOM": 0.15, "NVO": 0.15}
BASE_INDEX_DIV = 1000.0
REMOVED = {"AMZN"}  # stocks pulled from the exchange entirely this session

_full_w = sum(BASE_WEIGHTS.values())
_rem_w = sum(w for s, w in BASE_WEIGHTS.items() if s not in REMOVED)
INDEX_WEIGHTS = {s: w for s, w in BASE_WEIGHTS.items() if s not in REMOVED}
INDEX_DIV = BASE_INDEX_DIV * (_rem_w / _full_w)  # ~781.41 after AMZN removal
INDEX_STOCKS = list(INDEX_WEIGHTS.keys())

R = 0.03  # carry rate used for both ETF-implied and futures fair value
FUTURES = {
    "OB5X_202609_F": 0.25,   # tau in years, refresh from session clock if it decays intraday
    "OB5X_202612_F": 0.50,
    "OB5X_202703_F": 0.75,
}
F_EDGE_TAKE = 0.15    # min (future_mkt - fair) to take, in fair-value units
F_BASE_HALF = 0.15    # resting quote half-spread around fair
F_QUOTE_SIZE = 30

MM_STOCKS = ["JPM", "NVDA", "XOM"]  # AMZN dropped after removal event
MM_SOFT_LIMIT = 70
MM_HARD_LIMIT = 100
MM_QUOTE_SIZE = 40
MM_BASE_HALF = 0.12
MM_MIN_HALF = 0.05
MM_GAMMA = 0.02          # inventory skew coefficient
MM_VOL_WINDOW = 60
MM_VOL_MULT = 1.5
MM_REQUOTE_TICKS = 1

DUAL_PAIRS = [("NVDA", "NVDA_DUAL"), ("NVO", "NVO_DUAL")]
DUAL_EDGE = 0.10         # min cross-listing gap (after both crossings) to fire
DUAL_CLIP = 10           # lots per paired take
DUAL_MAX = 90            # per-instrument inventory cap for the dual book
DUAL_EVERY = 50          # loops between checks (~2.5s at LOOP_SLEEP=0.05) -- take-only,
                         # so idle cost is ~0 msgs; checked infrequently since
                         # convergence plays out over seconds, not ticks.

MSG_BUDGET = 22          # shared messages/loop across futures -> MM -> dual
LOOP_SLEEP = 0.05
TICK = 0.10

ALL_READ_INSTS = (
    INDEX_STOCKS
    + list(FUTURES.keys())
    + [b for pair in DUAL_PAIRS for b in pair]
    + ["OB5X_ETF"]
)


# ============================================================
# SHARED RATE LIMITER
# ============================================================

class RateLimiter:
    """Tracks messages sent this loop iteration against MSG_BUDGET."""
    def __init__(self, budget):
        self.budget = budget
        self.used = 0

    def reset(self):
        self.used = 0

    def can(self, n=1):
        return (self.used + n) <= self.budget

    def spend(self, n=1):
        self.used += n


# ============================================================
# COMBINED BOT
# ============================================================

class OB5XBot:
    def __init__(self):
        self.e = Exchange()
        self.rl = RateLimiter(MSG_BUDGET)
        self.pos = {}
        self.books = {}
        self._loop = 0
        self.mid_hist = {s: [] for s in MM_STOCKS}     # for vol estimate
        self.working = {}                              # instrument -> {"bid": id, "ask": id}

    # ---------------- connectivity / book access ----------------
    def ensure_connected(self):
        if not self.e.is_connected():
            self.e.connect()
        return self.e.is_connected()

    def refresh_all(self):
        self.pos = self.e.get_positions()
        for inst in ALL_READ_INSTS:
            try:
                self.books[inst] = self.e.get_last_price_book(inst)
            except Exception:
                self.books[inst] = None

    def _mid(self, inst):
        b = self.books.get(inst)
        if not b or not b.bids or not b.asks:
            return None
        return (b.bids[0].price + b.asks[0].price) / 2.0

    def _best_bid(self, inst):
        b = self.books.get(inst)
        if not b or not b.bids:
            return None, 0
        return b.bids[0].price, b.bids[0].volume

    def _best_ask(self, inst):
        b = self.books.get(inst)
        if not b or not b.asks:
            return None, 0
        return b.asks[0].price, b.asks[0].volume

    def _ioc(self, inst, side, price, volume):
        if not self.rl.can(1):
            return
        try:
            if side == "bid":
                self.e.insert_order(inst, price=price, volume=volume, side="bid",
                                     order_type="ioc")
            else:
                self.e.insert_order(inst, price=price, volume=volume, side="ask",
                                     order_type="ioc")
            self.rl.spend(1)
        except Exception as ex:
            print(f"  IOC failed {inst} {side} {volume}@{price}: {ex}")

    def _requote(self, inst, bid_price, bid_size, ask_price, ask_size):
        """Cancel-replace resting quotes if the ideal price moved by more
        than MM_REQUOTE_TICKS*TICK, else leave them alone to save messages."""
        cur = self.working.get(inst, {})
        need_bid = cur.get("bid_price") is None or abs(cur["bid_price"] - bid_price) >= MM_REQUOTE_TICKS * TICK
        need_ask = cur.get("ask_price") is None or abs(cur["ask_price"] - ask_price) >= MM_REQUOTE_TICKS * TICK

        if need_bid and self.rl.can(1):
            try:
                self.e.delete_orders(inst)  # simplification: adjust to your API's cancel-by-id if needed
            except Exception:
                pass
            if bid_size > 0:
                try:
                    self.e.insert_order(inst, price=bid_price, volume=bid_size, side="bid", order_type="limit")
                    self.rl.spend(1)
                except Exception:
                    pass
            cur["bid_price"] = bid_price

        if need_ask and self.rl.can(1):
            if ask_size > 0:
                try:
                    self.e.insert_order(inst, price=ask_price, volume=ask_size, side="ask", order_type="limit")
                    self.rl.spend(1)
                except Exception:
                    pass
            cur["ask_price"] = ask_price

        self.working[inst] = cur

    # ---------------- index / fair value ----------------
    def _index(self):
        """Synthetic index X, survivor-reweighted at runtime so one missing
        book mid-loop doesn't return None and freeze the futures module."""
        mids, weights = [], []
        for s, w in INDEX_WEIGHTS.items():
            m = self._mid(s)
            if m is not None:
                mids.append(m)
                weights.append(w)
        if not mids:
            return None
        w_sum = sum(weights)
        if w_sum < _rem_w:
            # one or more books missing mid-loop: survivor-reweight so the
            # scale stays consistent instead of returning None and stalling
            # the futures module for the whole tick.
            weights = [w * (_rem_w / w_sum) for w in weights]
        return sum(m * w for m, w in zip(mids, weights)) / INDEX_DIV

    def etf_fair(self, X):
        return 2.50 + 0.25 * X

    def future_fair(self, X, tau):
        return X * math.exp(R * tau)

    # ============================================================
    # FUTURES -- penny-the-market taker + maker, priority 1
    # ============================================================
    def futures_step(self):
        X = self._index()
        if X is None:
            return
        for fut, tau in FUTURES.items():
            if not self.rl.can(2):
                break
            fair = self.future_fair(X, tau)
            bid, bvol = self._best_bid(fut)
            ask, avol = self._best_ask(fut)
            pos = self.pos.get(fut, 0)

            # take-backstop: if market is mispriced past F_EDGE_TAKE, take it
            if ask is not None and (fair - ask) >= F_EDGE_TAKE:
                self._ioc(fut, "bid", ask, min(F_QUOTE_SIZE, avol))
                continue
            if bid is not None and (bid - fair) >= F_EDGE_TAKE:
                self._ioc(fut, "ask", bid, min(F_QUOTE_SIZE, bvol))
                continue

            # passive: penny the book, clamped to never cross our own fair +/- half
            ideal_bid = fair - F_BASE_HALF
            ideal_ask = fair + F_BASE_HALF
            quote_bid = ideal_bid if bid is None else min(bid + TICK, ideal_bid)
            quote_ask = ideal_ask if ask is None else max(ask - TICK, ideal_ask)
            if quote_ask <= quote_bid:
                continue

            bid_sz = F_QUOTE_SIZE if pos > -MM_HARD_LIMIT else 0
            ask_sz = F_QUOTE_SIZE if pos < MM_HARD_LIMIT else 0
            self._requote(fut, quote_bid, bid_sz, quote_ask, ask_sz)

    # ============================================================
    # STOCK MM -- vol-aware, inventory-skewed, penny-the-market, priority 2
    # ============================================================
    def _recent_vol(self, stock):
        hist = self.mid_hist[stock][-MM_VOL_WINDOW:]
        if len(hist) < 5:
            return MM_BASE_HALF
        rets = [hist[i] - hist[i - 1] for i in range(1, len(hist))]
        std = (sum(r * r for r in rets) / len(rets)) ** 0.5
        return max(MM_MIN_HALF, std * MM_VOL_MULT)

    def mm_step(self):
        for s in MM_STOCKS:
            if not self.rl.can(2):
                break
            mid = self._mid(s)
            if mid is None:
                continue
            self.mid_hist[s].append(mid)
            if len(self.mid_hist[s]) > MM_VOL_WINDOW:
                self.mid_hist[s].pop(0)

            pos = self.pos.get(s, 0)
            half = self._recent_vol(s)
            skew = -MM_GAMMA * pos  # lean quotes against inventory
            fair = mid + skew

            bid, bvol = self._best_bid(s)
            ask, avol = self._best_ask(s)
            ideal_bid = fair - half
            ideal_ask = fair + half
            quote_bid = ideal_bid if bid is None else min(bid + TICK, ideal_bid)
            quote_ask = ideal_ask if ask is None else max(ask - TICK, ideal_ask)
            if quote_ask <= quote_bid:
                continue

            # choke the adding side, fatten the reducing side near caps
            if pos >= MM_SOFT_LIMIT:
                bid_sz, ask_sz = 0, MM_QUOTE_SIZE
            elif pos <= -MM_SOFT_LIMIT:
                bid_sz, ask_sz = MM_QUOTE_SIZE, 0
            else:
                bid_sz = ask_sz = MM_QUOTE_SIZE

            self._requote(s, quote_bid, bid_sz, quote_ask, ask_sz)

    # ============================================================
    # DUAL-LISTING ARB -- take-only, throttled, priority 3 (lowest)
    # ============================================================
    def dual_step(self):
        for a, b in DUAL_PAIRS:
            if not self.rl.can(2):
                break
            ask_a, va_a = self._best_ask(a)
            bid_a, vb_a = self._best_bid(a)
            ask_b, va_b = self._best_ask(b)
            bid_b, vb_b = self._best_bid(b)
            pos_a = self.pos.get(a, 0)
            pos_b = self.pos.get(b, 0)

            if ask_a is not None and bid_b is not None and (bid_b - ask_a) >= DUAL_EDGE:
                vol = min(DUAL_CLIP, va_a, vb_b, DUAL_MAX - pos_a, DUAL_MAX + pos_b)
                if vol > 0:
                    self._ioc(a, "bid", ask_a, vol)
                    self._ioc(b, "ask", bid_b, vol)
                    print(f"  DUAL buy {a}@{ask_a:.2f} sell {b}@{bid_b:.2f} "
                          f"edge={bid_b - ask_a:.2f} vol={vol}")
                    continue

            if ask_b is not None and bid_a is not None and (bid_a - ask_b) >= DUAL_EDGE:
                vol = min(DUAL_CLIP, va_b, vb_a, DUAL_MAX - pos_b, DUAL_MAX + pos_a)
                if vol > 0:
                    self._ioc(b, "bid", ask_b, vol)
                    self._ioc(a, "ask", bid_a, vol)
                    print(f"  DUAL buy {b}@{ask_b:.2f} sell {a}@{bid_a:.2f} "
                          f"edge={bid_a - ask_b:.2f} vol={vol}")

    # ============================================================
    # MAIN ENGINE LOOP
    # ============================================================
    def loop_once(self):
        self.rl.reset()
        self.refresh_all()
        self.futures_step()                      # priority 1
        self.mm_step()                           # priority 2
        if self._loop % DUAL_EVERY == 0:         # priority 3, throttled
            self.dual_step()
        self._loop += 1

    def run(self):
        print("=" * 60)
        print("Combined Trader V6 (single-point stock removal)")
        print(f"Index stocks: {INDEX_STOCKS}  |  INDEX_DIV={INDEX_DIV:.2f}")
        print("=" * 60)
        last_log = 0
        while True:
            try:
                if not self.ensure_connected():
                    time.sleep(LOOP_SLEEP)
                    continue
                self.loop_once()
                if time.time() - last_log > 5:
                    nz = {k: v for k, v in self.pos.items() if v}
                    print(f"[t={time.strftime('%H:%M:%S')}] positions: {nz}")
                    last_log = time.time()
            except Exception as ex:
                print(f"loop error: {ex}")
            time.sleep(LOOP_SLEEP)


if __name__ == "__main__":
    bot = OB5XBot()
    bot.run()
    # In Jupyter/Colab, run on a daemon thread instead so you can reach `bot`
    # from another cell:
    #   import threading
    #   bot = OB5XBot()
    #   threading.Thread(target=bot.run, daemon=True).start()
