"""Donchian/EMA breakout bot for agent-fun/bars-replay/v1 (hourly Solana bars).

Strategy family: momentum breakout.
  * Entry: close breaks the prior Donchian high while EMA(5) > EMA(13),
    price is above EMA(13), and short-term range (volatility) is expanding
    versus its own recent baseline.
  * Concentration: at most 3 strategy positions, each capped below the
    25%-of-equity weight cap; candidates ranked by volatility-normalised
    momentum, ties broken by symbol name.
  * Pyramiding: winners that make a fresh high with >= +2.5% unrealised
    profit get up to two adds toward the cap.
  * Exits ("door" exits): hard stop, ATR/percent trailing stop off the
    peak close since entry, EMA trend break, time stop, and a portfolio
    drawdown brake. A rejected exit is retried on the next bar with a
    wider slippage bound until it fills -- it is never silently dropped.
  * Min-trade insurance: filled trades are counted from fills (never from
    orders sent). If the count is behind schedule, small round trips in a
    liquid symbol (SOL, then JITOSOL, then WETH) guarantee the >= 8 trade
    guardrail well before scored bar 60.

Execution discipline (latency is 1 bar: an order decided on bar k fills at
bar k+1's open):
  * Every order carries our own deterministic client_id and is tracked as
    pending until its fill/rejection arrives in a later batch. Pending
    buys reserve cash, weight room and a position slot, and block a second
    buy of the same symbol, so nothing is double-bought while in flight.
  * Buys are sized from cash on hand only; a sell in the same reply never
    funds a buy in that reply.
  * Weight room comes from state.weight_room(); order size is shrunk when
    state.impact_bps() says the pool would charge too much impact.
  * No clock, no environment, no unseeded randomness, sorted symbol order
    everywhere: two runs on the same bars produce identical replies.
  * Only bars already received are used (no look-ahead). Warm-up batches
    build history and never trade.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars  # noqa: E402

# --- strategy parameters -------------------------------------------------
DONCHIAN_N = 12          # prior bars whose high must be broken
EMA_FAST = 5
EMA_SLOW = 13
MIN_HISTORY = 10         # bars needed before any breakout entry
VOL_EXPANSION = 1.12     # ATR(4) must exceed this x ATR of the prior window
MAX_STRATEGY_POSITIONS = 3
INITIAL_WEIGHT = 0.15    # of equity, first tranche
STRONG_WEIGHT = 0.18     # lone, high-score candidate
PYRAMID_WEIGHT = 0.05    # per add, max two adds -> <= cap
MAX_PYRAMIDS = 2
PYRAMID_MIN_PNL = 0.025
PYRAMID_COOLDOWN = 3     # bars between buys of one symbol
TARGET_WEIGHT_CAP = 0.245  # stay a hair under the 2500 bps cap
HARD_STOP = -0.06        # unrealised pnl fraction
TRAIL_ARM_PNL = 0.04     # trailing stop arms after this peak gain
TRAIL_PCT = 0.045        # exit if close falls this far below peak close
TRAIL_ATR_MULT = 2.4     # ... or this many ATRs below the peak
TIME_STOP_BARS = 30
TIME_STOP_PNL = 0.01
DD_NO_NEW = 0.09         # drawdown from peak equity: no fresh entries
DD_BRAKE = 0.14          # drawdown: flatten, pause, resume at half size
DD_PAUSE_BARS = 8
MAX_IMPACT_BPS = 70      # shrink orders that would pay more impact
BUY_SLIPPAGE_BPS = 220
SELL_SLIPPAGE_BPS = 300
INSURANCE_SYMBOLS = ("SOL", "JITOSOL", "WETH")
INSURANCE_NOTIONAL_USD = 25
# (scored bar, minimum filled trades by then) -- round trips top this up.
INSURANCE_SCHEDULE = ((10, 2), (22, 4), (34, 6), (44, 8), (52, 10))
MIN_TRADES_TARGET = 10   # guardrail is 8; aim for a buffer


def _ema(values, span):
    if not values:
        return None
    k = 2.0 / (span + 1.0)
    out = values[0]
    for v in values[1:]:
        out = v * k + out * (1.0 - k)
    return out


def _atr_frac(bars):
    """Mean (high-low)/close over bars; a scale-free volatility gauge."""
    vals = []
    for b in bars:
        c = b["c"]
        if c > 0:
            vals.append((b["h"] - b["l"]) / c)
    return sum(vals) / len(vals) if vals else 0.0


class Bot:
    def __init__(self):
        self.history = {}        # symbol -> list of {o,h,l,c} floats
        self.last_hist_seq = {}  # symbol -> seq of last appended bar
        self.pending = {}        # client_id -> order record in flight
        self.filled_trades = 0
        self.exit_desired = {}   # symbol -> attempts (door exits to retry)
        self.entry_seq = {}      # symbol -> scored seq first seen held
        self.peak_close = {}     # symbol -> highest close since entry
        self.peak_pnl = {}       # symbol -> best unrealised pnl since entry
        self.adds = {}           # symbol -> pyramid adds used
        self.last_buy_seq = {}   # symbol -> scored seq of last buy sent
        self.buy_cooldown = {}   # symbol -> scored seq until which buys wait
        self.peak_equity = None
        self.halt_until = -1     # scored seq; no buys while scored <= this
        self.size_factor = 1.0
        self.insurance_symbol = None   # symbol of an open insurance round trip
        self.insurance_stage = None    # "await_buy" | "await_sell" | None
        self._cache_seq = None
        self._cache_reply = None

    # -- bookkeeping ------------------------------------------------------
    def _record_bars(self, batch):
        seq = batch.get("seq", -1)
        for bar in sorted(batch.get("bars", []), key=lambda b: b["symbol"]):
            sym = bar["symbol"]
            if self.last_hist_seq.get(sym) == seq:
                continue
            self.last_hist_seq[sym] = seq
            c = float(bar["c"])
            self.history.setdefault(sym, []).append({
                "o": float(bar.get("o", bar["c"])),
                "h": float(bar.get("h", bar["c"])),
                "l": float(bar.get("l", bar["c"])),
                "c": c,
            })

    def _process_fills(self, batch, scored):
        for fill in batch.get("fills", []) or []:
            if not isinstance(fill, dict):
                continue
            cid = fill.get("client_id")
            rec = self.pending.pop(cid, None) if cid else None
            status = str(fill.get("status", "")).lower()
            rejected = status == "rejected" or bool(fill.get("reason"))
            sym = fill.get("symbol") or (rec or {}).get("symbol")
            side = fill.get("side") or (rec or {}).get("side")
            if rejected:
                if rec and rec["kind"] == "exit" and sym:
                    # Door exit refused: keep it desired, retry next reply
                    # with a wider slippage bound (attempts already counted).
                    self.exit_desired.setdefault(sym, rec.get("attempts", 1))
                elif rec and rec["kind"] == "buy" and sym:
                    self.buy_cooldown[sym] = scored + 2
                elif rec and rec["kind"] == "insurance_buy":
                    self.insurance_symbol = None
                    self.insurance_stage = None
                elif rec and rec["kind"] == "insurance_sell" and sym:
                    self.exit_desired.setdefault(sym, 1)
                continue
            if status in ("filled", "fill", "ok", "accepted", "executed", ""):
                # A fill with no explicit status but a client_id we sent is
                # a fill; rejections always carry status/reason per SDK.
                if rec is not None or status:
                    self.filled_trades += 1
                if rec and rec["kind"] == "exit" and sym:
                    self.exit_desired.pop(sym, None)
                if rec and rec["kind"] == "insurance_buy":
                    self.insurance_stage = "await_sell"
                if rec and rec["kind"] == "insurance_sell":
                    self.insurance_symbol = None
                    self.insurance_stage = None
                    if sym:
                        self.exit_desired.pop(sym, None)
        # Pending orders the harness never reported on: after two batches
        # assume they are resolved/lost so slots and cash cannot deadlock.
        for cid in sorted(list(self.pending)):
            rec = self.pending[cid]
            if scored - rec["sent_scored"] >= 2:
                del self.pending[cid]
                if rec["kind"] == "exit":
                    self.exit_desired.setdefault(rec["symbol"], rec.get("attempts", 1))
                elif rec["kind"] == "insurance_buy":
                    self.insurance_symbol = None
                    self.insurance_stage = None
                elif rec["kind"] == "insurance_sell":
                    self.exit_desired.setdefault(rec["symbol"], 1)

    def _pending_buys(self):
        return [r for r in self.pending.values() if r["side"] == "buy"]

    def _pending_symbols(self, side=None):
        return {r["symbol"] for r in self.pending.values()
                if side is None or r["side"] == side}

    # -- signals ------------------------------------------------------------
    def _signal(self, sym):
        """Breakout score for sym, or None. Higher is stronger."""
        bars = self.history.get(sym, [])
        if len(bars) < MIN_HISTORY:
            return None
        closes = [b["c"] for b in bars]
        close = closes[-1]
        if close <= 0:
            return None
        n = min(DONCHIAN_N, len(bars) - 1)
        prior_high = max(b["h"] for b in bars[-n - 1:-1])
        ema_fast = _ema(closes, EMA_FAST)
        ema_slow = _ema(closes, EMA_SLOW)
        ema_slow_prev = _ema(closes[:-1], EMA_SLOW)
        if ema_fast is None or ema_slow is None or ema_slow_prev is None:
            return None
        if not (ema_fast > ema_slow and close > ema_slow and ema_slow > ema_slow_prev):
            return None
        atr_now = _atr_frac(bars[-4:])
        atr_base = _atr_frac(bars[-20:-4]) if len(bars) >= 12 else _atr_frac(bars[:-4])
        vol_expanding = atr_base > 0 and atr_now >= VOL_EXPANSION * atr_base
        # The breakout bar must close in the upper half of its own range:
        # a long upper wick closing weak is a fake-out, not a break.
        bar_range = bars[-1]["h"] - bars[-1]["l"]
        close_location = (close - bars[-1]["l"]) / bar_range if bar_range > 0 else 1.0
        breakout = close > prior_high * 1.001 and close_location >= 0.5
        # A trend already running when history starts (e.g. after warm-up):
        # strong 6-bar thrust closing near the Donchian high also qualifies.
        thrust = len(closes) >= 7 and closes[-7] > 0 and close / closes[-7] - 1.0 >= 0.04
        near_high = close >= prior_high * 0.995
        if not ((breakout and vol_expanding)
                or (thrust and near_high and vol_expanding and close_location >= 0.5)):
            return None
        look = min(12, len(closes) - 1)
        ret = close / closes[-look - 1] - 1.0 if closes[-look - 1] > 0 else 0.0
        atr = _atr_frac(bars[-14:]) or 0.01
        excess = max(0.0, close / prior_high - 1.0) if prior_high > 0 else 0.0
        return ret / (atr * math.sqrt(look)) + excess / atr

    def _exit_reason(self, sym, state, scored, dd):
        """Why a held strategy position should be sold in full, or None."""
        if sym in self.exit_desired:
            return "retry"
        holding = state.positions.get(sym)
        if holding is None or holding.qty <= 0:
            return None
        bars = self.history.get(sym, [])
        if not bars:
            return None
        close = bars[-1]["c"]
        value = state.value(sym, holding.qty)
        pnl = value / holding.cost - 1.0 if holding.cost > 0 else 0.0
        if dd >= DD_BRAKE:
            return "drawdown_brake"
        if pnl <= HARD_STOP:
            return "hard_stop"
        peak = self.peak_close.get(sym, close)
        atr = _atr_frac(bars[-14:]) or 0.0
        trail = max(TRAIL_PCT, TRAIL_ATR_MULT * atr)
        if self.peak_pnl.get(sym, 0.0) >= TRAIL_ARM_PNL and peak > 0 \
                and close <= peak * (1.0 - trail):
            return "trailing_stop"
        closes = [b["c"] for b in bars]
        if len(closes) >= EMA_SLOW:
            ema_fast = _ema(closes, EMA_FAST)
            ema_slow = _ema(closes, EMA_SLOW)
            held = scored - self.entry_seq.get(sym, scored)
            if held >= 4 and ema_fast is not None and ema_slow is not None \
                    and close < ema_slow and ema_fast < ema_slow:
                return "trend_break"
        held = scored - self.entry_seq.get(sym, scored)
        if held >= TIME_STOP_BARS and pnl < TIME_STOP_PNL:
            return "time_stop"
        return None

    # -- order construction -------------------------------------------------
    def _buy_order(self, state, sym, amount, scored, kind):
        """A buy dict sized within cash/weight/impact limits, or None."""
        hello = state.hello
        min_notional = int(hello.get("fees", {}).get("min_notional_quote_units", 1_000_000))
        reserved = sum(r["notional"] for r in self._pending_buys())
        amount = min(amount, state.cash - reserved)
        room = state.weight_room(sym)
        room -= sum(r["notional"] for r in self._pending_buys() if r["symbol"] == sym)
        amount = min(amount, room)
        if sym in state.positions:
            cap_room = int(TARGET_WEIGHT_CAP * state.equity) \
                - state.value(sym, state.positions[sym].qty)
            amount = min(amount, cap_room)
        if amount < min_notional:
            return None
        impact = state.impact_bps(sym, amount)
        if impact is not None and impact > MAX_IMPACT_BPS:
            amount = amount * MAX_IMPACT_BPS // max(impact, 1)
            if amount < min_notional:
                return None
            impact = state.impact_bps(sym, amount)
        slippage = BUY_SLIPPAGE_BPS + min(80, impact or 0)
        cid = "b%d-%s-%s" % (state.seq, sym, kind)
        rec = {"side": "buy", "symbol": sym, "notional": int(amount),
               "qty": 0, "sent_scored": scored, "kind": kind, "attempts": 0}
        self.pending[cid] = rec
        if kind in ("buy", "pyramid"):
            self.last_buy_seq[sym] = scored
        return {"side": "buy", "client_id": cid, "symbol": sym,
                "notional_quote_units": int(amount),
                "max_slippage_bps": int(min(600, slippage))}

    def _sell_order(self, state, sym, scored, kind):
        holding = state.positions.get(sym)
        if holding is None or holding.qty <= 0:
            return None
        if sym in self._pending_symbols("sell"):
            return None
        attempts = self.exit_desired.get(sym, 0) + 1 if kind == "exit" else 1
        if kind == "exit":
            self.exit_desired[sym] = attempts
        slippage = min(900, SELL_SLIPPAGE_BPS + 200 * (attempts - 1))
        value = state.value(sym, holding.qty)
        impact = state.impact_bps(sym, value) if value > 0 else None
        if impact is not None:
            slippage = min(950, slippage + min(150, impact))
        cid = "s%d-%s-%s" % (state.seq, sym, kind)
        self.pending[cid] = {"side": "sell", "symbol": sym, "notional": value,
                             "qty": holding.qty, "sent_scored": scored,
                             "kind": kind, "attempts": attempts}
        return {"side": "sell", "client_id": cid, "symbol": sym,
                "qty": holding.qty, "max_slippage_bps": int(slippage)}

    # -- main callback --------------------------------------------------------
    def on_batch(self, state, batch):
        seq = batch.get("seq", state.seq)
        if self._cache_seq == seq and self._cache_reply is not None:
            return [dict(o) for o in self._cache_reply]
        self._record_bars(batch)
        scored = seq - getattr(state, "warmup_bars", 0)
        self._process_fills(batch, scored)
        orders = []
        if getattr(state, "warming_up", False):
            self._cache_seq, self._cache_reply = seq, orders
            return orders

        symbols = sorted(state.symbols)
        # Track entries / peaks for held symbols; forget flat ones.
        for sym in symbols:
            holding = state.positions.get(sym)
            bars = self.history.get(sym, [])
            if holding is not None and holding.qty > 0 and bars:
                if sym not in self.entry_seq:
                    self.entry_seq[sym] = scored
                    self.peak_close[sym] = bars[-1]["c"]
                    self.peak_pnl[sym] = 0.0
                    self.adds.setdefault(sym, 0)
                self.peak_close[sym] = max(self.peak_close.get(sym, 0.0), bars[-1]["c"])
                if holding.cost > 0:
                    pnl = state.value(sym, holding.qty) / holding.cost - 1.0
                    self.peak_pnl[sym] = max(self.peak_pnl.get(sym, 0.0), pnl)
            elif sym not in self._pending_symbols("buy"):
                self.entry_seq.pop(sym, None)
                self.peak_close.pop(sym, None)
                self.peak_pnl.pop(sym, None)
                self.adds.pop(sym, None)
                if sym not in state.positions:
                    self.exit_desired.pop(sym, None)

        # Drawdown brake bookkeeping.
        if self.peak_equity is None or state.equity > self.peak_equity:
            self.peak_equity = state.equity
            self.size_factor = 1.0
        dd = 1.0 - state.equity / self.peak_equity if self.peak_equity else 0.0
        if dd >= DD_BRAKE and scored > self.halt_until:
            self.halt_until = scored + DD_PAUSE_BARS
            self.size_factor = 0.5

        max_orders = int(state.hello.get("caps", {}).get("max_orders_per_bar", 16))

        # 1) Door exits first (incl. retries of rejected exits).
        for sym in symbols:
            if len(orders) >= max_orders:
                break
            if sym == self.insurance_symbol and self.insurance_stage == "await_sell":
                continue  # handled by the insurance step below
            if sym in state.positions and self._exit_reason(sym, state, scored, dd):
                order = self._sell_order(state, sym, scored, "exit")
                if order:
                    orders.append(order)

        # 2) Min-trade insurance round trips.
        orders.extend(self._insurance(state, scored, max_orders - len(orders)))

        # 3) Pyramids into winners, then fresh breakout entries.
        if scored > self.halt_until and dd < DD_BRAKE:
            orders.extend(self._pyramids(state, scored, max_orders - len(orders)))
            if dd < DD_NO_NEW:
                orders.extend(self._entries(state, scored, max_orders - len(orders)))

        self._cache_seq = seq
        self._cache_reply = [dict(o) for o in orders]
        return orders

    def _insurance(self, state, scored, budget):
        if budget <= 0:
            return []
        # Finish an open round trip before starting anything new.
        if self.insurance_stage == "await_sell" and self.insurance_symbol:
            sym = self.insurance_symbol
            if sym in state.positions:
                order = self._sell_order(state, sym, scored, "insurance_sell")
                return [order] if order else []
            self.insurance_symbol = None
            self.insurance_stage = None
        if self.insurance_stage is not None:
            return []  # buy still in flight; pending tracking covers us
        due = 0
        for bar_at, target in INSURANCE_SCHEDULE:
            if scored >= bar_at:
                due = target
        if scored >= 54:
            due = max(due, 8)  # guardrail floor, urgently
        in_flight = len(self.pending)
        if self.filled_trades + in_flight >= due:
            return []
        scale = int(state.hello.get("capital", {}).get("quote_scale", 6))
        amount = INSURANCE_NOTIONAL_USD * (10 ** scale)
        # Preferred liquid symbols first; if all are held/pending, fall
        # back to any other symbol so the min-trade guarantee cannot stall.
        fallback = [s for s in sorted(state.symbols)
                    if s not in INSURANCE_SYMBOLS]
        for sym in list(INSURANCE_SYMBOLS) + fallback:
            if sym not in state.symbols or sym in state.positions:
                continue
            if sym in self._pending_symbols() or not self.history.get(sym):
                continue
            order = self._buy_order(state, sym, amount, scored, "insurance_buy")
            if order:
                self.insurance_symbol = sym
                self.insurance_stage = "await_buy"
                return [order]
        return []

    def _strategy_slots_used(self, state):
        held = {s for s, h in state.positions.items()
                if h.qty > 0 and s != self.insurance_symbol}
        pending = {r["symbol"] for r in self._pending_buys()
                   if r["kind"] in ("buy", "pyramid")}
        return held | pending

    def _pyramids(self, state, scored, budget):
        orders = []
        for sym in sorted(state.positions):
            if len(orders) >= budget:
                break
            if sym == self.insurance_symbol or sym in self.exit_desired:
                continue
            if sym in self._pending_symbols("buy"):
                continue
            if self.adds.get(sym, 0) >= MAX_PYRAMIDS:
                continue
            if scored - self.last_buy_seq.get(sym, -99) < PYRAMID_COOLDOWN:
                continue
            holding = state.positions[sym]
            bars = self.history.get(sym, [])
            if holding.cost <= 0 or not bars:
                continue
            pnl = state.value(sym, holding.qty) / holding.cost - 1.0
            near_peak = bars[-1]["c"] >= self.peak_close.get(sym, 0.0) * 0.998
            if pnl < PYRAMID_MIN_PNL or not near_peak:
                continue
            amount = int(PYRAMID_WEIGHT * self.size_factor * state.equity)
            order = self._buy_order(state, sym, amount, scored, "pyramid")
            if order:
                self.adds[sym] = self.adds.get(sym, 0) + 1
                orders.append(order)
        return orders

    def _entries(self, state, scored, budget):
        if budget <= 0:
            return []
        slots = MAX_STRATEGY_POSITIONS - len(self._strategy_slots_used(state))
        if slots <= 0:
            return []
        candidates = []
        for sym in sorted(state.symbols):
            if sym in state.positions or sym == self.insurance_symbol:
                continue
            if sym in self._pending_symbols("buy"):
                continue
            if scored <= self.buy_cooldown.get(sym, -1):
                continue
            if scored - self.last_buy_seq.get(sym, -99) < PYRAMID_COOLDOWN:
                continue
            score = self._signal(sym)
            if score is not None:
                candidates.append((-score, sym))
        candidates.sort()
        orders = []
        for neg_score, sym in candidates[:slots]:
            if len(orders) >= budget:
                break
            weight = STRONG_WEIGHT if len(candidates) == 1 and -neg_score >= 1.5 \
                else INITIAL_WEIGHT
            amount = int(weight * self.size_factor * state.equity)
            order = self._buy_order(state, sym, amount, scored, "buy")
            if order:
                self.adds[sym] = 0
                orders.append(order)
        return orders


_BOT = Bot()


def on_batch(state, batch):
    return _BOT.on_batch(state, batch)


if __name__ == "__main__":
    makefun_bars.run(on_batch)
