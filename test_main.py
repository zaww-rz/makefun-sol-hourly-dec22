"""Unit tests for the Donchian/EMA breakout bot (stdlib unittest only)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import main  # noqa: E402
import makefun_bars  # noqa: E402

SYMBOLS = ["FARTCOIN", "JITOSOL", "POPCAT", "RAY", "SOL", "WETH", "WIF"]
EQUITY = 10_000_000_000  # $10,000 in micro-USDC
DEEP = [50_000_000_000_000]  # pool depth: impact ~0 for test sizes


def hello(warmup=0):
    return {
        "protocol": "agent-fun/bars-replay/v1",
        "capital": {"quote_units": str(EQUITY), "quote_scale": 6},
        "symbols": [{"symbol": s, "qty_scale": 6, "price_scale": 6} for s in SYMBOLS],
        "caps": {"max_open_positions": 10, "max_orders_per_bar": 16,
                 "max_weight_bps": 2500},
        "fees": {"fee_bps": 10, "slippage_bps": 5,
                 "min_notional_quote_units": "1000000"},
        "warmup_bars": warmup,
    }


def bar(sym, close, spread=0.001, depth=None):
    c = int(close * 1_000_000)
    return {"symbol": sym, "o": c, "h": int(c * (1 + spread)),
            "l": int(c * (1 - spread)), "c": c,
            "o_depth": depth or DEEP, "c_depth": depth or DEEP}


class Runner:
    """Feeds batches through a real BarsState into a fresh Bot."""

    def __init__(self, warmup=0):
        self.state = makefun_bars.BarsState(hello(warmup))
        self.bot = main.Bot()
        self.seq = -1

    def step(self, bars, fills=(), positions=(), cash=EQUITY, equity=EQUITY):
        self.seq += 1
        batch = {
            "type": "batch", "seq": self.seq, "t": self.seq * 3600,
            "bars": bars, "fills": list(fills),
            "account": {
                "cash_quote_units": str(cash),
                "equity_quote_units": str(equity),
                "positions": [
                    {"symbol": s, "qty": str(q), "cost_quote_units": str(c)}
                    for s, q, c in positions
                ],
            },
        }
        self.state.apply_batch(batch)
        return self.bot.on_batch(self.state, batch)


def breakout_series(runner, sym="SOL"):
    """12 flat bars then a volatility-expanding Donchian break; returns
    the orders from the final (breakout) bar."""
    orders = []
    for _ in range(12):
        orders = runner.step([bar(sym, 100.0, spread=0.001)])
    for close in (100.5, 101.0, 102.0, 104.0):
        orders = runner.step([bar(sym, close, spread=0.01)])
    return orders


class TestBreakout(unittest.TestCase):
    def test_breakout_triggers_buy(self):
        r = Runner()
        r.bot.filled_trades = 10  # isolate signal from min-trade insurance
        orders = breakout_series(r)
        buys = [o for o in orders if o["side"] == "buy" and o["symbol"] == "SOL"]
        self.assertEqual(len(buys), 1)
        # Initial tranche is 15-18% of the $10k equity, under the 25% cap.
        self.assertGreaterEqual(buys[0]["notional_quote_units"], 1_400_000_000)
        self.assertLessEqual(buys[0]["notional_quote_units"], 2_450_000_000)
        self.assertGreater(buys[0]["max_slippage_bps"], 0)

    def test_flat_market_no_entry(self):
        r = Runner()
        r.bot.filled_trades = 10
        orders = []
        for _ in range(16):
            orders = r.step([bar("SOL", 100.0)])
        self.assertEqual(orders, [])

    def test_pending_blocks_double_buy(self):
        r = Runner()
        r.bot.filled_trades = 10
        first = breakout_series(r)
        self.assertEqual(len([o for o in first if o["side"] == "buy"]), 1)
        # Next bar, still breaking out, but the buy has not filled yet
        # (no fills reported): the bot must not buy SOL again.
        orders = r.step([bar("SOL", 106.0, spread=0.01)])
        self.assertEqual([o for o in orders
                          if o["side"] == "buy" and o["symbol"] == "SOL"], [])
        self.assertEqual(len(r.bot.pending), 1)


class TestCapsAndImpact(unittest.TestCase):
    def test_weight_cap_respected(self):
        r = Runner()
        # Already hold $2,000 of SOL (20% of equity): room to the 25% cap
        # is $500, so even a huge requested buy is clamped to <= $500.
        r.step([bar("SOL", 100.0)],
               positions=[("SOL", 20_000_000, 2_000_000_000)],
               cash=EQUITY - 2_000_000_000)
        order = r.bot._buy_order(r.state, "SOL", 9_000_000_000, 0, "buy")
        self.assertIsNotNone(order)
        self.assertLessEqual(order["notional_quote_units"], 500_000_000)

    def test_impact_shrinks_order(self):
        r = Runner()
        shallow = [2_000_000_000_000]  # $2M depth: $1,500 -> 7.5 bps... use less
        shallow = [200_000_000_000]    # $200k depth: $1,500 -> 75 bps impact
        r.step([bar("SOL", 100.0, depth=shallow)])
        order = r.bot._buy_order(r.state, "SOL", 1_500_000_000, 0, "buy")
        self.assertIsNotNone(order)
        self.assertLess(order["notional_quote_units"], 1_500_000_000)
        impact = r.state.impact_bps("SOL", order["notional_quote_units"])
        self.assertLessEqual(impact, main.MAX_IMPACT_BPS + 1)


class TestExitRetry(unittest.TestCase):
    def test_rejected_exit_is_retried_wider(self):
        r = Runner()
        r.bot.filled_trades = 10
        # Hold 10 SOL bought for $1,000, now worth $900: hard stop fires.
        pos = [("SOL", 10_000_000, 1_000_000_000)]
        orders = r.step([bar("SOL", 90.0)], positions=pos,
                        cash=EQUITY - 900_000_000)
        sells = [o for o in orders if o["side"] == "sell"]
        self.assertEqual(len(sells), 1)
        self.assertEqual(sells[0]["qty"], 10_000_000)
        # Harness rejects it (e.g. slippage): next bar must retry the exit
        # with a wider slippage bound, not forget it.
        orders = r.step(
            [bar("SOL", 90.0)],
            fills=[{"client_id": sells[0]["client_id"], "status": "rejected",
                    "reason": "max_slippage", "symbol": "SOL", "side": "sell"}],
            positions=pos, cash=EQUITY - 900_000_000)
        retry = [o for o in orders if o["side"] == "sell" and o["symbol"] == "SOL"]
        self.assertEqual(len(retry), 1)
        self.assertGreater(retry[0]["max_slippage_bps"],
                           sells[0]["max_slippage_bps"])
        # And when the retry fills, the door exit is cleared and counted.
        before = r.bot.filled_trades
        r.step([bar("SOL", 90.0)],
               fills=[{"client_id": retry[0]["client_id"], "status": "filled",
                       "symbol": "SOL", "side": "sell"}],
               positions=[], cash=EQUITY)
        self.assertNotIn("SOL", r.bot.exit_desired)
        self.assertEqual(r.bot.filled_trades, before + 1)


class TestInsurance(unittest.TestCase):
    def test_min_trade_insurance_round_trip(self):
        r = Runner()
        orders = []
        for seq in range(11):  # scored bars 0..10, flat: no signal
            orders = r.step([bar("SOL", 100.0), bar("JITOSOL", 100.0)])
            if seq < 10:
                self.assertEqual(orders, [], "no trades before schedule")
        buys = [o for o in orders if o["side"] == "buy"]
        self.assertEqual(len(buys), 1)
        self.assertEqual(buys[0]["symbol"], "SOL")
        self.assertEqual(buys[0]["notional_quote_units"], 25_000_000)  # $25
        # Buy fills; the very next decision sells the insurance position.
        orders = r.step(
            [bar("SOL", 100.0), bar("JITOSOL", 100.0)],
            fills=[{"client_id": buys[0]["client_id"], "status": "filled",
                    "symbol": "SOL", "side": "buy"}],
            positions=[("SOL", 250_000, 25_000_000)],
            cash=EQUITY - 25_000_000)
        sells = [o for o in orders if o["side"] == "sell" and o["symbol"] == "SOL"]
        self.assertEqual(len(sells), 1)
        self.assertEqual(r.bot.filled_trades, 1)
        # Sell fills: two filled trades banked toward the >= 8 guardrail.
        r.step([bar("SOL", 100.0), bar("JITOSOL", 100.0)],
               fills=[{"client_id": sells[0]["client_id"], "status": "filled",
                       "symbol": "SOL", "side": "sell"}],
               positions=[], cash=EQUITY)
        self.assertEqual(r.bot.filled_trades, 2)
        self.assertIsNone(r.bot.insurance_symbol)


class TestDeterminismAndWarmup(unittest.TestCase):
    def test_deterministic_replay(self):
        runs = []
        for _ in range(2):
            r = Runner()
            r.bot.filled_trades = 10
            seen = []
            for _i in range(12):
                seen.append(r.step([bar("SOL", 100.0), bar("WIF", 50.0)]))
            for close in (100.5, 101.0, 102.0, 104.0, 106.0):
                seen.append(r.step([bar("SOL", close, spread=0.01),
                                    bar("WIF", 50.0)]))
            runs.append(seen)
        self.assertEqual(runs[0], runs[1])

    def test_warmup_never_trades(self):
        r = Runner(warmup=20)
        orders = breakout_series(r)  # breakout occurs inside warm-up
        self.assertEqual(orders, [])
        self.assertEqual(r.bot.pending, {})
        self.assertGreater(len(r.bot.history["SOL"]), 10)  # history built


if __name__ == "__main__":
    unittest.main()
