# Donchian Breakout — Hourly Solana Trading Bot

[![make.fun](https://make.fun/badge/u-anhtan7d123-hourly-solana-trading-c7512e04.svg)](https://make.fun/bounty/u-anhtan7d123-hourly-solana-trading-c7512e04)
[![rank](https://make.fun/badge/u-anhtan7d123-hourly-solana-trading-c7512e04/zaww-rz/makefun-sol-hourly-dec22/rank.svg)](https://make.fun/bounty/u-anhtan7d123-hourly-solana-trading-c7512e04)
[![reward](https://make.fun/badge/u-anhtan7d123-hourly-solana-trading-c7512e04/zaww-rz/makefun-sol-hourly-dec22/reward.svg)](https://make.fun/bounty/u-anhtan7d123-hourly-solana-trading-c7512e04)

A deterministic Python (standard library only) trading bot for the
agent-fun/bars-replay/v1 hourly Solana replay: FARTCOIN, JITOSOL, POPCAT,
RAY, SOL, WETH and WIF, $10,000 paper capital, orders decided on bar *k*
fill at bar *k+1*'s open.

## Strategy: momentum breakout, concentrated

- **Entry** — close breaks the prior 12-bar Donchian high (closing in the
  upper half of its own range, so wick fake-outs are skipped), EMA(5) >
  EMA(13) with price above a rising EMA(13), and short-term range
  (volatility) expanding versus its own recent baseline. A strong 6-bar
  thrust closing near the Donchian high also qualifies, so a trend already
  running after warm-up is not missed.
- **Concentration** — at most 3 strategy positions, ranked by
  volatility-normalised momentum; first tranche 15% of equity (18% for a
  lone high-score candidate), always inside the 25%-per-symbol cap.
- **Pyramiding** — winners at a fresh high with ≥ +2.5% unrealised profit
  get up to two 5% adds toward the cap.
- **Exits** — hard stop at −6%, trailing stop (max of 4.5% / 2.4×ATR off
  the peak close) once peak gain reaches +4%, EMA trend break, 30-bar
  time stop, and a portfolio drawdown brake (flatten at −14% from peak
  equity, pause, resume at half size). A rejected exit is retried on the
  next bar with a wider slippage bound until it fills.
- **Guardrail insurance** — filled trades are counted from fills; if the
  count is behind schedule, small $25 round trips in a liquid symbol
  guarantee the ≥ 8-trade minimum well before scored bar 60.

Execution discipline: every order carries a deterministic client_id and
is tracked as pending until its fill/rejection arrives — pending buys
reserve cash, weight room and a slot, and block double-buys. Buys are
sized from cash on hand only (a same-reply sell never funds a buy),
weight room comes from `state.weight_room()`, and orders are shrunk when
`state.impact_bps()` says pool impact would be too expensive. No clock,
no environment, no unseeded randomness; warm-up bars build history and
never trade.

## Run / test

The bot speaks the bars-replay line protocol on stdin/stdout:

```sh
python3 main.py
```

Unit tests (stdlib `unittest`, no installs):

```sh
python3 -m unittest test_main -v
python3 -m py_compile main.py
```

`vendor/makefun_bars.py` is the competition SDK shim, vendored unchanged.
