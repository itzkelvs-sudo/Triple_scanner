#!/usr/bin/env python3
"""
Elder Triple Screen (Chapter 39) - percentage digest, no stops
===============================================================
Same system as before:
  Screen 1 (tide)  slope of the 13-EMA on the long-term chart (weekly, or daily in intraday mode)
  Screen 2 (wave)  2-day Force Index on the pullback bar (negative in an uptrend, positive in a downtrend; forex uses
                   the volume of the matching currency future, as Elder advises)
  Screen 3 (entry) the next bar breaks the pullback bar's high (long) / low (short); --confirm needs a CLOSE beyond it

NEW OUTPUT: the Double 7's style digest - one message per market, one line per signal, sorted by the biggest percentage first
  📈 STOCKS · TRIPLE SCREEN · 12 signal(s)
  MA  🟢 $626.50 ★ | TP1 $661.71 (+5.6%) TP2 $690.10 (+10.2%) | +15.5% vs 200-SMA | buy limits -3% $607.70, -5% $595.18
  * price      = close of the breakout bar          * TP1 = upper (long) / lower (short) channel line of the TRADE chart
  * TP2        = the same line on the TIDE chart (Elder sets profit targets on the long-term chart)
  * % vs 200-SMA = how far the price is from its 200-day average (trend strength, as in the Double 7's digest)
  * limits     = the Double 7's percentage entries below (long) / above (short) the price: deeper = bigger average gain per
                 trade but fewer fills (Connors' Ch. 8 stock test, a different strategy - a trade-off, not a forecast)
  * ★ marks a TP1 at or above --highlight % (default 5); --min-pct hides the small ones.

NO STOPS: as requested, no stop is calculated or shown. Exits are the targets, or - Elder's rule - close when the 2-day Force
Index crosses back through zero (short-term) / when the 13-EMA slope of the tide chart reverses (longer-term). Add --with-stops
to bring Elder's swing stop back into every line. (Elder himself always uses stops; your position size is then the only
brake, so size accordingly.)

Usage
    python elder_triple_screen.py --mode weekly_daily --confirm --once
    python elder_triple_screen.py --mode daily_hourly --confirm --once --limit-pcts 1,2
    python elder_triple_screen.py --min-pct 3 --highlight 6
    python elder_triple_screen.py --with-stops --stop-bars 5

Telegram routing (first one found wins): TS_STOCKS_TELEGRAM_BOT_TOKEN / ..._CHAT_ID (or TS_FOREX_...), then
TS_TELEGRAM_BOT_TOKEN / TS_TELEGRAM_CHAT_ID, then TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ════════════════════════════ CONFIG ════════════════════════════
EMA_TREND = 13
FORCE_N = 2
STATE_FILE = Path("ts_state.json")
INTRADAY_LIMIT = 30          # max stocks in daily_hourly mode (0 = no limit); forex is never capped
CHUNK = 60                   # tickers per Yahoo request
STOP_BARS = 5                # only used with --with-stops
LIMIT_PCTS = {"stocks": (3, 5), "forex": ()}      # % from the breakout-bar close (Double 7's percentage entries)
HIGHLIGHT_PCT = 5.0
CHANNEL_BARS, CHANNEL_PCT = 100, 0.95            # channel line: 26-EMA envelope holding ~95 % of the last 100 bars
PENETRATION_BARS = 60

TIMEFRAMES = {
    "weekly_daily": {"tide": "1wk", "wave": "1d", "history_tide": "10y", "history_wave": "2y"},
    "daily_hourly": {"tide": "1d", "wave": "60m", "history_tide": "2y", "history_wave": "60d"},
}
BAR_LENGTH = {"1wk": "5D", "1d": "1D", "60m": "60min"}      # a weekly bar is complete once Friday is over
FX_FUT = {"EURUSD=X": "6E=F", "GBPUSD=X": "6B=F", "AUDUSD=X": "6A=F", "NZDUSD=X": "6N=F",
          "USDJPY=X": "6J=F", "JPY=X": "6J=F", "USDCAD=X": "6C=F", "USDCHF=X": "6S=F"}
ICON = {"stocks": "📈", "forex": "💱"}
NAMES = {"weekly_daily": ("Weekly", "daily"), "daily_hourly": ("Daily", "hourly")}


def market_of(t: str) -> str:
    return "forex" if t.endswith("=X") else "stocks"


def fp(t: str, x: float) -> str:
    if t.endswith("=X"):
        return f"{x:.3f}" if "JPY" in t else f"{x:.5f}"
    return f"${x:,.2f}"


def tick_size(t: str, price: float) -> float:
    if t.endswith("=X"):
        return 0.01 if "JPY" in t else 0.0001
    return 0.01 if price >= 1 else 0.001


def avoid_round(stop: float, tick: float, sgn: int) -> float:
    stop = round(stop / tick) * tick
    if round(stop / tick) % 50 == 0:
        stop -= sgn * 6 * tick
    return stop


# ════════════════════════════ TELEGRAM (one route per market) ════════════════════════════
def creds(market: str | None) -> tuple[str | None, str | None]:
    m = market.upper() if market else None
    tok = ((os.getenv(f"TS_{m}_TELEGRAM_BOT_TOKEN") if m else None) or os.getenv("TS_TELEGRAM_BOT_TOKEN")
           or os.getenv("TELEGRAM_BOT_TOKEN"))
    chat = ((os.getenv(f"TS_{m}_TELEGRAM_CHAT_ID") if m else None) or os.getenv("TS_TELEGRAM_CHAT_ID")
            or os.getenv("TELEGRAM_CHAT_ID"))
    return tok, chat


def send_telegram(text: str, market: str | None = None) -> None:
    tok, chat = creds(market)
    if not tok or not chat:
        print(f"[no telegram creds] {text.replace(chr(10), ' | ')}")
        return
    try:
        r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                          data={"chat_id": chat, "text": text[:4000]}, timeout=15)
        if not r.ok:
            print(f"[telegram error] {r.status_code} {r.text}")
        else:
            print("[telegram] Message sent successfully.")
    except Exception as exc:                                     # noqa: BLE001
        print(f"[telegram error] {exc}")
    time.sleep(1.0)


# ════════════════════════════ WATCHLIST LOADING ════════════════════════════
def clean(t) -> str:
    t = str(t).strip().upper()
    return t if t.endswith("=X") else t.replace(".", "-")


def read_list(path: Path) -> list[str]:
    try:
        data = json.loads(path.read_text())
    except Exception as exc:                                     # noqa: BLE001
        print(f"[warn] Could not load {path.name}: {exc}")
        return []
    items = list(data.keys()) if isinstance(data, dict) else list(data)
    return [clean(x) for x in items if str(x).strip()]


def load_watchlists(mode: str, intraday_limit: int) -> list[str]:
    base = Path(__file__).parent / "watchlists"
    stocks, forex = read_list(base / "stocks.json"), read_list(base / "forex.json")
    if mode == "daily_hourly" and intraday_limit > 0:
        print(f"Intraday mode: limiting stocks to the first {intraday_limit} of {len(stocks)}.")
        stocks = stocks[:intraday_limit]
    return list(dict.fromkeys(stocks + forex))


# ════════════════════════════ DATA (batched, completed bars) ════════════════════════════
def drop_forming(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    if df.empty:
        return df
    ts = df.index[-1]
    now = pd.Timestamp.now(tz=ts.tz) if getattr(ts, "tzinfo", None) else pd.Timestamp.now()
    return df.iloc[:-1] if ts + pd.Timedelta(BAR_LENGTH[interval]) > now else df


def download(tickers: list[str], interval: str, period: str, live: bool = False) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), CHUNK):
        batch = tickers[i:i + CHUNK]
        raw = None
        for attempt in range(2):
            try:
                raw = yf.download(batch, period=period, interval=interval, group_by="ticker",
                                  auto_adjust=True, progress=False, threads=True)
                break
            except Exception as exc:                             # noqa: BLE001
                print(f"[warn] {interval} batch {i // CHUNK + 1} attempt {attempt + 1} failed: {exc}")
                time.sleep(3)
        if raw is None or raw.empty:
            continue
        for t in batch:
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if t not in raw.columns.get_level_values(0):
                        continue
                    sub = raw[t]
                else:
                    sub = raw
                sub = sub.dropna(subset=["Close", "High", "Low"])
                sub = sub if live else drop_forming(sub, interval)
                if len(sub) > 30:
                    out[t] = sub
            except Exception as exc:                             # noqa: BLE001
                print(f"[warn] {t}: {exc}")
    return out


def load_state() -> set[str]:
    try:
        return set(json.loads(STATE_FILE.read_text()))
    except Exception:                                            # noqa: BLE001
        return set()


def save_state(sent: set[str]) -> None:
    STATE_FILE.write_text(json.dumps(sorted(sent)[-5000:]))


# ════════════════════════════ VOLUME (forex proxy) AND INDICATORS ════════════════════════════
def align_volume(df: pd.DataFrame, fut: pd.DataFrame, interval: str) -> pd.Series:
    """Volume of a currency future mapped onto the forex bars (Elder's suggested proxy)."""
    v = fut["Volume"].astype(float)
    if interval in ("1d", "1wk"):
        by_day = v.groupby(v.index.date).sum()
        return pd.Series([by_day.get(d, np.nan) for d in df.index.date], index=df.index).ffill().fillna(0)
    fv = v.copy()
    fv.index = fv.index.tz_localize("UTC") if fv.index.tz is None else fv.index.tz_convert("UTC")
    di = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    return pd.Series(fv.reindex(di).to_numpy(), index=df.index).fillna(0)


def volume_for(t: str, df: pd.DataFrame, futs: dict, interval: str) -> tuple[pd.Series, str]:
    if market_of(t) == "stocks":
        v = df["Volume"].fillna(0).astype(float) if "Volume" in df else pd.Series(0.0, index=df.index)
        return (v, "volume") if float(v.sum()) > 0 else (pd.Series(1.0, index=df.index), "price-only force")
    code = FX_FUT.get(t)
    f = futs.get(code) if code else None
    if f is not None and "Volume" in f:
        v = align_volume(df, f, interval)
        if float(v.sum()) > 0:
            return v, f"{code} volume"
    return pd.Series(1.0, index=df.index), "price-only force"


def force_index(df: pd.DataFrame, vol: pd.Series, n: int = FORCE_N) -> pd.Series:
    return (df["Close"].diff() * vol).fillna(0).ewm(span=n, adjust=False).mean()


def weekly_trend_ema(df_tide: pd.DataFrame) -> pd.Series:
    return df_tide["Close"].ewm(span=EMA_TREND, adjust=False).mean()


def channel_levels(df: pd.DataFrame) -> tuple[float, float]:
    """Upper and lower channel line: 26-EMA envelope holding ~95 % of the last 100 bars (Elder, ch. 24)."""
    cl, hi, lo = df["Close"], df["High"], df["Low"]
    e26 = cl.ewm(span=26, adjust=False).mean()
    a = max(0, len(df) - CHANNEL_BARS)
    e = e26.iloc[a:]
    coef = float(np.quantile(np.maximum((hi.iloc[a:] - e) / e, (e - lo.iloc[a:]) / e), CHANNEL_PCT))
    p = float(e26.iloc[-1])
    return p * (1 + coef), p * (1 - coef)


def avg_penetration_limit(df: pd.DataFrame, sgn: int) -> float | None:
    """Elder (Ch. 39): limit at tomorrow's expected fast EMA minus the average downside penetration (shorts: plus upside)."""
    cl, hi, lo = df["Close"], df["High"], df["Low"]
    e13 = cl.ewm(span=13, adjust=False).mean()
    pen = ((e13 - lo) if sgn == 1 else (hi - e13)).iloc[-PENETRATION_BARS:]
    pen = pen[pen > 0]
    if len(pen) < 2:
        return None
    return float(e13.iloc[-1] + (e13.iloc[-1] - e13.iloc[-2])) - sgn * float(pen.mean())


# ════════════════════════════ SCANNER ════════════════════════════
def scan_triple_screen(tickers: list[str], mode: str, confirm: bool, sent: set[str], live: bool,
                       pcts: dict, stop_bars: int):
    """Returns (signals per market as dicts, counters per market)."""
    cfg = TIMEFRAMES[mode]
    tide_data = download(tickers, cfg["tide"], cfg["history_tide"], live)
    wave_data = download(tickers, cfg["wave"], cfg["history_wave"], live)
    fx_codes = sorted({FX_FUT[t] for t in tickers if t in FX_FUT})
    futs = download(fx_codes, cfg["wave"], cfg["history_wave"], live) if fx_codes else {}

    signals: dict[str, list[dict]] = {"stocks": [], "forex": []}
    stats = {m: {"requested": 0, "scanned": 0, "proxy": 0, "signals": 0} for m in signals}
    for t in tickers:
        mkt = market_of(t)
        stats[mkt]["requested"] += 1
        if t not in tide_data or t not in wave_data:
            continue
        wdf, df = tide_data[t], wave_data[t]
        if len(df) < 6 or len(wdf) < 15:
            continue
        stats[mkt]["scanned"] += 1

        ema = weekly_trend_ema(wdf)
        tide_up, tide_dn = ema.iloc[-1] > ema.iloc[-2], ema.iloc[-1] < ema.iloc[-2]
        vol, vlabel = volume_for(t, df, futs, cfg["wave"])
        if vlabel.startswith("price-only") and mkt == "forex":
            stats[mkt]["proxy"] += 1
        fi = force_index(df, vol)
        fi_sig = float(fi.iloc[-2])                    # Force Index on the pullback bar = the bar BEFORE the breakout bar

        prev_bar, curr_bar = df.iloc[-2], df.iloc[-1]
        trig_long = float(prev_bar["High"]) + tick_size(t, float(prev_bar["High"]))
        trig_short = float(prev_bar["Low"]) - tick_size(t, float(prev_bar["Low"]))
        br_long, br_short = curr_bar["High"] >= trig_long, curr_bar["Low"] <= trig_short
        if confirm:
            br_long, br_short = br_long and curr_bar["Close"] >= trig_long, br_short and curr_bar["Close"] <= trig_short

        if tide_up and fi_sig < 0 and br_long:
            sgn, trigger, side = 1, trig_long, "long"
        elif tide_dn and fi_sig > 0 and br_short:
            sgn, trigger, side = -1, trig_short, "short"
        else:
            continue
        key = f"{mode}_{side}|{t}|{df.index[-1]}"
        if key in sent:
            continue
        sent.add(key)
        stats[mkt]["signals"] += 1

        ref = float(curr_bar["Close"])
        up_w, dn_w = channel_levels(df)                 # trade-chart channel
        up_t, dn_t = channel_levels(wdf)                # tide-chart channel
        tp1, tp2 = (up_w, up_t) if sgn == 1 else (dn_w, dn_t)
        daily = df if cfg["wave"] == "1d" else wdf if cfg["tide"] == "1d" else None
        sma_pct = None
        if daily is not None and len(daily) >= 200:
            sma_pct = (ref / float(daily["Close"].rolling(200).mean().iloc[-1]) - 1) * 100
        stop = None
        if stop_bars > 0:
            ext = float(df["Low"].iloc[-stop_bars:].min() if sgn == 1 else df["High"].iloc[-stop_bars:].max())
            tk = tick_size(t, ext)
            stop = avoid_round(ext - sgn * tk, tk, sgn)
        signals[mkt].append({"sym": t, "side": side, "sgn": sgn, "ref": ref, "trigger": trigger, "tp1": tp1, "tp2": tp2,
                             "fav1": sgn * (tp1 / ref - 1) * 100, "fav2": sgn * (tp2 / ref - 1) * 100, "sma_pct": sma_pct,
                             "fi": fi_sig, "vlabel": vlabel, "stop": stop, "alt": avg_penetration_limit(df, sgn),
                             "pcts": pcts.get(mkt, ()), "bar": df.index[-1]})
    return signals, stats


# ════════════════════════════ MESSAGES ════════════════════════════
def tp_text(t: str, label: str, tp: float, ref: float, fav: float) -> str:
    return f"{label} {fp(t, tp)} ({'passed' if fav <= 0 else f'{(tp / ref - 1) * 100:+.1f}%'})"


def digest_line(s: dict, highlight: float, with_stops: bool) -> str:
    t, sgn, ref = s["sym"], s["sgn"], s["ref"]
    star = " ★" if s["fav1"] >= highlight else ""
    parts = [f"{t}  {'🟢' if sgn == 1 else '🔴'} {fp(t, ref)}{star}",
             f"{tp_text(t, 'TP1', s['tp1'], ref, s['fav1'])} {tp_text(t, 'TP2', s['tp2'], ref, s['fav2'])}"]
    if s["sma_pct"] is not None:
        parts.append(f"{s['sma_pct']:+.1f}% vs 200-SMA")
    def beyond(level: float) -> str:                       # only meaningful when stops are shown
        return " ✖" if with_stops and s["stop"] is not None and sgn * (level - s["stop"]) <= 0 else ""

    lims = [f"{'-' if sgn == 1 else '+'}{p:g}% {fp(t, ref * (1 - sgn * p / 100))}{beyond(ref * (1 - sgn * p / 100))}" for p in s["pcts"]]
    if lims:
        parts.append(f"{'buy' if sgn == 1 else 'short'} limits " + ", ".join(lims))
    if s["alt"] is not None:
        parts.append(f"Elder limit {fp(t, s['alt'])}{beyond(s['alt'])}")
    if with_stops and s["stop"] is not None:
        parts.append(f"stop {fp(t, s['stop'])} (✖ = limit beyond the stop)")
    return " | ".join(parts)


def send_digest(m: str, sigs: list[dict], mode: str, confirm: bool, highlight: float, with_stops: bool) -> int:
    tide_n, wave_n = NAMES[mode]
    sigs = sorted(sigs, key=lambda s: (-(s["fav1"] if s["fav1"] > 0 else -1), -s["fav2"]))
    best = sigs[0]
    head = (f"{ICON[m]} {m.upper()} · TRIPLE SCREEN · {len(sigs)} signal(s){{PART}}\n"
            f"{tide_n} tide / {wave_n} wave | breakout {'confirmed by a CLOSE' if confirm else 'tick breakout'} | "
            f"{'swing stops shown' if with_stops else 'no stops'}\n"
            f"Sorted by TP1 % (biggest first, best now: {best['sym']} {best['fav1']:+.1f}%). ★ = TP1 of {highlight:g}% or more. "
            f"TP1 = {wave_n} channel line, TP2 = {tide_n.lower()} channel line.\n"
            f"Exit: take profit at the targets, or close when the 2-day Force Index crosses back through zero; "
            f"the {tide_n.lower()} 13-EMA turning is the longer-term exit.")
    lines, parts, size = [], [], len(head)
    for s in sigs:
        ln = digest_line(s, highlight, with_stops)
        if lines and size + len(ln) + 1 > 3600:
            parts.append(lines)
            lines, size = [], len(head)
        lines.append(ln)
        size += len(ln) + 1
    if lines:
        parts.append(lines)
    for i, part in enumerate(parts, 1):
        send_telegram(head.replace("{PART}", f" ({i}/{len(parts)})" if len(parts) > 1 else "") + "\n" + "\n".join(part), m)
    return len(parts)


# ════════════════════════════ MAIN ════════════════════════════
def run(args) -> None:
    if args.tickers:
        tickers = [clean(t) for t in args.tickers.split(",") if t.strip()]
    else:
        tickers = load_watchlists(args.mode, args.intraday_limit)
        if not tickers:
            tickers = ["AAPL", "MSFT", "NVDA", "SPY"]
    n_st = sum(1 for t in tickers if market_of(t) == "stocks")
    sent = load_state()
    print(f"Scan started: {len(tickers)} tickers (stocks {n_st}, forex {len(tickers) - n_st}), mode {args.mode}")
    if args.start_message:
        send_telegram(f"🔄 Elder Triple Screen scan started: {args.mode.replace('_', ' ')}, {len(tickers)} tickers "
                      f"(stocks {n_st}, forex {len(tickers) - n_st})")

    signals, stats = scan_triple_screen(tickers, args.mode, args.confirm, sent, args.live, args.pcts,
                                        args.stop_bars if args.with_stops else 0)
    for m in ("stocks", "forex"):
        shown = [s for s in signals[m] if s["fav1"] >= args.min_pct]
        stats[m]["hidden"] = len(signals[m]) - len(shown)
        if shown:
            send_digest(m, shown, args.mode, args.confirm, args.highlight, args.with_stops)
    save_state(sent)

    for m in ("stocks", "forex"):
        s = stats[m]
        if not s["requested"]:
            continue
        note = f"\n⚠️ {s['proxy']} pair(s) use a price-only force (no futures volume)." if s["proxy"] else ""
        low = "\n⚠️ Many tickers returned no data - Yahoo may have limited this run." if s["scanned"] < 0.7 * s["requested"] else ""
        hid = f" ({s['hidden']} hidden by --min-pct)" if s.get("hidden") else ""
        if args.quiet and not s["signals"] and not low:
            continue
        send_telegram(f"✅ {ICON[m]} {m.upper()} Triple Screen scan complete: scanned {s['scanned']} of {s['requested']} tickers, "
                      f"{s['signals']} signal(s){hid}.{note}{low}", m)
    print("Done. " + ", ".join(f"{m}: {stats[m]['scanned']}/{stats[m]['requested']} scanned, {stats[m]['signals']} signal(s)" for m in stats))


def main() -> None:
    ap = argparse.ArgumentParser(description="Elder Triple Screen scanner - percentage digest, no stops")
    ap.add_argument("--tickers", help="comma separated list (overrides the watchlists)")
    ap.add_argument("--mode", choices=["weekly_daily", "daily_hourly"], default="weekly_daily")
    ap.add_argument("--confirm", action="store_true", help="require the breakout bar to CLOSE beyond the trigger price")
    ap.add_argument("--live", action="store_true", help="include the still-forming bars (tick breakouts as they happen)")
    ap.add_argument("--intraday-limit", type=int, default=INTRADAY_LIMIT, help="max stocks in daily_hourly mode (0 = no limit)")
    ap.add_argument("--limit-pcts", default="3,5", help="stock limit entries, %% from the breakout-bar close (e.g. 1,2 for hourly)")
    ap.add_argument("--forex-limit-pcts", default="", help="forex limit entries in %% (empty = none)")
    ap.add_argument("--no-limits", action="store_true", help="do not show the percentage limit entries")
    ap.add_argument("--highlight", type=float, default=HIGHLIGHT_PCT, help="star signals whose TP1 is at least this many %%")
    ap.add_argument("--min-pct", type=float, default=0.0, help="hide signals whose TP1 is below this %% (0 = show all)")
    ap.add_argument("--with-stops", action="store_true", help="also show Elder's swing stop in every line (off by default)")
    ap.add_argument("--stop-bars", type=int, default=STOP_BARS, help="bars used for the swing stop (with --with-stops)")
    ap.add_argument("--start-message", action="store_true", help="send a 'scan started' message")
    ap.add_argument("--quiet", action="store_true", help="skip the 'scan complete' message when there were no signals")
    ap.add_argument("--once", action="store_true", help="run once and exit (this is also the default)")
    ap.add_argument("--every", type=int, default=0, help="seconds between scans (0 = run once)")
    args = ap.parse_args()
    parse = lambda txt: tuple(float(x) if "." in x else int(x) for x in txt.replace(" ", "").split(",") if x)   # noqa: E731
    args.pcts = {"stocks": (), "forex": ()} if args.no_limits else {"stocks": parse(args.limit_pcts), "forex": parse(args.forex_limit_pcts)}
    while True:
        run(args)
        if args.once or args.every <= 0:
            break
        time.sleep(args.every)


if __name__ == "__main__":
    main()
