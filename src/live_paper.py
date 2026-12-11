import gzip
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import lightgbm as lgb
import intra5
from intra5 import features, BARS
from intra_eval import cost_frac, slip_tier
from upstox_dl import fetch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LIVE = os.path.join(ROOT, "runs", "live")
MODEL = os.path.join(ROOT, "runs", "intraday", "live_model")
HIST = os.path.join(LIVE, "history.parquet")
TRADES = os.path.join(LIVE, "paper_trades.csv")
INTRADAY = "https://api.upstox.com/v3/historical-candle/intraday/{key}/minutes/5"
INDEX_NAMES = {"IDX_NIFTY_50": "Nifty 50", "IDX_NIFTY_BANK": "Nifty Bank", "IDX_INDIA_VIX": "India VIX"}


def instrument_keys(master, stocks):
    d = json.load(gzip.open(master))
    eq = {x["trading_symbol"]: x["instrument_key"] for x in d if x.get("segment") == "NSE_EQ" and x.get("instrument_type") == "EQ"}
    idx = {x["name"]: x["instrument_key"] for x in d if x.get("segment") == "NSE_INDEX"}
    keys = {s: eq[s.replace("_", "&")] for s in stocks if s.replace("_", "&") in eq}
    keys.update({k: idx[v] for k, v in INDEX_NAMES.items()})
    return keys


def candles_to_frame(rows, name):
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume", "oi"]).drop(columns="oi")
    df["ts"] = pd.to_datetime(df.ts).dt.tz_localize(None)
    df["sym"] = name
    return df


def get_today(item):
    name, key = item
    url = INTRADAY.format(key=urllib.parse.quote(key, safe=""))
    for i in range(4):
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "quant-research-client"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return candles_to_frame(json.load(r).get("data", {}).get("candles", []), name)
        except Exception:
            time.sleep(1 + i)
    return None


def warmup(keys, days_back=110):
    end = datetime.now().date() - timedelta(days=1)
    start = end - timedelta(days=days_back)
    spans = [(str(p.start_time.date() if p.start_time.date() > start else start), str(min(p.end_time.date(), end))) for p in pd.period_range(start, end, freq="M")]

    def one(item):
        name, key = item
        rows = []
        for frm, to in spans:
            rows += fetch(key, frm, to)
        return candles_to_frame(rows, name)
    with ThreadPoolExecutor(6) as ex:
        frames = [f for f in ex.map(one, keys.items()) if f is not None]
    h = pd.concat(frames, ignore_index=True)
    os.makedirs(LIVE, exist_ok=True)
    h.astype({c: "float32" for c in ["open", "high", "low", "close", "volume"]}).to_parquet(HIST, index=False)
    return h


def to_arrays(long, stocks, upto_day):
    long = long[(long.ts.dt.time >= pd.Timestamp("09:15").time()) & (long.ts.dt.time <= pd.Timestamp("15:25").time())]
    days = pd.DatetimeIndex(sorted(long.ts.dt.normalize().unique()))
    days = days[days <= upto_day]
    idx = pd.DatetimeIndex([d + pd.Timedelta(hours=9, minutes=15) + pd.Timedelta(minutes=5 * b) for d in days for b in range(BARS)])
    piv = {c: long.pivot_table(index="ts", columns="sym", values=c, aggfunc="last").reindex(idx) for c in ["open", "high", "low", "close", "volume"]}
    A = {c: piv[c].reindex(columns=stocks).values.astype("float32").reshape(len(days), BARS, len(stocks)) for c in piv}
    ix = {n: {c: piv[c][n].values.astype("float32").reshape(len(days), BARS) for c in piv} for n in INDEX_NAMES}
    return days, A, ix


def add_ranks(df, ranked):
    for c in ranked:
        df["rk_" + c] = df[c].rank(pct=True).astype("float32")
    return df


def score_now(long, stocks, cfg, models, upto_day, decision):
    days, A, ix = to_arrays(long, stocks, upto_day)
    k = intra5.DECISIONS[decision]
    df = features(days, stocks, A, ix, decisions={decision: k}, live=True)
    df = add_ranks(df, cfg["ranked"])
    X = df[cfg["feats"]].values
    for side, m in models.items():
        df["s_" + side] = m.predict(X)
    return df


def pick_now(df, cfg):
    out = []
    if cfg["n_long"]:
        out.append(df.sort_values("s_long", ascending=False).head(cfg["n_long"]).assign(side=1))
    if cfg["n_short"]:
        out.append(df.sort_values("s_short", ascending=False).head(cfg["n_short"]).assign(side=-1))
    return pd.concat(out) if out else df.head(0).assign(side=0)


def settle(picks, today_long, decision, capital=100000.0):
    k = intra5.DECISIONS[decision]
    t0 = pd.Timestamp(datetime.now().date()) + pd.Timedelta(hours=9, minutes=15)
    entry_ts, exit_ts = t0 + pd.Timedelta(minutes=5 * (k + 1)), t0 + pd.Timedelta(minutes=5 * intra5.EXIT_BAR)
    rows = []
    for r in picks.itertuples():
        s = today_long[today_long.sym == r.sym].set_index("ts")
        if entry_ts not in s.index or exit_ts not in s.index:
            continue
        notional = capital / len(picks)
        entry, exit_ = float(s.loc[entry_ts, "open"]), float(s.loc[exit_ts, "close"])
        gross = r.side * (exit_ / entry - 1)
        cost = float(cost_frac(np.array([notional]), slip_tier(np.array([r.adv20])))[0])
        rows.append(dict(date=str(t0.date()), decision=decision, sym=r.sym, side=int(r.side), entry=entry, exit=exit_,
                         notional=notional, gross_bps=gross * 1e4, cost_bps=cost * 1e4, net_bps=(gross - cost) * 1e4, pnl=(gross - cost) * notional))
    out = pd.DataFrame(rows)
    if len(out):
        out.to_csv(TRADES, mode="a", header=not os.path.exists(TRADES), index=False)
    return out


def fetch_today(keys):
    with ThreadPoolExecutor(10) as ex:
        return pd.concat([f for f in ex.map(get_today, keys.items()) if f is not None], ignore_index=True)


def wait_until(ts):
    while datetime.now() < ts:
        time.sleep(min(30, max(1, (ts - datetime.now()).total_seconds())))


def run(master):
    cfg = json.load(open(os.path.join(MODEL, "config.json")))
    models = {side: lgb.Booster(model_file=os.path.join(MODEL, f"model_{side}.txt")) for side in ("long", "short") if cfg[f"n_{side}"]}
    stocks = cfg["stocks"]
    keys = instrument_keys(master, stocks)
    hist = pd.read_parquet(HIST) if os.path.exists(HIST) else warmup(keys)
    today = pd.Timestamp(datetime.now().date())
    dec = cfg["decision"]
    k = intra5.DECISIONS[dec]
    wait_until(today + pd.Timedelta(hours=9, minutes=15 + 5 * (k + 1), seconds=5))
    live = fetch_today(keys)
    df = score_now(pd.concat([hist, live], ignore_index=True), stocks, cfg, models, today, dec)
    picks = pick_now(df, cfg)
    print(datetime.now().strftime("%H:%M:%S"), "paper picks:", picks[["sym", "side"]].to_dict("records"), flush=True)
    wait_until(today + pd.Timedelta(hours=15, minutes=16))
    live = fetch_today(keys)
    res = settle(picks, live, dec)
    print(res.to_string(index=False) if len(res) else "nothing settled", flush=True)
    return picks, res


if __name__ == "__main__":
    if sys.argv[1] == "warmup":
        cfg = json.load(open(os.path.join(MODEL, "config.json")))
        warmup(instrument_keys(sys.argv[2], cfg["stocks"]))
    elif sys.argv[1] == "run":
        run(sys.argv[2])
