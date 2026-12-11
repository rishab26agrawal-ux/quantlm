import os
import sys
import numpy as np
import pandas as pd
from qdata import load_panels, universe_mask, market_index
import bt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "data", "features")
SLEEVES = [1, 5, 9, 13, 17]
TOP = 500
STOCK_FEATURES = ["mom_12_1", "mom_6_1", "mom_3_1", "rev_1m", "vol_60d", "dist_52w_high", "liquidity"]
MARKET_FEATURES = ["mkt_trend", "mkt_vol"]


def stock_arrays(close_ff, high, liq):
    n = close_ff.shape[0]

    def lag(k):
        a = np.full(close_ff.shape, np.nan)
        a[k:] = close_ff[:n - k]
        return a

    f = {}
    f["mom_12_1"] = lag(21) / lag(252) - 1
    f["mom_6_1"] = lag(21) / lag(126) - 1
    f["mom_3_1"] = lag(21) / lag(63) - 1
    f["rev_1m"] = close_ff / lag(21) - 1
    dret = close_ff / lag(1) - 1
    f["vol_60d"] = pd.DataFrame(dret).rolling(60, min_periods=60).std().values * np.sqrt(252)
    hi = pd.DataFrame(high).rolling(252, min_periods=200).max().values
    f["dist_52w_high"] = close_ff / hi - 1
    f["liquidity"] = np.log(pd.DataFrame(liq).rolling(63, min_periods=63).median().values)
    return f


def market_arrays(idx):
    trend = idx / idx.rolling(200).mean() - 1
    mvol = idx.pct_change().rolling(60, min_periods=60).std() * np.sqrt(252)
    return trend.values, mvol.values


def build(out_name="features.parquet"):
    P = load_panels()
    dates = P["close"].index
    names = np.array(P["close"].columns)
    close = P["close"].values.astype("float64")
    close_ff = P["close"].ffill().values.astype("float64")
    open_ = P["open"].values.astype("float64")
    high = P["high"].values.astype("float64")
    liq = (P["close"] * P["volume"]).values.astype("float64")
    mask = universe_mask(P["close"], P["close"] * P["volume"], TOP)
    mk = mask.values
    idx = market_index(P["close"], mask)
    trend, mvol = market_arrays(idx)
    F = stock_arrays(close_ff, high, liq)
    first_ok = int(np.argmax(mk.any(axis=1))) + 200

    frames = []
    for k in SLEEVES:
        reb = bt.rebalance_days(dates, k)
        nxt = list(reb[1:]) + [None]
        for a, b in zip(reb, nxt):
            s = a - 1
            if s < first_ok:
                continue
            ok = mk[s] & ~np.isnan(close[s]) & ~np.isnan(open_[a]) & ~np.isnan(F["mom_12_1"][s])
            cand = np.where(ok)[0]
            if len(cand) < 50:
                continue
            d = {"date": dates[a], "sleeve": k, "symbol": names[cand], "sym_idx": cand}
            for c in STOCK_FEATURES:
                d[c + "_raw"] = F[c][s, cand]
            d["mkt_trend"] = trend[s]
            d["mkt_vol"] = mvol[s]
            if b is None:
                d["exit_date"] = pd.NaT
                d["fwd_ret"] = np.nan
            else:
                exit_px = np.where(np.isnan(open_[b, cand]), close_ff[b - 1, cand], open_[b, cand])
                d["exit_date"] = dates[b]
                d["fwd_ret"] = exit_px / open_[a, cand] - 1
            frames.append(pd.DataFrame(d))
    df = pd.concat(frames, ignore_index=True)
    g = df.groupby(["date", "sleeve"])
    for c in STOCK_FEATURES:
        df[c] = g[c + "_raw"].rank(pct=True)
    df["target"] = g["fwd_ret"].rank(pct=True)
    df["date"] = pd.to_datetime(df["date"])
    df["exit_date"] = pd.to_datetime(df["exit_date"])
    cols = ["date", "sleeve", "symbol", "sym_idx", "exit_date"] + STOCK_FEATURES + MARKET_FEATURES + [c + "_raw" for c in STOCK_FEATURES] + ["fwd_ret", "target"]
    df = df[cols].astype({c: "float32" for c in STOCK_FEATURES + MARKET_FEATURES + ["target"]})
    os.makedirs(OUT, exist_ok=True)
    df.to_parquet(os.path.join(OUT, out_name), index=False)
    return df, dict(dates=dates, close_ff=close_ff, high=high, liq=liq, mk=mk, close=close, idx=idx)


def leak_check(df, env, n=40, seed=0):
    rng = np.random.default_rng(seed)
    dates = env["dates"]
    rows = df.iloc[rng.choice(len(df), n, replace=False)]
    worst = 0.0
    for r in rows.itertuples():
        a = dates.searchsorted(r.date)
        s = a - 1
        cut = s + 1
        Fc = stock_arrays(env["close_ff"][:cut], env["high"][:cut], env["liq"][:cut])
        for c in STOCK_FEATURES:
            v = Fc[c][s, r.sym_idx]
            full = getattr(r, c + "_raw")
            worst = max(worst, abs(v - full) / (abs(full) + 1e-9))
        t, m = market_arrays(env["idx"].iloc[:cut])
        worst = max(worst, abs(t[s] - r.mkt_trend) / (abs(r.mkt_trend) + 1e-9), abs(m[s] - r.mkt_vol) / (abs(r.mkt_vol) + 1e-9))
    return worst


def report(df, env):
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print("rows", len(df), "| dates", df.date.nunique(), "| first", df.date.min().date(), "| last", df.date.max().date())
    print("\nrows per year (all 5 sleeves)")
    print(df.groupby(df.date.dt.year).size().to_string())
    print("\nstocks per rebalance date: min %d, median %d, max %d" % tuple(df.groupby(["date", "sleeve"]).size().agg(["min", "median", "max"])))
    print("\nraw feature summary")
    print(df[[c + "_raw" for c in STOCK_FEATURES] + MARKET_FEATURES + ["fwd_ret"]].describe(percentiles=[0.01, 0.5, 0.99]).T.round(3).to_string())
    print("\nextreme next-month returns (check for bad data)")
    ex = df.nlargest(5, "fwd_ret")[["date", "symbol", "fwd_ret"]]
    lo = df.nsmallest(5, "fwd_ret")[["date", "symbol", "fwd_ret"]]
    print(pd.concat([ex, lo]).to_string(index=False))
    d0 = df[(df.sleeve == 1) & (df.date.dt.year == 2008) & (df.date.dt.month == 6)]
    d0 = d0.sort_values("liquidity", ascending=False).iloc[::50].head(10)
    print("\nsample: 2008-06 rebalance (sleeve 1), every 50th stock by liquidity")
    show = ["symbol", "mom_12_1_raw", "mom_12_1", "rev_1m_raw", "vol_60d_raw", "dist_52w_high_raw", "liquidity", "mkt_trend", "mkt_vol", "fwd_ret", "target"]
    print(d0[["date"] + show].round({c: 3 for c in show if c != "symbol"}).to_string(index=False))
    print("\nleak check: max relative difference when features are recomputed from data cut at the signal day:", f"{leak_check(df, env):.2e}")
    early = df[df.date < "2010-01-01"]
    ic = {c: early.groupby(["date", "sleeve"]).apply(lambda x, c=c: x[c].corr(x["target"]), include_groups=False).mean() for c in STOCK_FEATURES}
    print("\nsanity: average rank correlation of each feature with the target, 2005-2009 only (validation years untouched)")
    print(pd.Series(ic).round(3).to_string())


if __name__ == "__main__":
    df, env = build()
    report(df, env)
