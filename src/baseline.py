import numpy as np
import pandas as pd
import os
import sys
from datetime import datetime
from qdata import load_panels, universe_mask, market_index, load_corrections
import bt

P = load_panels()
dates = P["close"].index
close = P["close"].values.astype("float64")
N, M = close.shape
close_ff = P["close"].ffill().values.astype("float64")
liq = (P["close"] * P["volume"])

pos = np.where(np.isnan(close), -1, np.arange(N)[:, None])
last_trade = np.maximum.accumulate(pos, axis=0)
stale = np.where(last_trade < 0, 0, np.arange(N)[:, None] - last_trade)
ENV = dict(dates=dates, open=P["open"].values.astype("float64"), close_ff=close_ff, stale=stale)
OPEN = ENV["open"]
HIGH = P["high"].values.astype("float64")
LOW = P["low"].values.astype("float64")
PREV = np.vstack([np.full((1, M), np.nan), close_ff[:-1]])
GAP = OPEN / PREV - 1
LOCK_DN = (OPEN <= LOW * 1.0001) & (GAP <= -0.045)
ENV_REAL = dict(ENV, lock_dn=LOCK_DN)

dret = np.full(close.shape, np.nan)
dret[1:] = close_ff[1:] / close_ff[:-1] - 1
vol = pd.DataFrame(dret).rolling(252, min_periods=200).std().values * np.sqrt(252)


def ret_back(a, b):
    r = np.full(close.shape, np.nan)
    r[a:] = close_ff[a - b:N - b] / close_ff[:N - a] - 1 if b else close_ff[a:] / close_ff[:N - a] - 1
    return r


R12_1 = np.full(close.shape, np.nan)
R12_1[252:] = close_ff[231:N - 21] / close_ff[:N - 252] - 1
R12 = np.full(close.shape, np.nan)
R12[252:] = close_ff[252:] / close_ff[:N - 252] - 1
R6 = np.full(close.shape, np.nan)
R6[126:] = close_ff[126:] / close_ff[:N - 126] - 1


class Setup:
    def __init__(self, top, mask=None):
        self.mask = (universe_mask(P["close"], liq, top) if mask is None else mask)
        self.mk = self.mask.values
        idx = market_index(P["close"], self.mask)
        self.trend_ok = (idx >= idx.rolling(200).mean()).values
        self.idx = idx

    def signal(self, kind, use_trend=True, block=None):
        mk, trend_ok = self.mk, self.trend_ok

        def fn(s, t):
            if use_trend and not trend_ok[s]:
                return []
            ok = mk[s] & ~np.isnan(OPEN[t]) & ~np.isnan(close[s])
            if block is not None:
                ok &= ~block(s, t)
            if kind == "mom":
                sc = R12_1[s]
                ok &= ~np.isnan(sc)
                cand = np.where(ok)[0]
                score = sc[cand]
            else:
                a, b = R6[s] / vol[s], R12[s] / vol[s]
                ok &= ~np.isnan(a) & ~np.isnan(b)
                cand = np.where(ok)[0]
                score = pd.Series(a[cand]).rank(pct=True).values + pd.Series(b[cand]).rank(pct=True).values
            if len(cand) == 0:
                return []
            return list(cand[np.argsort(-score, kind="stable")[:10]])
        return fn


def run(env_setup, kind, start="2005-01-01", end="2018-12-31", log=None, env=ENV, **kw):
    si = dates.searchsorted(pd.Timestamp(start))
    ei = dates.searchsorted(pd.Timestamp(end), side="right") - 1
    fn = env_setup.signal(kind, **{k: kw.pop(k) for k in ["use_trend", "block"] if k in kw})
    curves = []
    for k in [1, 5, 9, 13, 17]:
        curves.append(bt.run_sleeve(env, fn, k, si, ei, log=log, **kw))
    return bt.combine(curves)


def ew_stats(setup, start="2005-01-01", end="2018-12-31"):
    x = setup.idx.loc[start:end]
    return (x.iloc[-1] / x.iloc[0]) ** (365.25 / (x.index[-1] - x.index[0]).days) - 1


STD_FACTORS = {0.5, 0.2, 0.1, 0.6667, 0.75, 0.3333, 0.5714, 0.25, 0.4, 0.6, 0.05, 0.1667, 0.02, 0.01, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0}


def build_blocks(odd_window=260):
    cols = list(P["close"].columns)
    cidx = {c: i for i, c in enumerate(cols)}
    prev = np.vstack([np.full((1, M), np.nan), close_ff[:-1]])
    gap = OPEN / prev - 1
    flat = (HIGH == LOW) & ~np.isnan(HIGH)
    lock = (OPEN >= HIGH * 0.9999) & (gap >= 0.045)
    frac = pd.DataFrame(flat.astype(float)).rolling(60, min_periods=30).mean().values
    sticky = frac >= 0.20
    sp = pd.read_csv(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "data", "clean", "bhav_splits.csv"),
                     parse_dates=["date"])
    fixed = set(zip(load_corrections().symbol, load_corrections().date))
    odd = sp[~sp.factor.round(4).isin(STD_FACTORS)]
    odd = odd[[(r.symbol, r.date) not in fixed for r in odd.itertuples()]]
    bad = np.zeros((N, M), bool)
    for r in odd.itertuples():
        if r.symbol in cidx and r.date <= dates[-1]:
            e = dates.searchsorted(r.date)
            bad[e:min(e + odd_window + 1, N), cidx[r.symbol]] = True
    return lock, sticky, bad


def make_block(lock=None, sticky=None, bad=None):
    def f(s, t):
        o = np.zeros(M, bool)
        if lock is not None:
            o |= lock[t]
        if sticky is not None:
            o |= sticky[s]
        if bad is not None:
            o |= bad[s]
        return o
    return f


def yearly(series, start, end):
    x = series.loc[start:end]
    y = x.groupby(x.index.year).last()
    first = x.iloc[0]
    return y / pd.concat([pd.Series([first], index=[y.index[0] - 1]), y.iloc[:-1]]).values - 1


def contributors(log, n=5):
    g = {}
    for j, d0, d1, r, gain, still_open in log:
        g[j] = g.get(j, 0.0) + gain
    return sorted(g, key=g.get, reverse=True)[:n], g


def validate(start="2010-01-01", end="2018-12-31"):
    lock, sticky, bad = build_blocks()
    names = np.array(P["close"].columns)
    rows = []
    for top in (500, 200):
        setup = Setup(top)
        ew = yearly(setup.idx, start, end)
        ew_cagr = ew_stats(setup, start, end)
        for label, kind in (("vol-adjusted momentum", "volrank"), ("12-1 momentum", "mom")):
            log = []
            curve, cagr, dd = run(setup, kind, start, end, log=log, env=ENV_REAL, block=make_block(lock, sticky, bad))
            top5, gains = contributors(log)
            excl = np.zeros(M, bool)
            excl[top5] = True
            base_block = make_block(lock, sticky, bad)
            _, cagr_ex5, _ = run(setup, kind, start, end, env=ENV_REAL, block=lambda s_, t_: base_block(s_, t_) | excl)
            yr = yearly(curve, start, end)
            total = sum(v for v in gains.values() if v > 0)
            rows.append({
                "universe": f"top {top}", "strategy": label, "cagr_pct": cagr * 100, "worst_drawdown_pct": dd * 100,
                "cagr_without_top5_pct": cagr_ex5 * 100, "years_beating_index": int((yr.values > ew.values).sum()), "years": len(yr),
                "top5_share_of_profit_pct": 100 * sum(max(gains[j], 0) for j in top5) / total if total > 0 else np.nan,
                "top5": ", ".join(names[top5]), "index_cagr_pct": ew_cagr * 100,
            })
            print(f"top {top} {label}: {cagr*100:.1f}% (without top 5: {cagr_ex5*100:.1f}%), worst drop {dd*100:.1f}%, beat index {rows[-1]['years_beating_index']}/{len(yr)} years", flush=True)
    res = pd.DataFrame(rows)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", datetime.now().strftime("baseline_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    res.to_csv(os.path.join(out, "baseline.csv"), index=False)
    return res, out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "validate":
        res, out = validate()
        print(res.round(1).to_string(index=False))
        print("saved to", out)
    else:
        s200 = Setup(200)
        print("universe mean size", s200.mk.sum(1)[300:].mean())
        print(f"EW top200 index (no cost/tax) CAGR {ew_stats(s200)*100:.1f}%")
        for name, kind in [("vol-adjusted top10 + trend", "volrank"), ("12-1 top10 + trend", "mom")]:
            n, c, d = run(s200, kind)
            print(f"{name}: CAGR {c*100:.1f}%  worst DD {d*100:.1f}%", flush=True)
