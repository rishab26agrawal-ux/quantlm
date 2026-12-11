import glob
import os
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BHAV = os.path.join(ROOT, "data", "clean", "bhav")
CORRECTIONS = os.path.join(ROOT, "data", "corrections.csv")
HARD_CAP = "2018-12-31"
COLS = ["open", "high", "low", "close", "volume", "value"]


def load_corrections():
    if not os.path.exists(CORRECTIONS):
        return pd.DataFrame(columns=["symbol", "date", "old_factor", "new_factor"])
    return pd.read_csv(CORRECTIONS, parse_dates=["date"])


def correct(d, fixes):
    for r in fixes.itertuples():
        k = r.new_factor / r.old_factor
        before = d.index < r.date
        d.loc[before, ["open", "high", "low", "close"]] *= k
        d.loc[before, "volume"] /= k
        if getattr(r, "kind", "factor") == "demerger":
            d.loc[d.index == r.date, ["open", "high", "low"]] = np.nan
    return d


def load_panels(cap=None):
    cap = cap or HARD_CAP
    fixes = load_corrections()
    names, frames = [], []
    for f in sorted(glob.glob(os.path.join(BHAV, "*.parquet"))):
        d = pd.read_parquet(f, columns=COLS)
        sym = os.path.basename(f)[:-8]
        if sym in set(fixes.symbol):
            d = correct(d, fixes[fixes.symbol == sym])
        d = d.loc[:cap]
        if len(d) == 0:
            continue
        names.append(os.path.basename(f)[:-8])
        frames.append(d.astype("float32"))
    idx = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in frames])))
    return {c: pd.concat([d[c].reindex(idx) for d in frames], axis=1, keys=names) for c in COLS}


def universe_mask(close, liq, top, min_price=10.0, min_hist=260):
    med = liq.rolling(63, min_periods=63).median()
    hist = close.notna().cumsum()
    ok = med.where((close >= min_price) & (hist >= min_hist))
    return ok.rank(axis=1, ascending=False, method="first") <= top


def market_index(close, mask):
    ret = close.ffill(limit=5).pct_change(fill_method=None)
    r = ret.where(mask.shift(1, fill_value=False)).mean(axis=1).fillna(0.0)
    return (1 + r).cumprod()
