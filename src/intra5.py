import glob
import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DIRS = [os.path.join(ROOT, "data", "clean", "intraday", "5m"), os.path.join(ROOT, "data", "intraday5m_extra")]
OUT = os.path.join(ROOT, "data", "features", "intra5_all.parquet")
SECTORS = os.path.join(ROOT, "data", "sectors_nifty500.csv")
BARS, EXIT_BAR = 75, 71
DECISIONS = {"09:30": 2, "09:45": 5, "10:15": 11, "11:15": 23, "12:15": 35, "13:15": 47}
TRAIN_END, VAL_END = "2024-12-31", "2025-12-31"
STOCK = ["gap", "ret_open", "r1", "r3", "r6", "rng_pos", "rng_atr", "vwap_dev", "relvol", "ivol", "first_bar",
         "ret_1d", "ret_5d", "ret_20d", "ret_60d", "vol_20d", "dist_hi20", "dist_lo20", "loc_prev", "adv20", "atr14",
         "ex_open", "ex_gap", "win_l1", "win_l5", "win_l20", "oc_l1", "sec_open", "ex_sec_open", "ex_sec_gap", "beta60", "ex_nifty_open"]
MARKET = ["mkt_open", "mkt_gap", "mkt_r3", "mkt_ret_5d", "mkt_vol_20d", "nifty_open", "nifty_gap", "nifty_r3", "bank_open",
          "vix_prev", "vix_chg", "minute", "dow", "td_to_eom"]


def read(path, idx):
    d = pd.read_parquet(path)
    d = d[~d.index.duplicated()]
    return {c: d[c].reindex(idx).values.astype("float32") for c in ["open", "high", "low", "close", "volume"]}


def load():
    files = {}
    for dr in DIRS:
        for f in sorted(glob.glob(os.path.join(dr, "*.parquet"))):
            files[os.path.basename(f)[:-8]] = f
    stocks = sorted(s for s in files if not s.startswith(("IDX_", "ETF_")))
    ref = pd.read_parquet(files["IDX_NIFTY_50"]).index
    ref = ref[(ref.time >= pd.Timestamp("09:15").time()) & (ref.time <= pd.Timestamp("15:25").time())]
    cnt = pd.Series(ref.normalize()).value_counts()
    days = pd.DatetimeIndex(sorted(cnt[cnt == BARS].index))
    idx = pd.DatetimeIndex([d + pd.Timedelta(minutes=5 * b) + pd.Timedelta(hours=9, minutes=15) for d in days for b in range(BARS)])
    A = {c: np.empty((len(days), BARS, len(stocks)), dtype="float32") for c in ["open", "high", "low", "close", "volume"]}
    for j, s in enumerate(stocks):
        r = read(files[s], idx)
        for c in A:
            A[c][:, :, j] = r[c].reshape(len(days), BARS)
    ix = {}
    for name in ["IDX_NIFTY_50", "IDX_NIFTY_BANK", "IDX_INDIA_VIX"]:
        r = read(files[name], idx)
        ix[name] = {c: r[c].reshape(len(days), BARS) for c in r}
    return days, stocks, A, ix


def daily_from_bars(A):
    o = A["open"][:, 0, :].astype("float64")
    c = A["close"][:, -1, :].astype("float64")
    h = np.nanmax(A["high"], axis=1).astype("float64")
    l = np.nanmin(A["low"], axis=1).astype("float64")
    tp = (A["high"] + A["low"] + A["close"]) / 3
    v = np.nansum(np.nan_to_num(A["volume"] * tp), axis=1).astype("float64")
    v[v == 0] = np.nan
    return [pd.DataFrame(x) for x in (o, h, l, c, v)]


def features(days, stocks, A, ix, decisions=DECISIONS, live=False):
    O, H, L, C, V = A["open"], A["high"], A["low"], A["close"], A["volume"]
    D, _, N = O.shape
    o, h, l, c, val = daily_from_bars(A)
    cf = c.ffill()
    pc = cf.shift(1)
    dr = cf / pc - 1
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()]).groupby(level=0).max() / pc
    nifty_c = pd.Series(ix["IDX_NIFTY_50"]["close"][:, -1]).ffill()
    nr = nifty_c / nifty_c.shift(1) - 1
    cov = dr.rolling(60, min_periods=40).cov(nr)
    beta = (cov.div(nr.rolling(60, min_periods=40).var(), axis=0)).shift(1).values
    F = {
        "gap": (o / pc - 1).values,
        "ret_1d": dr.shift(1).values,
        "ret_5d": (cf / cf.shift(5) - 1).shift(1).values,
        "ret_20d": (cf / cf.shift(20) - 1).shift(1).values,
        "ret_60d": (cf / cf.shift(60) - 1).shift(1).values,
        "vol_20d": dr.rolling(20, min_periods=15).std().shift(1).values,
        "dist_hi20": (cf / h.rolling(20, min_periods=15).max() - 1).shift(1).values,
        "dist_lo20": (cf / l.rolling(20, min_periods=15).min() - 1).shift(1).values,
        "loc_prev": ((c - l) / (h - l)).shift(1).values,
        "adv20": np.log(val.rolling(20, min_periods=15).mean()).shift(1).values,
        "atr14": tr.rolling(14, min_periods=10).mean().shift(1).values,
        "beta60": beta,
    }
    ew = dr.mean(axis=1)
    mkt_ret_5d = ew.rolling(5).sum().shift(1).values
    mkt_vol_20d = ew.rolling(20).std().shift(1).values
    sec = pd.read_csv(SECTORS).set_index("sym").sector
    sector = np.array([sec.get(s.replace("_", "&"), "Other") for s in stocks])
    sec_ids = {s: np.where(sector == s)[0] for s in np.unique(sector)}
    NI, BI, VI = ix["IDX_NIFTY_50"], ix["IDX_NIFTY_BANK"], ix["IDX_INDIA_VIX"]
    nifty_prev = pd.Series(NI["close"][:, -1]).shift(1).values
    vix_prev = pd.Series(VI["close"][:, -1]).shift(1).values
    eom = (days + pd.offsets.MonthEnd(0)).values.astype("datetime64[D]")
    td_to_eom = np.busday_count(days.values.astype("datetime64[D]") + 1, eom + 1)
    tp = (H + L + C) / 3
    cumval = np.cumsum(np.nan_to_num(V * tp), axis=1)
    cumv = np.cumsum(np.nan_to_num(V), axis=1)
    vwap = cumval / np.where(cumv > 0, cumv, np.nan)
    hi = np.fmax.accumulate(H, axis=1)
    lo = np.fmin.accumulate(L, axis=1)
    lr = np.log(C[:, 1:] / C[:, :-1])
    exit_px = C[:, EXIT_BAR]
    oc_l1 = pd.DataFrame(exit_px / O[:, 0] - 1).shift(1).values
    frames = []
    for name, k in decisions.items():
        avg = pd.DataFrame(cumval[:, k]).rolling(20, min_periods=15).mean().shift(1).values
        ret_open = C[:, k] / O[:, 0] - 1
        f = {
            "ret_open": ret_open,
            "r1": C[:, k] / C[:, k - 1] - 1,
            "r3": C[:, k] / (C[:, k - 3] if k >= 3 else O[:, 0]) - 1,
            "r6": C[:, k] / (C[:, k - 6] if k >= 6 else O[:, 0]) - 1,
            "rng_pos": (C[:, k] - lo[:, k]) / (hi[:, k] - lo[:, k]),
            "rng_atr": (hi[:, k] - lo[:, k]) / O[:, 0] / F["atr14"],
            "vwap_dev": C[:, k] / vwap[:, k] - 1,
            "relvol": cumval[:, k] / avg,
            "ivol": np.nanstd(lr[:, :k], axis=1) * np.sqrt(BARS) / F["vol_20d"],
            "first_bar": C[:, 0] / O[:, 0] - 1,
            "oc_l1": oc_l1,
        }
        for cname in ["gap", "ret_1d", "ret_5d", "ret_20d", "ret_60d", "vol_20d", "dist_hi20", "dist_lo20", "loc_prev", "adv20", "atr14", "beta60"]:
            f[cname] = F[cname]
        mkt_open = np.nanmean(ret_open, axis=1, keepdims=True)
        mkt_gap = np.nanmean(F["gap"], axis=1, keepdims=True)
        f["ex_open"] = ret_open - mkt_open
        f["ex_gap"] = F["gap"] - mkt_gap
        sec_open = np.full_like(ret_open, np.nan)
        sec_gap = np.full_like(ret_open, np.nan)
        for s, ids in sec_ids.items():
            sec_open[:, ids] = np.nanmean(ret_open[:, ids], axis=1, keepdims=True)
            sec_gap[:, ids] = np.nanmean(F["gap"][:, ids], axis=1, keepdims=True)
        f["sec_open"] = sec_open
        f["ex_sec_open"] = ret_open - sec_open
        f["ex_sec_gap"] = F["gap"] - sec_gap
        nifty_open = NI["close"][:, k] / NI["open"][:, 0] - 1
        f["ex_nifty_open"] = ret_open - nifty_open[:, None]
        entry = O[:, k + 1]
        fwd = exit_px / entry - 1
        win = pd.DataFrame(fwd).shift(1)
        f["win_l1"] = win.values
        f["win_l5"] = win.rolling(5, min_periods=3).mean().values
        f["win_l20"] = win.rolling(20, min_periods=10).mean().values
        if live:
            ok = np.isfinite(C[:, k]) & np.isfinite(ret_open) & np.isfinite(F["ret_20d"]) & (np.arange(D)[:, None] == D - 1)
        else:
            ok = np.isfinite(entry) & np.isfinite(exit_px) & np.isfinite(ret_open) & np.isfinite(F["ret_20d"]) & (entry > 0)
        di, ni = np.where(ok)
        d = {"date": days[di], "decision": name, "minute": np.full(len(di), (k + 1) * 5, dtype="int16"),
             "sym": np.array(stocks)[ni], "sym_idx": ni.astype("int16"), "sector": sector[ni]}
        for cname in STOCK:
            d[cname] = f[cname][di, ni].astype("float32")
        mk = {"mkt_open": mkt_open[:, 0], "mkt_gap": mkt_gap[:, 0], "mkt_r3": np.nanmean(f["r3"], axis=1),
              "mkt_ret_5d": mkt_ret_5d, "mkt_vol_20d": mkt_vol_20d, "nifty_open": nifty_open,
              "nifty_gap": NI["open"][:, 0] / nifty_prev - 1, "nifty_r3": NI["close"][:, k] / NI["close"][:, max(k - 3, 0)] - 1,
              "bank_open": BI["close"][:, k] / BI["open"][:, 0] - 1, "vix_prev": vix_prev, "vix_chg": VI["close"][:, k] / vix_prev - 1,
              "dow": days.dayofweek.values, "td_to_eom": td_to_eom}
        for cname, v in mk.items():
            d[cname] = np.asarray(v)[di].astype("float32")
        d["entry"] = entry[di, ni].astype("float32")
        d["fwd"] = fwd[di, ni].astype("float32")
        d["mfe"] = (np.fmax.reduce(H[:, k + 1:EXIT_BAR + 1], axis=1)[di, ni] / entry[di, ni] - 1).astype("float32")
        d["mae"] = (np.fmin.reduce(L[:, k + 1:EXIT_BAR + 1], axis=1)[di, ni] / entry[di, ni] - 1).astype("float32")
        frames.append(pd.DataFrame(d))
    return pd.concat(frames, ignore_index=True).replace([np.inf, -np.inf], np.nan)


def build():
    df = features(*load())
    df["split"] = np.where(df.date <= TRAIN_END, "train", np.where(df.date <= VAL_END, "val", "test"))
    df.to_parquet(OUT, index=False)
    return df


if __name__ == "__main__":
    df = build()
    pd.set_option("display.width", 220)
    print(len(df), df.sym.nunique(), df.groupby("split").size().to_dict())
    print(df[STOCK + MARKET].isna().mean().round(3).sort_values(ascending=False).head(10).to_string())
    print(df[STOCK + MARKET].describe().T[["mean", "50%", "min", "max"]].round(4).to_string())
