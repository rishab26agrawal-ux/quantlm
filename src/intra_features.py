import glob
import os
import sys
import numpy as np
import pandas as pd
import qdata

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TF = {
    "5m": dict(minutes=5, bars=75, exit=71, decisions={"09:30": 2, "09:45": 5, "10:15": 11, "11:15": 23, "12:15": 35, "13:15": 47},
               out=os.path.join(ROOT, "data", "features", "intraday.parquet")),
    "15m": dict(minutes=15, bars=25, exit=23, decisions={"09:45": 1, "10:15": 3, "11:15": 7, "12:15": 11, "13:15": 15},
                out=os.path.join(ROOT, "data", "features", "intraday_15m.parquet")),
}
OUT = TF["5m"]["out"]
TRAIN_END = "2024-12-31"
VAL_END = "2025-12-31"
STOCK = ["gap", "ret_open", "r1", "r3", "r6", "rng_pos", "rng_atr", "vwap_dev", "relvol", "ivol", "first_bar",
         "ret_1d", "ret_5d", "ret_20d", "ret_60d", "vol_20d", "dist_hi20", "dist_lo20", "loc_prev", "adv20", "atr14",
         "ex_open", "ex_gap", "win_l1", "win_l5", "win_l20", "oc_l1"]
MARKET = ["mkt_open", "mkt_gap", "mkt_r3", "mkt_ret_5d", "mkt_vol_20d", "minute", "dow"]


def load_intraday(cfg, tf):
    daily = set(os.path.basename(f)[:-8] for f in glob.glob(os.path.join(ROOT, "data", "clean", "bhav", "*.parquet")))
    fs = sorted(f for f in glob.glob(os.path.join(ROOT, "data", "clean", "intraday", tf, "*.parquet")) if os.path.basename(f)[:-8] in daily)
    syms = [os.path.basename(f)[:-8] for f in fs]
    frames = [pd.read_parquet(f) for f in fs]
    idx = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in frames])))
    arr = {c: np.stack([d[c].reindex(idx).values.astype("float32") for d in frames], axis=1) for c in ["open", "high", "low", "close", "volume"]}
    days = pd.DatetimeIndex(idx.normalize().unique())
    D, N = len(days), len(syms)
    arr = {c: v.reshape(D, cfg["bars"], N) for c, v in arr.items()}
    return days, syms, arr


def daily_features(days, syms):
    P = qdata.load_panels(cap=str(days[-1].date()))
    c = P["close"][syms].astype("float64")
    o = P["open"][syms].astype("float64")
    h = P["high"][syms].astype("float64")
    l = P["low"][syms].astype("float64")
    val = P["value"][syms].astype("float64")
    cf = c.ffill()
    pc = cf.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()]).groupby(level=0).max() / pc
    f = {
        "gap": o / pc - 1,
        "ret_1d": (cf / cf.shift(1) - 1).shift(1),
        "ret_5d": (cf / cf.shift(5) - 1).shift(1),
        "ret_20d": (cf / cf.shift(20) - 1).shift(1),
        "ret_60d": (cf / cf.shift(60) - 1).shift(1),
        "vol_20d": (cf / cf.shift(1) - 1).rolling(20, min_periods=15).std().shift(1),
        "dist_hi20": (cf / h.rolling(20, min_periods=15).max() - 1).shift(1),
        "dist_lo20": (cf / l.rolling(20, min_periods=15).min() - 1).shift(1),
        "loc_prev": ((c - l) / (h - l)).shift(1),
        "adv20": np.log(val.rolling(20, min_periods=15).mean()).shift(1),
        "atr14": tr.rolling(14, min_periods=10).mean().shift(1),
    }
    ew = (cf / cf.shift(1) - 1).mean(axis=1)
    mk = {"mkt_ret_5d": ew.rolling(5).sum().shift(1), "mkt_vol_20d": ew.rolling(20).std().shift(1)}
    return {k: v.reindex(days).values for k, v in f.items()}, {k: v.reindex(days).values for k, v in mk.items()}


def build(tf="5m"):
    cfg = TF[tf]
    BARS, EXIT_BAR, DECISIONS = cfg["bars"], cfg["exit"], cfg["decisions"]
    days, syms, A = load_intraday(cfg, tf)
    O, H, L, C, V = A["open"], A["high"], A["low"], A["close"], A["volume"]
    D, _, N = O.shape
    F, MK = daily_features(days, syms)
    tp = (H + L + C) / 3
    val = np.nan_to_num(V * tp)
    cumval = np.cumsum(val, axis=1)
    cumv = np.cumsum(np.nan_to_num(V), axis=1)
    vwap = np.cumsum(np.nan_to_num(V * tp), axis=1) / np.where(cumv > 0, cumv, np.nan)
    hi = np.fmax.accumulate(H, axis=1)
    lo = np.fmin.accumulate(L, axis=1)
    lr = np.log(C[:, 1:] / C[:, :-1])
    exit_px = C[:, EXIT_BAR]
    oc_l1 = pd.DataFrame(C[:, EXIT_BAR] / O[:, 0] - 1).shift(1).values
    frames = []
    for name, k in DECISIONS.items():
        cv = cumval[:, k]
        avg = pd.DataFrame(cv).rolling(20, min_periods=15).mean().shift(1).values
        f = {
            "ret_open": C[:, k] / O[:, 0] - 1,
            "r1": C[:, k] / C[:, k - 1] - 1,
            "r3": C[:, k] / (C[:, k - 3] if k >= 3 else O[:, 0]) - 1,
            "r6": C[:, k] / (C[:, k - 6] if k >= 6 else O[:, 0]) - 1,
            "rng_pos": (C[:, k] - lo[:, k]) / (hi[:, k] - lo[:, k]),
            "rng_atr": (hi[:, k] - lo[:, k]) / O[:, 0] / F["atr14"],
            "vwap_dev": C[:, k] / vwap[:, k] - 1,
            "relvol": cv / avg,
            "ivol": np.nanstd(lr[:, :k], axis=1) * np.sqrt(BARS) / F["vol_20d"],
            "first_bar": C[:, 0] / O[:, 0] - 1,
        }
        for c in ["gap", "ret_1d", "ret_5d", "ret_20d", "ret_60d", "vol_20d", "dist_hi20", "dist_lo20", "loc_prev", "adv20", "atr14"]:
            f[c] = F[c]
        mkt_open = np.nanmean(f["ret_open"], axis=1, keepdims=True)
        mkt_gap = np.nanmean(F["gap"], axis=1, keepdims=True)
        f["ex_open"] = f["ret_open"] - mkt_open
        f["ex_gap"] = F["gap"] - mkt_gap
        entry = O[:, k + 1]
        fwd = exit_px / entry - 1
        win = pd.DataFrame(fwd).shift(1)
        f["win_l1"] = win.values
        f["win_l5"] = win.rolling(5, min_periods=3).mean().values
        f["win_l20"] = win.rolling(20, min_periods=10).mean().values
        f["oc_l1"] = oc_l1
        ok = np.isfinite(entry) & np.isfinite(exit_px) & np.isfinite(f["ret_open"]) & np.isfinite(F["ret_20d"]) & (entry > 0)
        di, ni = np.where(ok)
        d = {"date": days[di], "decision": name, "minute": np.full(len(di), (k + 1) * cfg["minutes"], dtype="int16"), "sym": np.array(syms)[ni], "sym_idx": ni.astype("int16")}
        for c in STOCK:
            d[c] = f[c][di, ni].astype("float32")
        d["mkt_open"] = mkt_open[di, 0].astype("float32")
        d["mkt_gap"] = mkt_gap[di, 0].astype("float32")
        d["mkt_r3"] = np.nanmean(f["r3"], axis=1)[di].astype("float32")
        d["mkt_ret_5d"] = MK["mkt_ret_5d"][di].astype("float32")
        d["mkt_vol_20d"] = MK["mkt_vol_20d"][di].astype("float32")
        d["dow"] = days[di].dayofweek.astype("int8")
        d["entry"] = entry[di, ni].astype("float32")
        d["fwd"] = fwd[di, ni].astype("float32")
        d["mfe"] = (np.fmax.reduce(H[:, k + 1:EXIT_BAR + 1], axis=1)[di, ni] / entry[di, ni] - 1).astype("float32")
        d["mae"] = (np.fmin.reduce(L[:, k + 1:EXIT_BAR + 1], axis=1)[di, ni] / entry[di, ni] - 1).astype("float32")
        frames.append(pd.DataFrame(d))
    df = pd.concat(frames, ignore_index=True)
    df = df.replace([np.inf, -np.inf], np.nan)
    df["split"] = np.where(df.date <= TRAIN_END, "train", np.where(df.date <= VAL_END, "val", "test"))
    os.makedirs(os.path.dirname(cfg["out"]), exist_ok=True)
    df.to_parquet(cfg["out"], index=False)
    return df


if __name__ == "__main__":
    df = build(sys.argv[1] if len(sys.argv) > 1 else "5m")
    pd.set_option("display.width", 220)
    print(len(df), df.groupby("split").size().to_dict())
    print(df.groupby("decision").fwd.describe(percentiles=[0.01, 0.5, 0.99]).round(4))
    print(df[STOCK + MARKET].isna().mean().round(3).sort_values(ascending=False).head(8).to_string())
    print(df.sample(5, random_state=0)[["date", "decision", "sym", "gap", "ret_open", "relvol", "vwap_dev", "fwd", "mfe", "mae"]].round(4).to_string(index=False))
