import glob
import os
import numpy as np
import pandas as pd
from scipy.signal import lfilter

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DIRS = [os.path.join(ROOT, "data", "clean", "intraday", "5m"), os.path.join(ROOT, "data", "intraday5m_extra")]
BARS, EXIT_BAR, LAST_SIG = 75, 71, 56
VAL_END, LOCK_START, LOCK_END = "2025-12-31", "2026-01-01", "2026-10-07"
TOP_N, MIN_PRICE, INPLAY_N = 200, 100.0, 20
FIELDS = ["open", "high", "low", "close", "volume"]
EVENTS = pd.to_datetime([
    "2022-02-01", "2023-02-01", "2024-02-01", "2024-07-23", "2025-02-01", "2024-06-04",
    "2022-02-10", "2022-04-08", "2022-05-04", "2022-06-08", "2022-08-05", "2022-09-30", "2022-12-07",
    "2023-02-08", "2023-04-06", "2023-06-08", "2023-08-10", "2023-10-06", "2023-12-08",
    "2024-02-08", "2024-04-05", "2024-06-07", "2024-08-08", "2024-10-09", "2024-12-06",
    "2025-02-07", "2025-04-09", "2025-06-06", "2025-08-06", "2025-10-01", "2025-12-05",
    "2026-02-01", "2026-02-06", "2026-04-08", "2026-06-05", "2026-08-05", "2026-10-07"])


def files():
    out = {}
    for dr in DIRS:
        for f in sorted(glob.glob(os.path.join(dr, "*.parquet"))):
            out[os.path.basename(f)[:-8]] = f
    return out


def grid(fl, end):
    ref = pd.read_parquet(fl["IDX_NIFTY_50"]).index
    ref = ref[(ref.time >= pd.Timestamp("09:15").time()) & (ref.time <= pd.Timestamp("15:25").time())]
    cnt = pd.Series(ref.normalize()).value_counts()
    days = pd.DatetimeIndex(sorted(cnt[cnt == BARS].index))
    days = days[days <= pd.Timestamp(end)]
    offs = np.timedelta64(555, "m") + np.arange(BARS) * np.timedelta64(5, "m")
    idx = pd.DatetimeIndex((days.values[:, None] + offs[None, :]).ravel())
    return days, idx


def read(path, idx, D):
    d = pd.read_parquet(path)
    d = d[~d.index.duplicated()].reindex(idx)
    x = np.stack([d[c].values.astype("float32") for c in FIELDS], axis=1)
    c = pd.Series(x[:, 3]).ffill().values.astype("float32")
    miss = np.isnan(x[:, 3])
    for j in range(4):
        x[miss, j] = c[miss]
    x[np.isnan(x[:, 4]), 4] = 0.0
    return x.reshape(D, BARS, 5)


def daily(x):
    o, h, l, c, v = (x[..., j] for j in range(5))
    tp = (h + l + c) / 3
    val = np.nansum(v * tp, axis=1).astype("float64")
    return dict(o=o[:, 0].astype("float64"), h=np.nanmax(h, axis=1).astype("float64"), l=np.nanmin(l, axis=1).astype("float64"),
                c=c[:, -1].astype("float64"), val=val, v0=(v[:, 0] * tp[:, 0]).astype("float64"))


def dstats(dd):
    o, h, l, c, val, v0 = (pd.DataFrame(dd[k]) for k in ["o", "h", "l", "c", "val", "v0"])
    val = val.where(val > 0)
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()]).groupby(level=0).max() / pc
    s = dict(pc=pc.values, gap=(o / pc - 1).values, atr=tr.rolling(14, min_periods=14).mean().shift(1).values,
             adv=val.rolling(20, min_periods=20).mean().shift(1).values,
             rv0=(v0 / v0.where(v0 > 0).rolling(14, min_periods=10).mean().shift(1)).values,
             ph=h.shift(1).values, pl=l.shift(1).values, ret1=(c / pc - 1).shift(1).values,
             ret5=(c / c.shift(5) - 1).shift(1).values, ret20=(c / c.shift(20) - 1).shift(1).values)
    p = ((h + l + c) / 3).shift(1)
    rngp = (h - l).shift(1)
    s.update(P=p.values, R1=(2 * p - l.shift(1)).values, S1=(2 * p - h.shift(1)).values, R2=(p + rngp).values, S2=(p - rngp).values)
    return {k: np.asarray(v, dtype="float64") for k, v in s.items()}


def load(end=VAL_END):
    fl = files()
    days, idx = grid(fl, end)
    D = len(days)
    names = sorted(s for s in fl if not s.startswith(("IDX_", "ETF_")))
    dd = {k: np.full((D, len(names)), np.nan) for k in ["o", "h", "l", "c", "val", "v0"]}
    for j, s in enumerate(names):
        x = read(fl[s], idx, D)
        for k, v in daily(x).items():
            dd[k][:, j] = v
    st = dstats(dd)
    adv = np.where(np.isfinite(st["adv"]), st["adv"], -1)
    rank = (-adv).argsort(axis=1).argsort(axis=1)
    univ = (rank < TOP_N) & (adv > 0) & (st["pc"] >= MIN_PRICE) & np.isfinite(st["atr"]) & (np.abs(st["gap"]) <= 0.2) & (dd["v0"] > 0)
    keep = np.where(univ.any(axis=0))[0]
    names = [names[j] for j in keep]
    st = {k: v[:, keep] for k, v in st.items()}
    univ = univ[:, keep]
    rv0 = np.where(univ & np.isfinite(st["rv0"]), st["rv0"], -1)
    r0 = (-rv0).argsort(axis=1).argsort(axis=1)
    inplay = univ & (r0 < INPLAY_N) & (rv0 >= 1)
    N = len(names)
    A = {f: np.empty((D, BARS, N), dtype="float32") for f in FIELDS}
    for j, s in enumerate(names):
        x = read(fl[s], idx, D)
        for i, f in enumerate(FIELDS):
            A[f][:, :, j] = x[..., i]
    mk = {}
    for nm in ["IDX_NIFTY_50", "IDX_INDIA_VIX", "ETF_NIFTYBEES"]:
        x = read(fl[nm], idx, D)
        mk[nm] = {f: x[..., i][:, :, None].copy() for i, f in enumerate(FIELDS)}
        dly = daily(x)
        mk[nm]["st"] = dstats({k: v[:, None] for k, v in dly.items()})
    return dict(days=days, names=names, A=A, st=st, univ=univ, inplay=inplay, mk=mk)


def ema(x, n, alpha=None):
    a = 2.0 / (n + 1) if alpha is None else alpha
    zi = ((1 - a) * x[:1]).astype("float64")
    y, _ = lfilter([a], [1, a - 1], x.astype("float64"), axis=0, zi=zi)
    return y.astype("float32")


def wilder(x, n):
    return ema(x, n, 1.0 / n)


def tmajor(a):
    return a.reshape(-1, a.shape[-1])


def bfill0(x):
    df = pd.DataFrame(x)
    return df.bfill().ffill().values.astype("float32")


def true_range(H, L, C):
    pc = np.vstack([C[:1], C[:-1]])
    return np.maximum(H - L, np.maximum(np.abs(H - pc), np.abs(L - pc)))


def supertrend(H, L, C, n=10, m=3.0):
    atr = wilder(true_range(H, L, C), n)
    hl2 = (H + L) / 2
    bu, bl = hl2 + m * atr, hl2 - m * atr
    T, N = C.shape
    d = np.empty((T, N), dtype="int8")
    fu, fl = bu[0].copy(), bl[0].copy()
    d[0] = 1
    for t in range(1, T):
        nu = np.where((bu[t] < fu) | (C[t - 1] > fu), bu[t], fu)
        nl = np.where((bl[t] > fl) | (C[t - 1] < fl), bl[t], fl)
        d[t] = np.where(C[t] > fu, 1, np.where(C[t] < fl, -1, d[t - 1]))
        fu, fl = nu, nl
    return d


def adx(H, L, C, n=14):
    up = np.vstack([np.zeros_like(H[:1]), H[1:] - H[:-1]])
    dn = np.vstack([np.zeros_like(L[:1]), L[:-1] - L[1:]])
    pdm = np.where((up > dn) & (up > 0), up, 0).astype("float32")
    mdm = np.where((dn > up) & (dn > 0), dn, 0).astype("float32")
    atr = wilder(true_range(H, L, C), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi = np.nan_to_num(100 * wilder(pdm, n) / atr)
        mdi = np.nan_to_num(100 * wilder(mdm, n) / atr)
        dx = np.nan_to_num(100 * np.abs(pdi - mdi) / (pdi + mdi))
    return wilder(dx, n), pdi, mdi


def indicators(O, H, L, C, V):
    D, K, N = C.shape
    h, l, c = (bfill0(tmajor(a)) for a in (H, L, C))
    out = {}
    out["ema20"] = ema(c, 20).reshape(D, K, N)
    out["ema50"] = ema(c, 50).reshape(D, K, N)
    out["st"] = supertrend(h, l, c).reshape(D, K, N)
    a, p, m = adx(h, l, c)
    out["adx"], out["pdi"], out["mdi"] = (z.reshape(D, K, N) for z in (a, p, m))
    tp = (H + L + C) / 3
    cv = np.cumsum(np.nan_to_num(V * tp), axis=1)
    cvol = np.cumsum(np.nan_to_num(V), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["vwap"] = np.where(cvol > 0, cv / cvol, C).astype("float32")
        cs = np.cumsum(cv.astype("float64"), axis=0)
        prev = np.full_like(cs, np.nan)
        prev[21:] = (cs[20:-1] - cs[:-21]) / 20
        out["relvol"] = (cv / prev).astype("float32")
    return out


def swings(H, L, w=2):
    D, K, N = H.shape
    fh = np.zeros((D, K, N), bool)
    fl = np.zeros((D, K, N), bool)
    for j in range(w, K - w):
        nb = [j + o for o in range(-w, w + 1) if o != 0]
        fh[:, j] = np.all([H[:, j] > H[:, q] for q in nb], axis=0)
        fl[:, j] = np.all([L[:, j] < L[:, q] for q in nb], axis=0)
    shc = np.full((D, K, N), np.nan, dtype="float32")
    slc = np.full((D, K, N), np.nan, dtype="float32")
    shc[:, w * 2:] = np.where(fh[:, w:K - w], H[:, w:K - w], np.nan)
    slc[:, w * 2:] = np.where(fl[:, w:K - w], L[:, w:K - w], np.nan)
    return ffill_k(shc), ffill_k(slc)


def ffill_k(x):
    D, K, N = x.shape
    i = np.where(np.isnan(x), 0, np.arange(K)[None, :, None])
    i = np.maximum.accumulate(i, axis=1)
    y = np.take_along_axis(x, i, axis=1)
    first_nan = np.isnan(x[:, :1])
    y = np.where((i == 0) & first_nan, np.nan, y)
    return y


def market(data):
    mk = data["mk"]
    ni = mk["IDX_NIFTY_50"]
    D = len(data["days"])
    h, l, c = (bfill0(tmajor(ni[f])) for f in ("high", "low", "close"))
    a, p, m = adx(h, l, c)
    vix = mk["IDX_INDIA_VIX"]
    vc = pd.Series(vix["close"][:, -1, 0].astype("float64"))
    vprev = vc.shift(1)
    vq = vc.rolling(250, min_periods=120).quantile(0.8).shift(1)
    nst = ni["st"]
    ev = np.isin(data["days"].normalize(), EVENTS)
    return dict(adx=a.reshape(D, BARS), pdi=p.reshape(D, BARS), mdi=m.reshape(D, BARS),
                ret_open=(ni["close"][:, :, 0] / ni["open"][:, :1, 0] - 1), atr=nst["atr"][:, 0], gap=nst["gap"][:, 0],
                vix_prev=vprev.values, vix_hi=(vprev > vq).values, vix_chg=(vix["close"][:, :, 0] / vprev.values[:, None] - 1),
                event=ev, big_gap=np.abs(nst["gap"][:, 0]) > 0.5 * nst["atr"][:, 0])
