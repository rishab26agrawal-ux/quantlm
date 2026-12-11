import numpy as np
import pandas as pd
from tt_data import BARS, EXIT_BAR

NOTIONAL = 100000.0
YEARS = [2022, 2023, 2024, 2025]


def first(mask):
    return np.where(mask.any(axis=1), mask.argmax(axis=1), BARS)


def take(a, i):
    return np.take_along_axis(a, np.clip(i, 0, a.shape[1] - 1)[:, None, :], 1)[:, 0, :]


def simulate(O, H, L, C, e, side, stop=None, tgt=None, tx=EXIT_BAR, dyn=None, xl=None, xs=None, be=None, trail=None, act=None):
    D, K, N = O.shape
    ok = e >= 0
    ec = np.where(ok, e, 0)
    E = take(O, ec)
    s = np.where(side > 0, 1.0, -1.0).astype("float32")
    s3 = s[:, None, :]
    o = O * s3
    h = np.where(s3 > 0, H, -L)
    l = np.where(s3 > 0, L, -H)
    En = E * s
    st = np.full((D, N), -np.inf, "float32") if stop is None else (stop * s).astype("float32")
    tg = np.full((D, N), np.nan, "float32") if tgt is None else (tgt * s).astype("float32")
    txa = np.broadcast_to(np.asarray(tx), (D, N))
    with np.errstate(invalid="ignore"):
        ok = ok & np.isfinite(En) & (E > 0) & ~np.isnan(st) & (st < En) & ~(tg <= En) & (ec <= txa)
    k = np.arange(K)[None, :, None]
    M = (k >= ec[:, None, :]) & (k <= txa[:, None, :]) & ok[:, None, :]
    ninf = np.full((D, 1, N), -np.inf, "float32")
    sk = np.broadcast_to(st[:, None, :], (D, K, N))
    if be is not None or trail is not None:
        best = np.fmax.accumulate(np.where(M, h, -np.inf), axis=1)
        prev = np.concatenate([ninf, best[:, :-1]], axis=1)
        if be is not None:
            sk = np.where(prev >= (En + be)[:, None, :], np.maximum(sk, En[:, None, :]), sk)
        if trail is not None:
            sk = np.where(prev >= (En + act)[:, None, :], np.maximum(sk, prev - trail[:, None, :]), sk)
    if dyn is not None:
        dn = np.where(np.isfinite(dyn), dyn * s3, -np.inf)
        dm = np.maximum.accumulate(np.where(M, dn, -np.inf), axis=1)
        sk = np.maximum(sk, np.concatenate([ninf, dm[:, :-1]], axis=1))
    with np.errstate(invalid="ignore"):
        fs = first(M & (l <= sk))
        ft = first(M & (h >= tg[:, None, :]))
    fx = np.full((D, N), BARS)
    if xl is not None:
        xx = np.where(s3 > 0, xl, xs)
        xp = np.zeros_like(xx)
        xp[:, 1:] = xx[:, :-1]
        fx = first(M & xp & (k >= ec[:, None, :] + 1))
    keys = np.stack([np.where(fx < BARS, fx - 0.5, np.inf), np.where(fs < BARS, fs, np.inf),
                     np.where(ft < BARS, ft + 0.1, np.inf), txa + 0.9])
    why = keys.argmin(axis=0)
    bar = np.choose(why, [fx, fs, ft, txa]).astype(int)
    c = C * s3
    px = np.select([why == 0, why == 1, why == 2], [take(o, bar), np.minimum(take(o, bar), take(sk, bar)), tg], take(c, bar))
    gross = (px - En) / E
    reason = np.choose(why, [3, 1, 2, 0])
    return ok, gross.astype("float32"), bar, reason


def positions(O, C, pos, last=EXIT_BAR):
    D, K, N = O.shape
    pe = np.zeros((D, K, N), "int8")
    pe[:, 1:] = pos[:, :-1]
    p = pe.transpose(0, 2, 1)[:, :, :last + 1]
    z = np.zeros(p.shape[:2] + (1,), "int8")
    prev = np.concatenate([z, p[:, :, :-1]], axis=2)
    nxt = np.concatenate([p[:, :, 1:], z], axis=2)
    ds, ns, ks = np.nonzero((p != 0) & (p != prev))
    de, ne, ke = np.nonzero((p != 0) & (p != nxt))
    side = p[ds, ns, ks].astype("int8")
    entry = O[ds, ks, ns]
    forced = ke == last
    xb = np.where(forced, last, ke + 1)
    xpx = np.where(forced, C[de, last, ne], O[de, np.minimum(ke + 1, K - 1), ne])
    gross = (side * (xpx - entry) / entry).astype("float32")
    return ds, ns, ks, xb, side, gross, np.where(forced, 0, 3)


def tier(adv):
    return np.where(adv >= 1e9, 2e-4, np.where(adv >= 2.5e8, 4e-4, 8e-4))


def fixed_cost(orders):
    fees = 2 * (0.0000297 + 0.000001) * NOTIONAL
    return (orders * 20.0 * 1.18 + fees * 1.18 + 0.00025 * NOTIONAL + 0.00003 * NOTIONAL) / NOTIONAL


def add_costs(df, adv=None, slip=None):
    sl = np.full(len(df), 2e-4) if adv is None else tier(adv)
    if slip is not None:
        sl = sl * slip
    exit_mult = np.where(df.reason.values == 1, 2.0, 1.0)
    df["cost"] = (fixed_cost(df.orders.values) + sl * (1 + exit_mult)).astype("float32")
    df["net"] = (df.gross - df.cost).astype("float32")
    return df


def account(df, max_trades=3, cool=3, max_losses=2):
    if len(df) == 0:
        return np.array([], dtype=int)
    o = np.lexsort((-df.key.values, df.e.values, df.d.values))
    d, e, x, net = df.d.values[o], df.e.values[o], df.x.values[o], df.net.values[o]
    cut = np.flatnonzero(np.diff(d)) + 1
    starts, ends = np.r_[0, cut], np.r_[cut, len(d)]
    out = []
    for a, b in zip(starts, ends):
        eb = e[a:b]
        free, n, losses = 0, 0, 0
        while n < max_trades and losses < max_losses:
            i = np.searchsorted(eb, free, "left")
            if i >= b - a:
                break
            j = a + i
            out.append(j)
            n += 1
            losses += net[j] < 0
            free = x[j] + cool
    return o[np.array(out, dtype=int)]


def tstat(x):
    x = np.asarray(x, dtype="float64")
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    return x.mean() / sd * np.sqrt(len(x)) if sd > 0 else 0.0


def evaluate(df, days, years=YEARS, prefix=""):
    yr = days.year.values
    out = {}
    if len(df) == 0:
        for y in years:
            out[f"acc_{y}"] = 0.0
        return out
    acc = df.iloc[account(df)]
    dly = np.zeros(len(days))
    np.add.at(dly, acc.d.values, acc.net.values.astype("float64"))
    alld = df.groupby("d").net.mean()
    for y in years:
        m = yr == y
        a = acc[yr[acc.d.values] == y]
        s = df[yr[df.d.values] == y]
        out[f"acc_{y}"] = dly[m].sum() * 100
        out[f"n_{y}"] = len(a)
        out[f"bps_{y}"] = a.net.mean() * 1e4 if len(a) else np.nan
        out[f"sig_bps_{y}"] = s.net.mean() * 1e4 if len(s) else np.nan
        out[f"sig_n_{y}"] = len(s)
    m = np.isin(yr, years)
    out["acc_t"] = tstat(dly[m])
    out["acc_total"] = dly[m].sum() * 100
    out["gross_bps"] = acc[np.isin(yr[acc.d.values], years)].gross.mean() * 1e4
    out["win"] = (acc[np.isin(yr[acc.d.values], years)].net > 0).mean() * 100
    ad = alld[np.isin(yr[alld.index.values], years)]
    out["sig_t"] = tstat(ad.values)
    out["sig_bps"] = df[np.isin(yr[df.d.values], years)].net.mean() * 1e4
    return {prefix + k: v for k, v in out.items()}


def passes(r, val=(2023, 2024, 2025), extra=(2022,), tmin=2.5):
    p1 = all(r.get(f"acc_{y}", 0) > 0 for y in val)
    p2 = p1 and all(r.get(f"acc_{y}", 0) > 0 for y in extra) and r.get("acc_t", 0) >= tmin
    return p1, p2
