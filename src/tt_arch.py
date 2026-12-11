import numpy as np
from tt_data import BARS, LAST_SIG
from tt_sim import first, take


def sig_first(long, short, k0, k1=LAST_SIG):
    w = np.zeros(long.shape[1], bool)
    w[k0:k1 + 1] = True
    fl = first(long & w[None, :, None])
    fs = first(short & w[None, :, None])
    s = np.minimum(fl, fs)
    side = np.where(fl <= fs, 1, -1).astype("int8")
    return np.where(s < BARS, s, -1), side


def shift(x, j):
    y = np.full_like(x, np.nan, dtype="float32")
    y[:, j:] = x[:, :-j]
    return y


def spec(c, sig, side, stop=None, tgt=None, rr=None, astop=None, atgt=None, **kw):
    e = np.where(sig >= 0, sig + 1, -1)
    E = take(c["O"], np.maximum(e, 0))
    s = side.astype("float32")
    A = c["A"]
    if astop is not None:
        stop = E * (1 - s * astop * A)
    if atgt is not None:
        tgt = E * (1 + s * atgt * A)
    if rr is not None:
        tgt = E + s * rr * np.abs(E - stop)
    out = dict(sig=sig, e=e, side=side, E=E, stop=stop, tgt=tgt)
    out.update(kw)
    return out


def orb15(c):
    H, L, C = c["H"], c["L"], c["C"]
    rh, rl = H[:, :3].max(1), L[:, :3].min(1)
    sig, side = sig_first(C > rh[:, None], C < rl[:, None], 3)
    return spec(c, sig, side, stop=np.where(side > 0, rl, rh), rr=2.6)


def orb5_inplay(c):
    O, H, L, C = c["O"], c["H"], c["L"], c["C"]
    d0 = np.sign(C[:, 0] - O[:, 0])
    ok = c["inplay"]
    long = ((d0 > 0) & ok)[:, None] & (C > H[:, :1])
    short = ((d0 < 0) & ok)[:, None] & (C < L[:, :1])
    sig, side = sig_first(long, short, 1)
    return spec(c, sig, side, astop=0.1, key=c["rv0"])


def open_scalp(c):
    O, C = c["O"], c["C"]
    d0 = np.sign(C[:, 0] - O[:, 0])
    ok = (d0 != 0) & (np.abs(c["gap"]) <= 0.5 * c["A"])
    sig = np.where(ok, 0, -1)
    side = np.where(d0 > 0, 1, -1).astype("int8")
    return spec(c, sig, side, astop=0.15, atgt=0.15, tx=56)


def anchor_break(c):
    C, A = c["C"], c["A"]
    ref = C[:, 2]
    sig, side = sig_first(C >= (ref * (1 + 0.25 * A))[:, None], C <= (ref * (1 - 0.25 * A))[:, None], 3)
    sp = spec(c, sig, side, stop=ref)
    sp.update(trail=0.25 * A * sp["E"], act=np.zeros_like(A))
    return sp


def anchor_fade(c):
    C, A = c["C"], c["A"]
    ref = C[:, 2]
    sig, side = sig_first(C <= (ref * (1 - 0.25 * A))[:, None], C >= (ref * (1 + 0.25 * A))[:, None], 3)
    stop = np.where(side > 0, ref * (1 - 0.5 * A), ref * (1 + 0.5 * A))
    return spec(c, sig, side, stop=stop, tgt=ref)


def st_ema(c):
    st, stp, C, H, L, e20 = c["st"], c["stp"], c["C"], c["H"], c["L"], c["ema20"]
    up = (st == 1) & (stp == -1) & (C > e20)
    dn = (st == -1) & (stp == 1) & (C < e20)
    sig, side = sig_first(up, dn, 1)
    E = spec(c, sig, side)["E"]
    A = c["A"]
    stop = np.where(side > 0, np.minimum(take(L, sig), E * (1 - 0.05 * A)), np.maximum(take(H, sig), E * (1 + 0.05 * A)))
    return spec(c, sig, side, stop=stop, rr=3.0, xl=(st == -1), xs=(st == 1))


def adx_pull(c):
    O, H, L, C, a, p, m = c["O"], c["H"], c["L"], c["C"], c["adx"], c["pdi"], c["mdi"]
    a1, a2, p1, m1 = shift(a, 1), shift(a, 2), shift(p, 1), shift(m, 1)
    O1, C1, H1, L1, H2, L2 = shift(O, 1), shift(C, 1), shift(H, 1), shift(L, 1), shift(H, 2), shift(L, 2)
    rising = (a1 > 25) & (a1 > a2)
    long = rising & (p1 > m1) & (C1 < O1) & (L1 < L2) & (C > O) & (C > C1)
    short = rising & (m1 > p1) & (C1 > O1) & (H1 > H2) & (C < O) & (C < C1)
    sig, side = sig_first(long, short, 2)
    return spec(c, sig, side, astop=0.15, atgt=0.22)


def dprs(c):
    H, L, C, e20, e50, vw = c["H"], c["L"], c["C"], c["ema20"], c["ema50"], c["vwap"]
    tl = shift(((e20 > e50) & (C > vw)).astype("float32"), 1) > 0
    ts = shift(((e20 < e50) & (C < vw)).astype("float32"), 1) > 0
    e1, H1, L1 = shift(e20, 1), shift(H, 1), shift(L, 1)
    long = tl & (L1 <= e1) & (C > H1)
    short = ts & (H1 >= e1) & (C < L1)
    sig, side = sig_first(long, short, 2)
    return spec(c, sig, side, astop=0.125, legs=[dict(rr=1.0), dict(rr=2.5, be=1.0)])


def swing_break(c):
    C, sh, sl, A = c["C"], c["sh"], c["sl"], c["A"]
    sig, side = sig_first(C > sh, C < sl, 5)
    E = spec(c, sig, side)["E"]
    lo, hi = take(sl, sig), take(sh, sig)
    stop = np.where(side > 0, np.where(lo < E, lo, E * (1 - 0.25 * A)), np.where(hi > E, hi, E * (1 + 0.25 * A)))
    dyn = np.where(side[:, None, :] > 0, sl, sh)
    return spec(c, sig, side, stop=stop, dyn=dyn)


def ffill_nonzero(ev):
    K = ev.shape[1]
    i = np.where(ev != 0, np.arange(K)[None, :, None], 0)
    i = np.maximum.accumulate(i, axis=1)
    return np.take_along_axis(ev, i, axis=1)


def donchian_sar(c, n=12):
    H, L, C = c["H"], c["L"], c["C"]
    hh = np.full_like(C, np.nan)
    ll = np.full_like(C, np.nan)
    for k in range(6, C.shape[1]):
        a = max(0, k - n)
        hh[:, k] = H[:, a:k].max(1)
        ll[:, k] = L[:, a:k].min(1)
    ev = np.where(C > hh, 1, np.where(C < ll, -1, 0)).astype("int8")
    ev[:, :6] = 0
    ev[:, LAST_SIG + 1:] = 0
    return dict(pos=ffill_nonzero(ev))


def vwap_cross(c, cap=3):
    C, vw = c["C"], c["vwap"]
    D, K, N = C.shape
    up = (C > vw) & (shift(C, 1) <= shift(vw, 1))
    dn = (C < vw) & (shift(C, 1) >= shift(vw, 1))
    pos = np.zeros((D, K, N), "int8")
    cur = np.zeros((D, N), "int8")
    nl = np.zeros((D, N), "int8")
    ns = np.zeros((D, N), "int8")
    for k in range(3, K):
        u, d = up[:, k], dn[:, k]
        newl = u & (nl < cap) & (k <= LAST_SIG)
        news = d & (ns < cap) & (k <= LAST_SIG)
        flat = (u & (cur < 0)) | (d & (cur > 0))
        cur = np.where(newl, 1, np.where(news, -1, np.where(flat, 0, cur))).astype("int8")
        nl += newl
        ns += news
        pos[:, k] = cur
    return dict(pos=pos)


def inside15(c):
    H, L, C, vw = c["H"], c["L"], c["C"], c["vwap"]
    D, K, N = C.shape
    H15 = H.reshape(D, 25, 3, N).max(2)
    L15 = L.reshape(D, 25, 3, N).min(2)
    ins = np.zeros((D, 25, N), bool)
    ins[:, 1:] = (H15[:, 1:] <= H15[:, :-1]) & (L15[:, 1:] >= L15[:, :-1])
    lv = {k: np.full((D, K, N), np.nan, "float32") for k in ("mh", "ml", "ih", "il")}
    for b in range(1, 25):
        k0 = 3 * b + 3
        if k0 >= K:
            break
        m = ins[:, b][:, None, :]
        for key, src in (("mh", H15[:, b - 1]), ("ml", L15[:, b - 1]), ("ih", H15[:, b]), ("il", L15[:, b])):
            lv[key][:, k0:] = np.where(m, src[:, None, :], lv[key][:, k0:])
    sig, side = sig_first((C > lv["mh"]) & (C > vw), (C < lv["ml"]) & (C < vw), 6)
    stop = np.where(side > 0, take(lv["il"], sig), take(lv["ih"], sig))
    return spec(c, sig, side, stop=stop, rr=2.0)


def pivot_break(c):
    C, P, R1, S1, R2, S2 = c["C"], c["P"], c["R1"], c["S1"], c["R2"], c["S2"]
    sig, side = sig_first(C > R1[:, None], C < S1[:, None], 0)
    return spec(c, sig, side, stop=P, tgt=np.where(side > 0, R2, S2))


def pivot_fade(c):
    O, H, L, C, P, R1, S1, R2, S2 = c["O"], c["H"], c["L"], c["C"], c["P"], c["R1"], c["S1"], c["R2"], c["S2"]
    o0 = O[:, 0]
    short = (H >= R1[:, None]) & (C < R1[:, None]) & (o0 < R1)[:, None]
    long = (L <= S1[:, None]) & (C > S1[:, None]) & (o0 > S1)[:, None]
    sig, side = sig_first(long, short, 0)
    return spec(c, sig, side, stop=np.where(side > 0, S2, R2), tgt=P)


def pivot_bias(c):
    C, P = c["C"], c["P"]
    sig = np.where(np.isfinite(P), 0, -1)
    side = np.where(C[:, 0] > P, 1, -1).astype("int8")
    return spec(c, sig, side, astop=0.5, atgt=0.75)


def range_fade(c):
    O, H, L, C, A, a = c["O"], c["H"], c["L"], c["C"], c["A"], c["adx"]
    fh, fl = H[:, :12].max(1), L[:, :12].min(1)
    rg = fh - fl
    day = (rg < 0.6 * A * O[:, 0]) & (a[:, 11] < 20)
    short = day[:, None] & (H >= fh[:, None]) & (C < fh[:, None])
    long = day[:, None] & (L <= fl[:, None]) & (C > fl[:, None])
    sig, side = sig_first(long, short, 12)
    stop = np.where(side > 0, fl - 0.25 * rg, fh + 0.25 * rg)
    return spec(c, sig, side, stop=stop, tgt=(fh + fl) / 2, xl=a > 25, xs=a > 25)


def vwap_rev(c):
    C, vw, A = c["C"], c["vwap"], c["A"]
    sig, side = sig_first(C <= vw * (1 - 0.5 * A[:, None]), C >= vw * (1 + 0.5 * A[:, None]), 6)
    return spec(c, sig, side, astop=0.3, tgt=take(vw, sig))


def trend_day(c):
    O, H, L, C, A = c["O"], c["H"], c["L"], c["C"], c["A"]
    ro = C[:, 11] / O[:, 0] - 1
    hi, lo = H[:, :12].max(1), L[:, :12].min(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rp = (C[:, 11] - lo) / (hi - lo)
    long = (ro > 0.4 * A) & (rp >= 0.8)
    short = (ro < -0.4 * A) & (rp <= 0.2)
    sig = np.where(long | short, 11, -1)
    side = np.where(long, 1, -1).astype("int8")
    sp = spec(c, sig, side, astop=0.3)
    sp.update(trail=0.3 * A * sp["E"], act=np.zeros_like(A))
    return sp


def knn(c, k=25, hist=60):
    O, C, A, gap = c["O"], c["C"], c["A"], c["gap"]
    D, _, N = C.shape
    with np.errstate(invalid="ignore", divide="ignore"):
        X = np.concatenate([(gap / A)[:, None, :], (C[:, :12] / O[:, :1] - 1) / A[:, None, :]], axis=1)
        y = (C[:, 71] / O[:, 12] - 1) / A
    pred = np.full((D, N), np.nan, "float32")
    past = np.tril(np.ones((D, D), bool), -1)
    for j in range(N):
        x = X[:, :, j].astype("float64")
        vx = np.isfinite(x).all(1)
        vy = vx & np.isfinite(y[:, j])
        xx = np.where(vx[:, None], x, 0.0)
        sq = (xx ** 2).sum(1)
        dist = sq[:, None] + sq[None, :] - 2 * xx @ xx.T
        ok = past & vy[None, :]
        dist = np.where(ok, dist, np.inf)
        cnt = ok.sum(1)
        rows = np.where(vx & (cnt >= hist))[0]
        if len(rows) == 0:
            continue
        nb = np.argpartition(dist[rows], k, axis=1)[:, :k]
        pred[rows, j] = y[:, j][nb].mean(1)
    sig = np.where(np.isfinite(pred) & (pred != 0), 11, -1)
    side = np.where(pred > 0, 1, -1).astype("int8")
    return spec(c, sig, side, key=np.abs(np.nan_to_num(pred)))


ARCHS = [
    ("orb15", orb15, "trend", True),
    ("orb5_inplay", orb5_inplay, "trend", False),
    ("open_scalp", open_scalp, "trend", True),
    ("anchor_break", anchor_break, "trend", True),
    ("anchor_fade", anchor_fade, "fade", True),
    ("st_ema", st_ema, "trend", True),
    ("adx_pull", adx_pull, "trend", True),
    ("dprs", dprs, "trend", True),
    ("swing_break", swing_break, "trend", True),
    ("donchian_sar", donchian_sar, "trend", True),
    ("vwap_cross", vwap_cross, "trend", True),
    ("inside15", inside15, "trend", False),
    ("pivot_break", pivot_break, "trend", True),
    ("pivot_fade", pivot_fade, "fade", True),
    ("pivot_bias", pivot_bias, "trend", True),
    ("range_fade", range_fade, "fade", True),
    ("vwap_rev", vwap_rev, "fade", True),
    ("knn", knn, "none", False),
    ("trend_day", trend_day, "trend", True),
]
