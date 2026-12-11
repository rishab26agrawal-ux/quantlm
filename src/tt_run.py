import os
import sys
import time
import numpy as np
import pandas as pd
from tt_data import load, market, indicators, swings, BARS, EXIT_BAR, VAL_END, ROOT
from tt_sim import simulate, positions, fixed_cost, tier, evaluate, passes, take
from tt_arch import ARCHS

OUT = os.path.join(ROOT, "runs", "intraday", "tt")
CHUNK = 40
SEEDS = [1, 2, 3, 4, 5]
WINDOWS = {"w0920": (1, 8), "w1000": (9, 20), "w1100": (21, 32), "w1200": (33, 44), "w1300": (45, 57)}
EXITS = ["native", "x1", "x2", "x3"]
DAILY = ["atr", "gap", "P", "R1", "S1", "R2", "S2", "ret1", "ret5", "ret20", "adv", "rv0"]
INDK = ["ema20", "ema50", "st", "stp", "adx", "pdi", "mdi", "vwap", "relvol"]


def prev_st(st):
    D, K, N = st.shape
    f = st.reshape(-1, N)
    return np.vstack([f[:1], f[:-1]]).reshape(D, K, N)


def build_inst(A, st, univ, inplay):
    ind = indicators(A["open"], A["high"], A["low"], A["close"], A["volume"])
    ind["stp"] = prev_st(ind["st"])
    sh, sl = swings(A["high"], A["low"])
    return dict(A=A, ind=ind, sw=(sh, sl), st=st, univ=univ, inplay=inplay)


def ctx(inst, j):
    A, ind, st = inst["A"], inst["ind"], inst["st"]
    c = {k: np.ascontiguousarray(A[f][:, :, j]) for k, f in zip("OHLCV", ["open", "high", "low", "close", "volume"])}
    for k in INDK:
        c[k] = np.ascontiguousarray(ind[k][:, :, j])
    c["sh"], c["sl"] = (np.ascontiguousarray(x[:, :, j]) for x in inst["sw"])
    for k in DAILY:
        c[k] = st[k][:, j].astype("float32")
    c["A"] = c["atr"]
    c["univ"] = inst["univ"][:, j]
    c["inplay"] = inst["inplay"][:, j]
    c["hi"] = np.fmax.accumulate(c["H"], axis=1)
    c["lo"] = np.fmin.accumulate(c["L"], axis=1)
    return c


def feats(c, d, n, k, s, E, stop, tgt):
    g = lambda X: X[d, k, n]
    gd = lambda X: X[d, n]
    C, O = c["C"], c["O"]
    A = gd(c["A"])
    Ck, O0 = g(C), O[d, 0, n]
    C3 = np.where(k >= 3, C[d, np.maximum(k - 3, 0), n], O0)
    hi, lo = g(c["hi"]), g(c["lo"])
    with np.errstate(invalid="ignore", divide="ignore"):
        f = dict(ro_s=s * (Ck / O0 - 1) / A, gap_s=s * gd(c["gap"]) / A, r3_s=s * (Ck / C3 - 1) / A,
                 vw_s=s * (Ck / g(c["vwap"]) - 1) / A, rp_s=s * ((Ck - lo) / (hi - lo) - 0.5),
                 piv_s=s * (Ck - gd(c["P"])) / (gd(c["R1"]) - gd(c["S1"])), ret1_s=s * gd(c["ret1"]) / A,
                 ret5_s=s * gd(c["ret5"]) / A, ret20_s=s * gd(c["ret20"]) / A, relvol=g(c["relvol"]), atr=A,
                 ladv=np.log(gd(c["adv"])), adx=g(c["adx"]), di_s=s * (g(c["pdi"]) - g(c["mdi"])),
                 st_s=s * g(c["st"]).astype("float32"), ema_s=s * np.sign(g(c["ema20"]) - g(c["ema50"])),
                 risk_A=np.abs(E - stop) / (A * E) if stop is not None else np.full(len(d), np.nan),
                 tgt_A=np.abs(tgt - E) / (A * E) if tgt is not None else np.full(len(d), np.nan))
    out = {k: np.asarray(v, dtype="float32") for k, v in f.items()}
    return {k: np.where(np.isfinite(v), v, np.nan).astype("float32") for k, v in out.items()}


def rows_single(c, sp, res, off, key, orders=2, xmult=None, side=None):
    ok, gross, bar, reason = res
    m = ok & c["univ"] & (sp["e"] >= 0)
    d, n = np.nonzero(m)
    sd = sp["side"] if side is None else side
    xm = np.where(reason == 1, 2.0, 1.0) if xmult is None else xmult
    return dict(d=d.astype("int16"), n=(n + off).astype("int16"), sig=sp["sig"][d, n].astype("int8"), e=sp["e"][d, n].astype("int8"),
                x=bar[d, n].astype("int8"), side=sd[d, n].astype("int8"), gross=gross[d, n], reason=reason[d, n].astype("int8"),
                xmult=xm[d, n].astype("float32"), orders=np.full(len(d), orders, "int8"), key=key[d, n].astype("float32")), (d, n)


def run_single(c, sp, variant, seed=None):
    O, H, L, C = c["O"], c["H"], c["L"], c["C"]
    e, side, E, stop, tgt = sp["e"], sp["side"], sp["E"], sp["stop"], sp["tgt"]
    tx = sp.get("tx", EXIT_BAR)
    R = None if stop is None else np.abs(E - stop)
    kw = dict(dyn=sp.get("dyn"), xl=sp.get("xl"), xs=sp.get("xs"))
    if seed is not None:
        rs = np.random.default_rng(seed + 1000 * c["off"]).choice(np.array([-1, 1], "int8"), size=side.shape)
        st2 = None if R is None else E - rs * R
        if "legs" in sp:
            out = [simulate(O, H, L, C, e, rs, st2, E + rs * lg["rr"] * R, tx, be=lg["be"] * R if "be" in lg else None) for lg in sp["legs"]]
            return legs(out), 3, rs
        tg2 = None if tgt is None else E + rs * np.abs(tgt - E)
        return simulate(O, H, L, C, e, rs, st2, tg2, tx), 2, rs
    if variant == "native":
        if "legs" in sp:
            out = [simulate(O, H, L, C, e, side, stop, E + side * lg["rr"] * R, tx, be=lg["be"] * R if "be" in lg else None) for lg in sp["legs"]]
            return legs(out), 3, side
        return simulate(O, H, L, C, e, side, stop, tgt, tx, be=None, trail=sp.get("trail"), act=sp.get("act"), **kw), 2, side
    if variant == "x1":
        return simulate(O, H, L, C, e, side, None, None, EXIT_BAR), 2, side
    if R is None:
        return None, 2, side
    if "legs" in sp:
        tgt = E + side * 2.5 * R
    if variant == "x2":
        return simulate(O, H, L, C, e, side, stop, tgt, tx, be=R, trail=sp.get("trail"), act=sp.get("act"), **kw), 2, side
    return simulate(O, H, L, C, e, side, stop, None, tx, trail=R, act=R, **kw), 2, side


def legs(out):
    ok = out[0][0] & out[1][0]
    gross = (out[0][1] + out[1][1]) / 2
    bar = np.maximum(out[0][2], out[1][2])
    reason = np.where(out[1][3] == 1, 1, out[1][3])
    xmult = (np.where(out[0][3] == 1, 2.0, 1.0) + np.where(out[1][3] == 1, 2.0, 1.0)) / 2
    return ok, gross, bar, reason, xmult


def run_pos(c, sp, variant, off, seed=None):
    ds, ns, ks, xb, side, gross, reason = positions(c["O"], c["C"], sp["pos"])
    keep = c["univ"][ds, ns]
    ds, ns, ks, xb, side, gross, reason = (a[keep] for a in (ds, ns, ks, xb, side, gross, reason))
    sig = (ks - 1).astype("int8")
    key = c["relvol"][ds, np.maximum(sig, 0), ns]
    if variant == "x1":
        first = np.r_[True, (ds[1:] != ds[:-1]) | (ns[1:] != ns[:-1])]
        D, N = c["univ"].shape
        e = np.full((D, N), -1)
        sd = np.ones((D, N), "int8")
        e[ds[first], ns[first]] = ks[first]
        sd[ds[first], ns[first]] = side[first]
        sp1 = dict(e=e, side=sd, sig=np.where(e >= 0, e - 1, -1))
        res = simulate(c["O"], c["H"], c["L"], c["C"], e, sd, None, None, EXIT_BAR)
        k1 = np.zeros((D, N), "float32")
        k1[ds[first], ns[first]] = key[first]
        return rows_single(c, sp1, res, off, k1)[0], None
    if seed is not None:
        rs = np.random.default_rng(seed + 1000 * c["off"]).choice(np.array([-1, 1], "int8"), size=len(ds))
        side, gross = side * rs, gross * rs
    r = dict(d=ds.astype("int16"), n=(ns + off).astype("int16"), sig=sig, e=ks.astype("int8"), x=xb.astype("int8"),
             side=side.astype("int8"), gross=gross.astype("float32"), reason=reason.astype("int8"),
             xmult=np.ones(len(ds), "float32"), orders=np.full(len(ds), 2, "int8"), key=key.astype("float32"))
    return r, (ds, ns, sig, side)


def cat(parts):
    if not parts:
        return pd.DataFrame()
    return pd.DataFrame({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})


def costs(df, adv):
    if len(df) == 0:
        return df
    sl = tier(adv[df.d.values, df.n.values]) if adv is not None else np.full(len(df), 2e-4)
    df["cost"] = (fixed_cost(df.orders.values) + sl * (1 + df.xmult.values)).astype("float32")
    df["net"] = (df.gross - df.cost).astype("float32")
    return df


def gates(df, mk, family, stock):
    d, k, s = df.d.values, np.maximum(df.sig.values, 1), df.side.values
    adx = mk["adx"][d, k]
    trend = (adx > 25) & (adx > mk["adx"][d, k - 1]) & (s * (mk["pdi"][d, k] - mk["mdi"][d, k]) > 0)
    rng = adx < 20
    g = {"g_event": ~mk["event"][d], "g_gap": ~mk["big_gap"][d], "g_vix": ~mk["vix_hi"][d]}
    if family == "trend":
        g["g_market"] = trend
    elif family == "fade":
        g["g_market"] = rng
    if stock:
        g["g_relvol"] = df.relvol_sig.values >= 1.5
    allm = np.ones(len(df), bool)
    for v in g.values():
        allm &= v
    g["g_all"] = allm
    return g


def subsets(df, mk, family, stock):
    out = {}
    for w, (a, b) in WINDOWS.items():
        out[w] = df[(df.e >= a) & (df.e <= b)]
    for gname, m in gates(df, mk, family, stock).items():
        out[gname] = df[m]
    return out


def market_feats(cands, mk, days):
    d, k = cands.d.values, np.maximum(cands.sig.values, 1)
    s = cands.side.values.astype("float32")
    with np.errstate(invalid="ignore", divide="ignore"):
        cands["nro_s"] = s * mk["ret_open"][d, k] / mk["atr"][d]
        cands["nadx"] = mk["adx"][d, k]
        cands["ndi_s"] = s * (mk["pdi"][d, k] - mk["mdi"][d, k])
        cands["ngap_s"] = s * mk["gap"][d] / mk["atr"][d]
        cands["vix_prev"] = mk["vix_prev"][d]
        cands["vix_chg"] = mk["vix_chg"][d, k]
        cands["breadth_s"] = s * (mk["breadth"][d, k] - 0.5)
        cands["dow"] = days.day_of_week.values[d]
        cands["event"] = mk["event"][d].astype("int8")
    for col in cands.columns:
        if cands[col].dtype == "float64":
            cands[col] = cands[col].astype("float32")
    return cands


def run_arch(name, fn, family, inst, mk, days, stock, store):
    D, K, N = inst["A"]["close"].shape
    nat = None
    var = {v: [] for v in EXITS}
    plac = {s: [] for s in SEEDS}
    fparts = []
    for a in range(0, N, CHUNK):
        j = slice(a, min(N, a + CHUNK))
        c = ctx(inst, j)
        c["off"] = a
        sp = fn(c)
        if "pos" in sp:
            r, info = run_pos(c, sp, "native", a)
            r["relvol_sig"] = r["key"].copy()
            var["native"].append(r)
            if stock and len(r["d"]):
                ds, ns, sig, side = info
                f = feats(c, ds, ns, np.maximum(sig, 0), side.astype("float32"), c["O"][ds, sig + 1, ns], None, None)
                fparts.append({**r, **f})
            r1, _ = run_pos(c, sp, "x1", a)
            r1["relvol_sig"] = r1["key"].copy()
            var["x1"].append(r1)
            for s in SEEDS:
                rp, _ = run_pos(c, sp, "native", a, seed=s)
                rp["relvol_sig"] = rp["key"].copy()
                plac[s].append(rp)
            continue
        key = sp["key"] if "key" in sp else take(c["relvol"], sp["sig"])
        rv = take(c["relvol"], sp["sig"])
        for v in EXITS:
            res, orders, side = run_single(c, sp, v)
            if res is None:
                continue
            xm = res[4] if len(res) == 5 else None
            r, (d, n) = rows_single(c, sp, res[:4], a, key, orders, xm, side)
            r["relvol_sig"] = rv[d, n].astype("float32")
            var[v].append(r)
            if v == "native" and stock and len(d):
                f = feats(c, d, n, sp["sig"][d, n], sp["side"][d, n].astype("float32"), sp["E"][d, n],
                          None if sp["stop"] is None else sp["stop"][d, n], None if sp["tgt"] is None else sp["tgt"][d, n])
                fparts.append({**r, **f})
        for s in SEEDS:
            res, orders, rs = run_single(c, sp, "native", seed=s)
            xm = res[4] if len(res) == 5 else None
            r, (d, n) = rows_single(c, sp, res[:4], a, key, orders, xm, rs)
            r["relvol_sig"] = rv[d, n].astype("float32")
            plac[s].append(r)
    adv = inst["st"]["adv"] if stock else None
    rows, prow = [], []
    base = dict(arch=name, inst="stock" if stock else "niftybees", family=family)
    for v in EXITS:
        df = costs(cat(var[v]), adv)
        if len(df) == 0:
            continue
        r = evaluate(df, days)
        rows.append({**base, "variant": v, **r, **dict(zip(["p1", "p2"], passes(r)))})
        if v == "native":
            for sname, sub in subsets(df, mk, family, stock).items():
                r = evaluate(sub, days)
                rows.append({**base, "variant": sname, **r, **dict(zip(["p1", "p2"], passes(r)))})
    for s in SEEDS:
        df = costs(cat(plac[s]), adv)
        if len(df) == 0:
            continue
        for sname, sub in [("native", df)] + list(subsets(df, mk, family, stock).items()):
            r = evaluate(sub, days)
            p1, p2 = passes(r)
            prow.append({**base, "variant": sname, "seed": s, "p1": p1, "p2": p2, "acc_t": r.get("acc_t", 0),
                         **{f"acc_{y}": r.get(f"acc_{y}", 0) for y in (2022, 2023, 2024, 2025)}})
    if stock and fparts:
        fd = market_feats(costs(cat(fparts), adv), mk, days)
        fd["arch"] = name
        fd.to_parquet(os.path.join(store, f"{name}.parquet"), index=False)
    return rows, prow


def main(quick=False, end=VAL_END):
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    data = load(end)
    days = data["days"]
    A = data["A"]
    if quick:
        keep = slice(0, 80)
        A = {k: np.ascontiguousarray(v[:, :, keep]) for k, v in A.items()}
        data["st"] = {k: v[:, keep] for k, v in data["st"].items()}
        data["univ"], data["inplay"] = data["univ"][:, keep], data["inplay"][:, keep]
        data["names"] = data["names"][:80]
    print(f"loaded {len(days)} days, {len(data['names'])} stocks, {time.time() - t0:.0f}s", flush=True)
    mk = market(data)
    stock = build_inst(A, data["st"], data["univ"], data["inplay"])
    C, vw, u = A["close"], stock["ind"]["vwap"], data["univ"]
    mk["breadth"] = ((C > vw) & u[:, None, :]).sum(2) / np.maximum(u.sum(1), 1)[:, None]
    ea = data["mk"]["ETF_NIFTYBEES"]
    est = ea["st"]
    eu = np.isfinite(est["atr"]) & np.isfinite(est["P"])
    etf = build_inst({f: ea[f] for f in ["open", "high", "low", "close", "volume"]}, est, eu, np.zeros_like(eu))
    print(f"indicators ready {time.time() - t0:.0f}s", flush=True)
    rows, prow = [], []
    store = os.path.join(OUT, "cands_quick" if quick else "cands")
    os.makedirs(store, exist_ok=True)
    archs = ARCHS if not quick else [a for a in ARCHS if a[0] in ("orb15", "dprs", "vwap_cross", "knn", "swing_break")]
    for name, fn, family, on_etf in archs:
        r, p = run_arch(name, fn, family, stock, mk, days, True, store)
        rows += r
        prow += p
        if on_etf:
            r, p = run_arch(name, fn, family, etf, mk, days, False, store)
            rows += r
            prow += p
        print(f"{name} done {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(rows)
    pl = pd.DataFrame(prow)
    tag = "_quick" if quick else ""
    res.to_csv(os.path.join(OUT, f"results{tag}.csv"), index=False)
    pl.to_csv(os.path.join(OUT, f"placebo{tag}.csv"), index=False)
    pd.Series(data["names"]).to_csv(os.path.join(OUT, f"names{tag}.csv"), index=False)
    pd.Series(days).to_csv(os.path.join(OUT, f"days{tag}.csv"), index=False)
    print(f"finished {time.time() - t0:.0f}s; {len(res)} variants, {int(res.p1.sum())} pass 2023-25, {int(res.p2.sum())} pass full rule; "
          f"placebo {int(pl.p1.sum())}/{len(pl)} and {int(pl.p2.sum())}/{len(pl)}", flush=True)
    return res, pl


if __name__ == "__main__":
    main(quick=len(sys.argv) > 1 and sys.argv[1] == "--quick")
