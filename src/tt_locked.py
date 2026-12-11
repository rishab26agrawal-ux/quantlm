import os
import sys
import glob
from datetime import datetime
import numpy as np
import pandas as pd
import lightgbm as lgb
from tt_data import load, market, LOCK_END
from tt_run import OUT, CHUNK, build_inst, ctx, run_single, run_pos, rows_single, feats, costs, market_feats, cat
from tt_sim import take, evaluate, account, fixed_cost
from tt_arch import ARCHS
from tt_meta import agreement, labels, FEATS, PARAMS

LOCK_DIR = os.path.join(OUT, "locked")
MARKER = os.path.join(OUT, "LOCKED_TEST_DONE")


def native(name, fn, inst, mk, days, out_dir):
    N = inst["A"]["close"].shape[2]
    parts = []
    for a in range(0, N, CHUNK):
        c = ctx(inst, slice(a, min(N, a + CHUNK)))
        c["off"] = a
        sp = fn(c)
        if "pos" in sp:
            r, info = run_pos(c, sp, "native", a)
            r["relvol_sig"] = r["key"].copy()
            if len(r["d"]):
                ds, ns, sig, side = info
                parts.append({**r, **feats(c, ds, ns, np.maximum(sig, 0), side.astype("float32"), c["O"][ds, sig + 1, ns], None, None)})
            continue
        key = sp["key"] if "key" in sp else take(c["relvol"], sp["sig"])
        rv = take(c["relvol"], sp["sig"])
        res, orders, side = run_single(c, sp, "native")
        xm = res[4] if len(res) == 5 else None
        r, (d, n) = rows_single(c, sp, res[:4], a, key, orders, xm, side)
        r["relvol_sig"] = rv[d, n].astype("float32")
        if len(d):
            f = feats(c, d, n, sp["sig"][d, n], sp["side"][d, n].astype("float32"), sp["E"][d, n],
                      None if sp["stop"] is None else sp["stop"][d, n], None if sp["tgt"] is None else sp["tgt"][d, n])
            parts.append({**r, **f})
    fd = market_feats(costs(cat(parts), inst["st"]["adv"]), mk, days)
    fd["arch"] = name
    fd.to_parquet(os.path.join(out_dir, f"{name}.parquet"), index=False)


def generate():
    store = os.path.join(LOCK_DIR, "cands")
    os.makedirs(store, exist_ok=True)
    data = load(LOCK_END)
    days = data["days"]
    mk = market(data)
    inst = build_inst(data["A"], data["st"], data["univ"], data["inplay"])
    C, vw, u = data["A"]["close"], inst["ind"]["vwap"], data["univ"]
    mk["breadth"] = ((C > vw) & u[:, None, :]).sum(2) / np.maximum(u.sum(1), 1)[:, None]
    for name, fn, family, _ in ARCHS:
        native(name, fn, inst, mk, days, store)
        print(name, flush=True)
    pd.Series(days).to_csv(os.path.join(LOCK_DIR, "days.csv"), index=False)
    return days, data["A"]["high"], data["A"]["low"]


def verify(days):
    vdays = pd.DatetimeIndex(pd.read_csv(os.path.join(OUT, "days.csv")).iloc[:, 0])
    if not (days[:len(vdays)] == vdays).all():
        return ["calendars differ"]
    bad = []
    for f in sorted(glob.glob(os.path.join(OUT, "cands", "*.parquet"))):
        nm = os.path.basename(f)
        a = pd.read_parquet(f, columns=["d", "gross", "net"])
        b = pd.read_parquet(os.path.join(LOCK_DIR, "cands", nm), columns=["d", "gross", "net"])
        b = b[b.d < len(vdays)]
        if len(a) != len(b) or abs(a.gross.sum() - b.gross.sum()) > 1e-3 or abs(a.net.sum() - b.net.sum()) > 1e-3:
            bad.append(f"{nm}: {len(a)} vs {len(b)}")
    return bad


def main():
    if os.path.exists(MARKER):
        sys.exit("The locked 2026 test has already been run once; refusing to run again. See " + MARKER)
    days, H, L = generate()
    bad = verify(days)
    if bad:
        sys.exit("2022-2025 signals do not reproduce; locked test not scored: " + "; ".join(bad))
    print("2022-2025 signals reproduce exactly", flush=True)
    fs = sorted(glob.glob(os.path.join(LOCK_DIR, "cands", "*.parquet")))
    c = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    c["arch_id"] = pd.Categorical(c.arch).codes.astype("int16")
    c = labels(agreement(c))
    yr = days.year.values[c.d.values]
    tr = c[yr <= 2025]
    m = lgb.LGBMRanker(**PARAMS)
    m.fit(tr[FEATS], tr.lab, group=tr.groupby("q", sort=False).size().values, categorical_feature=["arch_id"])
    prev = sorted(set(c.d.values[yr <= 2025]))[-20:]
    pool = c[(yr == 2026) | c.d.isin(prev)].copy()
    pool["score"] = m.predict(pool[FEATS])
    by = pool.groupby("d").score.apply(np.array)
    ds = list(by.index)
    thr = pd.Series({d: np.quantile(np.concatenate([by[x] for x in ds[i - 20:i]]), 0.99) for i, d in enumerate(ds) if i >= 20})
    t = pool[days.year.values[pool.d.values] == 2026].copy()
    t["thr"] = t.d.map(thr)
    sel = t[t.score >= t.thr].copy()
    sel["key"] = sel.score
    r = evaluate(sel, days, years=[2026])
    acc = sel.iloc[account(sel)].copy()
    fx = fixed_cost(sel.orders.values)
    s2 = sel.copy()
    s2["net"] = (s2.gross - (fx + 2 * (s2.cost.values - fx))).astype("float32")
    r2 = evaluate(s2, days, years=[2026])
    mon = acc.groupby(days[acc.d.values].to_period("M")).net.sum() * 100
    top10 = acc.net.sort_values(ascending=False).head(10).sum() / acc.net.sum() * 100 if acc.net.sum() != 0 else np.nan
    locked_entries = int((H[acc.d.values, acc.e.values.astype(int), acc.n.values] == L[acc.d.values, acc.e.values.astype(int), acc.n.values]).sum())
    out = dict(pnl_pct_2026=r.get("acc_2026", 0.0), trades=r.get("n_2026", 0), net_bps=r.get("bps_2026", np.nan),
               gross_bps=acc.gross.mean() * 1e4 if len(acc) else np.nan, win_pct=(acc.net > 0).mean() * 100 if len(acc) else np.nan,
               t_stat=r.get("acc_t", 0.0), pnl_pct_double_slippage=r2.get("acc_2026", 0.0), months_positive=int((mon > 0).sum()),
               months=len(mon), short_share=(acc.side < 0).mean() * 100 if len(acc) else np.nan,
               top10_share_pct=top10, locked_entries=locked_entries, days=int((days.year == 2026).sum()))
    res = pd.DataFrame([out])
    res.to_csv(os.path.join(OUT, "locked_result.csv"), index=False)
    mon.to_csv(os.path.join(OUT, "locked_months.csv"))
    acc.to_parquet(os.path.join(OUT, "locked_trades.parquet"), index=False)
    by_arch = acc.groupby("arch").agg(n=("net", "size"), net_bps=("net", lambda x: x.mean() * 1e4))
    with open(MARKER, "w") as f:
        f.write(f"run {datetime.now():%Y-%m-%d %H:%M:%S}: " + ", ".join(f"{k}={v}" for k, v in out.items()) + "\n")
    pd.set_option("display.width", 250)
    print(res.round(2).T.to_string())
    print(mon.round(1).to_string())
    print(by_arch.round(1).to_string())
    return out


if __name__ == "__main__":
    main()
