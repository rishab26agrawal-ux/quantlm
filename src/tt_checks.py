import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from tt_meta import load_cands, agreement, labels, FEATS, PARAMS, TEST_YEARS
from tt_sim import evaluate, account, fixed_cost
from tt_run import OUT
from tt_data import load


def fit(tr, seed):
    m = lgb.LGBMRanker(**dict(PARAMS, seed=seed))
    m.fit(tr[FEATS], tr.lab, group=tr.groupby("q", sort=False).size().values, categorical_feature=["arch_id"])
    return m


def rolling_thr(sc, look=20, q=0.99):
    by = sc.groupby("d").score.apply(np.array)
    ds = list(by.index)
    thr = {}
    for i, d in enumerate(ds):
        if i >= look:
            thr[d] = np.quantile(np.concatenate([by[x] for x in ds[i - look:i]]), q)
    return pd.Series(thr)


def forward(c, yr, seed):
    out = []
    for y in TEST_YEARS:
        m = fit(c[yr < y], seed)
        prev = sorted(set(c.d.values[yr < y]))[-20:]
        pool = c[(yr == y) | c.d.isin(prev)].copy()
        pool["score"] = m.predict(pool[FEATS])
        thr = rolling_thr(pool[["d", "score"]])
        t = pool[yr[pool.index] == y].copy()
        t["thr"] = t.d.map(thr)
        out.append(t[t.score >= t.thr])
    return pd.concat(out)


def backward(c, yr, seed):
    m = fit(c[np.isin(yr, TEST_YEARS)], seed)
    t = c[yr == 2022].copy()
    t["score"] = m.predict(t[FEATS])
    t["thr"] = t.d.map(rolling_thr(t[["d", "score"]]))
    return t[t.score >= t.thr]


def acc_years(sel, days, years):
    s = sel.copy()
    s["key"] = s.score
    r = evaluate(s, days, years=years)
    return {str(y): round(r.get(f"acc_{y}", 0.0), 1) for y in years} | {"t": round(r.get("acc_t", 0.0), 2)}


def main():
    days = pd.DatetimeIndex(pd.read_csv(os.path.join(OUT, "days.csv")).iloc[:, 0])
    c = labels(agreement(load_cands()))
    yr = days.year.values[c.d.values]
    rows = []
    base = forward(c, yr, 0)
    rows.append(dict(check="seed 0 (the tested model)", **acc_years(base, days, TEST_YEARS)))
    for s in (1, 2):
        rows.append(dict(check=f"seed {s}", **acc_years(forward(c, yr, s), days, TEST_YEARS)))
        print(rows[-1], flush=True)
    for s in (0, 1, 2):
        rows.append(dict(check=f"2022 scored by a model trained on 2023-2025, seed {s}", **acc_years(backward(c, yr, s), days, [2022])))
        print(rows[-1], flush=True)
    fx = fixed_cost(base.orders.values)
    slip = base.cost.values - fx
    for mult in (2, 3):
        b = base.copy()
        b["net"] = (b.gross - (fx + mult * slip)).astype("float32")
        rows.append(dict(check=f"slippage x{mult}", **acc_years(b, days, TEST_YEARS)))
    data = load()
    H, L = data["A"]["high"], data["A"]["low"]
    e = base.e.values.astype(int)
    locked = (H[base.d.values, e, base.n.values] == L[base.d.values, e, base.n.values])
    sig_locked = (H[base.d.values, base.sig.values.astype(int), base.n.values] == L[base.d.values, base.sig.values.astype(int), base.n.values])
    b = base[~(locked | sig_locked)]
    rows.append(dict(check=f"drop entries on locked bars ({int((locked | sig_locked).sum())} of {len(base)} candidates)", **acc_years(b, days, TEST_YEARS)))
    s = base.copy()
    s["key"] = s.score
    acc = s.iloc[account(s)]
    top = acc.sort_values("net", ascending=False).index[:30]
    a2 = acc.drop(index=top)
    yy = days.year.values[a2.d.values]
    rows.append(dict(check="without the best 30 account trades", **{str(y): round(a2.net[yy == y].sum() * 100, 1) for y in TEST_YEARS}))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "meta_checks.csv"), index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
