import glob
import os
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from tt_sim import evaluate, passes, account, tstat
from tt_run import OUT

FEATS = ["arch_id", "side", "sig", "risk_A", "tgt_A", "ro_s", "gap_s", "r3_s", "vw_s", "rp_s", "piv_s", "ret1_s", "ret5_s", "ret20_s",
         "relvol", "atr", "ladv", "adx", "di_s", "st_s", "ema_s", "nro_s", "nadx", "ndi_s", "ngap_s", "vix_prev", "vix_chg",
         "breadth_s", "dow", "event", "agree", "disagree"]
PARAMS = dict(objective="lambdarank", num_leaves=15, min_data_in_leaf=200, learning_rate=0.05, n_estimators=300,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0)
TEST_YEARS = [2023, 2024, 2025]


def load_cands(tag=""):
    fs = sorted(glob.glob(os.path.join(OUT, "cands" + tag, "*.parquet")))
    c = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    c["arch_id"] = pd.Categorical(c.arch).codes.astype("int16")
    return c


def agreement(c):
    c = c.sort_values(["sig", "d", "n"], kind="stable").reset_index(drop=True)
    c["same"] = c.groupby(["d", "n", "side", "arch"]).cumcount() + 1
    for s, name in ((1, "cum_p"), (-1, "cum_m")):
        t = c[c.side == s].groupby(["d", "n", "sig"]).size().rename("k").reset_index()
        t["cum"] = t.groupby(["d", "n"]).k.cumsum()
        t = t.sort_values("sig", kind="stable")
        m = pd.merge_asof(c[["sig", "d", "n"]].reset_index(), t[["sig", "d", "n", "cum"]], on="sig", by=["d", "n"])
        c[name] = m.set_index("index").cum.reindex(c.index).fillna(0).values
    own = np.where(c.side.values > 0, c.cum_p.values, c.cum_m.values)
    opp = np.where(c.side.values > 0, c.cum_m.values, c.cum_p.values)
    c["agree"] = (own - c.same.values).astype("float32")
    c["disagree"] = opp.astype("float32")
    return c.drop(columns=["same", "cum_p", "cum_m"])


def labels(c):
    q = c.d.values.astype("int64") * 10 + c.sig.values // 12
    c = c.assign(q=q).sort_values(["q", "sig"], kind="stable").reset_index(drop=True)
    pct = c.groupby("q").net.rank(pct=True, method="first")
    c["lab"] = np.minimum((pct * 10).astype(int), 9)
    return c


def walk(c, days):
    yr = days.year.values[c.d.values]
    c["score"] = np.nan
    imp = {}
    for y in TEST_YEARS:
        tr = c[yr < y]
        te = yr == y
        grp = tr.groupby("q", sort=False).size().values
        m = lgb.LGBMRanker(**PARAMS)
        m.fit(tr[FEATS], tr.lab, group=grp, categorical_feature=["arch_id"])
        c.loc[te, "score"] = m.predict(c.loc[te, FEATS])
        last = sorted(set(c.d.values[yr < y]))[-20:]
        tail = c.d.isin(last)
        c.loc[tail & ~te, "score_tail_%d" % y] = m.predict(c.loc[tail & ~te, FEATS])
        imp[y] = pd.Series(m.booster_.feature_importance("gain"), index=FEATS)
    return c, pd.DataFrame(imp)


def thresholds(c, days, q=0.99, look=20):
    yr = days.year.values
    thr = {}
    for y in TEST_YEARS:
        ds = np.where(yr == y)[0]
        sc = c.loc[days.year.values[c.d.values] == y, ["d", "score"]]
        tail = c.loc[c["score_tail_%d" % y].notna(), ["d", "score_tail_%d" % y]].rename(columns={"score_tail_%d" % y: "score"})
        pool = pd.concat([tail, sc])
        by = pool.groupby("d").score.apply(np.array)
        order = list(by.index)
        for d in ds:
            prev = [x for x in order if x < d][-look:]
            if len(prev) < look:
                continue
            thr[d] = np.quantile(np.concatenate([by[x] for x in prev]), q)
    return pd.Series(thr)


def main(tag=""):
    days = pd.DatetimeIndex(pd.read_csv(os.path.join(OUT, f"days{tag}.csv")).iloc[:, 0])
    c = load_cands(tag)
    print("candidates", len(c), flush=True)
    c = agreement(c)
    c = labels(c)
    rows = []
    vote = c[c.agree >= 1]
    r = evaluate(vote, days)
    rows.append(dict(combo="agreement vote (rule)", **r, **dict(zip(["p1", "p2"], passes(r)))))
    c, imp = walk(c, days)
    thr = thresholds(c, days)
    c["thr"] = c.d.map(thr)
    yr = days.year.values[c.d.values]
    sel = c[(np.isin(yr, TEST_YEARS)) & (c.score >= c.thr)].copy()
    sel["key"] = sel.score
    r = evaluate(sel, days, years=TEST_YEARS)
    p1 = all(r.get(f"acc_{y}", 0) > 0 for y in TEST_YEARS)
    rows.append(dict(combo="LambdaRank meta-model, top 1% of recent scores", **r, p1=p1, p2=p1 and r.get("acc_t", 0) >= 2.5))
    diag = []
    for y in TEST_YEARS:
        t = c[yr == y]
        top = t[t.score >= t.thr]
        dec = t.groupby(pd.qcut(t.score.rank(method="first"), 10, labels=False)).net.mean() * 1e4
        diag.append(dict(year=y, all_bps=t.net.mean() * 1e4, top1pct_bps=top.net.mean() * 1e4, top1pct_n=len(top),
                         top_decile_bps=dec.iloc[-1], bottom_decile_bps=dec.iloc[0],
                         spearman=t[["score", "net"]].corr(method="spearman").iloc[0, 1]))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, f"combo{tag}.csv"), index=False)
    pd.DataFrame(diag).to_csv(os.path.join(OUT, f"meta_diag{tag}.csv"), index=False)
    imp.to_csv(os.path.join(OUT, f"meta_importance{tag}.csv"))
    sel[["d", "n", "arch", "sig", "e", "x", "side", "gross", "net", "score", "thr"]].to_parquet(os.path.join(OUT, f"meta_selected{tag}.parquet"), index=False)
    pd.set_option("display.width", 250)
    print(res.round(2).to_string())
    print(pd.DataFrame(diag).round(3).to_string())
    print((imp / imp.sum() * 100).round(1).sort_values(2025, ascending=False).to_string())
    return res


if __name__ == "__main__":
    main("_quick" if len(sys.argv) > 1 and sys.argv[1] == "--quick" else "")
