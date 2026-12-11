import os
import sys
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
import lightgbm as lgb
import baseline as B
import bt
from features import STOCK_FEATURES, MARKET_FEATURES, OUT as FEAT_DIR

FEATS = STOCK_FEATURES + MARKET_FEATURES
SLEEVES = [1, 5, 9, 13, 17]
VAL_START, VAL_END = "2010-01-01", "2018-12-31"
YEARS = list(range(2010, 2019))
TARGETS = {500: 15.9, 200: 9.1}

SETTINGS = {
    "ridge": ("ridge", dict(alpha=100.0)),
    "gbr_a": ("gbr", dict(max_leaf_nodes=15, min_samples_leaf=200, learning_rate=0.05, max_iter=200, l2_regularization=1.0)),
    "gbr_b": ("gbr", dict(max_leaf_nodes=15, min_samples_leaf=1000, learning_rate=0.05, max_iter=200, l2_regularization=10.0)),
    "gbr_c": ("gbr", dict(max_leaf_nodes=15, min_samples_leaf=200, learning_rate=0.05, max_iter=100, l2_regularization=1.0)),
    "rank_a": ("rank", dict(num_leaves=15, min_child_samples=200, learning_rate=0.05, n_estimators=200, reg_lambda=1.0)),
    "rank_b": ("rank", dict(num_leaves=15, min_child_samples=1000, learning_rate=0.05, n_estimators=200, reg_lambda=10.0)),
    "rank_c": ("rank", dict(num_leaves=15, min_child_samples=200, learning_rate=0.05, n_estimators=100, reg_lambda=1.0)),
}


def load_features():
    return pd.read_parquet(os.path.join(FEAT_DIR, "features.parquet"))


def design(df, kind):
    X = df[FEATS].astype("float64")
    if kind == "ridge":
        X = X.fillna({c: 0.5 for c in STOCK_FEATURES})
    return X.values


def fit(kind, params, train):
    if kind == "ridge":
        m = make_pipeline(StandardScaler(), Ridge(**params))
        return m.fit(design(train, kind), train.target.values - 0.5)
    if kind == "gbr":
        m = HistGradientBoostingRegressor(early_stopping=False, random_state=0, **params)
        return m.fit(design(train, kind), train.target.values - 0.5)
    tr = train.sort_values(["date", "sleeve"], kind="stable")
    label = np.minimum(np.floor(tr.target.values * 5), 4).astype(int)
    groups = tr.groupby(["date", "sleeve"], sort=False).size().values
    m = lgb.LGBMRanker(objective="lambdarank", random_state=0, n_jobs=4, verbose=-1, **params)
    return m.fit(design(tr, kind), label, group=groups)


def walk_forward(df, name):
    kind, params = SETTINGS[name]
    pred = pd.Series(np.nan, index=df.index)
    models = {}
    for y in YEARS:
        test = df[df.date.dt.year == y]
        first = test.date.min()
        train = df[(df.exit_date <= first - pd.DateOffset(months=1)) & df.target.notna()]
        m = fit(kind, params, train)
        pred[test.index] = m.predict(design(test, kind))
        models[y] = (m, kind, train.date.min(), train.exit_date.max(), len(train))
    return pred, models


def daily_ic(df, col):
    d = df[df[col].notna() & df.target.notna()]
    r = d.groupby(["date", "sleeve"])[col].rank(pct=True)
    tmp = pd.DataFrame({"date": d.date, "sleeve": d.sleeve, "p": r, "t": d.target})
    return tmp.groupby(["date", "sleeve"]).apply(lambda x: x.p.corr(x.t), include_groups=False)


def yearly_ic(df, col):
    ic = daily_ic(df, col)
    return ic.groupby(ic.index.get_level_values(0).year).mean()


def score_signal(setup, df, col, block):
    dates = B.dates
    by_t = {}
    for (d, k), g in df[df[col].notna()].groupby(["date", "sleeve"]):
        g = g.sort_values("sym_idx")
        by_t[dates.get_loc(d)] = (g.sym_idx.values, g[col].values.astype("float64"))
    mk, trend_ok = setup.mk, setup.trend_ok

    def fn(s, t):
        if not trend_ok[s] or t not in by_t:
            return []
        j, sc = by_t[t]
        ok = mk[s, j] & ~block(s, t)[j]
        j, sc = j[ok], sc[ok]
        return list(j[np.argsort(-sc, kind="stable")[:10]])
    return fn


def backtest(fn, start=VAL_START, end=VAL_END, log=None):
    si = B.dates.searchsorted(pd.Timestamp(start))
    ei = B.dates.searchsorted(pd.Timestamp(end), side="right") - 1
    return bt.combine([bt.run_sleeve(B.ENV_REAL, fn, k, si, ei, log=log) for k in SLEEVES])


def evaluate(setup, df, col, block, start=VAL_START, end=VAL_END):
    log = []
    curve, cagr, dd = backtest(score_signal(setup, df, col, block), start, end, log=log)
    top5, gains = B.contributors(log)
    excl = np.zeros(B.M, bool)
    excl[top5] = True
    _, cagr_ex5, _ = backtest(score_signal(setup, df, col, lambda s, t: block(s, t) | excl), start, end)
    yr = B.yearly(curve, start, end)
    ew = B.yearly(setup.idx, start, end)
    return dict(cagr=cagr * 100, cagr_ex5=cagr_ex5 * 100, years_beat=int((yr.values > ew.values).sum()), years=len(yr),
                worst_drop=dd * 100, top5=", ".join(np.array(B.P["close"].columns)[top5])), curve


def permutation_importance(df, models, repeats=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for y, (m, kind, *_) in models.items():
        test = df[(df.date.dt.year == y) & df.target.notna()].copy()
        test["p"] = m.predict(design(test, kind))
        base = daily_ic(test, "p").mean()
        for c in FEATS:
            for r in range(repeats):
                t2 = test.copy()
                t2[c] = rng.permutation(t2[c].values)
                t2["p"] = m.predict(design(t2, kind))
                rows.append(dict(year=y, feature=c, drop=base - daily_ic(t2, "p").mean()))
    return pd.DataFrame(rows).groupby("feature")["drop"].mean().reindex(FEATS)


def pipeline_check():
    df = load_features()
    df["score"] = df["mom_12_1_raw"]
    lock, sticky, bad = B.build_blocks()
    block = B.make_block(lock, sticky, bad)
    setup = B.Setup(500)
    ref_curve, ref_cagr, ref_dd = B.run(setup, "mom", VAL_START, VAL_END, env=B.ENV_REAL, block=block)
    curve, cagr, dd = backtest(score_signal(setup, df, "score", block))
    diff = float((curve - ref_curve).abs().max())
    print(f"baseline.py 12-1 top 500: CAGR {ref_cagr*100:.4f}%  worst drop {ref_dd*100:.4f}%")
    print(f"model path  12-1 top 500: CAGR {cagr*100:.4f}%  worst drop {dd*100:.4f}%")
    print(f"largest daily difference between the two equity curves: {diff:.2e}")
    return diff


def validate():
    df = load_features()
    df = df[df.date <= VAL_END].reset_index(drop=True)
    lock, sticky, bad = B.build_blocks()
    block = B.make_block(lock, sticky, bad)
    setups = {500: B.Setup(500), 200: B.Setup(200)}
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", datetime.now().strftime("models_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    val = df[df.date >= VAL_START]
    summary, ics, imps, preds, train_info = [], {}, {}, {}, []
    df["mom_12_1_score"] = df["mom_12_1_raw"]
    ics["12-1 momentum"] = yearly_ic(df[df.date >= VAL_START], "mom_12_1_score")
    for name in SETTINGS:
        pred, models = walk_forward(df, name)
        df[name] = pred
        preds[name] = pred[val.index].astype("float32")
        for y, (_, _, a, b, n) in models.items():
            train_info.append(dict(model=name, year=y, train_from=a.date(), last_label_end=b.date(), rows=n))
        ics[name] = yearly_ic(df[df.date >= VAL_START], name)
        imps[name] = permutation_importance(df, models)
        for top, setup in setups.items():
            res, _ = evaluate(setup, df, name, block)
            res.update(model=name, universe=f"top {top}", target=TARGETS[top], beats_target=res["cagr"] > TARGETS[top])
            summary.append(res)
            print(f"{name} top {top}: CAGR {res['cagr']:.1f}% (without top 5: {res['cagr_ex5']:.1f}%), beat index {res['years_beat']}/{res['years']}, worst drop {res['worst_drop']:.1f}%, mean IC {ics[name].mean():.3f}", flush=True)
    summary = pd.DataFrame(summary)[["model", "universe", "cagr", "cagr_ex5", "years_beat", "years", "worst_drop", "target", "beats_target", "top5"]]
    ic_tab = pd.DataFrame(ics)
    imp_tab = pd.DataFrame(imps)
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)
    ic_tab.to_csv(os.path.join(out, "yearly_ic.csv"))
    imp_tab.to_csv(os.path.join(out, "importance.csv"))
    pd.DataFrame(train_info).to_csv(os.path.join(out, "train_windows.csv"), index=False)
    p = val[["date", "sleeve", "sym_idx", "symbol", "target"]].copy()
    for k, v in preds.items():
        p[k] = v
    p.to_parquet(os.path.join(out, "val_predictions.parquet"), index=False)
    return summary, ic_tab, imp_tab, out


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        pipeline_check()
    else:
        s, ic, imp, out = validate()
        print(s.round(1).to_string(index=False))
        print("\nyearly rank correlation")
        print(ic.round(3).to_string())
        print("\npermutation importance (drop in mean rank correlation)")
        print(imp.round(4).to_string())
        print("saved to", out)
