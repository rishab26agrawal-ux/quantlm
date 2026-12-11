import os
import sys
import json
from datetime import datetime
import numpy as np
import pandas as pd
import lightgbm as lgb
from intra_features import TF, STOCK, MARKET
from intra_eval import pick, simulate, summary

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "runs", "intraday", "attempts.csv")
RANKED = ["win_l1", "win_l5", "win_l20", "gap", "ret_open", "r3", "vwap_dev", "relvol", "rng_pos", "ret_1d", "ret_5d", "ret_20d", "vol_20d", "ivol", "ex_sec_open", "beta60"]
BASE = dict(objective="lambdarank", num_leaves=15, min_child_samples=200, learning_rate=0.05, n_estimators=300,
            reg_lambda=1.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, n_jobs=8, verbose=-1)


def load(ranks=True, tf="5m"):
    if tf == "all":
        import intra5
        df = pd.read_parquet(intra5.OUT)
        feats = intra5.STOCK + intra5.MARKET
    else:
        df = pd.read_parquet(TF[tf]["out"])
        feats = STOCK + MARKET
    if ranks:
        g = df.groupby(["date", "decision"])
        for c in [c for c in RANKED if c in df.columns]:
            df["rk_" + c] = g[c].rank(pct=True).astype("float32")
        feats = feats + ["rk_" + c for c in RANKED if c in df.columns]
    df = df.sort_values(["date", "decision", "sym_idx"], kind="stable").reset_index(drop=True)
    return df, feats


def labels(df, side, buckets, norm=False):
    a = df.atr14.where(df.atr14 > 0)
    y = (df.fwd / a.fillna(a.median()) if norm else df.fwd) * side
    r = y.groupby([df.date, df.decision]).rank(pct=True, method="first")
    return np.minimum(np.floor(r * buckets), buckets - 1).astype(int).values


def fit_ranker(tr, feats, side, buckets, params):
    tr = tr.sort_values(["date", "decision", "sym_idx"], kind="stable")
    grp = tr.groupby(["date", "decision"], sort=False).size().values
    p = dict(BASE, **params)
    norm = p.pop("norm", False)
    p["label_gain"] = list(range(buckets)) if p.pop("linear_gain", False) else [2 ** i - 1 for i in range(buckets)]
    m = lgb.LGBMRanker(**p)
    return m.fit(tr[feats].values, labels(tr, side, buckets, norm), group=grp)


def walk_forward(df, feats, buckets, params, start, end, retrain="M"):
    pred = pd.DataFrame(index=df.index, columns=["s_long", "s_short"], dtype="float64")
    periods = pd.period_range(start, end, freq=retrain)
    for per in periods:
        te = df[(df.date >= per.start_time) & (df.date <= per.end_time)]
        if te.empty:
            continue
        tr = df[(df.date < per.start_time - pd.Timedelta(days=1)) & df.fwd.notna()]
        for side, col in ((1, "s_long"), (-1, "s_short")):
            m = fit_ranker(tr, feats, side, buckets, params)
            pred.loc[te.index, col] = m.predict(te[feats].values)
    return pred


def evaluate(df, pred, split, decisions, n_long, n_short, slip=0.0002):
    d = df.join(pred)
    d = d[(d.split == split) & d.s_long.notna()]
    days = pd.DatetimeIndex(sorted(d.date.unique()))
    rows = []
    for dec in decisions:
        t = pick(d, "s_long", "s_short" if n_short else None, n_long, n_short, decisions=[dec])
        t, daily = simulate(t, slip)
        rows.append(dict(decision=dec, **summary(t, daily, days)))
    return pd.DataFrame(rows)


def record(name, params, res):
    res = res.assign(attempt=name, params=json.dumps(params), time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    res.to_csv(RES, mode="a", header=not os.path.exists(RES), index=False)
