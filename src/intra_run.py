import sys
import json
import numpy as np
import pandas as pd
from intra_rank import load, walk_forward, record
from intra_eval import pick, simulate, summary

DECS = ["09:30", "09:45", "10:15", "11:15", "12:15", "13:15"]
YEARS = [2023, 2024, 2025]
SIDES = (("short only", 0, 1), ("long only", 1, 0), ("long+short", 1, 1))


def score(df, pred, n=1, slip=0.0002):
    d = df.join(pred)
    d = d[d.s_long.notna()]
    decs = sorted(d.decision.unique())
    rows = []
    for y in YEARS:
        x = d[d.date.dt.year == y]
        days = pd.DatetimeIndex(sorted(x.date.unique()))
        for dec in decs:
            for side, nl, ns in SIDES:
                t = pick(x, "s_long", "s_short" if ns else None, nl * n, ns * n, decisions=[dec])
                t, daily = simulate(t, slip)
                rows.append(dict(year=y, decision=dec, side=side, **summary(t, daily, days)))
    return pd.DataFrame(rows)


def table(r):
    net = r.pivot_table(index=["side", "decision"], columns="year", values="net_bps")
    net["min"] = net[YEARS].min(axis=1)
    net["mean"] = net[YEARS].mean(axis=1)
    sh = r.pivot_table(index=["side", "decision"], columns="year", values="sharpe")
    net["sharpe_mean"] = sh[YEARS].mean(axis=1)
    return net.round(2)


def run(name, params, buckets=10, retrain="Y", n=1, ranks=True, tag=None, tf="5m", slip=0.0002):
    df, feats = load(ranks, tf)
    pred = walk_forward(df, feats, buckets, params, "2023-01", "2025-12", retrain=retrain)
    pred.astype("float32").to_parquet(f"runs/intraday/pred_{tag or name.split()[0]}.parquet")
    r = score(df, pred, n, slip)
    record(name, dict(params, buckets=buckets, retrain=retrain, n=n, tf=tf, slip=slip), r)
    return r, table(r)


if __name__ == "__main__":
    name = sys.argv[1]
    params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    kw = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    r, t = run(name, params, **kw)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 100)
    print(t.to_string())
    best = t.sort_values("min", ascending=False).head(3)
    print("\nbest by worst year:\n" + best.to_string())
