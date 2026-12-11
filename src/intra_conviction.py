import sys
import numpy as np
import pandas as pd
from intra_rank import load
from intra_eval import simulate

YEARS = [2023, 2024, 2025]


def conviction(df, pred, qs=(0.0, 0.8, 0.9, 0.95), window=60, slip="tier"):
    d = df.join(pred)
    d = d[d.s_long.notna()]
    rows = []
    for dec, x in d.groupby("decision"):
        for side, col in ((1, "s_long"), (-1, "s_short")):
            top = x.sort_values(col, ascending=False).groupby("date").head(1).set_index("date").sort_index()
            for q in qs:
                thr = top[col].shift(1).rolling(window, min_periods=40).quantile(q) if q > 0 else pd.Series(-np.inf, index=top.index)
                t = top[top[col] > thr].reset_index().assign(side=side)
                if t.empty:
                    continue
                t, _ = simulate(t, slip)
                for y in YEARS:
                    g = t[t.date.dt.year == y]
                    rows.append(dict(decision=dec, side="long" if side == 1 else "short", q=q, year=y, trades=len(g),
                                     net_bps=g.net.mean() * 1e4 if len(g) else np.nan, gross_bps=g.gross.mean() * 1e4 if len(g) else np.nan,
                                     year_pnl_pct=g.net.sum() * 100))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    tag, tf = sys.argv[1], sys.argv[2]
    df, _ = load(False, tf)
    pred = pd.read_parquet(f"runs/intraday/pred_{tag}.parquet")
    r = conviction(df, pred)
    t = r.pivot_table(index=["side", "decision", "q"], columns="year", values="net_bps")
    t["min"] = t[YEARS].min(axis=1)
    t["trades/yr"] = r.groupby(["side", "decision", "q"]).trades.mean()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 100)
    print(t.round(1).to_string())
    print("\ncells positive in all three years:", int((t["min"] > 0).sum()), "of", len(t))
    r.to_csv(f"runs/intraday/conviction_{tag}.csv", index=False)
