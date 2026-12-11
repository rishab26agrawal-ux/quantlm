import os
import numpy as np
import pandas as pd
from tt_run import OUT

YRS = [2022, 2023, 2024, 2025]
NAMES = {"native": "as described", "x1": "hold to 15:15", "x2": "breakeven after 1R", "x3": "trailing 1R",
         "w0920": "09:20-10:00", "w1000": "10:00-11:00", "w1100": "11:00-12:00", "w1200": "12:00-13:00", "w1300": "13:00-14:05",
         "g_market": "market trend/range filter", "g_event": "skip event days", "g_gap": "skip big Nifty gaps",
         "g_vix": "skip high VIX", "g_relvol": "relative volume >= 1.5", "g_all": "all filters"}


def fmt(df, cols, nd=1):
    out = df[cols].copy()
    for c in cols:
        if out[c].dtype.kind == "f":
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.{nd}f}")
    return out


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def tables():
    r = pd.read_csv(os.path.join(OUT, "results.csv"))
    p = pd.read_csv(os.path.join(OUT, "placebo.csv"))
    r["trades_yr"] = r[[f"n_{y}" for y in YRS]].mean(axis=1)
    r["min_23_25"] = r[[f"acc_{y}" for y in YRS[1:]]].min(axis=1)
    r["yrs_pos"] = (r[[f"acc_{y}" for y in YRS]] > 0).sum(axis=1)
    nat = r[r.variant == "native"].copy()
    nat["name"] = nat.arch + np.where(nat.inst == "stock", "", " (NIFTYBEES)")
    t1 = fmt(nat.sort_values("acc_t", ascending=False), ["name"] + [f"acc_{y}" for y in YRS] + ["trades_yr", "gross_bps", "win", "sig_bps", "acc_t"])
    t1.columns = ["strategy", "2022 %", "2023 %", "2024 %", "2025 %", "trades/yr", "gross bps/trade", "win %", "all-signal net bps", "t"]
    k = dict(variants=len(r), pass_23_25=int(r.p1.sum()), pass_full=int(r.p2.sum()), placebo=len(p),
             placebo_pass_23_25=int(p.p1.sum()), placebo_pass_full=int(p.p2.sum()))
    top = r.sort_values("acc_t", ascending=False).head(15).copy()
    top["name"] = top.arch + np.where(top.inst == "stock", "", " (NIFTYBEES)") + ", " + top.variant.map(NAMES)
    t2 = fmt(top, ["name"] + [f"acc_{y}" for y in YRS] + ["trades_yr", "acc_t"])
    t2.columns = ["strategy, variant", "2022 %", "2023 %", "2024 %", "2025 %", "trades/yr", "t"]
    agg = r.groupby("variant").agg(tested=("arch", "size"), pos_23_25=("p1", "sum"), full=("p2", "sum"),
                                   median_total=("acc_total", "median"), median_t=("acc_t", "median")).reset_index()
    pp = p.groupby("variant").agg(placebo_runs=("arch", "size"), placebo_pos_23_25=("p1", "sum")).reset_index()
    agg = agg.merge(pp, on="variant", how="left")
    agg["variant"] = agg.variant.map(NAMES)
    t3 = fmt(agg, list(agg.columns))
    t3.columns = ["variant", "tested", "positive 2023-25", "full rule", "median 4-yr P&L %", "median t", "random-direction runs", "random runs positive 2023-25"]
    return r, p, nat, k, t1, t2, t3


if __name__ == "__main__":
    r, p, nat, k, t1, t2, t3 = tables()
    pd.set_option("display.width", 250)
    print(k)
    print(md(t1))
    print(md(t2))
    print(md(t3))
