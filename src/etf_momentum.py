import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
X = os.path.join(ROOT, "data", "intraday5m_extra")
DECS = {"10:15": 11, "11:15": 23, "12:15": 35, "13:15": 47}


def bars(name):
    d = pd.read_parquet(os.path.join(X, name + ".parquet"))
    d = d[(d.index.time >= pd.Timestamp("09:15").time()) & (d.index.time <= pd.Timestamp("15:25").time())]
    d["day"] = d.index.normalize()
    d["bar"] = ((d.index - d.day) / pd.Timedelta(minutes=5)).astype(int) - 111
    full = d.groupby("day").size()
    d = d[d.day.isin(full[full == 75].index)]
    return {c: d.pivot(index="day", columns="bar", values=c) for c in ["open", "high", "low", "close"]}


def etf_cost(notional, stt_sell, slip):
    brk = np.clip(0.001 * notional, 5, 20)
    fees = 0.0000307 * notional
    gst = 0.18 * (brk + fees)
    return (2 * (brk + fees + gst) + stt_sell * notional + 0.00003 * notional) / notional + 2 * slip


def run(q=0.75, capital=1e5):
    nf, etf = bars("IDX_NIFTY_50"), bars("ETF_NIFTYBEES")
    days = nf["open"].index.intersection(etf["open"].index)
    rows = []
    for dec, k in DECS.items():
        move = (nf["close"][k] / nf["open"][0] - 1).reindex(days)
        fwd = (etf["close"][71] / etf["open"][k + 1] - 1).reindex(days)
        for y in range(2022, 2026):
            hist = move[move.index.year < y] if y > 2022 else move[move.index.year == 2022]
            thr = hist.abs().quantile(q)
            m, f = move[move.index.year == y], fwd[fwd.index.year == y]
            sig = np.sign(m).where(m.abs() >= thr, 0)
            for label, longonly in (("long and short", False), ("long only", True)):
                s = sig.clip(lower=0) if longonly else sig
                g = (s * f)[s != 0]
                for cname, stt in (("ETF STT 0.001%", 0.00001), ("stock STT 0.025%", 0.00025)):
                    c = etf_cost(capital, stt, 0.0002)
                    rows.append(dict(decision=dec, year=y, variant=label, costs=cname, trades=len(g), gross_bps=g.mean() * 1e4,
                                     net_bps=(g.mean() - c) * 1e4, cost_bps=c * 1e4, year_ret_pct=((1 + (g - c)).prod() - 1) * 100,
                                     hit=(g > c).mean() * 100, corr=m.corr(f)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    r = run(float(sys.argv[1]) if len(sys.argv) > 1 else 0.75)
    pd.set_option("display.width", 220)
    print(r[(r.costs == "ETF STT 0.001%") & (r.variant == "long and short")].pivot_table(index="decision", columns="year", values=["corr", "trades", "gross_bps"]).round(3).to_string())
    for v in ["net_bps", "year_ret_pct"]:
        print(v)
        print(r.pivot_table(index=["variant", "costs", "decision"], columns="year", values=v).round(1).to_string())
    print("cost bps:", r.groupby("costs").cost_bps.first().round(1).to_dict())
