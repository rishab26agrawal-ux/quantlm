import os
import sys
from datetime import datetime
import numpy as np
import pandas as pd
import baseline as B
from models import backtest, VAL_START, VAL_END, FEAT_DIR

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def load(pred_dir):
    p = pd.read_parquet(os.path.join(pred_dir, "val_predictions.parquet"), columns=["date", "sleeve", "sym_idx", "ridge"])
    f = pd.read_parquet(os.path.join(FEAT_DIR, "features.parquet"), columns=["date", "sleeve", "sym_idx", "mom_12_1_raw"])
    d = f.merge(p, on=["date", "sleeve", "sym_idx"], how="inner")
    by_t = {}
    for (dt, k), g in d.groupby(["date", "sleeve"]):
        g = g.sort_values("sym_idx")
        by_t[B.dates.get_loc(dt)] = (g.sym_idx.values, g.mom_12_1_raw.values.astype("float64"), g.ridge.values.astype("float64"))
    return by_t


def pct(x):
    return pd.Series(x).rank(pct=True).values


def make_signal(kind, setup, by_t, block):
    mk, trend_ok = setup.mk, setup.trend_ok

    def fn(s, t):
        if not trend_ok[s] or t not in by_t:
            return []
        j, mom, rdg = by_t[t]
        u = mk[s, j]
        j, mom, rdg = j[u], mom[u], rdg[u]
        mr, rr = pct(mom), pct(rdg)
        ok = ~block(s, t)[j]
        if kind == "momentum":
            sc = mom
        elif kind == "blend":
            sc = (mr + rr) / 2
        else:
            idx = np.where(ok)[0]
            idx = idx[np.argsort(-mom[idx], kind="stable")[:30]]
            idx = idx[rr[idx] > 0.5]
            return list(j[idx[:10]])
        idx = np.where(ok)[0]
        return list(j[idx[np.argsort(-sc[idx], kind="stable")[:10]]])
    return fn


def evaluate(kind, setup, by_t, block):
    log = []
    curve, cagr, dd = backtest(make_signal(kind, setup, by_t, block), log=log)
    top5, _ = B.contributors(log)
    excl = np.zeros(B.M, bool)
    excl[top5] = True
    _, cagr_ex5, _ = backtest(make_signal(kind, setup, by_t, lambda s, t: block(s, t) | excl))
    yr = B.yearly(curve, VAL_START, VAL_END)
    ew = B.yearly(setup.idx, VAL_START, VAL_END)
    return dict(cagr=cagr * 100, cagr_ex5=cagr_ex5 * 100, years_beat=int((yr.values > ew.values).sum()), years=len(yr),
                worst_drop=dd * 100, top5=", ".join(np.array(B.P["close"].columns)[top5]))


def main(pred_dir):
    by_t = load(pred_dir)
    lock, sticky, bad = B.build_blocks()
    block = B.make_block(lock, sticky, bad)
    rows = []
    for top in (500, 200):
        setup = B.Setup(top)
        for kind in ("momentum", "blend", "filter"):
            r = evaluate(kind, setup, by_t, block)
            r.update(variant=kind, universe=f"top {top}")
            rows.append(r)
            print(f"{kind} top {top}: CAGR {r['cagr']:.1f}% (without top 5: {r['cagr_ex5']:.1f}%), beat index {r['years_beat']}/{r['years']}, worst drop {r['worst_drop']:.1f}%", flush=True)
    res = pd.DataFrame(rows)[["variant", "universe", "cagr", "cagr_ex5", "years_beat", "years", "worst_drop", "top5"]]
    out = os.path.join(ROOT, "runs", datetime.now().strftime("variants_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    res.to_csv(os.path.join(out, "variants.csv"), index=False)
    return res, out


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    res, out = main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "runs", "models_20261130_210724"))
    print(res.round(1).to_string(index=False))
    print("saved to", out)
