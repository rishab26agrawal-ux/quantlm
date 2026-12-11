import os
import numpy as np
import pandas as pd
from tt_opt import DATA, OUT, LOT, VAL_YEARS, spot_info, rates, pick, legs_for
from tt_sim import tstat


def cost(p_in, p_out, short, day, sm):
    stt, ex = rates(day)
    slip = sm * (max(0.10, 0.005 * p_in) + max(0.10, 0.005 * p_out))
    return 2 * 20.0 * 1.18 / LOT + slip + (p_in + p_out) * (ex * 1.18 + 1e-6) + stt * (p_in if short else p_out) + 0.00003 * (p_out if short else p_in)


def leg(r, stop, day, sm, fill):
    px = r.o * (1 + stop) * fill if r.h >= r.o * (1 + stop) else r.c
    return (r.o - px) - cost(r.o, px, True, day, sm)


def chains():
    op = pd.read_parquet(DATA)
    op = op[op.date.dt.year.isin(VAL_YEARS)]
    sp = spot_info()
    out = []
    for day, g in op.groupby("date"):
        s = sp.loc[day].open
        exps = sorted(e for e in g.expiry.unique() if e >= day)
        ch = legs_for(g, exps[0], s)
        if ch is None or not np.isfinite(s):
            continue
        out.append((day, s, exps[0] == day, ch[ch.typ == "CE"], ch[ch.typ == "PE"]))
    return out


def strangle(cs, pct, stop, sm=1.0, fill=1.02):
    rows = []
    for day, s, exp, cw, pw in cs:
        kc, kp = pick(cw, s * (1 + pct)), pick(pw, s * (1 - pct))
        p = leg(cw[cw.strike == kc].iloc[0], stop, day, sm, fill) + leg(pw[pw.strike == kp].iloc[0], stop, day, sm, fill)
        rows.append((day, p * LOT, exp))
    d = pd.DataFrame(rows, columns=["date", "pnl", "expiry_day"]).set_index("date")
    return d


def yearly(x):
    r = {str(y): round(x[x.index.year == y].sum()) for y in VAL_YEARS}
    r["t"] = round(tstat(x.values), 2)
    return r


def main():
    cs = chains()
    rows = []
    base = strangle(cs, 0.01, 0.5)
    rows.append(dict(check="O6 as registered", **yearly(base.pnl)))
    rows.append(dict(check="double slippage, stop filled 4% worse", **yearly(strangle(cs, 0.01, 0.5, 2.0, 1.04).pnl)))
    top = base.pnl.sort_values(ascending=False).index[:10]
    rows.append(dict(check="without its best 10 days", **yearly(base.pnl.drop(index=top))))
    rows.append(dict(check="expiry days only", **yearly(base.pnl[base.expiry_day])))
    rows.append(dict(check="other days only", **yearly(base.pnl[~base.expiry_day])))
    for pct in (0.0075, 0.01, 0.0125):
        for stop in (0.4, 0.5, 0.6):
            if pct == 0.01 and stop == 0.5:
                continue
            rows.append(dict(check=f"neighbour: {pct * 100:.2f}% OTM, {int(stop * 100)}% stop", **yearly(strangle(cs, pct, stop).pnl)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "options_checks.csv"), index=False)
    mon = base.pnl.groupby(base.index.to_period("M")).sum()
    print(res.to_string(index=False))
    print("months positive", int((mon > 0).sum()), "of", len(mon), "; worst 5 days:", base.pnl.nsmallest(5).round(0).to_dict())
    print("stop hit rate per leg is visible in the data; days traded", len(base))


if __name__ == "__main__":
    main()
