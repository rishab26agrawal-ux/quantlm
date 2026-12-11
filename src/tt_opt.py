import os
import sys
from datetime import datetime
import numpy as np
import pandas as pd
from tt_data import files, grid, read, dstats, daily, EVENTS, LOCK_END
from tt_sim import tstat

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.join(ROOT, "data", "nse_fo", "nifty_options.parquet")
OUT = os.path.join(ROOT, "runs", "intraday", "tt")
MARKER = os.path.join(OUT, "OPTIONS_HOLDOUT_DONE")
LOT = 65
VAL_YEARS = [2022, 2023, 2024, 2025]
STRATS = ["O1", "O2", "O3", "O4", "O5", "O6", "O7", "O8"]
NAMES = {"O1": "ATM straddle, no stop", "O2": "ATM straddle, 25% stop per leg", "O3": "ATM straddle, 50% stop per leg",
         "O4": "ATM straddle, 25% stop, next expiry on expiry day", "O5": "iron fly: O2 plus wings 3% away",
         "O6": "1% OTM strangle, 50% stop per leg", "O7": "pivot direction: sell one ATM leg, 30% stop",
         "O8": "O2 skipping event and big-gap days"}


def spot_info(end=LOCK_END):
    fl = files()
    days, idx = grid(fl, end)
    x = read(fl["IDX_NIFTY_50"], idx, len(days))
    st = dstats({k: v[:, None] for k, v in daily(x).items()})
    f = lambda k: st[k][:, 0]
    return pd.DataFrame(dict(open=x[:, 0, 0], P=f("P"), atr=f("atr"), gap=f("gap")), index=days)


def rates(day):
    new = day >= pd.Timestamp("2024-10-01")
    return (0.001 if new else 0.000625), (0.0003503 if new else 0.000495)


def leg_cost(p_in, p_out, short, day):
    stt, ex = rates(day)
    brk = 2 * 20.0 * 1.18 / LOT
    slip = np.maximum(0.10, 0.005 * p_in) + np.maximum(0.10, 0.005 * p_out)
    exch = (p_in + p_out) * (ex * 1.18 + 1e-6)
    tax = stt * (p_in if short else p_out)
    stamp = 0.00003 * (p_out if short else p_in)
    return brk + slip + exch + tax + stamp


def short_leg(r, stop, day):
    o, h, c = r.o, r.h, r.c
    if stop is not None and h >= o * (1 + stop):
        px = o * (1 + stop) * 1.02
    else:
        px = c
    return (o - px) - leg_cost(o, px, True, day)


def long_leg(r, day):
    return (r.c - r.o) - leg_cost(r.o, r.c, False, day)


def pick(chain, strike_target):
    s = chain.strike.values
    return s[np.abs(s - strike_target).argmin()]


def legs_for(g, expiry, spot, mult=1.0):
    ch = g[(g.expiry == expiry) & (g.o > 0) & (g.c > 0) & (g.h > 0) & (g.vol > 0)]
    both = ch.groupby("strike").typ.nunique()
    ch = ch[ch.strike.isin(both[both == 2].index)]
    if len(ch) == 0:
        return None
    return ch


def day_pnl(g, day, sp):
    spot = sp.open
    exps = sorted(e for e in g.expiry.unique() if e >= day)
    if not exps or not np.isfinite(spot):
        return {}
    out = {}
    near = exps[0]
    ch = legs_for(g, near, spot)
    if ch is None:
        return {}
    k = pick(ch, spot)
    ce = ch[(ch.strike == k) & (ch.typ == "CE")].iloc[0]
    pe = ch[(ch.strike == k) & (ch.typ == "PE")].iloc[0]
    out["O1"] = short_leg(ce, None, day) + short_leg(pe, None, day)
    out["O2"] = short_leg(ce, 0.25, day) + short_leg(pe, 0.25, day)
    out["O3"] = short_leg(ce, 0.50, day) + short_leg(pe, 0.50, day)
    out["credit"] = ce.o + pe.o
    if near == day and len(exps) > 1:
        ch2 = legs_for(g, exps[1], spot)
        if ch2 is not None:
            k2 = pick(ch2, spot)
            c2 = ch2[(ch2.strike == k2) & (ch2.typ == "CE")].iloc[0]
            p2 = ch2[(ch2.strike == k2) & (ch2.typ == "PE")].iloc[0]
            out["O4"] = short_leg(c2, 0.25, day) + short_leg(p2, 0.25, day)
    else:
        out["O4"] = out["O2"]
    cw = ch[(ch.typ == "CE")]
    pw = ch[(ch.typ == "PE")]
    kc, kp = pick(cw, spot * 1.03), pick(pw, spot * 0.97)
    if kc > k and kp < k:
        out["O5"] = out["O2"] + long_leg(cw[cw.strike == kc].iloc[0], day) + long_leg(pw[pw.strike == kp].iloc[0], day)
        out["wing"] = max(kc - k, k - kp)
    kc1, kp1 = pick(cw, spot * 1.01), pick(pw, spot * 0.99)
    out["O6"] = short_leg(cw[cw.strike == kc1].iloc[0], 0.5, day) + short_leg(pw[pw.strike == kp1].iloc[0], 0.5, day)
    if np.isfinite(sp.P):
        out["O7"] = short_leg(pe, 0.30, day) if spot > sp.P else short_leg(ce, 0.30, day)
    skip = (day in EVENTS) or (np.isfinite(sp.atr) and abs(sp.gap) > 0.5 * sp.atr)
    if not skip:
        out["O8"] = out["O2"]
    return out


def build():
    op = pd.read_parquet(DATA)
    sp = spot_info()
    rows = []
    for day, g in op.groupby("date"):
        if day not in sp.index:
            continue
        r = day_pnl(g, day, sp.loc[day])
        if r:
            rows.append(dict(date=day, **r))
    return pd.DataFrame(rows).set_index("date").sort_index()


def summarize(pnl, years):
    res = []
    for s in STRATS:
        x = pnl[s].dropna() * LOT
        x = x[x.index.year.isin(years)]
        if len(x) == 0:
            continue
        eq = x.cumsum()
        r = dict(strategy=s, name=NAMES[s], days=len(x))
        for y in years:
            r[str(y)] = x[x.index.year == y].sum()
        r.update(per_day=x.mean(), win=(x > 0).mean() * 100, worst_day=x.min(), max_dd=(eq - eq.cummax()).min(), t=tstat(x.values))
        r["pass"] = all(r[str(y)] > 0 for y in years) and r["t"] >= 2.5
        res.append(r)
    return pd.DataFrame(res)


def main():
    pnl = build()
    pnl.to_parquet(os.path.join(OUT, "options_daily.parquet"))
    val = pnl[pnl.index.year.isin(VAL_YEARS)]
    res = summarize(val, VAL_YEARS)
    res.to_csv(os.path.join(OUT, "options_results.csv"), index=False)
    pd.set_option("display.width", 250)
    print(res.round(1).to_string(index=False))
    print("days with options data by year", val.groupby(val.index.year).size().to_dict())
    print("median opening straddle credit (points)", val.groupby(val.index.year).credit.median().round(1).to_dict())
    return res


def holdout(strategy):
    if os.path.exists(MARKER):
        sys.exit("The 2026 options holdout has already been run once; refusing to run again.")
    pnl = pd.read_parquet(os.path.join(OUT, "options_daily.parquet"))
    x = pnl[strategy].dropna() * LOT
    x = x[x.index.year == 2026]
    eq = x.cumsum()
    out = dict(strategy=strategy, name=NAMES[strategy], days=len(x), pnl_rs=x.sum(), per_day=x.mean(), win=(x > 0).mean() * 100,
               worst_day=x.min(), max_dd=(eq - eq.cummax()).min(), t=tstat(x.values),
               months_positive=int((x.groupby(x.index.to_period("M")).sum() > 0).sum()), months=x.index.to_period("M").nunique())
    with open(MARKER, "w") as f:
        f.write(f"run {datetime.now():%Y-%m-%d %H:%M:%S}: " + ", ".join(f"{k}={v}" for k, v in out.items()) + "\n")
    pd.DataFrame([out]).to_csv(os.path.join(OUT, "options_holdout.csv"), index=False)
    print(pd.Series(out).to_string())
    return out


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--holdout":
        holdout(sys.argv[2])
    else:
        main()
