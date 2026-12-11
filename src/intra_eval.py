import numpy as np
import pandas as pd

CAPITAL = 100000.0


def cost_frac(notional, slip=0.0002):
    brk = np.clip(0.001 * notional, 5.0, 20.0)
    fees = (0.0000297 + 0.000001) * notional
    gst = 0.18 * (brk + fees)
    per_side = brk + fees + gst
    total = 2 * per_side + 0.00025 * notional + 0.00003 * notional
    return total / notional + 2 * slip


def pick(df, score_long, score_short=None, n_long=1, n_short=1, decisions=None, min_long=None, max_short=None):
    d = df if decisions is None else df[df.decision.isin(decisions)]
    out = []
    if n_long:
        s = d.assign(_s=d[score_long])
        if min_long is not None:
            s = s[s._s >= min_long]
        out.append(s.sort_values("_s", ascending=False).groupby(["date", "decision"]).head(n_long).assign(side=1))
    if n_short:
        col = score_short or score_long
        s = d.assign(_s=d[col])
        if score_short is None:
            s = s.sort_values("_s", ascending=True)
            if max_short is not None:
                s = s[s._s <= max_short]
        else:
            s = s.sort_values("_s", ascending=False)
            if max_short is not None:
                s = s[s._s >= max_short]
        out.append(s.groupby(["date", "decision"]).head(n_short).assign(side=-1))
    return pd.concat(out, ignore_index=True)


def slip_tier(adv20):
    adv = np.exp(adv20)
    return np.where(adv >= 1e9, 0.0002, np.where(adv >= 2.5e8, 0.0004, 0.0008))


def simulate(trades, slip=0.0002, capital=CAPITAL):
    t = trades.copy()
    per_day = t.groupby("date").size()
    t["notional"] = capital / t.date.map(per_day)
    t["gross"] = t.side * t.fwd
    s = slip_tier(t.adv20.values) if slip == "tier" else slip
    t["cost"] = cost_frac(t.notional.values, s)
    t["net"] = t.gross - t.cost
    t["pnl"] = t.net * t.notional
    daily = t.groupby("date").pnl.sum() / capital
    return t, daily


def summary(t, daily, all_days):
    r = daily.reindex(all_days, fill_value=0.0)
    eq = (1 + r).cumprod()
    yrs = len(r) / 250
    return dict(trades=len(t), days_traded=int((daily != 0).sum()), gross_bps=t.gross.mean() * 1e4, cost_bps=t.cost.mean() * 1e4,
                net_bps=t.net.mean() * 1e4, hit=(t.net > 0).mean() * 100, ann_ret=(eq.iloc[-1] ** (1 / yrs) - 1) * 100,
                sharpe=r.mean() / r.std() * np.sqrt(250) if r.std() > 0 else 0.0, max_dd=(eq / eq.cummax() - 1).min() * 100)
