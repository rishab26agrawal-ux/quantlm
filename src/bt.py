import numpy as np
import pandas as pd

BROK_CAP = 20.0
BROK_MIN = 5.0
STT = 0.001
STAMP = 0.00015
EXCH = 0.0000297
SEBI = 0.000001
GST = 0.18
DP = 20.0
LT_RATE = 0.125
ST_RATE = 0.20
LT_EXEMPT = 125000.0
LT_DAYS = 365
CASH_RATE = 0.06
STALE_DAYS = 10
MIN_BUY = 2000.0


def side_cost(value, buy):
    c = min(BROK_CAP, max(BROK_MIN, 0.001 * value)) + value * (EXCH + SEBI)
    c += GST * c
    c += value * STT
    if buy:
        c += value * STAMP
    else:
        c += DP * (1 + GST)
    return c


def fy_of(ts):
    return ts.year if ts.month >= 4 else ts.year - 1


def rebalance_days(dates, k):
    ym = dates.year * 100 + dates.month
    pos = pd.Series(np.arange(len(dates)), index=dates).groupby(ym).cumcount().values + 1
    return np.where(pos == k)[0]


def run_sleeve(env, signal_fn, k, start_i, end_i, capital=100000.0, n_pick=10, slip=0.001,
               tax=True, interest=True, log=None):
    dates, open_, close_ff, stale = env["dates"], env["open"], env["close_ff"], env["stale"]
    lock_dn = env.get("lock_dn")
    pending = set()
    cash = capital
    sh, basis, bdate = {}, {}, {}
    fy_st, fy_lt = {}, {}
    reb = set(i for i in rebalance_days(dates, k) if i >= start_i)
    eq = np.full(len(dates), np.nan)

    def sell(j, px, dt):
        nonlocal cash
        q = sh.pop(j)
        px = px * (1 - slip)
        proceeds = q * px
        c = side_cost(proceeds, False)
        cash += proceeds - c
        gain = proceeds - c - basis.pop(j)
        d0 = bdate.pop(j)
        book = fy_lt if (dt - d0).days > LT_DAYS else fy_st
        fy = fy_of(dt)
        book[fy] = book.get(fy, 0.0) + gain
        pending.discard(j)
        if log is not None:
            log.append((j, d0, dt, gain / (proceeds - c - gain), gain, False))

    def pay_tax(fy):
        nonlocal cash
        st, lt = fy_st.pop(fy, 0.0), fy_lt.pop(fy, 0.0)
        if st < 0 < lt:
            lt, st = lt + st, 0.0
        elif lt < 0 < st:
            st, lt = st + lt, 0.0
        cash -= ST_RATE * max(st, 0.0) + LT_RATE * max(lt - LT_EXEMPT, 0.0)

    for di in range(start_i, end_i + 1):
        dt = dates[di]
        if interest and di > start_i and cash > 0:
            cash *= (1 + CASH_RATE) ** ((dt - dates[di - 1]).days / 365.0)
        for j in [j for j in sh if stale[di, j] >= STALE_DAYS]:
            sell(j, close_ff[di, j], dt)
        for j in [j for j in pending if j in sh and not np.isnan(open_[di, j]) and not lock_dn[di, j]]:
            sell(j, open_[di, j], dt)
        if di in reb:
            picks = signal_fn(di - 1, di)
            keep = set(picks)
            pending -= keep
            for j in [j for j in sh if j not in keep and j not in pending]:
                px = open_[di, j]
                if lock_dn is not None and lock_dn[di, j]:
                    pending.add(j)
                    continue
                sell(j, close_ff[di - 1, j] if np.isnan(px) else px, dt)
            held_val = sum(q * (close_ff[di - 1, j] if np.isnan(open_[di, j]) else open_[di, j]) for j, q in sh.items())
            target = (cash + held_val) / n_pick
            for j in picks:
                if j in sh:
                    continue
                alloc = min(target, cash)
                if alloc < MIN_BUY:
                    continue
                px = open_[di, j] * (1 + slip)
                q = int(np.floor(alloc / (px * 1.003)))
                if q < 1:
                    continue
                cost = q * px
                c = side_cost(cost, True)
                cash -= cost + c
                sh[j], basis[j], bdate[j] = q, cost + c, dt
        nxt = dates[di + 1] if di + 1 < len(dates) else None
        if tax and (nxt is None or fy_of(nxt) != fy_of(dt) or di == end_i) and (nxt is None or fy_of(nxt) != fy_of(dt)):
            pay_tax(fy_of(dt))
        eq[di] = cash + sum(q * close_ff[di, j] for j, q in sh.items())
    if log is not None:
        for j, q in sh.items():
            v = q * close_ff[end_i, j]
            log.append((j, bdate[j], dates[end_i], v / basis[j] - 1, v - basis[j], True))
    return pd.Series(eq, index=dates).iloc[start_i:end_i + 1]


def combine(curves):
    n = pd.concat([c / c.iloc[0] for c in curves], axis=1).mean(axis=1)
    yrs = (n.index[-1] - n.index[0]).days / 365.25
    return n, n.iloc[-1] ** (1 / yrs) - 1, (n / n.cummax() - 1).min()
