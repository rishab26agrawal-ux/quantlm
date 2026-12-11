import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import candles as C

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "clean" / "intraday" / "5m"
CACHE = ROOT / "data" / "rl_cache"
RUNS = ROOT / "runs"
B = 75
CUT = 71
HOLDS = (1, 3, 6, 12)
TICK = 0.05
THRESHOLDS = (0, 5, 10, 20, 40, 80)
CONT = ["slot", "r1", "r3", "r6", "r12", "day_ret", "range_pos", "gap", "vol_ratio", "body", "upper", "lower", "log_sigma", "mkt_r6", "mkt_day"]
PATTERNS = C.NAMES
PDIR = np.array([C.DIRECTION[k] for k in PATTERNS], dtype=np.int8)


def charges(notional):
    brk = max(5.0, min(20.0, 0.001 * notional))
    exch = 0.0000297 * notional * 2
    sebi = 0.000001 * notional * 2
    ipft = 0.000001 * notional * 2
    stt = 0.00025 * notional
    stamp = 0.00003 * notional
    gst = 0.18 * (2 * brk + exch + sebi + ipft)
    return (2 * brk + exch + sebi + ipft + stt + stamp + gst) / notional


def stock_frames(max_stocks):
    files = sorted(DATA.glob("*.parquet"))
    if max_stocks:
        files = files[:max_stocks]
    if not files:
        raise SystemExit(f"no 5-minute files in {DATA}")
    for f in files:
        d = pd.read_parquet(f)
        n = len(d) // B * B
        if n < 20 * B:
            continue
        yield f.stem, d.iloc[:n]


def one_bar_returns(o, c):
    r = np.empty_like(c)
    r[1:] = np.log(c[1:] / c[:-1])
    r[0] = np.log(c[0] / o[0])
    first = np.arange(len(c)) % B == 0
    r[first] = np.log(c[first] / o[first])
    return r


def build(max_stocks):
    t0 = time.time()
    days = set()
    for _, d in stock_frames(max_stocks):
        days.update(d.index.values[::B].astype("datetime64[D]"))
    all_days = np.array(sorted(days))
    msum = np.zeros((len(all_days), B))
    mcnt = np.zeros((len(all_days), B))
    for _, d in stock_frames(max_stocks):
        di = np.searchsorted(all_days, d.index.values[::B].astype("datetime64[D]"))
        r = one_bar_returns(d["open"].to_numpy(float), d["close"].to_numpy(float)).reshape(-1, B)
        ok = np.isfinite(r)
        msum[di] += np.where(ok, r, 0.0)
        mcnt[di] += ok
    mr = (msum / np.fmax(mcnt, 1)).ravel()
    msig = np.fmax(pd.Series(mr).rolling(60, min_periods=20).std().to_numpy(), 1e-5)
    slot_all = np.tile(np.arange(B), len(all_days))
    mkt_r6 = (pd.Series(mr).rolling(6, min_periods=6).sum().to_numpy() / (msig * math.sqrt(6))).reshape(-1, B)
    mday = (np.cumsum(mr.reshape(-1, B), axis=1).ravel() / (msig * np.sqrt(slot_all + 1))).reshape(-1, B)
    print(f"market index built from {len(all_days)} trading days ({time.time() - t0:.0f}s)", flush=True)

    out = {k: [] for k in ("cont", "flags", "gross", "price", "sigma", "stock", "day", "slot")}
    names = []
    for s, (name, d) in enumerate(stock_frames(max_stocks)):
        names.append(name)
        o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        n = len(c)
        D = n // B
        di = np.searchsorted(all_days, d.index.values[::B].astype("datetime64[D]"))
        slot = np.tile(np.arange(B), D)
        r1 = one_bar_returns(o, c)
        sig = np.fmax(pd.Series(r1).rolling(60, min_periods=20).std().to_numpy(), 1e-4)
        feats = {"slot": slot / (B - 1)}
        feats["r1"] = r1 / sig
        for k in (3, 6, 12):
            feats[f"r{k}"] = pd.Series(r1).rolling(k, min_periods=k).sum().to_numpy() / (sig * math.sqrt(k))
        o2, h2, l2, c2, v2 = (x.reshape(D, B) for x in (o, h, l, c, v))
        sig2 = sig.reshape(D, B)
        feats["day_ret"] = (np.log(c2 / o2[:, :1]) / (sig2 * np.sqrt(np.arange(B) + 1))).ravel()
        hi = np.maximum.accumulate(h2, axis=1)
        lo = np.minimum.accumulate(l2, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            feats["range_pos"] = np.nan_to_num((c2 - lo) / (hi - lo) - 0.5).ravel()
            prev_close = np.r_[np.nan, c2[:-1, -1]]
            gap = np.log(o2[:, 0] / prev_close)
            feats["gap"] = np.nan_to_num(np.repeat(gap, B) / (sig * math.sqrt(B)))
            vmean = pd.Series(v).rolling(20, min_periods=5).mean().shift(1).to_numpy()
            feats["vol_ratio"] = np.log((v + 1) / (vmean + 1))
            rng = h - l
            feats["body"] = np.nan_to_num((c - o) / rng)
            feats["upper"] = np.nan_to_num((h - np.maximum(o, c)) / rng)
            feats["lower"] = np.nan_to_num((np.minimum(o, c) - l) / rng)
        feats["log_sigma"] = np.log(sig * 1e4)
        feats["mkt_r6"] = mkt_r6[di].ravel()
        feats["mkt_day"] = mday[di].ravel()
        avg_body = pd.Series(np.abs(c - o)).rolling(10, min_periods=5).mean().shift(1).to_numpy().reshape(D, B)
        found = C.detect(o2, h2, l2, c2, v2, avg_body)
        flags = np.stack([found[k][1].ravel() for k in PATTERNS], axis=1)
        nxt = np.minimum(np.arange(B) + 1, B - 1)
        tradable_next = ((v2[:, nxt] > 0) & (h2[:, nxt] > l2[:, nxt])).ravel()
        entry = o2[:, nxt]
        gross = np.stack([(c2[:, np.minimum(np.arange(B) + hd, CUT)] / entry - 1).ravel() for hd in HOLDS], axis=1)
        cont = np.stack([feats[k] for k in CONT], axis=1)
        keep = flags.any(axis=1) & (slot < CUT) & tradable_next & np.isfinite(cont).all(axis=1) & np.isfinite(gross).all(axis=1)
        out["cont"].append(cont[keep].astype(np.float32))
        out["flags"].append(flags[keep].astype(np.uint8))
        out["gross"].append(gross[keep].astype(np.float32))
        out["price"].append(c[keep].astype(np.float32))
        out["sigma"].append(sig[keep].astype(np.float32))
        out["stock"].append(np.full(keep.sum(), s, dtype=np.int16))
        out["day"].append(np.repeat(di, B)[keep].astype(np.int32))
        out["slot"].append(slot[keep].astype(np.int8))
        if (s + 1) % 20 == 0:
            print(f"  {s + 1} stocks done ({time.time() - t0:.0f}s)", flush=True)
    ev = {k: np.concatenate(v) for k, v in out.items()}
    order = np.lexsort((ev["stock"], ev["slot"], ev["day"]))
    ev = {k: v[order] for k, v in ev.items()}
    ev["days"] = all_days.astype("datetime64[D]").astype(str)
    ev["names"] = np.array(names)
    ev["patterns"] = np.array(PATTERNS)
    print(f"{len(ev['day'])} decision points from {len(names)} stocks ({time.time() - t0:.0f}s)", flush=True)
    return ev


def load_events(a):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"events_{a.max_stocks or 'all'}.npz"
    if path.exists() and not a.rebuild:
        z = np.load(path)
        ev = {k: z[k] for k in z.files}
        if list(ev["patterns"]) == PATTERNS:
            print(f"loaded {len(ev['day'])} decision points from cache", flush=True)
            return ev
    ev = build(a.max_stocks)
    np.savez(path, **ev)
    return ev


class QNet(nn.Module):
    def __init__(self, d_in, n_out, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, n_out))

    def forward(self, x):
        return self.net(x)


class Agent:
    def __init__(self, ev, a, train_mask):
        self.ev = ev
        self.fade = 2 if a.fade else 1
        self.nh = len(HOLDS)
        self.na = len(PATTERNS) * self.fade * self.nh
        p = np.repeat(np.arange(len(PATTERNS)), self.fade * self.nh)
        f = np.tile(np.repeat(np.arange(self.fade), self.nh), len(PATTERNS))
        self.a_pattern = p
        self.a_dir = (PDIR[p] * np.where(f == 0, 1, -1)).astype(np.float32)
        self.a_hold = np.tile(np.arange(self.nh), len(PATTERNS) * self.fade)
        self.cost = (charges(a.notional) + 2 * a.slip_ticks * TICK / ev["price"]).astype(np.float32)
        ratio = (self.cost / ev["sigma"])[:, None].astype(np.float32)
        raw = np.hstack([ev["cont"], np.log(ratio)])
        self.mu = raw[train_mask].mean(axis=0)
        self.sd = raw[train_mask].std(axis=0) + 1e-6
        self.X = np.clip((raw - self.mu) / self.sd, -5, 5).astype(np.float32)
        self.device = torch.device(a.device)
        self.q = QNet(self.X.shape[1] + len(PATTERNS), self.na, a.width).to(self.device)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=a.lr)

    def state(self, idx):
        return torch.from_numpy(np.hstack([self.X[idx], self.ev["flags"][idx].astype(np.float32)])).to(self.device)

    def mask(self, idx):
        return np.repeat(self.ev["flags"][idx].astype(bool), self.fade * self.nh, axis=1)

    def net_return(self, idx, act):
        g = self.ev["gross"][idx, self.a_hold[act]]
        return self.a_dir[act] * g - self.cost[idx]

    def values(self, idx, chunk=65536):
        best = np.empty(len(idx), dtype=np.int64)
        val = np.empty(len(idx), dtype=np.float32)
        self.q.eval()
        with torch.no_grad():
            for i in range(0, len(idx), chunk):
                j = idx[i : i + chunk]
                q = self.q(self.state(j)).cpu().numpy()
                q[~self.mask(j)] = -np.inf
                best[i : i + chunk] = q.argmax(axis=1)
                val[i : i + chunk] = q.max(axis=1)
        self.q.train()
        return best, val

    def learn(self, idx, act, rew, steps, batch):
        loss_fn = nn.SmoothL1Loss()
        total = 0.0
        for _ in range(steps):
            k = np.random.randint(0, len(idx), size=min(batch, len(idx)))
            s = self.state(idx[k].astype(np.int64))
            a = torch.from_numpy(act[k].astype(np.int64)).to(self.device)
            r = torch.from_numpy(rew[k]).to(self.device)
            q = self.q(s).gather(1, a[:, None]).squeeze(1)
            loss = loss_fn(q, r)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            total += loss.item()
        return total / max(steps, 1)


def scaled(net):
    return np.clip(net * 1e4 / 100.0, -5, 5).astype(np.float32)


def account(ev, idx, act, score, agent, a, rng):
    if len(idx) == 0:
        df = pd.DataFrame(columns=["event", "action", "day", "slot", "exit_slot", "stock", "net"])
        df.attrs["wiped"] = None
        return df
    gts = ev["day"][idx].astype(np.int64) * B + ev["slot"][idx]
    order = np.lexsort((rng.random(len(idx)), -score, gts))
    idx, act, gts = idx[order], act[order], gts[order]
    exit_slot = np.minimum(ev["slot"][idx] + np.array(HOLDS)[agent.a_hold[act]], CUT)
    exit_gts = ev["day"][idx].astype(np.int64) * B + exit_slot
    stock = ev["stock"][idx]
    starts = np.flatnonzero(np.r_[True, gts[1:] != gts[:-1]])
    ends = np.r_[starts[1:], len(gts)]
    gain = agent.net_return(idx, act) * a.notional
    open_pos = []
    taken = []
    pnl = 0.0
    wiped = None
    for st, en in zip(starts, ends):
        if wiped is not None:
            break
        now = gts[st]
        open_pos = [p for p in open_pos if p[0] > now]
        if len(open_pos) >= a.slots:
            continue
        held = {p[1] for p in open_pos}
        for i in range(st, en):
            if stock[i] in held:
                continue
            open_pos.append((exit_gts[i], stock[i]))
            held.add(stock[i])
            taken.append(i)
            pnl += gain[i]
            if a.capital + pnl <= 0:
                wiped = int(ev["day"][idx[i]])
                break
            if len(open_pos) >= a.slots:
                break
    t = np.array(taken, dtype=np.int64)
    e = idx[t]
    df = pd.DataFrame({
        "event": e, "action": act[t], "day": ev["day"][e], "slot": ev["slot"][e], "exit_slot": exit_slot[t],
        "stock": ev["stock"][e], "net": agent.net_return(e, act[t]),
    })
    df.attrs["wiped"] = wiped
    return df


def summary(trades, ev, period_days, a):
    days = pd.Index(period_days)
    rupees = trades["net"].to_numpy() * a.notional if len(trades) else np.zeros(0)
    daily = pd.Series(rupees, index=trades["day"].to_numpy() if len(trades) else []).groupby(level=0).sum().reindex(days, fill_value=0.0)
    eq = a.capital + daily.cumsum()
    sd = daily.std(ddof=1)
    traded = daily[daily != 0]
    return {
        "trades": int(len(trades)),
        "trades_per_day": len(trades) / max(len(days), 1),
        "win_rate": float((trades["net"] > 0).mean()) if len(trades) else 0.0,
        "avg_net_bps": float(trades["net"].mean() * 1e4) if len(trades) else 0.0,
        "net_rupees": float(rupees.sum()),
        "return_pct": float(rupees.sum() / a.capital * 100),
        "max_drawdown_pct": float((eq / eq.cummax() - 1).min() * 100),
        "t_stat_days": float(daily.mean() / (sd / math.sqrt(len(daily)))) if sd > 0 else 0.0,
        "pct_traded_days_positive": float((traded > 0).mean()) if len(traded) else 0.0,
        "wiped": trades.attrs.get("wiped"),
        "daily": daily,
    }


def random_choice(mask, rng):
    r = rng.random(mask.shape, dtype=np.float32)
    r[~mask] = -1
    return r.argmax(axis=1)


def random_actions(agent, idx, rng, chunk=65536):
    return np.concatenate([random_choice(agent.mask(idx[i : i + chunk]), rng) for i in range(0, len(idx), chunk)])


def run(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    start = time.time()
    ev = load_events(a)
    days = pd.to_datetime(ev["days"])
    period_of_day = np.where(days <= pd.Timestamp(a.train_end), 0, np.where(days <= pd.Timestamp(a.val_end), 1, 2))
    period = period_of_day[ev["day"]]
    train_idx, val_idx, test_idx = (np.flatnonzero(period == k) for k in range(3))
    pdays = [np.flatnonzero(period_of_day == k) for k in range(3)]
    if not len(train_idx) or not len(val_idx) or not len(test_idx):
        raise SystemExit("a period has no data, check --train-end and --val-end")
    agent = Agent(ev, a, period == 0)
    print(f"train {len(train_idx)} | validation {len(val_idx)} | test {len(test_idx)} decision points; {agent.na} possible trades per decision; round-trip cost {charges(a.notional) * 1e4:.1f} bps + {a.slip_ticks} tick slippage per side", flush=True)

    pattern_rows = []
    for split, idx in (("train", train_idx), ("test", test_idx)):
        g = ev["gross"][idx]
        cst = agent.cost[idx]
        for p, name in enumerate(PATTERNS):
            m = ev["flags"][idx, p].astype(bool)
            for h, hd in enumerate(HOLDS):
                x = PDIR[p] * g[m, h]
                pattern_rows.append({"split": split, "pattern": name, "direction": "buy" if PDIR[p] > 0 else "short", "hold_min": hd * 5, "count": int(m.sum()),
                                     "avg_move_bps": float(x.mean() * 1e4) if m.any() else np.nan, "hit_rate": float((x > 0).mean()) if m.any() else np.nan,
                                     "avg_net_bps": float((x - cst[m]).mean() * 1e4) if m.any() else np.nan})
    pstats = pd.DataFrame(pattern_rows)

    total_chunks = a.epochs * math.ceil(len(train_idx) / a.chunk)
    decay = max(1, int(total_chunks * a.explore_share))
    cap = a.buffer
    b_idx = np.zeros(cap, dtype=np.int32)
    b_act = np.zeros(cap, dtype=np.int16)
    b_rew = np.zeros(cap, dtype=np.float32)
    filled = 0
    head = 0
    step = 0
    log = []
    best = None
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        rewards = []
        explored = chosen = 0
        losses = []
        for i in range(0, len(train_idx), a.chunk):
            idx = train_idx[i : i + a.chunk]
            eps = max(a.eps_end, 1.0 - step / decay * (1.0 - a.eps_end))
            mask = agent.mask(idx)
            rand = random_choice(mask, rng)
            greedy, val = agent.values(idx)
            explore = rng.random(len(idx)) < eps
            act = np.where(explore, rand, greedy)
            go = explore | (val > 0)
            idx, act = idx[go], act[go]
            explored += int(explore.sum())
            chosen += int(go.sum())
            net = agent.net_return(idx, act)
            rewards.append(net)
            n = len(idx)
            pos = (head + np.arange(n)) % cap
            b_idx[pos], b_act[pos], b_rew[pos] = idx, act, scaled(net)
            head = (head + n) % cap
            filled = min(cap, filled + n)
            if filled >= a.batch:
                losses.append(agent.learn(b_idx[:filled], b_act[:filled], b_rew[:filled], a.updates, a.batch))
            step += 1
        r = np.concatenate(rewards) if rewards else np.zeros(1)
        act, val = agent.values(val_idx)
        sel = []
        for tau in THRESHOLDS:
            go = val > tau / 100.0
            vs = summary(account(ev, val_idx[go], act[go], val[go], agent, a, rng), ev, pdays[1], a)
            sel.append({"min_expected_bps": tau, "signals": int(go.sum()), "trades": vs["trades"], "avg_net_bps": vs["avg_net_bps"], "win_rate": vs["win_rate"], "net_rupees": vs["net_rupees"]})
        ok = [i for i, x in enumerate(sel) if x["trades"] >= a.min_val_trades] or [0]
        k = max(ok, key=lambda i: sel[i]["net_rupees"])
        vs = sel[k]
        row = {"epoch": epoch, "epsilon_end": round(eps, 3), "train_trades": len(r), "train_random_share": explored / max(chosen, 1), "train_avg_net_bps": float(r.mean() * 1e4),
               "train_win_rate": float((r > 0).mean()), "loss": float(np.mean(losses)) if losses else np.nan, "best_threshold_bps": vs["min_expected_bps"],
               "val_trades": vs["trades"], "val_avg_net_bps": vs["avg_net_bps"], "val_win_rate": vs["win_rate"], "val_net_rupees": vs["net_rupees"], "seconds": time.time() - t0}
        log.append(row)
        print(f"epoch {epoch}/{a.epochs}  exploring {eps:.2f}  train avg {row['train_avg_net_bps']:+.1f} bps/trade  |  validation best at >= {vs['min_expected_bps']} bps expected: {vs['trades']} trades, {vs['avg_net_bps']:+.1f} bps/trade, Rs {vs['net_rupees']:+,.0f}  ({row['seconds']:.0f}s)", flush=True)
        if best is None or vs["net_rupees"] > best[0]:
            best = (vs["net_rupees"], {k: v.detach().clone() for k, v in agent.q.state_dict().items()}, epoch, vs["min_expected_bps"], sel)
    agent.q.load_state_dict(best[1])
    tau = best[3]
    print(f"chosen on validation: epoch {best[2]}, trade only when expected profit after costs >= {tau} bps (validation Rs {best[0]:+,.0f})", flush=True)

    act, val = agent.values(test_idx)
    go = val > tau / 100.0
    tt = account(ev, test_idx[go], act[go], val[go], agent, a, rng)
    ts = summary(tt, ev, pdays[2], a)

    rand_act = random_actions(agent, test_idx, rng)
    rt = account(ev, test_idx, rand_act, rng.random(len(test_idx)), agent, a, rng)
    h30 = HOLDS.index(6)
    p_first = np.argmax(ev["flags"][test_idx], axis=1)
    follow = p_first * agent.fade * agent.nh + h30
    ft = account(ev, test_idx, follow, rng.random(len(test_idx)), agent, a, rng)
    best_single, best_val = None, -np.inf
    for k in range(agent.na):
        m = ev["flags"][train_idx, agent.a_pattern[k]].astype(bool)
        if m.sum() < 300:
            continue
        v = agent.net_return(train_idx[m], np.full(m.sum(), k)).mean()
        if v > best_val:
            best_single, best_val = k, v
    comps = {
        "RL agent (trained)": ts,
        "Random pattern choice": summary(rt, ev, pdays[2], a),
        "Follow every pattern, 30 min": summary(ft, ev, pdays[2], a),
    }
    if best_single is not None:
        m = ev["flags"][test_idx, agent.a_pattern[best_single]].astype(bool)
        st = account(ev, test_idx[m], np.full(int(m.sum()), best_single), rng.random(int(m.sum())), agent, a, rng)
        comps[f"Best single pattern on training data ({label(agent, best_single)})"] = summary(st, ev, pdays[2], a)

    learned = []
    for p, name in enumerate(PATTERNS):
        seen = ev["flags"][test_idx, p].astype(bool)
        mine = go & (agent.a_pattern[act] == p)
        nets = agent.net_return(test_idx[mine], act[mine]) if mine.any() else np.zeros(0)
        taken = tt[agent.a_pattern[tt["action"].to_numpy()] == p] if len(tt) else tt
        holds = pd.Series(np.array(HOLDS)[agent.a_hold[act[mine]]] * 5).value_counts()
        fades = float((agent.a_dir[act[mine]] != PDIR[p]).mean()) if mine.any() else 0.0
        learned.append({"pattern": name, "direction": "buy" if PDIR[p] > 0 else "short", "seen": int(seen.sum()), "agent_wanted": int(mine.sum()),
                        "share_wanted": float(mine.sum() / max(seen.sum(), 1)), "usual_hold_min": int(holds.index[0]) if len(holds) else 0,
                        "faded_share": fades, "avg_net_bps": float(nets.mean() * 1e4) if len(nets) else np.nan,
                        "win_rate": float((nets > 0).mean()) if len(nets) else np.nan, "trades_taken": int(len(taken)),
                        "rupees": float(taken["net"].sum() * a.notional) if len(taken) else 0.0})
    learned = pd.DataFrame(learned).sort_values("agent_wanted", ascending=False)

    out = RUNS / datetime.now().strftime("rl_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
    pstats.to_csv(out / "pattern_stats.csv", index=False)
    learned.to_csv(out / "learned_patterns.csv", index=False)
    if len(tt):
        tr = tt.copy()
        tr["date"] = ev["days"][tr["day"]]
        tr["time"] = [f"{9 + (15 + 5 * s) // 60:02d}:{(15 + 5 * s) % 60:02d}" for s in tr["slot"] + 1]
        tr["exit_time"] = [f"{9 + (20 + 5 * s) // 60:02d}:{(20 + 5 * s) % 60:02d}" for s in tr["exit_slot"]]
        tr["stock"] = ev["names"][tr["stock"]]
        tr["pattern"] = [PATTERNS[agent.a_pattern[x]] for x in tr["action"]]
        tr["side"] = np.where(agent.a_dir[tr["action"]] > 0, "buy", "short")
        tr["net_bps"] = (tr["net"] * 1e4).round(1)
        tr["rupees"] = (tr["net"] * a.notional).round(0)
        tr[["date", "time", "exit_time", "stock", "pattern", "side", "net_bps", "rupees"]].to_csv(out / "test_trades.csv", index=False)
    pd.DataFrame({"date": ev["days"][pdays[2]], "agent_rupees": ts["daily"].to_numpy(), "equity": a.capital + ts["daily"].cumsum().to_numpy()}).to_csv(out / "test_daily.csv", index=False)
    torch.save({"state": best[1], "threshold_bps": tau, "mu": agent.mu, "sd": agent.sd, "patterns": PATTERNS, "holds": HOLDS, "fade": a.fade, "width": a.width}, out / "model.pt")
    cfg = {k: v for k, v in vars(a).items()}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    report(out, a, ev, period_of_day, train_idx, val_idx, test_idx, pstats, log, best, comps, learned, time.time() - start)
    print(f"\nreport written to {out / 'report.md'}")


def label(agent, k):
    p = PATTERNS[agent.a_pattern[k]]
    side = "buy" if agent.a_dir[k] > 0 else "short"
    return f"{p}, {side}, {HOLDS[agent.a_hold[k]] * 5} min"


def cell(v, f):
    if pd.isna(v):
        return "-"
    if f:
        return f.format(v)
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return f"{int(v):,}"
    return str(v)


def table(df, cols, fmt):
    head = "| " + " | ".join(c.replace("_", " ") for c in cols) + " |\n|" + "---|" * len(cols) + "\n"
    rows = ["| " + " | ".join(cell(r[c], fmt.get(c)) for c in cols) + " |" for _, r in df.iterrows()]
    return head + "\n".join(rows) + "\n"


def report(out, a, ev, period_of_day, train_idx, val_idx, test_idx, pstats, log, best, comps, learned, seconds):
    best_epoch, tau, selection = best[2], best[3], pd.DataFrame(best[4])
    d = ev["days"]
    rng_txt = lambda k: f"{d[period_of_day == k][0]} to {d[period_of_day == k][-1]}"
    agent = comps["RL agent (trained)"]
    base = comps["Random pattern choice"]
    L = []
    L.append("# RL candlestick trader: training report\n")
    L.append(f"Run finished {datetime.now():%d %b %Y %H:%M}, took {seconds / 60:.1f} minutes. Everything ran offline on local 5-minute data.\n")
    L.append("## Verdict\n")
    if best[0] <= 0:
        L.append(f"Even its best setting lost money on the validation period (Rs {best[0]:+,.0f}), so the honest answer from training is: do not trade these patterns. The results below show what that best setting would have done anyway.\n")
    if agent["trades"] == 0:
        L.append("On the test period the agent found no trade it expected to pay for its costs, so it did not trade at all.\n")
    else:
        word = "made" if agent["net_rupees"] > 0 else "lost"
        L.append(f"On the test period ({rng_txt(2)}), which it never saw during training, the agent {word} Rs {abs(agent['net_rupees']):,.0f} on Rs {a.capital:,.0f} ({agent['return_pct']:+.1f}%), over {agent['trades']} trades ({agent['trades_per_day']:.1f} a day), winning {agent['win_rate']:.0%} of them.\n")
        if agent["wiped"] is not None:
            L.append(f"The account was wiped out on {ev['days'][agent['wiped']]} and trading stopped there.\n")
        diff = agent["net_rupees"] - base["net_rupees"]
        L.append(f"Picking patterns at random over the same period gave Rs {base['net_rupees']:+,.0f}, so the agent did Rs {abs(diff):,.0f} {'better' if diff > 0 else 'worse'} than random.\n")
        t = agent["t_stat_days"]
        if t >= 3:
            strength = "strong evidence of a real edge"
        elif t >= 2:
            strength = "weak evidence of an edge"
        elif t > -2:
            strength = "not enough evidence to tell skill from luck"
        else:
            strength = "it lost money consistently, not through bad luck"
        L.append(f"Day-by-day consistency score (t-stat) is {t:.1f}: {strength}. Worst drop from a peak: {agent['max_drawdown_pct']:.1f}%.\n")
    L.append("## Setup\n")
    L.append(f"- Data: {len(ev['names'])} stocks, 5-minute candles, {d[0]} to {d[-1]}.")
    L.append(f"- Training: {rng_txt(0)} ({len(train_idx):,} decision points). Validation, used only to pick the epoch and how choosy to be: {rng_txt(1)} ({len(val_idx):,}). Test, untouched until the end: {rng_txt(2)} ({len(test_idx):,}).")
    L.append(f"- Patterns: all 38 from the PDF (21 bullish, 17 bearish). A decision point is any candle where at least one pattern has just completed.")
    L.append(f"- Each trade: buy or short at the next candle's open, hold {', '.join(str(h * 5) for h in HOLDS)} minutes (the agent picks), always closed by 15:15. {'The agent may also trade a pattern in reverse (fade it).' if a.fade else 'The agent always trades in the direction the pattern implies.'}")
    L.append(f"- Money: capital Rs {a.capital:,.0f}, {a.slots} position(s) at a time, Rs {a.notional:,.0f} per trade{f' ({a.leverage:g}x intraday leverage)' if a.leverage > 1 else ''}. Groww intraday charges {charges(a.notional) * 1e4:.1f} bps per round trip plus {a.slip_ticks} tick slippage each side.")
    L.append(f"- Learning: reward = profit after costs of the trade it picked (positive if it made money, negative if not). It starts by picking patterns completely at random and slowly shifts to the ones that paid, keeping {a.eps_end:.0%} random choices to keep exploring. {a.epochs} passes over the training data.")
    L.append(f"- Chosen on validation: epoch {best_epoch}, and the agent only trades when it expects at least {tau} bps profit after costs.")
    L.append("- No future data: every input uses only candles up to the decision candle. Future prices are used only to score the trade after it is chosen.\n")
    L.append("## How it compares on the test period\n")
    rows = pd.DataFrame([{"strategy": k, **{x: v[x] for x in ("trades", "win_rate", "avg_net_bps", "net_rupees", "return_pct", "max_drawdown_pct", "t_stat_days")}} for k, v in comps.items()])
    rows.loc[len(rows)] = {"strategy": "Do nothing", "trades": 0, "win_rate": np.nan, "avg_net_bps": np.nan, "net_rupees": 0.0, "return_pct": 0.0, "max_drawdown_pct": 0.0, "t_stat_days": np.nan}
    L.append(table(rows, ["strategy", "trades", "win_rate", "avg_net_bps", "net_rupees", "return_pct", "max_drawdown_pct", "t_stat_days"],
                   {"win_rate": "{:.0%}", "avg_net_bps": "{:+.1f}", "net_rupees": "{:+,.0f}", "return_pct": "{:+.1f}%", "max_drawdown_pct": "{:.1f}%", "t_stat_days": "{:.1f}"}))
    L.append("bps = hundredths of a percent; 10 bps on Rs 1,00,000 is Rs 100.\n")
    L.append("## What the agent learned (test period)\n")
    L.append("How often it chose to act on each pattern when it appeared, and how those choices worked out before the one-position limit:\n")
    cols = ["pattern", "direction", "seen", "agent_wanted", "share_wanted", "usual_hold_min"] + (["faded_share"] if a.fade else []) + ["avg_net_bps", "win_rate", "trades_taken", "rupees"]
    L.append(table(learned, cols,
                   {"share_wanted": "{:.1%}", "faded_share": "{:.0%}", "avg_net_bps": "{:+.1f}", "win_rate": "{:.0%}", "rupees": "{:+,.0f}"}))
    L.append("## Do the patterns do what the PDF says? (raw check, before any learning)\n")
    L.append("Average move in the direction the pattern predicts, 30 minutes after entry. Hit rate above 50% and a positive move mean the pattern held its assumption; net is after costs.\n")
    p30 = pstats[pstats.hold_min == 30].pivot_table(index=["pattern", "direction"], columns="split", values=["count", "avg_move_bps", "hit_rate", "avg_net_bps"]).reset_index()
    p30.columns = [" ".join(str(x) for x in c).strip() for c in p30.columns]
    p30 = p30.sort_values("count train", ascending=False)
    L.append(table(p30, ["pattern", "direction", "count train", "avg_move_bps train", "hit_rate train", "avg_net_bps train", "avg_move_bps test", "hit_rate test", "avg_net_bps test"],
                   {"count train": "{:,.0f}", "avg_move_bps train": "{:+.1f}", "hit_rate train": "{:.1%}", "avg_net_bps train": "{:+.1f}", "avg_move_bps test": "{:+.1f}", "hit_rate test": "{:.1%}", "avg_net_bps test": "{:+.1f}"}))
    L.append("## How choosy the agent should be (validation, chosen epoch)\n")
    L.append(f"The agent estimates the profit of each possible trade. Requiring a higher estimate means fewer, more confident trades. Settings with fewer than {a.min_val_trades} validation trades are not eligible, because a handful of trades proves nothing:\n")
    L.append(table(selection, ["min_expected_bps", "signals", "trades", "avg_net_bps", "win_rate", "net_rupees"], {"avg_net_bps": "{:+.1f}", "win_rate": "{:.0%}", "net_rupees": "{:+,.0f}"}))
    L.append("## Training progress\n")
    lg = pd.DataFrame(log)
    L.append(table(lg, ["epoch", "epsilon_end", "train_trades", "train_avg_net_bps", "train_win_rate", "best_threshold_bps", "val_trades", "val_avg_net_bps", "val_win_rate", "val_net_rupees"],
                   {"epsilon_end": "{:.2f}", "train_trades": "{:,.0f}", "train_avg_net_bps": "{:+.1f}", "train_win_rate": "{:.0%}", "val_avg_net_bps": "{:+.1f}", "val_win_rate": "{:.0%}", "val_net_rupees": "{:+,.0f}"}))
    if agent["trades"]:
        m = agent["daily"].copy()
        m.index = pd.to_datetime(ev["days"][m.index]).to_period("M")
        mm = m.groupby(level=0).sum().reset_index()
        mm.columns = ["month", "rupees"]
        mm["month"] = mm["month"].astype(str)
        L.append("## Agent's monthly profit and loss (test period)\n")
        L.append(table(mm, ["month", "rupees"], {"rupees": "{:+,.0f}"}))
    L.append("## Files in this folder\n")
    L.append("- `test_trades.csv`: every trade the agent took in the test period\n- `test_daily.csv`: daily profit and equity\n- `learned_patterns.csv`, `pattern_stats.csv`, `training_log.csv`: the tables above in full\n- `model.pt`: the trained agent\n- `config.json`: the settings used\n")
    L.append("## Notes\n")
    L.append("- On 5-minute candles prices almost never gap between candles, so where the PDF says a candle 'gaps', the script reads it as the candle's body sitting at or beyond the previous close. Patterns that need real gaps or five specific candles (mat hold, concealing baby swallow) are rare intraday.")
    L.append("- A backtest is not live trading: real fills can be worse than the next candle's open, and results on one test period can differ from the future.")
    (out / "report.md").write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description="Reinforcement-learning trader that learns which candlestick patterns to trade on 5-minute data.")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--capital", type=float, default=100000)
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--leverage", type=float, default=1.0)
    ap.add_argument("--slip-ticks", type=float, default=1.0)
    ap.add_argument("--fade", action="store_true")
    ap.add_argument("--train-end", default="2024-12-31")
    ap.add_argument("--val-end", default="2025-06-30")
    ap.add_argument("--max-stocks", type=int, default=0)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--updates", type=int, default=8)
    ap.add_argument("--buffer", type=int, default=4_000_000)
    ap.add_argument("--eps-end", type=float, default=0.05)
    ap.add_argument("--min-val-trades", type=int, default=30)
    ap.add_argument("--explore-share", type=float, default=0.5)
    a = ap.parse_args()
    a.notional = a.capital * a.leverage / a.slots
    run(a)


if __name__ == "__main__":
    main()
