import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import candles as C

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "clean" / "intraday" / "5m"
RUNS = ROOT / "runs"
B = 75
HORIZONS = (1, 3, 6, 12)
PATTERNS = C.NAMES
PDIR = np.array([C.DIRECTION[k] for k in PATTERNS], dtype=float)
PERIODS = ("2022-2024", "2025-2026", "all")


def forward(c2, h):
    out = np.full_like(c2, np.nan)
    out[:, :-h] = (c2[:, h:] / c2[:, :-h] - 1) * 1e4
    return out


def scan(a):
    files = sorted(DATA.glob("*.parquet"))
    if a.max_stocks:
        files = files[: a.max_stocks]
    if not files:
        raise SystemExit(f"no 5-minute files in {DATA}")
    P, H = len(PATTERNS), len(HORIZONS)
    n = np.zeros((2, H))
    sy = np.zeros((2, H))
    syy = np.zeros((2, H))
    sx = np.zeros((2, H, P))
    sxy = np.zeros((2, H, P))
    hits = np.zeros((2, H, P))
    xtx = np.zeros((P, P))
    xs = np.zeros(P)
    nx = 0
    split = np.datetime64(a.split)
    used = 0
    t0 = time.time()
    for k, f in enumerate(files, 1):
        d = pd.read_parquet(f)
        m = len(d) // B * B
        if m < 20 * B:
            continue
        d = d.iloc[:m]
        used += 1
        o2, h2, l2, c2, v2 = (d[x].to_numpy(float).reshape(-1, B) for x in ("open", "high", "low", "close", "volume"))
        avg = pd.Series(np.abs(d["close"] - d["open"]).to_numpy()).rolling(10, min_periods=5).mean().shift(1).to_numpy().reshape(-1, B)
        found = C.detect(o2, h2, l2, c2, v2, avg)
        X = np.stack([found[p][1] for p in PATTERNS], axis=-1)
        live = (v2 > 0) & (h2 > l2)
        late = d.index.values[::B].astype("datetime64[D]") > split
        xl = X[live].astype(np.float64)
        xtx += xl.T @ xl
        xs += xl.sum(axis=0)
        nx += len(xl)
        for hi, hz in enumerate(HORIZONS):
            y = forward(c2, hz)
            ok = live & np.isfinite(y)
            for p in (0, 1):
                mm = ok & (late[:, None] == bool(p))
                yy = y[mm]
                xx = X[mm]
                n[p, hi] += len(yy)
                sy[p, hi] += yy.sum()
                syy[p, hi] += (yy * yy).sum()
                sx[p, hi] += xx.sum(axis=0)
                sxy[p, hi] += yy @ xx
                hits[p, hi] += (xx & (PDIR * yy[:, None] > 0)).sum(axis=0)
        if k % 20 == 0:
            print(f"  {k} stocks scanned ({time.time() - t0:.0f}s)", flush=True)
    print(f"{used} stocks, {int(n[:, 0].sum()):,} candles ({time.time() - t0:.0f}s)", flush=True)
    stack = lambda z: np.concatenate([z, z.sum(axis=0, keepdims=True)], axis=0)
    return used, stack(n), stack(sy), stack(syy), stack(sx), stack(sxy), stack(hits), xtx, xs, nx


def stats(n, sy, syy, sx, sxy, hits):
    rows = []
    for p, period in enumerate(PERIODS):
        for hi, hz in enumerate(HORIZONS):
            N = n[p, hi]
            my = sy[p, hi] / N
            vy = syy[p, hi] / N - my * my
            for j, name in enumerate(PATTERNS):
                cnt = sx[p, hi, j]
                fx = cnt / N
                cov = sxy[p, hi, j] / N - fx * my
                vx = fx - fx * fx
                corr = cov / np.sqrt(vx * vy) if vx > 0 and vy > 0 else np.nan
                cm = sxy[p, hi, j] / cnt if cnt else np.nan
                rows.append({
                    "period": period, "horizon_min": hz * 5, "pattern": name, "direction": "bullish" if PDIR[j] > 0 else "bearish",
                    "count": int(cnt), "frequency_pct": fx * 100, "covariance_bps": cov, "correlation": corr,
                    "avg_move_after_bps": cm, "avg_move_all_bps": my, "move_in_pdf_direction_bps": PDIR[j] * (cm - my) if cnt else np.nan,
                    "hit_rate": hits[p, hi, j] / cnt if cnt else np.nan,
                    "agrees_with_pdf": bool(np.sign(corr) == PDIR[j]) if cnt and np.isfinite(corr) else None,
                })
    return pd.DataFrame(rows)


def pair_matrix(xtx, xs, nx):
    m = xs / nx
    cov = xtx / nx - np.outer(m, m)
    sd = np.sqrt(np.diag(cov))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / np.outer(sd, sd)
    return pd.DataFrame(cov, index=PATTERNS, columns=PATTERNS), pd.DataFrame(corr, index=PATTERNS, columns=PATTERNS)


def cell(v, f):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if f:
        return f.format(v)
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return f"{int(v):,}"
    return str(v)


def table(df, cols, fmt):
    head = "| " + " | ".join(c.replace("_", " ") for c in cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "\n".join("| " + " | ".join(cell(r[c], fmt.get(c)) for c in cols) + " |" for _, r in df.iterrows()) + "\n"


def report(out, a, used, df, pcorr, seconds):
    main_h = a.horizon
    allp = df[(df.period == "all") & (df.horizon_min == main_h)].copy()
    early = df[(df.period == PERIODS[0]) & (df.horizon_min == main_h)].set_index("pattern")["correlation"]
    late = df[(df.period == PERIODS[1]) & (df.horizon_min == main_h)].set_index("pattern")["correlation"]
    allp["same_sign_both_periods"] = [bool(np.sign(early[p]) == np.sign(late[p])) if np.isfinite(early[p]) and np.isfinite(late[p]) else None for p in allp.pattern]
    allp["abs_corr"] = allp.correlation.abs()
    allp = allp.sort_values("abs_corr", ascending=False)
    agree = int((allp.agrees_with_pdf == True).sum())
    stable = int((allp.same_sign_both_periods == True).sum())
    top = allp.iloc[0]
    L = ["# Pattern covariance with future candle moves\n"]
    L.append(f"Run finished {datetime.now():%d %b %Y %H:%M}, took {seconds / 60:.1f} minutes, offline on {used} stocks of 5-minute data.\n")
    L.append("## What this measures\n")
    L.append("For every candle, each pattern is 1 if it just completed and 0 if not. The script measures how that 0/1 signal moves together with the price change over the next 5, 15, 30 and 60 minutes, within the same day.\n")
    L.append("- **Covariance (bps)**: roughly how often the pattern appears times how much the move after it differs from an average candle. Positive means the price tends to rise after it.")
    L.append("- **Correlation**: the same thing scaled from -1 to +1, so patterns can be compared. 0 means the pattern tells you nothing about the next move.")
    L.append("- **Agrees with PDF**: a bullish pattern should have positive correlation, a bearish one negative.\n")
    L.append("## Summary\n")
    L.append(f"- At {main_h} minutes, {agree} of {len(allp)} patterns move in the direction the PDF says; {len(allp) - agree} move the other way or not at all.")
    L.append(f"- {stable} of {len(allp)} keep the same sign in 2022-2024 and in 2025-2026.")
    L.append(f"- The strongest link is {top.pattern} with correlation {top.correlation:+.4f}. For scale, a correlation of 0.01 means the pattern explains about 0.01% of the variation in the next move.\n")
    L.append(f"## Each pattern vs the move over the next {main_h} minutes (all years)\n")
    L.append(table(allp, ["pattern", "direction", "count", "frequency_pct", "covariance_bps", "correlation", "move_in_pdf_direction_bps", "hit_rate", "agrees_with_pdf", "same_sign_both_periods"],
                   {"count": "{:,}", "frequency_pct": "{:.3f}%", "covariance_bps": "{:+.4f}", "correlation": "{:+.4f}", "move_in_pdf_direction_bps": "{:+.2f}", "hit_rate": "{:.1%}"}))
    L.append("move in pdf direction = average move after the pattern minus the average of all candles, counted positive when it goes the way the PDF predicts.\n")
    L.append("## Correlation at every horizon (all years)\n")
    wide = df[df.period == "all"].pivot_table(index="pattern", columns="horizon_min", values="correlation").reindex(allp.pattern).reset_index()
    wide.columns = ["pattern"] + [f"{c} min" for c in wide.columns[1:]]
    L.append(table(wide, list(wide.columns), {c: "{:+.4f}" for c in wide.columns[1:]}))
    L.append("## Patterns that tend to appear together\n")
    pairs = []
    for i, p in enumerate(PATTERNS):
        for j in range(i + 1, len(PATTERNS)):
            v = pcorr.iat[i, j]
            if np.isfinite(v):
                pairs.append({"pattern_a": p, "pattern_b": PATTERNS[j], "correlation": v})
    pairs = pd.DataFrame(pairs).sort_values("correlation", ascending=False).head(10)
    L.append(table(pairs, ["pattern_a", "pattern_b", "correlation"], {"correlation": "{:+.3f}"}))
    L.append("## Files in this folder\n")
    L.append("- `pattern_covariance.csv`: every pattern, horizon and period (2022-2024, 2025-2026, all)\n- `pattern_pair_covariance.csv`, `pattern_pair_correlation.csv`: 38 x 38 matrices of how patterns overlap\n")
    (out / "report.md").write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description="Covariance and correlation of each candlestick pattern with the price move that follows it.")
    ap.add_argument("--split", default="2024-12-31")
    ap.add_argument("--horizon", type=int, default=30, choices=[h * 5 for h in HORIZONS])
    ap.add_argument("--max-stocks", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    used, n, sy, syy, sx, sxy, hits, xtx, xs, nx = scan(a)
    df = stats(n, sy, syy, sx, sxy, hits)
    pcov, pcorr = pair_matrix(xtx, xs, nx)
    out = RUNS / datetime.now().strftime("pattern_cov_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "pattern_covariance.csv", index=False)
    pcov.to_csv(out / "pattern_pair_covariance.csv")
    pcorr.to_csv(out / "pattern_pair_correlation.csv")
    report(out, a, used, df, pcorr, time.time() - t0)
    print(f"report written to {out / 'report.md'}")


if __name__ == "__main__":
    main()
