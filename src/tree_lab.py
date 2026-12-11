import argparse
import gc
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import qdata

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LATEST = "2026-12-31"
VAL = (2010, 2018)
SEEN = (2019, 2026)
LEVELS = {"lambdarank": 5, "lambdarank_top10": 10, "xendcg": 5}


def settings(quick):
    trees = 30 if quick else 100
    forest = 20 if quick else 150
    tree = dict(num_leaves=15, min_child_samples=200, learning_rate=0.05, n_estimators=trees, reg_lambda=1.0)
    hgb = dict(max_leaf_nodes=15, min_samples_leaf=200, learning_rate=0.05, max_iter=trees, l2_regularization=1.0)
    rf = dict(n_estimators=forest, min_samples_leaf=500, max_features=0.5, max_samples=0.3, n_jobs=-1, random_state=0)
    others = {
        "lambdarank_top10": ("lambdarank_top10", dict(tree, lambdarank_truncation_level=10)),
        "xendcg_ranker": ("xendcg", dict(tree)),
        "top20_classifier": ("hgb_class", hgb),
        "random_forest": ("rf", rf),
        "extra_trees": ("et", dict(rf, bootstrap=True)),
    }
    return tree, others


def pattern_features(B, rows, chunk=100):
    import candles as C
    names = C.NAMES
    bull = np.array([C.DIRECTION[n] > 0 for n in names])
    cols = [f"pat_{n}" for n in names] + ["pat_bull_5d", "pat_bear_5d", "pat_net_21d"]
    s_idx = B.dates.get_indexer(rows["date"]) - 1
    j_idx = rows["sym_idx"].values
    out = np.zeros((len(rows), len(cols)), np.float32)
    raw = {k: B.P[k].values for k in ("open", "high", "low", "close", "volume")}
    for c0 in range(0, B.M, chunk):
        c1 = min(B.M, c0 + chunk)
        sel = np.flatnonzero((j_idx >= c0) & (j_idx < c1))
        if not len(sel):
            continue
        a = {k: v[:, c0:c1].T.astype(np.float64) for k, v in raw.items()}
        avg = pd.DataFrame(np.abs(a["close"] - a["open"]).T).rolling(10, min_periods=5).mean().shift(1).values.T
        found = C.detect(a["open"], a["high"], a["low"], a["close"], a["volume"], avg)
        r, s = j_idx[sel] - c0, s_idx[sel]

        def window(m, k):
            cum = np.concatenate([np.zeros((m.shape[0], 1), np.int32), np.cumsum(m, axis=1, dtype=np.int32)], axis=1)
            return cum[r, s + 1] - cum[r, np.maximum(s + 1 - k, 0)]

        bull5 = np.zeros(len(sel), np.float32)
        bear5 = np.zeros(len(sel), np.float32)
        net21 = np.zeros(len(sel), np.float32)
        for p, n in enumerate(names):
            m = found[n][1]
            c5 = window(m, 5)
            out[sel, p] = c5
            if bull[p]:
                bull5 += c5
                net21 += window(m, 21)
            else:
                bear5 += c5
                net21 -= window(m, 21)
        out[sel, len(names)] = bull5
        out[sel, len(names) + 1] = bear5
        out[sel, len(names) + 2] = net21
        del a, avg, found
    return pd.DataFrame(out, index=rows.index, columns=cols)


def fit(kind, params, train, cols):
    import lightgbm as lgb
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier, RandomForestRegressor
    if kind in LEVELS:
        tr = train.sort_values(["date", "sleeve"], kind="stable")
        levels = LEVELS[kind]
        label = np.minimum(np.floor(tr.target.values * levels), levels - 1).astype(int)
        groups = tr.groupby(["date", "sleeve"], sort=False).size().values
        objective = "rank_xendcg" if kind == "xendcg" else "lambdarank"
        m = lgb.LGBMRanker(objective=objective, random_state=0, n_jobs=-1, verbose=-1, **params)
        return m.fit(tr[cols].values.astype(np.float32), label, group=groups)
    X = train[cols].values.astype(np.float32)
    if kind == "hgb_class":
        return HistGradientBoostingClassifier(early_stopping=False, random_state=0, **params).fit(X, (train.target.values >= 0.8).astype(int))
    model = RandomForestRegressor if kind == "rf" else ExtraTreesRegressor
    return model(**params).fit(np.nan_to_num(X, nan=0.5), train.target.values - 0.5)


def predict(m, kind, df, cols):
    X = df[cols].values.astype(np.float32)
    if kind == "hgb_class":
        return m.predict_proba(X)[:, 1]
    if kind in ("rf", "et"):
        return m.predict(np.nan_to_num(X, nan=0.5))
    return m.predict(X)


def walk_forward(df, cols, kind, params, years, label):
    pred = pd.Series(np.nan, index=df.index, dtype="float64")
    models = {}
    for y in years:
        test = df[df.date.dt.year == y]
        if test.empty:
            continue
        first = test.date.min()
        train = df[(df.exit_date <= first - pd.DateOffset(months=1)) & df.target.notna()]
        t0 = time.time()
        m = fit(kind, params, train, cols)
        pred[test.index] = predict(m, kind, test, cols)
        models[y] = m
        print(f"  {label}: trained for {y} on {len(train):,} rows ({time.time() - t0:.0f}s)", flush=True)
    return pred, models


def group_importance(Mo, df, models, kind, cols, group, years, seed=0):
    rng = np.random.default_rng(seed)
    drops = {}
    for y in years:
        test = df[(df.date.dt.year == y) & df.target.notna()].copy()
        if test.empty or y not in models:
            continue
        test["p"] = predict(models[y], kind, test, cols)
        base = Mo.daily_ic(test, "p").mean()
        test[group] = test[group].values[rng.permutation(len(test))]
        test["p"] = predict(models[y], kind, test, cols)
        drops[y] = base - Mo.daily_ic(test, "p").mean()
    return pd.Series(drops, dtype="float64")


def gain_importance(models, cols):
    g = np.zeros(len(cols))
    for m in models.values():
        b = m.booster_.feature_importance(importance_type="gain")
        g += b / max(b.sum(), 1e-12)
    return pd.Series(g / max(len(models), 1), index=cols).sort_values(ascending=False)


def cell(v, f):
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    return f.format(v) if f else str(v)


def table(df, cols, fmt):
    head = "| " + " | ".join(c.replace("_", " ") for c in cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "\n".join("| " + " | ".join(cell(r[c], fmt.get(c)) for c in cols) + " |" for _, r in df.iterrows()) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Ranked boosted trees with daily candlestick-pattern features, plus other tree methods if the patterns do not help.")
    ap.add_argument("--quick", action="store_true", help="short test run: 2 validation years, 1 later year, small models")
    ap.add_argument("--compare-all", action="store_true", help="also try the other tree methods when the patterns do help")
    a = ap.parse_args()
    start_time = time.time()
    val_years = list(range(VAL[0], VAL[0] + 2)) if a.quick else list(range(VAL[0], VAL[1] + 1))
    seen_years = [SEEN[0]] if a.quick else list(range(SEEN[0], SEEN[1] + 1))
    TREE, OTHERS = settings(a.quick)
    val_range = (f"{val_years[0]}-01-01", f"{val_years[-1]}-12-31")
    seen_range = (f"{seen_years[0]}-01-01", f"{seen_years[-1]}-12-31")

    qdata.HARD_CAP = LATEST
    import features
    print("building the standard features on all data up to the latest date", flush=True)
    features.build("features_tree_lab.parquet")
    gc.collect()
    import baseline as B
    import models as Mo
    df = pd.read_parquet(os.path.join(features.OUT, "features_tree_lab.parquet"))
    os.remove(os.path.join(features.OUT, "features_tree_lab.parquet"))
    last_day = B.dates[-1]
    seen_range = (seen_range[0], min(pd.Timestamp(seen_range[1]), last_day).strftime("%Y-%m-%d"))
    print(f"data runs to {last_day.date()}; {len(df):,} stock-months", flush=True)

    t0 = time.time()
    pat = pattern_features(B, df)
    df = pd.concat([df, pat], axis=1)
    PAT = list(pat.columns)
    BASE = Mo.FEATS
    print(f"candlestick patterns read from daily candles: {len(PAT)} pattern features ({time.time() - t0:.0f}s)", flush=True)

    block = B.make_block(*B.build_blocks())
    setups = {500: B.Setup(500), 200: B.Setup(200)}
    years = val_years + seen_years
    df["momentum"] = df["mom_12_1_raw"]
    rows = []

    def evaluate(name, col, features_used):
        for period, (s, e) in (("validation", val_range), ("later, already seen", seen_range)):
            window = df[(df.date >= s) & (df.date <= e)]
            ic = Mo.daily_ic(window, col).mean()
            for top, setup in setups.items():
                res, _ = Mo.evaluate(setup, df, col, block, s, e)
                rows.append(dict(model=name, features=features_used, period=period, universe=f"top {top}", mean_rank_corr=ic, **res))
                print(f"  {name} | {period} | top {top}: {res['cagr']:.1f}% a year (without top 5: {res['cagr_ex5']:.1f}%), beat index {res['years_beat']}/{res['years']}, worst drop {res['worst_drop']:.1f}%", flush=True)

    print("\nmomentum baseline", flush=True)
    evaluate("12-1 momentum (baseline)", "momentum", "-")
    voladj = {}
    for period, (s, e) in (("validation", val_range), ("later, already seen", seen_range)):
        _, c, _ = B.run(setups[200], "volrank", s, e, env=B.ENV_REAL, block=block)
        voladj[period] = c * 100

    print("\nstep 1: ranked boosted tree (LambdaRank) without and with candlestick patterns", flush=True)
    sets = {"standard": BASE, "standard + patterns": BASE + PAT}
    fitted = {}
    for label, cols in sets.items():
        name = f"lambdarank ({label})"
        df[name], fitted[label] = walk_forward(df, cols, "lambdarank", dict(TREE), years, name)
        evaluate(name, name, label)
    imp_val = group_importance(Mo, df, fitted["standard + patterns"], "lambdarank", BASE + PAT, PAT, val_years)
    imp_seen = group_importance(Mo, df, fitted["standard + patterns"], "lambdarank", BASE + PAT, PAT, seen_years)
    gains = gain_importance({y: m for y, m in fitted["standard + patterns"].items() if y in val_years}, BASE + PAT)
    res = pd.DataFrame(rows)
    v = res[res.period == "validation"].set_index(["model", "universe"])
    ic_base = v.loc[("lambdarank (standard)", "top 500"), "mean_rank_corr"]
    ic_pat = v.loc[("lambdarank (standard + patterns)", "top 500"), "mean_rank_corr"]
    helped = int((imp_val > 0).sum())
    need = max(1, int(np.ceil(len(imp_val) * 2 / 3)))
    decisive = helped >= need and ic_pat > ic_base
    print(f"\npatterns helped the ranking in {helped} of {len(imp_val)} validation years; mean rank correlation {ic_base:.4f} without, {ic_pat:.4f} with -> {'decisive' if decisive else 'not decisive'}", flush=True)

    chosen = BASE + PAT if decisive else BASE
    chosen_label = "standard + patterns" if decisive else "standard"
    if not decisive or a.compare_all:
        print(f"\nstep 2: other decision-tree methods, using the {chosen_label} features", flush=True)
        for name, (kind, params) in OTHERS.items():
            df[name], _ = walk_forward(df, chosen, kind, params, years, name)
            evaluate(name, name, chosen_label)

    res = pd.DataFrame(rows)
    v = res[res.period == "validation"]
    mom = v[v.model == "12-1 momentum (baseline)"].set_index("universe")
    bar500 = mom.loc["top 500", "cagr"]
    bar200 = max(mom.loc["top 200", "cagr"], voladj["validation"])
    bar_ex5 = mom.loc["top 500", "cagr_ex5"]
    verdict = []
    for name in res.model.unique():
        if name.startswith("12-1"):
            continue
        r5 = v[(v.model == name) & (v.universe == "top 500")].iloc[0]
        r2 = v[(v.model == name) & (v.universe == "top 200")].iloc[0]
        ok = r5.cagr > bar500 and r2.cagr > bar200 and r5.cagr_ex5 >= bar_ex5
        verdict.append(dict(model=name, features=r5.features, top500=r5.cagr, top500_without_top5=r5.cagr_ex5, top200=r2.cagr, passes=ok))
    verdict = pd.DataFrame(verdict)
    passing = list(verdict[verdict.passes].model)

    out = os.path.join(ROOT, "runs", datetime.now().strftime("tree_lab_%Y%m%d_%H%M%S"))
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    import joblib
    final = sorted(set([f"lambdarank ({chosen_label})"] + passing))
    print("\ntraining the final model(s) on all data up to the latest date", flush=True)
    for name in final:
        if name.startswith("lambdarank ("):
            kind, params, cols = "lambdarank", dict(TREE), sets[name[len("lambdarank ("):-1]]
        else:
            (kind, params), cols = OTHERS[name], chosen
        train = df[df.target.notna()]
        m = fit(kind, params, train, cols)
        joblib.dump({"model": m, "kind": kind, "features": cols, "trained_to": str(train.exit_date.max().date()), "rows": len(train)}, os.path.join(out, "models", name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus") + ".joblib"))
        print(f"  saved {name}: trained on {len(train):,} stock-months up to {train.exit_date.max().date()}", flush=True)

    res.to_csv(os.path.join(out, "results.csv"), index=False)
    verdict.to_csv(os.path.join(out, "verdict.csv"), index=False)
    pd.DataFrame({"validation": imp_val, "later": imp_seen}).to_csv(os.path.join(out, "pattern_group_importance.csv"))
    gains.to_csv(os.path.join(out, "feature_gain.csv"), header=["share_of_gain"])
    ic_rows = {}
    for name in res.model.unique():
        col = "momentum" if name.startswith("12-1") else name
        ic_rows[name] = Mo.yearly_ic(df[df.date.dt.year.isin(years)], col)
    pd.DataFrame(ic_rows).to_csv(os.path.join(out, "yearly_rank_corr.csv"))

    L = ["# Ranked boosted trees and candlestick patterns: report\n"]
    L.append(f"Run finished {datetime.now():%d %b %Y %H:%M}, took {(time.time() - start_time) / 60:.0f} minutes, offline. Data up to {last_day.date()}.{' QUICK TEST RUN: small models and few years, not a real result.' if a.quick else ''}\n")
    L.append("## Verdict\n")
    L.append(f"- **Candlestick patterns:** {'they helped' if decisive else 'they did not help enough'}. Adding the 38 PDF patterns improved the ranker's predictions in {helped} of {len(imp_val)} validation years (needed {need}), and its average rank correlation went from {ic_base:.3f} to {ic_pat:.3f}.")
    if passing:
        L.append(f"- **Models that passed:** {', '.join(passing)}. Each beat momentum on the top 500 ({bar500:.1f}%) and the top 200 ({bar200:.1f}%), and kept at least {bar_ex5:.1f}% without its 5 best stocks.")
    else:
        L.append(f"- **No tree model passed.** None beat momentum on both the top 500 ({bar500:.1f}%) and the top 200 ({bar200:.1f}%) while keeping at least {bar_ex5:.1f}% without its 5 best stocks, all in 2010-2018. Momentum stays the strategy.")
    L.append(f"- {len(verdict)} models were tried. With that many tries, one can pass by luck, so a pass is a reason to paper-trade, not to invest.")
    L.append(f"- Saved for paper trading: {', '.join(final)}, retrained on all data up to {last_day.date()}.\n")
    L.append("## How it was tested\n")
    L.append("- Every month, each model ranks the 500 most-traded NSE stocks and the top 10 are bought, using the same backtest as the momentum baseline: Groww costs, slippage, tax, the 200-day market trend filter, circuit-lock rules, 5 trading days per month averaged.")
    L.append("- Walk-forward: each year's model is trained only on data that ended at least a month before that year starts.")
    L.append(f"- Decisions use 2010-2018 only. Results for {seen_range[0][:4]}-{seen_range[1][:4]} are shown for reference, but that period was already used for the locked test, so it is not a fair test any more.")
    L.append("- Candlestick patterns were read from daily candles, the timeframe the PDF patterns were designed for. For each stock the inputs are how often each pattern appeared in the last 5 trading days, plus bullish and bearish totals.\n")
    L.append("## Do the candlestick patterns help?\n")
    pi = pd.DataFrame({"year": imp_val.index, "improvement_from_patterns": imp_val.values})
    L.append("Drop in prediction quality when the pattern inputs are scrambled. Positive means the patterns were helping that year:\n")
    L.append(table(pi, ["year", "improvement_from_patterns"], {"year": "{:.0f}", "improvement_from_patterns": "{:+.4f}"}))
    top_pat = gains[gains.index.str.startswith("pat_")].head(8).reset_index()
    top_pat.columns = ["input", "share_of_model_reliance"]
    share = gains[gains.index.str.startswith("pat_")].sum()
    if ic_pat > ic_base and not decisive:
        L.append(f"The ranker with patterns scored a different accuracy ({ic_pat:.3f} vs {ic_base:.3f}), but scrambling the patterns barely changed it, so that difference came from the trees growing along a different path, not from the patterns themselves. Small changes like this moving the result is a sign of how unstable the ranker is.\n")
    L.append(f"The model leaned on the pattern inputs for {share:.0%} of its learning (share of total split gain). The patterns it used most:\n")
    L.append(table(top_pat, ["input", "share_of_model_reliance"], {"share_of_model_reliance": "{:.1%}"}))
    L.append("## All results\n")
    show = res.copy()
    cols = ["model", "features", "universe", "cagr", "cagr_ex5", "years_beat", "years", "worst_drop", "mean_rank_corr"]
    fmt = {"cagr": "{:.1f}%", "cagr_ex5": "{:.1f}%", "years_beat": "{:.0f}", "years": "{:.0f}", "worst_drop": "{:.1f}%", "mean_rank_corr": "{:.3f}"}
    L.append(f"Validation, 2010-2018 (decides). Yearly return after costs and tax; 'cagr ex5' is the same without the 5 best stocks. Vol-adjusted momentum made {voladj['validation']:.1f}% on the top 200.\n")
    L.append(table(show[show.period == "validation"], cols, fmt))
    L.append(f"Later period, {seen_range[0][:4]}-{seen_range[1][:4]} (already seen, reference only). Vol-adjusted momentum made {voladj['later, already seen']:.1f}% on the top 200.\n")
    L.append(table(show[show.period != "validation"], cols, fmt))
    L.append("## Pass check (2010-2018)\n")
    L.append(table(verdict, ["model", "features", "top500", "top500_without_top5", "top200", "passes"], {"top500": "{:.1f}%", "top500_without_top5": "{:.1f}%", "top200": "{:.1f}%"}))
    L.append("## Files\n")
    L.append("- `results.csv`, `verdict.csv`, `yearly_rank_corr.csv`, `pattern_group_importance.csv`, `feature_gain.csv`: the tables in full\n- `models/`: the final model(s), loadable with joblib\n")
    open(os.path.join(out, "report.md"), "w").write("\n".join(L))
    print(f"\nreport written to {os.path.join(out, 'report.md')}")


if __name__ == "__main__":
    main()
