import gc
import os
import sys
from datetime import datetime
import numpy as np
import pandas as pd
import qdata

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MARKER = os.path.join(ROOT, "runs", "LOCKED_TEST_DONE.txt")
TEST = ("2019-01-01", "2026-10-08")
DRY = ("2010-01-01", "2018-12-31")
RANKER = "rank_c"
SLEEVES = [1, 5, 9, 13, 17]
SLIPS = (("0.1% slippage", 0.001), ("0.3% slippage", 0.003))


def main(mode):
    run = mode == "--run"
    if run:
        if os.path.exists(MARKER):
            sys.exit("locked test already run: " + open(MARKER).read())
        qdata.HARD_CAP = TEST[1]
    start, end = TEST if run else DRY
    import features
    fname = "features_full.parquet" if run else "features_dry.parquet"
    features.build(fname)
    gc.collect()
    import baseline as B
    import models as Mo
    import bt
    if run and B.dates[-1] < pd.Timestamp(TEST[1]) - pd.Timedelta(days=7):
        sys.exit("panels do not reach the end of the test period")
    df = pd.read_parquet(os.path.join(features.OUT, fname))
    df["momentum"] = df["mom_12_1_raw"]
    df["ranker"] = np.nan
    kind, params = Mo.SETTINGS[RANKER]
    train_info = []
    for y in range(int(start[:4]), int(end[:4]) + 1):
        test = df[df.date.dt.year == y]
        first = test.date.min()
        train = df[(df.exit_date <= first - pd.DateOffset(months=1)) & df.target.notna()]
        m = Mo.fit(kind, params, train)
        df.loc[test.index, "ranker"] = m.predict(Mo.design(test, kind))
        train_info.append(dict(year=y, train_from=train.date.min().date(), last_label_end=train.exit_date.max().date(), first_prediction=first.date(), rows=len(train)))
        print(f"ranker trained for {y}: {len(train)} rows, last label ends {train.exit_date.max().date()}, first prediction {first.date()}", flush=True)
    block = B.make_block(*B.build_blocks())
    setup = B.Setup(500)
    ew = B.yearly(setup.idx, start, end)
    si = B.dates.searchsorted(pd.Timestamp(start))
    ei = B.dates.searchsorted(pd.Timestamp(end), side="right") - 1

    def momentum(blk, slip, log=None):
        return B.run(setup, "mom", start, end, log=log, env=B.ENV_REAL, block=blk, slip=slip)

    def ranker(blk, slip, log=None):
        fn = Mo.score_signal(setup, df, "ranker", blk)
        return bt.combine([bt.run_sleeve(B.ENV_REAL, fn, k, si, ei, slip=slip, log=log) for k in SLEEVES])

    rows, yearly = [], {}
    names = np.array(B.P["close"].columns)
    for name, runner in (("12-1 momentum", momentum), ("LambdaRank ranker", ranker)):
        for label, slip in SLIPS:
            log = []
            curve, cagr, dd = runner(block, slip, log)
            top5, _ = B.contributors(log)
            excl = np.zeros(B.M, bool)
            excl[top5] = True
            _, cagr_ex5, _ = runner(lambda s, t: block(s, t) | excl, slip)
            yr = B.yearly(curve, start, end)
            rows.append(dict(strategy=name, costs=label, cagr_pct=cagr * 100, cagr_without_top5_pct=cagr_ex5 * 100,
                             years_beating_index=int((yr.values > ew.values).sum()), years=len(yr), worst_drawdown_pct=dd * 100,
                             top5=", ".join(names[top5])))
            if slip == 0.001:
                yearly[name] = yr * 100
            print(f"{name}, {label}: {cagr*100:.1f}% (without top 5: {cagr_ex5*100:.1f}%), beat index {rows[-1]['years_beating_index']}/{len(yr)}, worst drop {dd*100:.1f}%", flush=True)
    yearly["equal-weight index"] = ew * 100
    res = pd.DataFrame(rows)
    yearly = pd.DataFrame(yearly)
    window = df[(df.date >= start) & (df.date <= end)]
    ic = pd.DataFrame({"12-1 momentum": Mo.yearly_ic(window, "momentum"), "LambdaRank ranker": Mo.yearly_ic(window, "ranker")})
    index_cagr = B.ew_stats(setup, start, end) * 100
    tag = "locked_test" if run else "locked_test_dry"
    out = os.path.join(ROOT, "runs", datetime.now().strftime(f"{tag}_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    res.to_csv(os.path.join(out, "result.csv"), index=False)
    yearly.to_csv(os.path.join(out, "yearly.csv"))
    ic.to_csv(os.path.join(out, "rank_correlation.csv"))
    pd.DataFrame(train_info).to_csv(os.path.join(out, "ranker_train_windows.csv"), index=False)
    if run:
        with open(MARKER, "w") as f:
            f.write(f"{datetime.now().isoformat()} {out}\n")
    else:
        os.remove(os.path.join(features.OUT, fname))
    pd.set_option("display.width", 220)
    print(res.round(1).to_string(index=False))
    print(f"\nequal-weight index CAGR (no costs or tax): {index_cagr:.1f}%")
    print("\nyear by year, 0.1% slippage (%)")
    print(yearly.round(1).to_string())
    print("\nyearly rank correlation with next-month return")
    print(ic.round(3).to_string())
    print("saved to", out)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("--run", "--dry"):
        sys.exit("usage: python src/locked_test.py --dry | --run")
    main(sys.argv[1])
