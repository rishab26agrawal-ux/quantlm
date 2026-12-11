import io
import os
import sys
import time
import zipfile
import urllib.request
import urllib.error
import numpy as np
import pandas as pd
from tt_data import files, grid, read, LOCK_END

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "data", "nse_fo")
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
OLD = "https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{y}/{m}/fo{d}{m}{y}bhav.csv.zip"
NEW = "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
SWITCH = pd.Timestamp("2024-07-08")


def fetch(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*", "Referer": "https://www.nseindia.com/"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 * (i + 1))
        except Exception:
            time.sleep(2 * (i + 1))
    return None


def urls(day):
    old = OLD.format(y=day.year, m=day.strftime("%b").upper(), d=day.strftime("%d"))
    new = NEW.format(ymd=day.strftime("%Y%m%d"))
    return [new, old] if day >= SWITCH else [old, new]


def parse(raw, day, spot):
    z = zipfile.ZipFile(io.BytesIO(raw))
    d = pd.read_csv(z.open(z.namelist()[0]))
    if "SYMBOL" in d.columns:
        d = d[(d.SYMBOL.str.strip() == "NIFTY") & (d.INSTRUMENT.str.strip() == "OPTIDX")]
        out = pd.DataFrame(dict(expiry=pd.to_datetime(d.EXPIRY_DT.str.strip(), format="%d-%b-%Y"), strike=d.STRIKE_PR, typ=d.OPTION_TYP.str.strip(),
                                o=d.OPEN, h=d.HIGH, l=d.LOW, c=d.CLOSE, vol=d.CONTRACTS, oi=d.OPEN_INT, lot=np.nan))
    else:
        d = d[(d.TckrSymb == "NIFTY") & (d.FinInstrmTp == "IDO")]
        out = pd.DataFrame(dict(expiry=pd.to_datetime(d.XpryDt), strike=d.StrkPric, typ=d.OptnTp, o=d.OpnPric, h=d.HghPric, l=d.LwPric,
                                c=d.ClsPric, vol=d.TtlTradgVol, oi=d.OpnIntrst, lot=d.NewBrdLotQty))
    ex = sorted(e for e in out.expiry.unique() if e >= day)[:3]
    out = out[out.expiry.isin(ex) & (out.strike >= spot * 0.93) & (out.strike <= spot * 1.07)].copy()
    out["date"] = day
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    fl = files()
    days, idx = grid(fl, LOCK_END)
    x = read(fl["IDX_NIFTY_50"], idx, len(days))
    spot = pd.Series(x[:, 0, 0], index=days)
    path = os.path.join(OUT, "nifty_options.parquet")
    have = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame()
    done = set(have.date.unique()) if len(have) else set()
    parts, miss = [have] if len(have) else [], []
    for i, day in enumerate(days):
        if day in done:
            continue
        raw = None
        for u in urls(day):
            raw = fetch(u)
            if raw:
                break
        if raw is None:
            miss.append(day)
        else:
            parts.append(parse(raw, day, float(spot[day])))
        time.sleep(0.3)
        if (i + 1) % 50 == 0 or i == len(days) - 1:
            pd.concat(parts, ignore_index=True).to_parquet(path, index=False)
            print(f"{i + 1}/{len(days)} {day.date()} missing {len(miss)}", flush=True)
    pd.Series(miss, dtype="datetime64[ns]").to_csv(os.path.join(OUT, "missing_days.csv"), index=False)
    print("done", len(miss), "missing", flush=True)


if __name__ == "__main__":
    main()
