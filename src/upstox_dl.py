import gzip
import json
import os
import sys
import time
import glob
import urllib.request
import urllib.error
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "data", "intraday5m_extra")
URL = "https://api.upstox.com/v3/historical-candle/{key}/minutes/5/{to}/{frm}"
START, END = "2022-01-01", "2026-10-07"
INDICES = ["Nifty 50", "Nifty Bank", "India VIX", "Nifty IT", "Nifty Auto", "Nifty Pharma", "Nifty FMCG", "Nifty Metal",
           "Nifty Realty", "Nifty Energy", "Nifty PSU Bank", "Nifty Fin Service", "Nifty Midcap 100", "NIFTY MID SELECT", "Nifty Infra", "Nifty Media"]
ETFS = ["NIFTYBEES", "BANKBEES"]


def targets(master):
    d = json.load(gzip.open(master))
    eq = {x["trading_symbol"]: x["instrument_key"] for x in d if x.get("segment") == "NSE_EQ" and x.get("instrument_type") == "EQ"}
    idx = {x["name"]: x["instrument_key"] for x in d if x.get("segment") == "NSE_INDEX"}
    have = set(os.path.basename(f)[:-8] for f in glob.glob(os.path.join(ROOT, "data", "clean", "intraday", "5m", "*.parquet")))
    daily = set(os.path.basename(f)[:-8] for f in glob.glob(os.path.join(ROOT, "data", "clean", "bhav", "*.parquet")))
    want = sorted(os.path.basename(f)[:-8] for f in glob.glob(os.path.join(ROOT, "data", "clean", "intraday", "15m", "*.parquet")))
    out, missing = {}, []
    for s in want:
        if s in have or s not in daily:
            continue
        k = eq.get(s.replace("_", "&"))
        if k:
            out[s] = k
        else:
            missing.append(s)
    for n in INDICES:
        if n in idx:
            out["IDX_" + n.upper().replace(" ", "_")] = idx[n]
        else:
            missing.append(n)
    for e in ETFS:
        if e in eq:
            out["ETF_" + e] = eq[e]
    return out, missing


def months():
    p = pd.period_range(START, END, freq="M")
    return [(str(max(x.start_time.date(), pd.Timestamp(START).date())), str(min(x.end_time.date(), pd.Timestamp(END).date()))) for x in p]


def fetch(key, frm, to, tries=6):
    url = URL.format(key=urllib.parse.quote(key, safe=""), to=to, frm=frm)
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "quant-research-client"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r).get("data", {}).get("candles", [])
        except urllib.error.HTTPError as e:
            if e.code == 400:
                return []
            time.sleep(2 ** i)
        except Exception:
            time.sleep(2 ** i)
    raise RuntimeError(f"failed {key} {frm}")


def one(name, key):
    path = os.path.join(OUT, name + ".parquet")
    if os.path.exists(path):
        return name, "exists"
    rows = []
    for frm, to in months():
        rows += fetch(key, frm, to)
        time.sleep(0.15)
    if not rows:
        return name, "empty"
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume", "oi"])
    df["ts"] = pd.to_datetime(df.ts).dt.tz_localize(None)
    df = df.drop(columns="oi").drop_duplicates("ts").set_index("ts").sort_index().astype("float32")
    df.to_parquet(path)
    return name, len(df)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tg, missing = targets(sys.argv[1])
    print(f"{len(tg)} instruments to fetch; not found in master: {missing}", flush=True)
    with ThreadPoolExecutor(4) as ex:
        for i, (n, r) in enumerate(ex.map(lambda kv: one(*kv), tg.items())):
            print(f"{i + 1}/{len(tg)} {n} {r}", flush=True)
