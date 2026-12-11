import csv
import glob
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CONF = os.path.expanduser("~/.config/quantlm/kite.json")
OUT = os.path.join(ROOT, "data", "kite5m")
API = "https://api.kite.trade"
START, END = "2015-01-01", "2026-10-07"
INDICES = {"IDX_NIFTY_50": "NIFTY 50", "IDX_NIFTY_BANK": "NIFTY BANK", "IDX_INDIA_VIX": "INDIA VIX"}


def headers():
    c = json.load(open(CONF))
    return {"X-Kite-Version": "3", "Authorization": f"token {c['api_key']}:{c['access_token']}"}


def get(url, h, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (400, 403):
                raise SystemExit(f"Kite refused the request ({e.code}): {e.read()[:300]!r}")
            time.sleep(2 ** i)
        except Exception:
            time.sleep(2 ** i)
    raise RuntimeError(url)


def tokens(h):
    rows = list(csv.DictReader(io.StringIO(get(f"{API}/instruments/NSE", h).decode())))
    eq = {r["tradingsymbol"]: r["instrument_token"] for r in rows if r["segment"] == "NSE" and r["instrument_type"] == "EQ"}
    ix = {r["tradingsymbol"]: r["instrument_token"] for r in rows if r["segment"] == "INDICES"}
    syms = set()
    for d in [os.path.join(ROOT, "data", "clean", "intraday", "5m"), os.path.join(ROOT, "data", "intraday5m_extra")]:
        syms |= {os.path.basename(f)[:-8] for f in glob.glob(os.path.join(d, "*.parquet")) if not os.path.basename(f).startswith(("IDX_", "ETF_"))}
    out = {s: eq[s.replace("_", "&")] for s in sorted(syms) if s.replace("_", "&") in eq}
    out.update({k: ix[v] for k, v in INDICES.items() if v in ix})
    missing = sorted(s for s in syms if s.replace("_", "&") not in eq)
    return out, missing


def spans():
    s, e = pd.Timestamp(START), pd.Timestamp(END)
    while s <= e:
        t = min(s + pd.Timedelta(days=99), e)
        yield s.strftime("%Y-%m-%d+09:00:00"), t.strftime("%Y-%m-%d+15:30:00")
        s = t + pd.Timedelta(days=1)


def one(name, token, h):
    path = os.path.join(OUT, name + ".parquet")
    if os.path.exists(path):
        return "exists"
    rows = []
    for frm, to in spans():
        d = json.loads(get(f"{API}/instruments/historical/{token}/5minute?from={frm}&to={to}", h))
        rows += d.get("data", {}).get("candles", [])
        time.sleep(0.36)
    if not rows:
        return "empty"
    df = pd.DataFrame([r[:6] for r in rows], columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df.ts).dt.tz_localize(None)
    df.drop_duplicates("ts").set_index("ts").sort_index().astype("float32").to_parquet(path)
    return len(df)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    h = headers()
    tk, missing = tokens(h)
    print(f"{len(tk)} instruments; not on Kite: {missing}", flush=True)
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        name = "IDX_NIFTY_50"
        d = json.loads(get(f"{API}/instruments/historical/{tk[name]}/5minute?from=2015-01-05+09:00:00&to=2015-01-06+15:30:00", h))
        c = d.get("data", {}).get("candles", [])
        print(name, len(c), "candles on 5-6 Jan 2015; first:", c[:1])
        sys.exit()
    for i, (n, t) in enumerate(tk.items()):
        print(f"{i + 1}/{len(tk)} {n} {one(n, t, h)}", flush=True)
