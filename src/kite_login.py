import hashlib
import json
import os
import sys
import urllib.parse
import urllib.request

CONF = os.path.expanduser("~/.config/quantlm/kite.json")


def main():
    c = json.load(open(CONF))
    if len(sys.argv) < 2:
        print(f"https://kite.zerodha.com/connect/login?v=3&api_key={c['api_key']}")
        return
    rt = sys.argv[1].split("request_token=")[-1].split("&")[0]
    cs = hashlib.sha256((c["api_key"] + rt + c["api_secret"]).encode()).hexdigest()
    data = urllib.parse.urlencode({"api_key": c["api_key"], "request_token": rt, "checksum": cs}).encode()
    req = urllib.request.Request("https://api.kite.trade/session/token", data=data, headers={"X-Kite-Version": "3"})
    r = json.load(urllib.request.urlopen(req))
    c["access_token"] = r["data"]["access_token"]
    with open(CONF, "w") as f:
        json.dump(c, f)
    os.chmod(CONF, 0o600)
    print("access token saved; valid until about 6 am tomorrow")


if __name__ == "__main__":
    main()
