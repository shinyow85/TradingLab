"""Downloads daily prices into data/. Run by GitHub Actions."""
import datetime, json, os
import pandas as pd
import yfinance as yf

SP500 = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
# Large Bursa Malaysia counters. Add more as "code name".
BURSA = """1155 Maybank;1295 Public Bank;1023 CIMB;5347 Tenaga;5225 IHH;8869 Press Metal;
5183 Petronas Chemicals;6947 CelcomDigi;4197 Sime Darby;5285 SD Guthrie;6033 Petronas Gas;
1066 RHB Bank;5819 Hong Leong Bank;4863 Telekom;6888 Axiata;3816 MISC;4065 PPB;4707 Nestle;
5681 Petronas Dagangan;6012 Maxis;4677 YTL;6742 YTL Power;1961 IOI;2445 KL Kepong;
5211 Sunway;3182 Genting;4715 Genting Malaysia;5326 99 Speed Mart"""

stocks = {}
for r in pd.read_csv(SP500).itertuples():
    stocks[r.Symbol.replace(".", "-")] = (r.Security, "sp500")
for item in BURSA.split(";"):
    code, name = item.strip().split(" ", 1)
    stocks[code + ".KL"] = (name, "bursa")

raw = yf.download(list(stocks), period="2y", interval="1d", auto_adjust=True,
                  group_by="ticker", progress=False)
os.makedirs("data", exist_ok=True)
summary = []
for sym, (name, market) in stocks.items():
    try:
        df = raw[sym][["Open", "High", "Low", "Close"]].dropna()
    except KeyError:
        continue
    if len(df) < 2:
        continue
    rows = [{"t": int(i.timestamp()), "o": round(o, 4), "h": round(h, 4),
             "l": round(l, 4), "c": round(c, 4)}
            for i, o, h, l, c in df.itertuples()]
    with open(f"data/{sym}.json", "w") as f:
        json.dump(rows, f)
    last, prev = rows[-1]["c"], rows[-2]["c"]
    summary.append({"symbol": sym, "name": name, "market": market,
                    "price": last, "change": (last / prev - 1) * 100})

# Fail rather than publish a mostly empty site if the download is blocked
if len(summary) < len(stocks) * 0.8:
    raise SystemExit(f"Only {len(summary)} of {len(stocks)} stocks downloaded")
now = datetime.datetime.now(datetime.timezone.utc).strftime("%d %b %Y %H:%M UTC")
with open("data/summary.json", "w") as f:
    json.dump({"updated": now, "stocks": summary}, f)
