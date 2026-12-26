"""Downloads daily prices into data/. Run by GitHub Actions."""
import datetime, json, os
import pandas as pd
import yfinance as yf

SP500 = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
# The 50 FBM KLCI stocks from 21 Dec 2026, plus Genting and Genting Malaysia
BURSA = """1155 Maybank;1295 Public Bank;1023 CIMB;5347 Tenaga;5225 IHH;8869 Press Metal;
5183 Petronas Chemicals;6947 CelcomDigi;5285 SD Guthrie;6033 Petronas Gas;1066 RHB Bank;
5819 Hong Leong Bank;4863 Telekom;6888 Axiata;3816 MISC;4065 PPB;4707 Nestle;
5681 Petronas Dagangan;6012 Maxis;4677 YTL;6742 YTL Power;1961 IOI;2445 KL Kepong;
5211 Sunway;5398 Gamuda;5326 99 Speed Mart;5296 Mr DIY;1015 AMMB;5555 Sunway Healthcare;
5249 IOI Properties;2488 Alliance Bank;7277 Dialog;5337 Eco-Shop;0128 Frontken;
5209 Gas Malaysia;5227 IGB REIT;3336 IJM;0166 Inari;5878 KPJ Healthcare;3794 Malayan Cement;
3867 MPI;7084 QL Resources;4197 Sime Darby;5288 Sime Darby Property;5263 Sunway Construction;
5031 TIME dotCom;7113 Top Glove;2089 United Plantations;0097 ViTrox;5246 Westports;
3182 Genting;4715 Genting Malaysia"""

stocks = {}
for r in pd.read_csv(SP500).itertuples():
    stocks[r.Symbol.replace(".", "-")] = (r.Security, "sp500")
for item in BURSA.split(";"):
    code, name = item.strip().split(" ", 1)
    stocks[code + ".KL"] = (name, "bursa")

raw = yf.download(list(stocks), period="2y", interval="1d", auto_adjust=True,
                  group_by="ticker", progress=False)
os.makedirs("data", exist_ok=True)
summary, stats, unusual = [], {}, []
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
    close = df["Close"]
    volume = raw[sym]["Volume"].reindex(df.index)
    usual = volume.iloc[-21:-1].mean()
    recent = (pd.Timestamp.now() - df.index[-1].tz_localize(None)).days <= 7
    if recent and usual > 0 and volume.iloc[-1] >= 3 * usual:
        unusual.append({"symbol": sym, "name": name, "market": market,
                        "times": float(volume.iloc[-1] / usual),
                        "change": float((last / prev - 1) * 100),
                        "date": df.index[-1].strftime("%d %b %Y")})
    # Score only stocks with a full year of prices and a recent quote
    if len(close) >= 253 and (pd.Timestamp.now() - close.index[-1].tz_localize(None)).days <= 7:
        year = close.iloc[-253:]
        # Latest volume spike in 10 sessions: +1 if price rose that day, -1 if it fell
        ratio = volume / volume.shift(1).rolling(20).mean()
        spikes = close.pct_change().iloc[-10:][ratio.iloc[-10:] >= 3]
        spike = 0 if spikes.empty else (1 if spikes.iloc[-1] > 0 else -1)
        stats[sym] = {
            "spike": spike,
            "mom": (year.iloc[-22] / year.iloc[0] - 1) * 100,   # 12 months, skipping the latest
            "vol": year.pct_change().std() * 252 ** 0.5 * 100,  # yearly volatility
            "dd": (1 - year / year.cummax()).max() * 100,       # worst fall from a peak
            "up": bool(last > close.iloc[-200:].mean()),        # above 200-day average
            "market": market}
    summary.append({"symbol": sym, "name": name, "market": market,
                    "price": last, "change": (last / prev - 1) * 100})

# Rank within each market: rising trend required, then return, calmness and shallow falls
top = {}

def fill_gaps(t, i, price):
    """Calculate any missing figure from the latest annual statements."""
    def latest(table, *names):
        try:
            d = getattr(t, table)
            for n in names:
                if n in d.index:
                    v = d.loc[n].dropna()
                    if len(v):
                        return float(v.iloc[0])   # newest year comes first
        except Exception as e:
            print("No", table, e)
        return None
    equity = latest("balance_sheet", "Stockholders Equity")
    eps = latest("income_stmt", "Diluted EPS", "Basic EPS")
    if i.get("returnOnEquity") is None and equity and equity > 0:
        income = latest("income_stmt", "Net Income Common Stockholders", "Net Income")
        if income is not None:
            i["returnOnEquity"] = income / equity
    if i.get("debtToEquity") is None and equity and equity > 0:
        debt = latest("balance_sheet", "Total Debt")
        if debt is not None:
            i["debtToEquity"] = 100 * debt / equity
    if i.get("trailingPE") is None and eps:
        i["trailingPE"] = price / eps
    if i.get("freeCashflow") is None:
        i["freeCashflow"] = latest("cashflow", "Free Cash Flow")
    if i.get("trailingAnnualDividendYield") is None:
        try:
            d = t.dividends
            paid = float(d[d.index >= pd.Timestamp.now(tz=d.index.tz) - pd.Timedelta(days=365)].sum())
            i["trailingAnnualDividendYield"] = paid / price
            if i.get("payoutRatio") is None and eps and eps > 0:
                i["payoutRatio"] = paid / eps
        except Exception as e:
            print("No dividend history", e)
    return i

def fundamentals(symbols):
    """Scores 0-100 on five company measures. Missing data counts as a neutral 50."""
    rows = {}
    for s in symbols:
        t = yf.Ticker(s)
        try:
            i = dict(t.info)
        except Exception as e:
            print("No company data for", s, e)
            i = {}
        i = fill_gaps(t, i, float(raw[s]["Close"].dropna().iloc[-1]))
        rows[s] = {k: i.get(k) for k in ["sector", "returnOnEquity", "debtToEquity", "trailingPE",
                   "freeCashflow", "trailingAnnualDividendYield", "payoutRatio"]}
    f = pd.DataFrame.from_dict(rows, orient="index")
    for c in f.columns.drop("sector"):
        f[c] = pd.to_numeric(f[c], errors="coerce")
    fin = f["sector"] == "Financial Services"   # debt and cash flow don't compare for lenders
    pts = pd.DataFrame(index=f.index)
    pts["profit"] = f["returnOnEquity"].rank(pct=True) * 100
    pts["debt"] = f["debtToEquity"].mask(fin).rank(pct=True, ascending=False) * 100
    pe = f["trailingPE"].where(f["trailingPE"] > 0)
    sector = f["sector"].fillna("?")
    within = pe.groupby(sector).rank(pct=True, ascending=False)
    pts["value"] = within.where(pe.groupby(sector).transform("count") >= 3,
                                pe.rank(pct=True, ascending=False)) * 100
    pts.loc[f["trailingPE"] <= 0, "value"] = 0
    pts["cash"] = ((f["freeCashflow"] > 0) * 100.0).where(f["freeCashflow"].notna() & ~fin)
    y, p = f["trailingAnnualDividendYield"], f["payoutRatio"]
    div = pd.Series(50.0, index=f.index)
    div[y == 0] = 40
    div[(y > 0) & (p > 0) & (p <= 0.75)] = 100
    div[(y > 0.08) | (p > 1)] = 0
    pts["dividend"] = div
    f["fund"] = pts.fillna(50).mean(axis=1)
    return f

def num(v, scale=1):
    return None if pd.isna(v) else float(v) * scale

table = pd.DataFrame.from_dict(stats, orient="index")
for market, group in table.groupby("market"):
    g = group[group["up"].astype(bool) & (group["mom"] > 0)].copy()
    g["score"] = 100 * (0.4 * g["mom"].rank(pct=True)
                        + 0.3 * g["vol"].rank(pct=True, ascending=False)
                        + 0.3 * g["dd"].rank(pct=True, ascending=False))
    g = g.nlargest(40, "score")
    if len(g):
        g = g.join(fundamentals(g.index))
        g["score"] = 0.5 * g["score"] + 0.5 * g["fund"]
    g["score"] += g["spike"].map({1: 5, 0: 0, -1: -10})
    top[market] = [{"symbol": s, "name": stocks[s][0], "score": float(r.score), "spike": int(r.spike), "fund": float(r.fund),
                    "roe": num(r.returnOnEquity, 100), "de": num(r.debtToEquity),
                    "pe": num(r.trailingPE), "fcf": num(r.freeCashflow),
                    "yield": num(r.trailingAnnualDividendYield, 100),
                    "mom": float(r.mom), "vol": float(r.vol), "dd": float(r.dd)}
                   for s, r in g.nlargest(10, "score").iterrows()]

unusual.sort(key=lambda x: -x["times"])
# Disclosed insider dealings, for US stocks that are unusual or in the Top 10 only
watch = {x["symbol"] for x in unusual + top.get("sp500", []) if stocks[x["symbol"]][1] == "sp500"}
insiders, failed = [], 0
for sym in sorted(watch)[:60]:
    try:
        t = yf.Ticker(sym).insider_transactions
        if t is None or t.empty:
            continue
        t = t[pd.to_datetime(t["Start Date"]) >= pd.Timestamp.now() - pd.Timedelta(days=90)]
        for _, r in t.iterrows():
            insiders.append({"symbol": sym, "date": pd.to_datetime(r["Start Date"]).strftime("%Y-%m-%d"),
                             "who": str(r["Insider"]), "role": str(r["Position"]),
                             "what": str(r["Text"] or "Not described"),
                             "shares": float(r["Shares"]) if pd.notna(r["Shares"]) else 0})
    except Exception as e:
        failed += 1
        print("No insider data for", sym, e)
insiders.sort(key=lambda x: x["date"], reverse=True)

missing = set(stocks) - {x["symbol"] for x in summary}
print("No prices for:", sorted(x for x in missing if x.endswith(".KL")) or "no Bursa stocks")

# Fail rather than publish a mostly empty site if the download is blocked
if len(summary) < len(stocks) * 0.8:
    raise SystemExit(f"Only {len(summary)} of {len(stocks)} stocks downloaded")
now = datetime.datetime.now(datetime.timezone.utc).strftime("%d %b %Y %H:%M UTC")
with open("data/summary.json", "w") as f:
    json.dump({"updated": now, "stocks": summary, "top": top,
               "unusual": unusual, "insiders": insiders[:200], "insider_failed": failed}, f)
