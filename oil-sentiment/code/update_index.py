#!/usr/bin/env python3
"""
Oil Investors' Sentiment Index: monthly update.

Replicates the oil sentiment index of
  Anastasiou, D., Ftiti, Z., Louhichi, W., Rizos, A., Stratopoulou, A. (2025),
  "The influence of oil investors' sentiment on inflation dynamics and uncertainty",
  Energy Economics 142, 108097. https://doi.org/10.1016/j.eneco.2024.108097

The index is the residual of an OLS regression of the monthly % change in the Brent
price on the previous month's % changes of a set of oil-market fundamentals
(demand, supply and financial/speculative factors). Its volatility is the conditional
standard deviation from a GARCH(1,1) model of the index.

Every run downloads all inputs from their public sources, re-estimates both models on
the full sample (1998m3 to the latest month with complete data), runs validation checks
and only then writes the output files. If any check fails the script exits with an error
and nothing is written, so the website keeps the last good vintage.

The four FRED series (Brent, IGREA, 3-month T-bill, industrial production) come from the
official FRED API, which needs a free key in the environment variable FRED_API_KEY
(https://fredaccount.stlouisfed.org/apikeys). FRED's website has refused automated CSV
downloads since December 2026.

usage:
  FRED_API_KEY=... python update_index.py --site-dir oil-sentiment [--config oil-sentiment/code/config.json]
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.signal import lfilter

UA = "Mozilla/5.0 (compatible; oil-sentiment-index-updater; +https://anastasioud.github.io/oil-sentiment/)"
START = pd.Period("1998-03", "M")   # first month of the published index

# --------------------------------------------------------------------------------------
# Downloads
# --------------------------------------------------------------------------------------
SESSION = requests.Session()
SESSION.headers["User-Agent"] = UA

FRED_API = "https://api.stlouisfed.org/fred/series/observations"
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"


def fred_key() -> str:
    return os.environ.get("FRED_API_KEY", "").strip()


def redact(text: str) -> str:
    """Keep the FRED API key out of error messages and logs."""
    key = fred_key()
    return text.replace(key, "***") if key else text


def error_detail(r: requests.Response) -> str:
    """Reason given in a JSON error body (the FRED API explains a bad or missing key this way)."""
    try:
        body = r.json()
    except ValueError:
        return ""
    msg = body.get("error_message", "") if isinstance(body, dict) else ""
    return f" ({msg})" if msg else ""


def get(url: str, *, tries: int = 4, timeout: int = 120, **kw) -> requests.Response:
    last = None
    for k in range(tries):
        try:
            r = SESSION.get(url, timeout=timeout, **kw)
            if r.status_code == 200 and r.content:
                return r
            last = RuntimeError(f"HTTP {r.status_code} for {url}{error_detail(r)}")
        except requests.RequestException as e:  # network hiccup
            last = e
        time.sleep(3 * (k + 1))
    raise RuntimeError(redact(f"download failed: {url}: {last}"))


def fred(series_id: str) -> pd.Series:
    """Monthly FRED series: from the official FRED API when FRED_API_KEY is set, otherwise
    from the fredgraph CSV endpoint (which has refused automated downloads since December 2026)."""
    key = fred_key()
    if key:
        r = get(FRED_API, params={"series_id": series_id, "api_key": key, "file_type": "json"})
        obs = r.json().get("observations") or []
        if not obs:
            raise RuntimeError(f"FRED API returned no observations for {series_id}")
        d = pd.DataFrame(obs)[["date", "value"]]
    else:
        print(f"warning: FRED_API_KEY is not set; trying the fredgraph CSV endpoint for {series_id}",
              file=sys.stderr)
        r = get(FRED_CSV.format(series_id))
        d = pd.read_csv(io.StringIO(r.text))
    d.columns = ["date", series_id]
    d["date"] = pd.PeriodIndex(pd.to_datetime(d["date"]), freq="M")
    s = pd.to_numeric(d.set_index("date")[series_id], errors="coerce").dropna()
    return s.rename(series_id)


def gpr() -> pd.Series:
    """Caldara & Iacoviello (2022) geopolitical risk index, monthly."""
    r = get("https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls")
    d = pd.read_excel(io.BytesIO(r.content), engine="xlrd")
    d["month"] = pd.PeriodIndex(pd.to_datetime(d["month"]), freq="M")
    return pd.to_numeric(d.set_index("month")["GPR"], errors="coerce").dropna().rename("GPR")


def eia_steo(ids: list[str]) -> dict:
    """EIA Short-Term Energy Outlook bulk file: returns {id: (series, lastHistoricalPeriod)}
    plus the STEO release month."""
    r = get("https://www.eia.gov/opendata/bulk/STEO.zip", timeout=300)
    out, release = {}, None
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        name = [n for n in z.namelist() if n.upper().endswith(".TXT")][0]
        with z.open(name) as f:
            for line in f:
                d = json.loads(line)
                sid = d.get("series_id")
                if sid in ids:
                    s = pd.Series({pd.Period(f"{k[:4]}-{k[4:6]}", "M"): v for k, v in d["data"]}).sort_index()
                    out[sid] = (pd.to_numeric(s, errors="coerce").dropna(),
                                pd.Period(f"{d['lastHistoricalPeriod'][:4]}-{d['lastHistoricalPeriod'][4:6]}", "M"))
                    release = pd.Period(pd.Timestamp(d["last_updated"][:10]), "M")
    missing = set(ids) - set(out)
    if missing:
        raise RuntimeError(f"STEO series not found: {missing}")
    return {"series": out, "release": release}


def worldbank_gold() -> pd.Series:
    """World Bank Commodity Price Data (Pink Sheet): gold, US$/troy oz, monthly average."""
    page = get("https://www.worldbank.org/en/research/commodity-markets").text
    links = sorted(set(re.findall(r'https?://[^"\']*CMO-Historical-Data-Monthly[^"\']*\.xlsx', page)))
    if not links:
        raise RuntimeError("Pink Sheet link not found on the World Bank commodity-markets page")
    r = get(links[0])
    d = pd.read_excel(io.BytesIO(r.content), sheet_name="Monthly Prices", header=None)
    hdr = d.iloc[4].astype(str).str.strip().tolist()
    col = hdr.index("Gold")
    rows = d.iloc[6:, [0, col]].dropna()
    rows = rows[rows[0].astype(str).str.match(r"^\d{4}M\d{2}$")]
    idx = pd.PeriodIndex([f"{x[:4]}-{x[5:7]}" for x in rows[0].astype(str)], freq="M")
    return pd.Series(pd.to_numeric(rows[col], errors="coerce").to_numpy(), index=idx, name="GOLD").dropna()


def yahoo_month_end(symbol: str, today: dt.date) -> pd.Series:
    """Last daily close of each complete calendar month (Yahoo Finance chart endpoint)."""
    p1 = int(dt.datetime(1996, 1, 1).timestamp())
    p2 = int(dt.datetime.combine(today + dt.timedelta(days=1), dt.time()).timestamp())
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{requests.utils.quote(symbol)}"
           f"?interval=1d&period1={p1}&period2={p2}&events=history")
    j = get(url, headers={"User-Agent": "Mozilla/5.0"}).json()["chart"]["result"][0]
    ts = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None)
    s = pd.Series(j["indicators"]["quote"][0]["close"], index=ts, dtype=float).dropna()
    s = s.groupby(s.index.to_period("M")).last()
    current = pd.Period(today, "M")
    return s[s.index < current]          # complete months only


# --------------------------------------------------------------------------------------
# Data assembly
# --------------------------------------------------------------------------------------
VARS = ["OIL_PRICE", "SHIPPING", "INVENTORIES", "OPEC_PRODUCTION", "GOLD", "SP500",
        "TBILL3M", "USDX", "INDPRO", "GPR"]

SOURCES = {
    "OIL_PRICE": "Brent crude oil spot price, US$/bbl, monthly average (EIA via FRED: MCOILBRENTEU)",
    "SHIPPING": "Index of Global Real Economic Activity based on dry-bulk shipping rates (Kilian, 2009; FRED: IGREA), first difference",
    "INVENTORIES": "U.S. end-of-month commercial crude oil and petroleum products inventories excl. SPR, million bbl (EIA STEO: PASC_US)",
    "OPEC_PRODUCTION": "OPEC crude oil production, million bbl/day (EIA STEO: COPR_OPEC)",
    "GOLD": "Gold price, US$/troy oz, monthly average (World Bank Pink Sheet)",
    "SP500": "S&P 500 index, last close of the month (Yahoo Finance: ^GSPC)",
    "TBILL3M": "3-month Treasury bill secondary market rate, % (Federal Reserve via FRED: TB3MS)",
    "USDX": "U.S. Dollar Index (ICE DXY), last close of the month (Yahoo Finance: DX-Y.NYB)",
    "INDPRO": "Industrial production index, seasonally adjusted (Federal Reserve G.17 via FRED: INDPRO)",
    "GPR": "Geopolitical risk index (Caldara and Iacoviello, 2022)",
}


def download_all(today: dt.date, cfg: dict) -> tuple[pd.DataFrame, dict]:
    log = {}
    s = {}
    s["OIL_PRICE"] = fred("MCOILBRENTEU")
    if cfg.get("shipping", "igrea") == "bdi_csv":
        b = pd.read_csv(cfg["bdi_csv_path"])  # columns: month (YYYY-MM), bdi (month-end)
        s["SHIPPING"] = pd.Series(b["bdi"].to_numpy(float), index=pd.PeriodIndex(b["month"], freq="M"))
    else:
        s["SHIPPING"] = fred("IGREA")
    st = eia_steo(["STEO.PASC_US.M", "STEO.COPR_OPEC.M"])
    release = st["release"]
    inv, inv_last_hist = st["series"]["STEO.PASC_US.M"]
    opec, opec_last_hist = st["series"]["STEO.COPR_OPEC.M"]
    # never use STEO forecasts: keep months strictly before the STEO release month
    s["INVENTORIES"] = inv[inv.index < release]
    s["OPEC_PRODUCTION"] = opec[opec.index < release]
    log["steo_release"] = str(release)
    log["steo_last_historical"] = {"INVENTORIES": str(inv_last_hist), "OPEC_PRODUCTION": str(opec_last_hist)}
    s["GOLD"] = worldbank_gold()
    s["SP500"] = yahoo_month_end("^GSPC", today)
    s["TBILL3M"] = fred("TB3MS")
    s["USDX"] = yahoo_month_end("DX-Y.NYB", today)
    s["INDPRO"] = fred("INDPRO")
    s["GPR"] = gpr()
    current = pd.Period(today, "M")
    for k in s:
        s[k] = s[k][s[k].index < current].astype(float)
        log.setdefault("last_month", {})[k] = str(s[k].index.max())
    panel = pd.DataFrame(s).sort_index()
    panel = panel[panel.index >= pd.Period("1996-01", "M")]
    return panel, log


# --------------------------------------------------------------------------------------
# Index construction
# --------------------------------------------------------------------------------------
def changes(panel: pd.DataFrame, shipping_mode: str) -> pd.DataFrame:
    ch = (panel / panel.shift(1) - 1.0) * 100.0
    if shipping_mode == "igrea":   # IGREA is a % deviation from trend (can be negative): use differences
        ch["SHIPPING"] = panel["SHIPPING"].diff()
    return ch


def design(panel: pd.DataFrame, timing: str, shipping_mode: str) -> tuple[pd.Series, pd.DataFrame]:
    ch = changes(panel, shipping_mode)
    X = pd.DataFrame(index=ch.index)
    for v in VARS:
        contemporaneous = timing == "paper" and v in ("INVENTORIES", "OPEC_PRODUCTION")
        X[f"{'' if contemporaneous else 'L.'}d_{v}"] = ch[v] if contemporaneous else ch[v].shift(1)
    y = ch["OIL_PRICE"].rename("d_OIL_PRICE")
    return y, X


def estimate_index(panel: pd.DataFrame, timing: str, shipping_mode: str, end: pd.Period | None = None):
    y, X = design(panel, timing, shipping_mode)
    d = pd.concat([y, X], axis=1)
    d = d[d.index >= START]
    if end is not None:
        d = d[d.index <= end]
    d = d.dropna()
    res = sm.OLS(d[y.name], sm.add_constant(d.drop(columns=y.name))).fit(cov_type="HC1")
    return res.resid.rename("oil_sentiment"), res


def last_complete_month(panel: pd.DataFrame, timing: str, shipping_mode: str) -> pd.Period:
    y, X = design(panel, timing, shipping_mode)
    ok = pd.concat([y, X], axis=1).dropna()
    return ok.index.max()


def garch11_eviews(y: np.ndarray, lam: float = 0.7):
    """GARCH(1,1) with a constant mean and normal errors, presample variance set by
    EViews' exponential-smoothing backcast (lambda = 0.7). Returns (params, cond. sd)."""
    T = len(y)
    w = lam ** np.arange(T)            # weight lam^(k-1) on e2_k, k = 1..T

    def filt(p):
        c, om, a, b = p
        e2 = (y - c) ** 2
        s0 = lam ** T * e2.mean() + (1 - lam) * np.sum(w * e2)
        x = om + a * np.concatenate(([s0], e2[:-1]))
        h, _ = lfilter([1.0], [1.0, -b], x, zi=[b * s0])
        return h, e2

    def nll(p):
        c, om, a, b = p
        if om <= 0 or a < 0 or b < 0 or a + b >= 0.9999:
            return 1e12
        h, e2 = filt(p)
        if np.any(h <= 0):
            return 1e12
        return 0.5 * np.sum(np.log(2 * np.pi) + np.log(h) + e2 / h)

    v = y.var()
    best = None
    for start in ([y.mean(), 0.2 * v, 0.10, 0.70], [y.mean(), 0.5 * v, 0.20, 0.30],
                  [0.0, 0.05 * v, 0.05, 0.90], [y.mean(), 0.8 * v, 0.10, 0.10]):
        r = minimize(nll, start, method="Nelder-Mead",
                     options={"maxiter": 40000, "maxfev": 40000, "xatol": 1e-9, "fatol": 1e-10})
        if best is None or r.fun < best.fun:
            best = r
    h, _ = filt(best.x)
    return {"c": best.x[0], "omega": best.x[1], "alpha": best.x[2], "beta": best.x[3],
            "loglik": -best.fun}, np.sqrt(h)


# --------------------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------------------
# Major oil-market events shaded in the charts. The first six follow Figure 3 of the article
# (periods read from the figure); the last one marks Russia's invasion of Ukraine.
EVENTS = [
    {"start": "2000-04", "end": "2000-10", "label": "Production falls", "long": "production falls in the early 2000s due to lack of investment"},
    {"start": "2008-01", "end": "2008-12", "label": "Global Financial Crisis", "long": "the 2008 global financial crisis"},
    {"start": "2010-10", "end": "2011-01", "label": "Arab Spring", "long": "the Arab Spring"},
    {"start": "2014-11", "end": "2015-03", "label": "Yemen intervention", "long": "the Saudi Arabian-led intervention in Yemen"},
    {"start": "2018-08", "end": "2018-12", "label": "Excess supply", "long": "excessive supply by oil-producing countries"},
    {"start": "2019-11", "end": "2020-12", "label": "COVID-19", "long": "the outbreak of the COVID-19 pandemic"},
    {"start": "2022-02", "end": "2022-02", "label": "Ukraine", "long": "Russia's invasion of Ukraine"},
]


# --------------------------------------------------------------------------------------
# Monthly note: a short commentary written from the latest release (data-driven only)
# --------------------------------------------------------------------------------------
ORD_WORDS = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh",
             8: "eighth", 9: "ninth", 10: "tenth", 11: "eleventh", 12: "twelfth"}


def _ord(n: int) -> str:
    if n in ORD_WORDS:
        return ORD_WORDS[n]
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def _signed(x: float) -> str:
    if abs(x) < 0.05:
        return "0.0"
    return ("+" if x > 0 else "−") + f"{abs(x):.1f}"


def _span(a: pd.Period, b: pd.Period) -> str:
    if a == b:
        return a.strftime("%B")
    if a.year == b.year:
        return f"{a.strftime('%B')}–{b.strftime('%B')}"
    return f"{a.strftime('%B %Y')}–{b.strftime('%B %Y')}"


def make_note(idx: pd.DataFrame) -> dict:
    s = idx["oil_sentiment"]
    vol = idx["oil_sentiment_volatility"]
    pre = idx["preliminary"].astype(bool)
    L, P = idx.index[-1], idx.index[-2]
    v, vp = float(s.iloc[-1]), float(s.iloc[-2])
    d = v - vp
    first = idx.index[0]
    since = str(first.year)
    rank_hi = int((s > v).sum()) + 1            # 1 = highest
    rank_lo = int((s < v).sum()) + 1            # 1 = lowest
    prev_hi = int((s > vp).sum()) + 1
    prev_lo = int((s < vp).sum()) + 1
    pct = round(100 * float((s.iloc[:-1] < v).mean()))
    month, pmonth = L.strftime("%B %Y"), P.strftime("%B")
    parts = []

    # 1) headline move
    def extreme(rh, rl):
        if rh <= 10:
            return "highest" if rh == 1 else f"{_ord(rh)}-highest"
        if rl <= 10:
            return "lowest" if rl == 1 else f"{_ord(rl)}-lowest"
        return ""
    cur_ext = extreme(rank_hi, rank_lo)
    prev_ext = extreme(prev_hi, prev_lo) if min(prev_hi, prev_lo) <= 5 else ""
    cur_tag = f", the {cur_ext} reading since {since}," if cur_ext else ""
    if prev_ext:
        prev_tag = f", itself the {prev_ext}" if cur_ext else f", which was the {prev_ext} reading since {since}"
    else:
        prev_tag = ""
    if v > 0 >= vp:
        head = f"Oil sentiment turned positive at {_signed(v)}{cur_tag or ','} from {_signed(vp)} in {pmonth}{prev_tag}"
    elif v < 0 <= vp:
        head = f"Oil sentiment turned negative at {_signed(v)}{cur_tag or ','} from {_signed(vp)} in {pmonth}{prev_tag}"
    elif abs(d) < 3:
        head = f"Oil sentiment was broadly stable at {_signed(v)}{cur_tag.rstrip(',')} ({_signed(vp)} in {pmonth}{prev_tag})"
    else:
        if v > 0:
            verb = "jumped" if d >= 10 else "rose" if d > 0 else "cooled" if d <= -10 else "eased"
        else:
            verb = "recovered" if d >= 10 else "improved" if d > 0 else "slumped" if d <= -10 else "fell"
        head = f"Oil sentiment {verb} to {_signed(v)}{cur_tag} from {_signed(vp)} in {pmonth}{prev_tag}"
    # streak of the same sign
    sign = np.sign(s.to_numpy())
    k = 1
    while k < len(sign) and sign[-1 - k] == sign[-1] != 0:
        k += 1
    if sign[-1] != 0 and k >= 3 and np.sign(vp) == sign[-1]:
        word = "positive" if v > 0 else "negative"
        head += f", and it has now been {word} for {ORD_WORDS.get(k, str(k))} consecutive months" if k > 12 else \
                f", and it stayed {word} for a {ORD_WORDS[k]} consecutive month"
    parts.append(head + ".")
    if rank_hi > 10 and rank_lo > 10:
        if pct >= 70:
            parts.append(f"At this level it is higher than {pct}% of all months since {first.strftime('%B %Y')}.")
        elif pct <= 30:
            parts.append(f"At this level it is lower than {100 - pct}% of all months since {first.strftime('%B %Y')}.")
        elif abs(v) < 2:
            parts.append("That is close to its long-run average of zero.")

    # 2) volatility
    w, wp = float(vol.iloc[-1]), float(vol.iloc[-2])
    med = float(vol.median())
    dv = w - wp
    vverb = "jumped" if dv >= 3 else "rose" if dv >= 0.5 else "eased" if dv <= -0.5 else "held"
    vtxt = f"Volatility {vverb} {'at' if vverb == 'held' else 'to'} {w:.1f}"
    vrank = int((vol > w).sum()) + 1
    higher = vol[(vol > w) & (vol.index < L)]
    quals = []
    if len(higher) and (L - higher.index[-1]).n > 12:
        quals.append(f"its highest since {higher.index[-1].strftime('%B %Y')}")
    if vrank <= 10:
        quals.append("the highest on record" if vrank == 1 else f"the {_ord(vrank)}-highest on record")
    if not quals:
        if w >= 1.5 * med:
            quals.append(f"well above its long-run median of {med:.1f}")
        elif w <= 0.85 * med:
            quals.append(f"below its long-run median of {med:.1f}")
        else:
            quals.append(f"close to its long-run median of {med:.1f}")
    vtxt += ", " + " and ".join(quals)
    high_vol = w >= 1.5 * med
    if high_vol:
        vtxt += ": the oil market is optimistic but nervous" if v > 0 else ": pessimism comes with unusual nervousness"
    elif w <= 0.85 * med:
        vtxt += ": market conditions are calm"
    parts.append(vtxt + ".")

    # 3) what the article's estimates imply (average historical responses, not a forecast)
    if v > 0:
        link = "In our Energy Economics estimates, positive sentiment shocks lift EU headline inflation over the following twelve months"
        if vp < 0:
            link += ", and the pass-through is strongest when, as now, they follow a low-sentiment period"
    else:
        link = ("In our Energy Economics estimates, oil sentiment and EU headline inflation move together over the "
                "following twelve months, so readings below zero lean against inflation")
    parts.append(link + ".")
    if high_vol:
        parts.append("Volatility spikes, by contrast, tend to weigh on inflation five to eight months later, "
                     "so the two forces now pull in opposite directions." if v > 0 else
                     "Volatility spikes also tend to weigh on inflation five to eight months later, "
                     "so both point to softer price pressure.")

    # 4) data caveat
    if pre.iloc[-1]:
        pm = idx.index[pre.to_numpy()]
        parts.append(f"The {_span(pm[0], pm[-1])} readings are preliminary and will be revised as EIA finalises OPEC production data.")
    return {"month": str(L), "title": month, "text": " ".join(parts)}


def update_notes(data_dir: Path, note: dict, updated: str):
    """Keep every monthly note: notes.json (one per month) and notes.md (newest first)."""
    path = data_dir / "notes.json"
    notes = json.loads(path.read_text()) if path.exists() else []
    notes = [n for n in notes if n["month"] != note["month"]] + [dict(note, updated=updated)]
    notes.sort(key=lambda n: n["month"], reverse=True)
    path.write_text(json.dumps(notes, indent=1, ensure_ascii=False))
    md = ["# Oil Investors' Sentiment Index: monthly notes", "",
          "Written automatically from each monthly release. Source: https://anastasioud.github.io/oil-sentiment/", ""]
    for n in notes:
        md += [f"## {n['title']}", "", n["text"], ""]
    (data_dir / "notes.md").write_text("\n".join(md), encoding="utf-8")

REGRESSOR_NAMES = {
    "Constant": "Constant", "L.d_OIL_PRICE": "Brent, lag", "L.d_SHIPPING": "Shipping activity, lag",
    "d_INVENTORIES": "U.S. inventories, same month", "L.d_INVENTORIES": "U.S. inventories, lag",
    "d_OPEC_PRODUCTION": "OPEC production, same month", "L.d_OPEC_PRODUCTION": "OPEC production, lag",
    "L.d_GOLD": "Gold, lag", "L.d_SP500": "S&P 500, lag", "L.d_TBILL3M": "3-month T-bill, lag",
    "L.d_USDX": "U.S. dollar index, lag", "L.d_INDPRO": "Industrial production, lag", "L.d_GPR": "Geopolitical risk, lag",
}


def write_excel(path: Path, idx: pd.DataFrame, published: pd.DataFrame | None, meta: dict, coefs: pd.DataFrame):
    from openpyxl import Workbook
    from openpyxl.chart import LineChart, BarChart, Reference
    from openpyxl.styles import Font, Alignment, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = "Index"
    head = ["Month", "Oil sentiment", "Oil sentiment volatility (GARCH)", "Preliminary"]
    ws.append(head)
    for c in range(1, len(head) + 1):
        ws.cell(row=1, column=c).font = Font(bold=True)
    for m, r in idx.iterrows():
        ws.append([dt.date(m.year, m.month, 1), round(float(r["oil_sentiment"]), 4),
                   round(float(r["oil_sentiment_volatility"]), 4), "yes" if r["preliminary"] else ""])
    for row in ws.iter_rows(min_row=2, min_col=1, max_col=1):
        row[0].number_format = "yyyy-mm"
    for c, wdt in zip("ABCD", (11, 15, 31, 12)):
        ws.column_dimensions[c].width = wdt
    ws.freeze_panes = "A2"

    ch = wb.create_sheet("Chart")
    n = len(idx) + 1
    bar = BarChart()
    bar.type = "col"
    bar.title = "Oil investors' sentiment index"
    bar.y_axis.title = "Sentiment (% points)"
    bar.add_data(Reference(ws, min_col=2, min_row=1, max_row=n), titles_from_data=True)
    bar.set_categories(Reference(ws, min_col=1, min_row=2, max_row=n))
    bar.gapWidth = 0
    bar.legend = None
    bar.height, bar.width = 9, 26
    line = LineChart()
    line.title = "Oil sentiment volatility (GARCH s.d.)"
    line.y_axis.title = "Percentage points"
    line.add_data(Reference(ws, min_col=3, min_row=1, max_row=n), titles_from_data=True)
    line.set_categories(Reference(ws, min_col=1, min_row=2, max_row=n))
    line.legend = None
    line.height, line.width = 9, 26
    for c in (bar, line):
        c.x_axis.number_format = "yyyy"
        c.x_axis.tickLblPos = "low"          # year labels below the plot, not on the zero line
        c.x_axis.tickLblSkip = 24
        c.x_axis.tickMarkSkip = 12
        c.x_axis.delete = False              # keep both axes visible in recent Excel versions
        c.y_axis.delete = False
    ch.add_chart(bar, "A1")
    ch.add_chart(line, "A20")

    ab = wb.create_sheet("About")
    lines = [
        ("Oil Investors' Sentiment Index", True),
        (f"Vintage: {meta['latest_month']} (updated {meta['updated']})", False),
        ("", False),
        ("Source of the index: Anastasiou, D., Ftiti, Z., Louhichi, W., Rizos, A., Stratopoulou, A. (2025). "
         "The influence of oil investors' sentiment on inflation dynamics and uncertainty. Energy Economics, 142, 108097. "
         "https://doi.org/10.1016/j.eneco.2024.108097", False),
        ("", False),
        ("Construction", True),
        (meta["method_text"], False),
        ("", False),
        ("Inputs and sources", True),
    ] + [(f"{k}: {v}", False) for k, v in meta["sources"].items()] + [
        ("", False),
        ("Notes", True),
    ] + [(x, False) for x in meta["notes"]] + [
        ("", False),
        ("Web page: https://anastasioud.github.io/oil-sentiment/", False),
    ]
    for i, (t, bold) in enumerate(lines, start=1):
        c = ab.cell(row=i, column=1, value=t)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if bold:
            c.font = Font(bold=True, size=12 if i == 1 else 11)
    ab.column_dimensions["A"].width = 120

    if published is not None:
        pb = wb.create_sheet("Published 2025")
        pb.append(["Month", "Oil sentiment (published)", "Oil sentiment volatility (published)"])
        for c in range(1, 4):
            pb.cell(row=1, column=c).font = Font(bold=True)
        for m, r in published.iterrows():
            pb.append([dt.date(m.year, m.month, 1), round(float(r["oil_sentiment"]), 6),
                       round(float(r["oil_sentiment_volatility"]), 6)])
        for row in pb.iter_rows(min_row=2, min_col=1, max_col=1):
            row[0].number_format = "yyyy-mm"
        pb.column_dimensions["A"].width = 11
        pb.column_dimensions["B"].width = 26
        pb.column_dimensions["C"].width = 36
    wb.save(path)


def write_png(path: Path, idx: pd.DataFrame, meta: dict):
    """Static chart (1200x630, also used as the page's social-media preview)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    paper, ink, ink2, grid = "#F1F2EE", "#1A2238", "#4A5167", "#D6D8D0"
    pos, neg = "#018d87", "#922943"
    t = idx.index.to_timestamp(how="start") + pd.Timedelta(days=14)
    v = idx["oil_sentiment"].to_numpy()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig = plt.figure(figsize=(12, 6.3), dpi=100, facecolor=paper)
    ax = fig.add_axes([0.065, 0.14, 0.905, 0.58], facecolor=paper)
    a = np.nanmax(np.abs(v)) * 1.08
    ax.set_ylim(-a, a)
    ax.fill_between(t, v, 0, where=v >= 0, interpolate=True, color=pos, alpha=0.25, linewidth=0)
    ax.fill_between(t, v, 0, where=v < 0, interpolate=True, color=neg, alpha=0.25, linewidth=0)
    navy = "#1D4E99"
    pmask = idx["preliminary"].to_numpy(bool)
    k = int(np.argmax(pmask)) if pmask.any() else len(v)      # first preliminary month
    ax.plot(t[:k], v[:k], color=navy, linewidth=1.4, solid_joinstyle="round")
    if k < len(v):                                              # preliminary months: dashed
        ax.plot(t[max(k - 1, 0):], v[max(k - 1, 0):], color=navy, linewidth=1.4, linestyle=(0, (3, 2)))
    ax.axhline(0, color="#8A8F9C", linewidth=0.9)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ends = [-np.inf, -np.inf, -np.inf]
    for ev in EVENTS:
        p0, p1 = pd.Period(ev["start"], "M"), pd.Period(ev["end"], "M")
        if p1 < idx.index[0] or p0 > idx.index[-1]:
            continue
        x0e, x1e = p0.to_timestamp(how="start"), (p1 + 1).to_timestamp(how="start")
        ax.axvspan(x0e, x1e, color=ink, alpha=0.08, linewidth=0, zorder=0)
        txt = ax.text(x0e, a * 1.02, ev["label"], fontsize=9, color=ink2, va="bottom")
        bb = txt.get_window_extent(renderer)
        for row in range(3):
            if bb.x0 >= ends[row] + 6:
                txt.set_y(a * (1.02 + 0.115 * row))
                ends[row] = bb.x1
                break
        else:
            txt.remove()
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=ink2, length=0)
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(t[0] - pd.Timedelta(days=30), t[-1] + pd.Timedelta(days=30))
    last = idx.index[-1]
    fig.text(0.065, 0.92, "Oil Investors' Sentiment Index", fontsize=24, color=ink, weight="bold")
    sub = fig.text(0.065, 0.865, f"Brent return not explained by fundamentals, percentage points, "
                   f"{idx.index[0].strftime('%b %Y')} to {last.strftime('%b %Y')}. Latest: {v[-1]:+.1f}"
                   + (" (preliminary, dashed)" if pmask[-1] else ""), fontsize=12.5, color=ink2)
    fig.canvas.draw()
    while sub.get_window_extent(fig.canvas.get_renderer()).x1 > fig.bbox.width * 0.97 and sub.get_fontsize() > 9:
        sub.set_fontsize(sub.get_fontsize() - 0.5)
    fig.text(0.065, 0.045, "Anastasiou, Ftiti, Louhichi, Rizos and Stratopoulou (2025), Energy Economics 142, 108097. "
             f"Updated {meta['updated']}.  anastasioud.github.io/oil-sentiment", fontsize=10, color=ink2)
    fig.savefig(path, facecolor=paper)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site-dir", required=True, help="folder of the web page (contains data/ and code/)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--today", default=None, help="YYYY-MM-DD (testing)")
    ap.add_argument("--dry-run", action="store_true", help="run all steps and checks, write nothing")
    ap.add_argument("--panel-cache", default=None, help="(testing) pickle to reuse downloaded inputs")
    ap.add_argument("--only-if-new-month", action="store_true",
                    help="write nothing unless the latest month is newer than in the current release")
    args = ap.parse_args()

    site = Path(args.site_dir)
    cfg = json.loads(Path(args.config or site / "code" / "config.json").read_text())
    timing, shipping = cfg["timing"], cfg.get("shipping", "igrea")
    if timing not in ("paper", "lagged") or shipping not in ("igrea", "bdi_csv"):
        raise SystemExit(f"bad config: timing={timing} shipping={shipping}")
    today = dt.date.fromisoformat(args.today) if args.today else dt.datetime.now(dt.timezone.utc).date()
    data_dir = site / "data"

    if args.panel_cache and Path(args.panel_cache).exists():
        import pickle
        panel, log = pickle.load(open(args.panel_cache, "rb"))
    else:
        panel, log = download_all(today, cfg)
        if args.panel_cache:
            import pickle
            pickle.dump((panel, log), open(args.panel_cache, "wb"))
    end = last_complete_month(panel, timing, shipping)
    sent, res = estimate_index(panel, timing, shipping, end)
    gparams, gsd = garch11_eviews(sent.to_numpy())
    idx = pd.DataFrame({"oil_sentiment": sent, "oil_sentiment_volatility": gsd}, index=sent.index)

    # months that rely on EIA STEO estimates (after EIA's last historical month) are preliminary
    need = {"INVENTORIES": 0 if timing == "paper" else 1, "OPEC_PRODUCTION": 0 if timing == "paper" else 1}
    prelim = pd.Series(False, index=idx.index)
    for v, lag in need.items():
        last_hist = pd.Period(log["steo_last_historical"][v], "M")
        prelim |= (idx.index - lag) > last_hist   # (index month - lag) is the latest input month used
    idx["preliminary"] = prelim

    # ---------------- validation ----------------
    problems = []
    pub_path = data_dir / "published_2025.csv"
    published = None
    if pub_path.exists():
        published = pd.read_csv(pub_path)
        published.index = pd.PeriodIndex(published.pop("month"), freq="M")
        j = pd.concat([published["oil_sentiment"], idx["oil_sentiment"]], axis=1, keys=["pub", "new"]).dropna()
        corr_pub = float(j["pub"].corr(j["new"]))
        log["corr_with_published"] = round(corr_pub, 4)
        log["n_overlap_published"] = int(len(j))
        if corr_pub < cfg.get("min_corr_published", 0.95 if timing == "paper" else 0.90):
            problems.append(f"correlation with the published series fell to {corr_pub:.3f}")
    prev_path = data_dir / "oil_sentiment_index.csv"
    if prev_path.exists():
        prev = pd.read_csv(prev_path)
        prev.index = pd.PeriodIndex(prev.pop("month"), freq="M")
        j = pd.concat([prev["oil_sentiment"], idx["oil_sentiment"]], axis=1, keys=["old", "new"]).dropna()
        corr_prev = float(j["old"].corr(j["new"]))
        log["corr_with_previous_vintage"] = round(corr_prev, 4)
        if corr_prev < cfg.get("min_corr_previous", 0.97):
            problems.append(f"correlation with the previous vintage fell to {corr_prev:.3f}")
        if end < prev.index.max():
            problems.append(f"latest month went backwards ({end} < {prev.index.max()})")
    if end < pd.Period(today, "M") - 4:
        problems.append(f"latest complete month {end} is more than 4 months old: an input is stale")
    if idx.isna().any().any() or not np.isfinite(idx[["oil_sentiment", "oil_sentiment_volatility"]].to_numpy()).all():
        problems.append("missing or non-finite values in the index")
    gap = pd.period_range(idx.index.min(), idx.index.max(), freq="M").difference(idx.index)
    if len(gap):
        problems.append(f"gaps in the index: {list(map(str, gap))[:6]}")
    if not (0 < gparams["alpha"] + gparams["beta"] < 1):
        problems.append("GARCH estimates outside the stationary region")
    log["problems"] = problems
    print(json.dumps(log, indent=1, default=str))
    if problems:
        print("VALIDATION FAILED - nothing written", file=sys.stderr)
        sys.exit(1)
    if args.dry_run:
        print(idx.tail(6).round(3).to_string())
        return
    if args.only_if_new_month and prev_path.exists() and end <= prev.index.max():
        print(f"latest month {end} is not newer than the current release: nothing written")
        return

    # ---------------- outputs ----------------
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "vintages").mkdir(exist_ok=True)
    out = idx.copy()
    out.insert(0, "month", out.index.astype(str))
    out["oil_sentiment"] = out["oil_sentiment"].round(4)
    out["oil_sentiment_volatility"] = out["oil_sentiment_volatility"].round(4)
    out["preliminary"] = out["preliminary"].map({True: 1, False: 0})
    out.to_csv(data_dir / "oil_sentiment_index.csv", index=False)
    out.to_csv(data_dir / "vintages" / f"oil_sentiment_index_{end}.csv", index=False)

    free_inputs = panel.drop(columns=["SP500", "USDX"])       # licensed market data are not redistributed
    fi = free_inputs[free_inputs.index <= end].copy()
    fi.insert(0, "month", fi.index.astype(str))
    fi.round(6).to_csv(data_dir / "inputs_public.csv", index=False)

    names = {"const": "Constant"}
    coefs = pd.DataFrame({"coef": res.params, "se": res.bse}).rename(index=names)
    updated = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    if timing == "paper":
        method_text = ("Each month, the % change in the Brent price is regressed (OLS) on the previous month's % changes in "
                       "shipping activity, gold, the S&P 500, the 3-month T-bill rate, the U.S. dollar index, industrial "
                       "production and geopolitical risk, on its own lag, and on the same-month % changes in U.S. commercial "
                       "oil inventories and OPEC crude production (the timing of these two inputs in the published dataset). "
                       "The residual is the oil sentiment index; its volatility is the conditional s.d. of a GARCH(1,1) model.")
    else:
        method_text = ("Each month, the % change in the Brent price is regressed (OLS) on its own lag and on the previous "
                       "month's % changes in shipping activity, U.S. commercial oil inventories, OPEC crude production, gold, "
                       "the S&P 500, the 3-month T-bill rate, the U.S. dollar index, industrial production and geopolitical "
                       "risk. The residual is the oil sentiment index; its volatility is the conditional s.d. of a GARCH(1,1) model.")
    notes = [
        "The models are re-estimated on the full sample at every update, so earlier values can be revised slightly. "
        "Every vintage is archived in data/vintages/.",
        "Months flagged 'preliminary' use EIA STEO estimates of OPEC production and/or inventories that EIA has not yet "
        "replaced with final data.",
    ]
    if shipping == "igrea":
        notes.insert(0, "The published index used the Baltic Dry Index, which is proprietary (Baltic Exchange). The update uses "
                        "the freely available Kilian (2009) index of global real economic activity, which is built from dry-bulk "
                        "shipping rates, in its place.")
    meta = {
        "title": "Oil Investors' Sentiment Index",
        "updated": updated,
        "latest_month": str(end),
        "sample_start": str(START),
        "nobs": int(res.nobs),
        "r2": float(res.rsquared),
        "timing": timing,
        "shipping": shipping,
        "garch": {k: round(float(v), 6) for k, v in gparams.items()},
        "corr_with_published": log.get("corr_with_published"),
        "n_overlap_published": log.get("n_overlap_published"),
        "steo_release": log["steo_release"],
        "inputs_last_month": log["last_month"],
        "sources": SOURCES,
        "method_text": method_text,
        "notes": notes,
        "events": EVENTS,
        "note": make_note(idx),
        "citation": ("Anastasiou, D., Ftiti, Z., Louhichi, W., Rizos, A., & Stratopoulou, A. (2025). The influence of oil "
                     "investors' sentiment on inflation dynamics and uncertainty. Energy Economics, 142, 108097."),
        "doi": "https://doi.org/10.1016/j.eneco.2024.108097",
    }
    js = {
        "meta": meta,
        "series": [[str(m), round(float(r["oil_sentiment"]), 4), round(float(r["oil_sentiment_volatility"]), 4),
                    int(bool(r["preliminary"]))] for m, r in idx.iterrows()],
    }
    (data_dir / "oil_sentiment_index.json").write_text(json.dumps(js, separators=(",", ":")))
    update_notes(data_dir, meta["note"], updated)
    write_excel(data_dir / "oil_sentiment_index.xlsx", idx, None, meta, coefs)
    write_png(data_dir / "oil_sentiment_index.png", idx, meta)
    print(f"written: vintage {end}, {len(idx)} months, corr with published = {log.get('corr_with_published')}")


if __name__ == "__main__":
    main()
