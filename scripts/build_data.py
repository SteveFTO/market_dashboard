"""
Build dashboard data for static GitHub Pages deployment.
Run from repo root: python scripts/build_data.py [--out-dir data]
Outputs: data/snapshot.json, data/events.json, data/meta.json, data/charts/*.png
"""
from __future__ import print_function
import argparse
import json
import os
import re
import time

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from io import BytesIO
from scipy.stats import rankdata

import urllib.request
from zoneinfo import ZoneInfo

# ---------------------------------------------------------------------------
# US economic event keywords
# ---------------------------------------------------------------------------
KEY_EVENTS = [
    "Fed", "Federal Reserve", "Interest Rate", "FOMC",
    "ISM Manufacturing", "ISM Non-Manufacturing", "ISM Services", "ISM",
    "CPI", "Consumer Price Index", "Nonfarm Payrolls", "NFP", "Employment",
    "PPI", "Producer Price Index", "PCE", "Core PCE", "Personal Consumption",
    "Retail Sales", "GDP", "Gross Domestic Product", "Unemployment", "Jobless Claims", "Initial Claims",
    "Housing Starts", "Building Permits", "Durable Goods", "Factory Orders",
    "Consumer Confidence", "Michigan Consumer", "Trade Balance", "Trade Deficit",
    "Beige Book", "Fed Minutes", "JOLTS", "Job Openings"
]

# ---------------------------------------------------------------------------
# UK economic event keywords
# ---------------------------------------------------------------------------
UK_KEY_EVENTS = [
    "Bank of England", "BoE", "Monetary Policy Committee", "MPC", "Base Rate", "Bank Rate",
    "UK CPI", "UK GDP", "UK Retail Sales", "UK Unemployment",
    "Claimant Count", "Average Earnings", "Wage Growth",
    "UK Manufacturing PMI", "UK Services PMI", "UK Construction PMI", "UK PMI",
    "UK Budget", "Autumn Statement", "Spring Statement",
    "Nationwide", "Halifax House", "UK Trade Balance",
    "UK Industrial Production", "UK House Price", "UK Inflation",
    "UK Interest Rate"
]

# ---------------------------------------------------------------------------
# US stock groups
# ---------------------------------------------------------------------------
STOCK_GROUPS = {
    "Indices": ["QQQE", "MGK", "QQQ", "IBIT", "RSP", "MDY", "IWM", "TLT", "SPY", "ETHA", "DIA"],
    "S&P Style ETFs": ["IJS", "IJR", "IJT", "IJJ", "IJH", "IJK", "IVE", "IVV", "IVW"],
    "Sel Sectors": ["XLK", "XLI", "XLC", "XLF", "XLU", "XLY", "XLRE", "XLP", "XLB", "XLE", "XLV"],
    "EW Sectors": ["RSPT", "RSPC", "RSPN", "RSPF", "RSP", "RSPD", "RSPU", "RSPR", "RSPH", "RSPM", "RSPS", "RSPG"],
    "Industries": [
        "TAN", "KCE", "IBUY", "QQQE", "JETS", "IBB", "SMH", "CIBR", "UTES", "ROBO", "IGV", "WCLD", "ITA", "PAVE", "BLOK", "AIQ", "IYZ", "PEJ", "FDN", "KBE",
        "UNG", "BOAT", "KWEB", "KRE", "IBIT", "XRT", "IHI", "DRIV", "MSOS", "SOCL", "XLU", "ARKF", "SLX", "ARKK", "XTN", "XME", "KIE", "GLD", "GXC", "SCHH",
        "GDX", "IPAY", "IWM", "XOP", "VNQ", "EATZ", "FXI", "DBA", "ICLN", "SILJ", "REZ", "LIT", "SLV", "XHB", "XHE", "PBJ", "USO", "DBC", "FCG", "XBI",
        "ARKG", "CPER", "XES", "OIH", "PPH", "FNGS", "URA", "WGMI", "REMX"
    ],
    "Countries": [
        "EZA", "ARGT", "EWA", "THD", "EIDO", "EWC", "GREK", "EWP", "EWG", "EWL", "EUFN", "EWY", "IEUR", "EFA", "ACWI",
        "IEV", "EWQ", "EWI", "EWJ", "EWW", "ECH", "EWD", "ASHR", "EWS", "KSA", "INDA", "EEM", "EWZ", "TUR", "EWH", "EWT", "MCHI"
    ]
}

# ---------------------------------------------------------------------------
# UK stock groups  (all tickers use Yahoo Finance .L suffix for LSE)
# ---------------------------------------------------------------------------
UK_STOCK_GROUPS = {
    "UK Indices": [
        "ISF.L",   # iShares Core FTSE 100 UCITS ETF  (benchmark; most liquid)
        "VUKE.L",  # Vanguard FTSE 100 UCITS ETF
        "VMID.L",  # Vanguard FTSE 250 UCITS ETF
        "MIDD.L",  # iShares FTSE 250 UCITS ETF
        "VWRL.L",  # Vanguard FTSE All-World UCITS ETF
        "VFEM.L",  # Vanguard FTSE Emerging Markets UCITS ETF
    ],
    "UK UCITS ETFs": [
        "IWDA.L",  # iShares Core MSCI World UCITS ETF
        "EQQQ.L",  # Invesco EQQQ NASDAQ-100 UCITS ETF  (≈ QQQ for UK investors)
        "VUSA.L",  # Vanguard S&P 500 UCITS ETF
        "CSPX.L",  # iShares Core S&P 500 UCITS ETF
        "IITU.L",  # iShares S&P 500 IT Sector UCITS ETF
        "IUHC.L",  # iShares S&P 500 Health Care Sector UCITS ETF
        "IUKD.L",  # iShares UK Dividend UCITS ETF
        "IUKP.L",  # iShares UK Property UCITS ETF
        "INRG.L",  # iShares Global Clean Energy UCITS ETF
        "SGLN.L",  # iShares Physical Gold ETC
    ],
    "UK Large Caps": [
        "AZN.L",   # AstraZeneca         – Health Care
        "SHEL.L",  # Shell               – Energy
        "HSBA.L",  # HSBC Holdings       – Financials
        "ULVR.L",  # Unilever            – Consumer Staples
        "BP.L",    # BP                  – Energy
        "RIO.L",   # Rio Tinto           – Materials
        "GSK.L",   # GSK                 – Health Care
        "LSEG.L",  # LSE Group           – Financials
        "REL.L",   # RELX                – Industrials
        "DGE.L",   # Diageo              – Consumer Staples
        "LLOY.L",  # Lloyds Banking      – Financials
        "BARC.L",  # Barclays            – Financials
        "AAL.L",   # Anglo American      – Materials
        "VOD.L",   # Vodafone            – Communication Services
        "BA.L",    # BAE Systems         – Industrials
        "NG.L",    # National Grid       – Utilities
    ],
}

# ---------------------------------------------------------------------------
# Per-group RS benchmark: UK groups compare vs ISF.L, US groups vs SPY
# ---------------------------------------------------------------------------
GROUP_BENCHMARK = {
    "Indices":       "SPY",
    "S&P Style ETFs":"SPY",
    "Sel Sectors":   "SPY",
    "EW Sectors":    "SPY",
    "Industries":    "SPY",
    "Countries":     "SPY",
    "UK Indices":    "ISF.L",
    "UK UCITS ETFs": "ISF.L",
    "UK Large Caps": "ISF.L",
}

LEVERAGED_ETFS = {
    "QQQ": {"long": ["TQQQ"], "short": ["SQQQ"]},
    "MDY": {"long": ["MIDU"], "short": []},
    "IWM": {"long": ["TNA"], "short": ["TZA"]},
    "TLT": {"long": ["TMF"], "short": ["TMV"]},
    "SPY": {"long": ["SPXL", "UPRO"], "short": ["SPXS", "SH"]},
    "ETHA": {"long": ["ETHU"], "short": []},
    "XLK": {"long": ["TECL"], "short": ["TECS"]},
    "XLI": {"long": ["DUSL"], "short": []},
    "XLC": {"long": ["LTL"], "short": []},
    "XLF": {"long": ["FAS"], "short": ["FAZ"]},
    "XLU": {"long": ["UTSL"], "short": []},
    "XLY": {"long": ["WANT"], "short": ["SCC"]},
    "XLRE": {"long": ["DRN"], "short": ["DRV"]},
    "XLP": {"long": ["UGE"], "short": ["SZK"]},
    "XLB": {"long": ["UYM"], "short": ["SMN"]},
    "XLE": {"long": ["ERX"], "short": ["ERY"]},
    "XLV": {"long": ["CURE"], "short": []},
    "SMH": {"long": ["SOXL"], "short": ["SOXS"]},
    "ARKK": {"long": ["TARK"], "short": ["SARK"]},
    "XTN": {"long": ["TPOR"], "short": []},
    "KWEB": {"long": ["CWEB"], "short": []},
    "XRT": {"long": ["RETL"], "short": []},
    "KRE": {"long": ["DPST"], "short": []},
    "DRIV": {"long": ["EVAV"], "short": []},
    "XBI": {"long": ["LABU"], "short": ["LABD"]},
    "ROBO": {"long": ["UBOT"], "short": []},
    "XHB": {"long": ["NAIL"], "short": []},
    "FNGS": {"long": ["FNGB"], "short": ["FNGD"]},
    "WCLD": {"long": ["CLDL"], "short": []},
    "XOP": {"long": ["GUSH"], "short": ["DRIP"]},
    "FDN": {"long": ["WEBL"], "short": ["WEBS"]},
    "FXI": {"long": ["YINN"], "short": ["YANG"]},
    "PEJ": {"long": ["OOTO"], "short": []},
    "USO": {"long": ["UCO"], "short": ["SCO"]},
    "PPH": {"long": ["PILL"], "short": []},
    "ITA": {"long": ["DFEN"], "short": []},
    "SLV": {"long": ["AGQ"], "short": ["ZSL"]},
    "GLD": {"long": ["UGL"], "short": ["GLL"]},
    "UNG": {"long": ["BOIL"], "short": ["KOLD"]},
    "GDX": {"long": ["NUGT", "GDXU"], "short": ["JDST", "GDXD"]},
    "IBIT": {"long": ["BITX", "BITU"], "short": ["SBIT", "BITI"]},
    "MSOS": {"long": ["MSOX"], "short": []},
    "REMX": {"long": [], "short": []},
    "EWY": {"long": ["KORU"], "short": []},
    "IEV": {"long": ["EURL"], "short": []},
    "EWJ": {"long": ["EZJ"], "short": []},
    "EWW": {"long": ["MEXX"], "short": []},
    "ASHR": {"long": ["CHAU"], "short": []},
    "INDA": {"long": ["INDL"], "short": []},
    "EEM": {"long": ["EDC"], "short": ["EDZ"]},
    "EWZ": {"long": ["BRZU"], "short": []}
}

SECTOR_COLORS = {
    "Information Technology": "#3f51b5", "Industrials": "#333", "Emerging Markets": "#00bcd4",
    "Consumer Discretionary": "#4caf50", "Health Care": "#e91e63", "Financials": "#ff5722",
    "Energy": "#795548", "Communication Services": "#9c27b0", "Real Estate": "#673ab7",
    "Commodities": "#8b6914", "Materials": "#ff9800", "Utilities": "#009688",
    "Consumer Staples": "#8bc34a", "Broad Market": "#9e9e9e",
}

Industries_COLORS = {
    "SMH": "#3f51b5", "ARKK": "#3f51b5", "XTN": "#333", "KWEB": "#00bcd4", "XRT": "#4caf50", "KRE": "#ff5722",
    "ARKF": "#3f51b5", "ARKG": "#e91e63", "BOAT": "#333", "DRIV": "#4caf50", "KBE": "#ff5722", "XES": "#795548",
    "XBI": "#e91e63", "OIH": "#795548", "SOCL": "#9c27b0", "ROBO": "#333", "AIQ": "#3f51b5", "XHB": "#4caf50",
    "FNGS": "#9e9e9e", "BLOK": "#3f51b5", "LIT": "#ff9800", "WCLD": "#3f51b5", "XOP": "#795548", "FDN": "#4caf50",
    "TAN": "#795548", "IBB": "#e91e63", "PAVE": "#333", "PEJ": "#4caf50", "KCE": "#ff5722", "XHE": "#e91e63",
    "IBUY": "#4caf50", "MSOS": "#4caf50", "FCG": "#795548", "JETS": "#4caf50", "IPAY": "#ff5722", "SLX": "#ff9800",
    "IGV": "#3f51b5", "CIBR": "#3f51b5", "EATZ": "#4caf50", "PPH": "#e91e63", "IHI": "#e91e63", "UTES": "#009688",
    "ICLN": "#795548", "XME": "#ff9800", "IYZ": "#9c27b0", "URA": "#795548", "ITA": "#333", "VNQ": "#673ab7",
    "SCHH": "#673ab7", "KIE": "#ff5722", "REZ": "#673ab7", "CPER": "#8b6914", "PBJ": "#8bc34a", "SLV": "#8b6914",
    "GLD": "#8b6914", "SILJ": "#ff9800", "GDX": "#ff9800", "FXI": "#00bcd4", "GXC": "#00bcd4", "USO": "#8b6914",
    "DBA": "#8b6914", "UNG": "#8b6914", "DBC": "#8b6914", "WGMI": "#3f51b5", "REMX": "#ff9800",
}

# Sector colour mapping for UK Large Caps (reuses SECTOR_COLORS palette)
UK_LARGE_CAP_COLORS = {
    "AZN.L":  "#e91e63",  # Health Care
    "SHEL.L": "#795548",  # Energy
    "HSBA.L": "#ff5722",  # Financials
    "ULVR.L": "#8bc34a",  # Consumer Staples
    "BP.L":   "#795548",  # Energy
    "RIO.L":  "#ff9800",  # Materials
    "GSK.L":  "#e91e63",  # Health Care
    "LSEG.L": "#ff5722",  # Financials
    "REL.L":  "#333",     # Industrials
    "DGE.L":  "#8bc34a",  # Consumer Staples
    "LLOY.L": "#ff5722",  # Financials
    "BARC.L": "#ff5722",  # Financials
    "AAL.L":  "#ff9800",  # Materials
    "VOD.L":  "#9c27b0",  # Communication Services
    "BA.L":   "#333",     # Industrials
    "NG.L":   "#009688",  # Utilities
}

# ---------------------------------------------------------------------------
# Human-readable names for all tracked tickers
# ---------------------------------------------------------------------------
TICKER_NAMES = {
    # US Indices
    "QQQE": "Nasdaq-100 Equal Weight", "MGK": "Vanguard Mega Cap Growth",
    "QQQ": "Nasdaq-100", "IBIT": "iShares Bitcoin Trust",
    "RSP": "S&P 500 Equal Weight", "MDY": "S&P MidCap 400",
    "IWM": "Russell 2000", "TLT": "20+ Year Treasury Bond",
    "SPY": "S&P 500", "ETHA": "iShares Ethereum Trust",
    "DIA": "Dow Jones Industrial Avg",
    # S&P Style ETFs
    "IJS": "S&P 600 Small Cap Value", "IJR": "S&P 600 Small Cap Core",
    "IJT": "S&P 600 Small Cap Growth", "IJJ": "S&P 400 Mid Cap Value",
    "IJH": "S&P 400 Mid Cap Core", "IJK": "S&P 400 Mid Cap Growth",
    "IVE": "S&P 500 Value", "IVV": "S&P 500 Core", "IVW": "S&P 500 Growth",
    # Select Sectors (SPDR XL)
    "XLK": "Technology", "XLI": "Industrials",
    "XLC": "Communication Services", "XLF": "Financials",
    "XLU": "Utilities", "XLY": "Consumer Discretionary",
    "XLRE": "Real Estate", "XLP": "Consumer Staples",
    "XLB": "Materials", "XLE": "Energy", "XLV": "Health Care",
    # Equal Weight Sectors (Invesco RSP)
    "RSPT": "EW Technology", "RSPC": "EW Communication Svcs",
    "RSPN": "EW Industrials", "RSPF": "EW Financials",
    "RSPD": "EW Consumer Disc", "RSPU": "EW Utilities",
    "RSPR": "EW Real Estate", "RSPH": "EW Health Care",
    "RSPM": "EW Materials", "RSPS": "EW Consumer Staples",
    "RSPG": "EW Energy",
    # Industries
    "TAN": "Solar Energy", "KCE": "Capital Markets",
    "IBUY": "Online Retail", "JETS": "Airlines",
    "IBB": "Biotech", "SMH": "Semiconductors",
    "CIBR": "Cybersecurity", "UTES": "Utilities Dividend",
    "ROBO": "Robotics & AI", "IGV": "Software",
    "WCLD": "Cloud Computing", "ITA": "Aerospace & Defense",
    "PAVE": "Infrastructure", "BLOK": "Blockchain",
    "AIQ": "Artificial Intelligence", "IYZ": "Telecom",
    "PEJ": "Leisure & Entertainment", "FDN": "Internet",
    "KBE": "Banking", "UNG": "Natural Gas",
    "BOAT": "Marine Shipping", "KWEB": "China Internet",
    "KRE": "Regional Banks", "XRT": "Retail",
    "IHI": "Medical Devices", "DRIV": "EV & Autonomous Vehicles",
    "MSOS": "Cannabis", "SOCL": "Social Media",
    "ARKF": "ARK Fintech", "SLX": "Steel",
    "ARKK": "ARK Innovation", "XTN": "Transportation",
    "XME": "Metals & Mining", "KIE": "Insurance",
    "GLD": "Gold", "GXC": "China Broad Market",
    "SCHH": "REITs", "GDX": "Gold Miners",
    "IPAY": "Digital Payments", "XOP": "Oil & Gas E&P",
    "VNQ": "Real Estate (REIT)", "EATZ": "Restaurants",
    "FXI": "China Large Cap", "DBA": "Agriculture",
    "ICLN": "Clean Energy", "SILJ": "Silver Miners",
    "REZ": "Residential REIT", "LIT": "Lithium & Battery Tech",
    "SLV": "Silver", "XHB": "Homebuilders",
    "XHE": "Health Care Equipment", "PBJ": "Food & Beverage",
    "USO": "Oil", "DBC": "Commodities",
    "FCG": "Natural Gas Producers", "XBI": "Biotech",
    "ARKG": "ARK Genomic Revolution", "CPER": "Copper",
    "XES": "Oil & Gas Equipment", "OIH": "Oil Services",
    "PPH": "Pharma", "FNGS": "Tech Giants",
    "URA": "Uranium", "WGMI": "Bitcoin Mining",
    "REMX": "Rare Earth Metals",
    # Countries
    "EZA": "South Africa", "ARGT": "Argentina",
    "EWA": "Australia", "THD": "Thailand",
    "EIDO": "Indonesia", "EWC": "Canada",
    "GREK": "Greece", "EWP": "Spain",
    "EWG": "Germany", "EWL": "Switzerland",
    "EUFN": "European Financials", "EWY": "South Korea",
    "IEUR": "Europe", "EFA": "Developed Markets ex-US",
    "ACWI": "All Country World", "IEV": "Europe ETF",
    "EWQ": "France", "EWI": "Italy",
    "EWJ": "Japan", "EWW": "Mexico",
    "ECH": "Chile", "EWD": "Sweden",
    "ASHR": "China A-Shares", "EWS": "Singapore",
    "KSA": "Saudi Arabia", "INDA": "India",
    "EEM": "Emerging Markets", "EWZ": "Brazil",
    "TUR": "Turkey", "EWH": "Hong Kong",
    "EWT": "Taiwan", "MCHI": "China",
    # UK Indices
    "ISF.L": "FTSE 100 (iShares)", "VUKE.L": "FTSE 100 (Vanguard)",
    "VMID.L": "FTSE 250 (Vanguard)", "MIDD.L": "FTSE 250 (iShares)",
    "VWRL.L": "FTSE All-World", "VFEM.L": "FTSE Emerging Markets",
    # UK UCITS ETFs
    "IWDA.L": "MSCI World", "EQQQ.L": "Nasdaq-100 UCITS",
    "VUSA.L": "S&P 500 (Vanguard)", "CSPX.L": "S&P 500 (iShares)",
    "IITU.L": "S&P 500 IT Sector", "IUHC.L": "S&P 500 Health Care",
    "IUKD.L": "UK Dividend", "IUKP.L": "UK Property REIT",
    "INRG.L": "Global Clean Energy", "SGLN.L": "Physical Gold ETC",
    # UK Large Caps
    "AZN.L": "AstraZeneca", "SHEL.L": "Shell",
    "HSBA.L": "HSBC Holdings", "ULVR.L": "Unilever",
    "BP.L": "BP", "RIO.L": "Rio Tinto",
    "GSK.L": "GSK", "LSEG.L": "London Stock Exch Group",
    "REL.L": "RELX", "DGE.L": "Diageo",
    "LLOY.L": "Lloyds Banking Group", "BARC.L": "Barclays",
    "AAL.L": "Anglo American", "VOD.L": "Vodafone",
    "BA.L": "BAE Systems", "NG.L": "National Grid",
}


def get_ticker_to_sector_mapping():
    color_to_sector = {c: s for s, c in SECTOR_COLORS.items()}
    mapping = {t: color_to_sector.get(c, "Broad Market") for t, c in Industries_COLORS.items()}
    # Add UK large cap sector mappings using the same colour→sector lookup
    for t, c in UK_LARGE_CAP_COLORS.items():
        mapping[t] = color_to_sector.get(c, "Broad Market")
    return mapping


TICKER_TO_SECTOR = get_ticker_to_sector_mapping()


def get_leveraged_etfs(ticker):
    if ticker in LEVERAGED_ETFS:
        return LEVERAGED_ETFS[ticker].get("long", []), LEVERAGED_ETFS[ticker].get("short", [])
    return [], []


# ---------------------------------------------------------------------------
# Economic calendar  (US + UK combined)
# ---------------------------------------------------------------------------

# Forex Factory's public weekly calendar feeds (investpy's investing.com
# scraper is blocked). Each event has title, country (currency code),
# date (ISO 8601 with offset) and impact (High/Medium/Low/Holiday).
FF_CALENDAR_URLS = [
    "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
    "https://nfs.faireconomy.media/ff_calendar_nextweek.json",
]
FF_COUNTRIES = {"USD": "US", "GBP": "UK"}


def _fetch_ff_week(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (market-dashboard)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_upcoming_key_events(days_ahead=7):
    uk_tz = ZoneInfo("Europe/London")
    now = datetime.now(uk_tz)
    end_date = now + timedelta(days=days_ahead)
    pattern = re.compile('|'.join(KEY_EVENTS + UK_KEY_EVENTS), re.IGNORECASE)

    events, seen = [], set()
    for url in FF_CALENDAR_URLS:
        try:
            week = _fetch_ff_week(url)
        except Exception as e:
            print(f"Economic calendar error ({url}):", e)
            continue
        for item in week:
            country = FF_COUNTRIES.get(item.get("country"))
            title = item.get("title") or ""
            if not country or (item.get("impact") or "").lower() != "high" or not pattern.search(title):
                continue
            try:
                when = datetime.fromisoformat(item["date"]).astimezone(uk_tz)
            except (KeyError, ValueError):
                continue
            if not (now <= when <= end_date):
                continue
            key = (when, title, country)
            if key in seen:
                continue
            seen.add(key)
            events.append((when, {"date": when.strftime('%d/%m/%Y'), "time": when.strftime('%H:%M'),
                                  "event": title, "country": country}))

    events.sort(key=lambda e: e[0])
    return [e[1] for e in events]


# ---------------------------------------------------------------------------
# Benchmark history cache  (avoids re-downloading SPY/ISF.L for every ticker)
# ---------------------------------------------------------------------------

_benchmark_cache = {}


def get_benchmark_history(benchmark, start_date, end_date):
    key = (benchmark, start_date.date(), end_date.date())
    if key not in _benchmark_cache:
        print(f"  Fetching benchmark {benchmark}...")
        _benchmark_cache[key] = yf.Ticker(benchmark).history(start=start_date, end=end_date)
    return _benchmark_cache[key]


# ---------------------------------------------------------------------------
# Technical indicator helpers
# ---------------------------------------------------------------------------

def calculate_atr(hist_data, period=14):
    try:
        hl = hist_data['High'] - hist_data['Low']
        hc = (hist_data['High'] - hist_data['Close'].shift()).abs()
        lc = (hist_data['Low'] - hist_data['Close'].shift()).abs()
        tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
        return tr.ewm(alpha=1/period, adjust=False).mean().iloc[-1]
    except Exception:
        return None


def calculate_rrs(stock_data, benchmark_data, atr_length=14, length_rolling=50, length_sma=20, atr_multiplier=1.0):
    try:
        merged = pd.merge(
            stock_data[['High', 'Low', 'Close']], benchmark_data[['High', 'Low', 'Close']],
            left_index=True, right_index=True, suffixes=('_stock', '_spy'), how='inner'
        )
        if len(merged) < atr_length + 1:
            return None
        for prefix in ['stock', 'spy']:
            h, l, c = merged[f'High_{prefix}'], merged[f'Low_{prefix}'], merged[f'Close_{prefix}']
            tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
            merged[f'atr_{prefix}'] = tr.ewm(alpha=1/atr_length, adjust=False).mean()
        sc = merged['Close_stock'] - merged['Close_stock'].shift(1)
        spy_c = merged['Close_spy'] - merged['Close_spy'].shift(1)
        spy_pi = spy_c / merged['atr_spy']
        expected = spy_pi * merged['atr_stock'] * atr_multiplier
        rrs = (sc - expected) / merged['atr_stock']
        rolling_rrs = rrs.rolling(window=length_rolling, min_periods=1).mean()
        rrs_sma = rolling_rrs.rolling(window=length_sma, min_periods=1).mean()
        return pd.DataFrame({'RRS': rrs, 'rollingRRS': rolling_rrs, 'RRS_SMA': rrs_sma}, index=merged.index)
    except Exception:
        return None


def calculate_sma(hist_data, period=50):
    try:
        return hist_data['Close'].rolling(window=period).mean().iloc[-1]
    except Exception:
        return None


def calculate_ema(hist_data, period=10):
    try:
        return hist_data['Close'].ewm(span=period, adjust=False).mean().iloc[-1]
    except Exception:
        return None


def calculate_abc_rating(hist_data):
    try:
        ema10 = calculate_ema(hist_data, 10)
        ema20 = calculate_ema(hist_data, 20)
        sma50 = calculate_sma(hist_data, 50)
        if ema10 is None or ema20 is None or sma50 is None:
            return None
        if ema10 > ema20 and ema20 > sma50:
            return "A"
        if (ema10 > ema20 and ema20 < sma50) or (ema10 < ema20 and ema20 > sma50):
            return "B"
        if ema10 < ema20 and ema20 < sma50:
            return "C"
    except Exception:
        pass
    return None


def create_rs_chart_png(rrs_data, ticker, charts_dir):
    try:
        recent = rrs_data.tail(20)
        if len(recent) == 0:
            return None
        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(8, 2))
        fig.patch.set_facecolor('#1a1a1a')
        ax.set_facecolor('#1a1a1a')
        rolling_rrs = recent['rollingRRS'].values
        rrs_sma = recent['RRS_SMA'].values
        max_idx = rolling_rrs.argmax()
        bar_colors = ['#4ade80' if i == max_idx else '#b0b0b0' for i in range(len(rolling_rrs))]
        ax.bar(range(len(rolling_rrs)), rolling_rrs, color=bar_colors, width=0.8, edgecolor='none')
        ax.plot(range(len(rrs_sma)), rrs_sma, color='yellow', lw=2)
        ax.axhline(y=0, color='#808080', linestyle='--', linewidth=1)
        mn = min(rolling_rrs.min(), rrs_sma.min() if len(rrs_sma) else 0)
        mx = max(rolling_rrs.max(), rrs_sma.max() if len(rrs_sma) else 0)
        pad = 0.1 if mn == mx else (mx - mn) * 0.2
        ax.set_ylim(mn - pad, mx + pad)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        fig.tight_layout(pad=0)
        safe = re.sub(r'[^a-zA-Z0-9]', '_', ticker)
        path = os.path.join(charts_dir, f"{safe}.png")
        fig.savefig(path, format='png', dpi=80, bbox_inches='tight', facecolor='#1a1a1a')
        plt.close(fig)
        return f"data/charts/{safe}.png"
    except Exception as e:
        print("Chart error", ticker, e)
        return None


def get_stock_data(ticker_symbol, charts_dir, benchmark="SPY"):
    try:
        stock = yf.Ticker(ticker_symbol)
        hist = stock.history(period="21d")
        daily = stock.history(period="60d")
        if len(hist) < 2 or len(daily) < 50:
            return None

        daily_change = (hist['Close'].iloc[-1] / hist['Close'].iloc[-2] - 1) * 100
        intraday_change = (hist['Close'].iloc[-1] / hist['Open'].iloc[-1] - 1) * 100
        five_day_change = (hist['Close'].iloc[-1] / hist['Close'].iloc[-6] - 1) * 100 if len(hist) >= 6 else None
        twenty_day_change = (hist['Close'].iloc[-1] / hist['Close'].iloc[-21] - 1) * 100 if len(hist) >= 21 else None

        sma50 = calculate_sma(daily)
        atr = calculate_atr(daily)
        current_close = daily['Close'].iloc[-1]
        atr_pct = (atr / current_close) * 100 if atr and current_close else None
        dist_sma50_atr = (100 * (current_close / sma50 - 1) / atr_pct) if (sma50 and atr_pct and atr_pct != 0) else None
        abc_rating = calculate_abc_rating(daily)

        rs_sts = None
        rrs_data = None
        end_date = datetime.now()
        start_date = end_date - timedelta(days=120)
        try:
            stock_history = stock.history(start=start_date, end=end_date)
            benchmark_history = get_benchmark_history(benchmark, start_date, end_date)
            if stock_history is not None and benchmark_history is not None:
                rrs_data = calculate_rrs(stock_history, benchmark_history, atr_length=14, length_rolling=50, length_sma=20, atr_multiplier=1.0)
                if rrs_data is not None and len(rrs_data) >= 21:
                    recent_21 = rrs_data['rollingRRS'].iloc[-21:]
                    ranks = rankdata(recent_21, method='average')
                    rs_sts = ((ranks[-1] - 1) / (len(recent_21) - 1)) * 100
        except Exception as e:
            print("RRS error", ticker_symbol, e)

        rs_chart_path = create_rs_chart_png(rrs_data, ticker_symbol, charts_dir) if rrs_data is not None and len(rrs_data) > 0 else None
        long_etfs, short_etfs = get_leveraged_etfs(ticker_symbol)

        return {
            "ticker": ticker_symbol,
            "daily": round(daily_change, 2) if daily_change is not None else None,
            "intra": round(intraday_change, 2) if intraday_change is not None else None,
            "5d": round(five_day_change, 2) if five_day_change is not None else None,
            "20d": round(twenty_day_change, 2) if twenty_day_change is not None else None,
            "atr_pct": round(atr_pct, 1) if atr_pct is not None else None,
            "dist_sma50_atr": round(dist_sma50_atr, 2) if dist_sma50_atr is not None else None,
            "rs": round(rs_sts, 0) if rs_sts is not None else None,
            "rs_chart": rs_chart_path,
            "long": long_etfs,
            "short": short_etfs,
            "abc": abc_rating
        }
    except Exception as e:
        print("Error", ticker_symbol, e)
        return None


def save_uk_ohlcv_json(out_dir):
    """Save 2-year OHLCV + EMA/SMA data for all pre-defined UK stocks (for Lightweight Charts)."""
    ohlcv_dir = os.path.join(out_dir, "charts", "ohlcv")
    os.makedirs(ohlcv_dir, exist_ok=True)
    all_uk_tickers = [t for g in UK_STOCK_GROUPS.values() for t in g]
    end_date = datetime.now()
    start_date = end_date - timedelta(days=730)
    print(f"  Saving OHLCV for {len(all_uk_tickers)} UK stocks...")
    for ticker in all_uk_tickers:
        try:
            hist = yf.Ticker(ticker).history(start=start_date, end=end_date)
            if len(hist) < 20:
                print(f"  Skipping {ticker}: insufficient data"); continue
            c = hist['Close']
            ema8   = c.ewm(span=8,   adjust=False).mean()
            ema21  = c.ewm(span=21,  adjust=False).mean()
            sma50  = c.rolling(50).mean()
            sma150 = c.rolling(150).mean()
            sma200 = c.rolling(200).mean()
            def s2l(series):
                return [{"time": dt.strftime('%Y-%m-%d'), "value": round(float(v), 2)}
                        for dt, v in series.items() if not pd.isna(v)]
            ohlcv = []
            for dt, row in hist.iterrows():
                try:
                    ohlcv.append({"time": dt.strftime('%Y-%m-%d'),
                                  "open":   round(float(row['Open']),  2),
                                  "high":   round(float(row['High']),  2),
                                  "low":    round(float(row['Low']),   2),
                                  "close":  round(float(row['Close']), 2),
                                  "volume": int(row['Volume'])})
                except Exception:
                    continue
            safe = re.sub(r'[^a-zA-Z0-9]', '_', ticker)
            data = {"ticker": ticker, "ohlcv": ohlcv,
                    "ema8": s2l(ema8), "ema21": s2l(ema21),
                    "sma50": s2l(sma50), "sma150": s2l(sma150), "sma200": s2l(sma200)}
            path = os.path.join(ohlcv_dir, f"{safe}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            print(f"  Saved OHLCV {ticker} ({len(ohlcv)} days)")
            time.sleep(0.1)
        except Exception as e:
            print(f"  OHLCV error {ticker}: {e}")


def build_uk_screener(out_dir):
    """Query TradingView Screener for UK stocks, compute derived metrics, save JSON."""
    try:
        from tradingview_screener import Query, Column
    except ImportError:
        print("tradingview-screener not installed – skipping UK screener"); return
    import math
    print("Building UK screener data...")
    fields = ['name', 'close', 'change', 'volume', 'market_cap_basic',
              'RSI', 'EMA8', 'EMA21', 'SMA50', 'SMA150', 'SMA200',
              'ATR', 'sector', 'industry',
              'price_52_week_high', 'price_52_week_low',
              'Perf.1M', 'Perf.3M', 'Perf.6M', 'Perf.YTD',
              'Perf.1Y', 'Perf.3Y', 'Perf.5Y', 'Perf.10Y',
              'relative_volume_10d_calc']
    try:
        count, df = (Query()
                     .select(*fields)
                     .set_markets('uk')
                     .where(Column('market_cap_basic') > 50_000_000,
                            Column('volume') > 50_000)
                     .order_by('market_cap_basic', ascending=False)
                     .limit(500)
                     .get_scanner_data())
        if 'change' in df.columns:
            df = df.rename(columns={'change': 'change_pct'})
        for ma in ['EMA8', 'EMA21', 'SMA50', 'SMA150', 'SMA200']:
            if ma in df.columns:
                df[f'vs_{ma}'] = ((df['close'] - df[ma]) / df[ma] * 100).round(2)
        if 'ATR' in df.columns:
            df['ATR_pct'] = (df['ATR'] / df['close'] * 100).round(2)
        if 'price_52_week_high' in df.columns:
            df['vs_52wk_high'] = ((df['close'] - df['price_52_week_high']) / df['price_52_week_high'] * 100).round(2)
        # Rename dotted/long field names to clean JSON keys
        df = df.rename(columns={k: v for k, v in {
            'Perf.1M': 'perf_1m', 'Perf.3M': 'perf_3m', 'Perf.6M': 'perf_6m',
            'Perf.YTD': 'perf_ytd', 'Perf.1Y': 'perf_1y', 'Perf.3Y': 'perf_3y',
            'Perf.5Y': 'perf_5y', 'Perf.10Y': 'perf_10y',
            'relative_volume_10d_calc': 'rel_vol',
        }.items() if k in df.columns})
        for col in ['close', 'RSI', 'EMA8', 'EMA21', 'SMA50', 'SMA150', 'SMA200', 'ATR', 'change_pct',
                    'price_52_week_high', 'price_52_week_low', 'rel_vol',
                    'perf_1m', 'perf_3m', 'perf_6m', 'perf_ytd',
                    'perf_1y', 'perf_3y', 'perf_5y', 'perf_10y']:
            if col in df.columns:
                df[col] = df[col].round(2)
        if 'ticker' in df.columns:
            df = df.rename(columns={'ticker': 'tv_symbol'})
        stocks = df.to_dict('records')
        for stock in stocks:
            for k, v in list(stock.items()):
                if isinstance(v, float) and math.isnan(v):
                    stock[k] = None
        screener = {"built_at": datetime.utcnow().isoformat() + "Z",
                    "total": count, "stocks": stocks}
        path = os.path.join(out_dir, "uk_screener.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(screener, f, ensure_ascii=False, indent=2)
        print(f"Wrote {path} ({len(stocks)} of {count} stocks)")
    except Exception as e:
        print(f"UK screener error: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data", help="Output directory (default: data)")
    args = parser.parse_args()
    out_dir = args.out_dir
    charts_dir = os.path.join(out_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)

    print("Fetching economic events (US + UK)...")
    events = get_upcoming_key_events()

    # Merge US and UK groups into one ordered dict for processing
    all_groups = {**STOCK_GROUPS, **UK_STOCK_GROUPS}

    print("Fetching stock data...")
    groups_data = {}
    for group_name, tickers in all_groups.items():
        benchmark = GROUP_BENCHMARK.get(group_name, "SPY")
        rows = []
        for i, ticker in enumerate(tickers):
            print(f"  [{group_name}] {i+1}/{len(tickers)} {ticker}  (vs {benchmark})")
            row = get_stock_data(ticker, charts_dir, benchmark=benchmark)
            if row:
                rows.append(row)
            time.sleep(0.15)
        groups_data[group_name] = rows

    print("Computing column ranges...")
    column_ranges = {}
    for group_name, rows in groups_data.items():
        daily_v = [r["daily"] for r in rows if r.get("daily") is not None]
        intra_v = [r["intra"] for r in rows if r.get("intra") is not None]
        five_v = [r["5d"] for r in rows if r.get("5d") is not None]
        twenty_v = [r["20d"] for r in rows if r.get("20d") is not None]
        column_ranges[group_name] = {
            "daily": (min(daily_v) if daily_v else -10, max(daily_v) if daily_v else 10),
            "intra": (min(intra_v) if intra_v else -10, max(intra_v) if intra_v else 10),
            "5d": (min(five_v) if five_v else -20, max(five_v) if five_v else 20),
            "20d": (min(twenty_v) if twenty_v else -30, max(twenty_v) if twenty_v else 30),
        }

    snapshot = {
        "built_at": datetime.utcnow().isoformat() + "Z",
        "groups": groups_data,
        "column_ranges": column_ranges,
    }

    # Merge Industries_COLORS and UK_LARGE_CAP_COLORS for frontend colour lookup
    combined_colors = {**Industries_COLORS, **UK_LARGE_CAP_COLORS}

    meta = {
        "SECTOR_COLORS": SECTOR_COLORS,
        "TICKER_TO_SECTOR": TICKER_TO_SECTOR,
        "Industries_COLORS": combined_colors,
        "SECTOR_ORDER": list(SECTOR_COLORS.keys()),
        "default_symbol": STOCK_GROUPS["Indices"][0] if STOCK_GROUPS["Indices"] else "SPY",
        "GROUP_BENCHMARK": GROUP_BENCHMARK,
        "TICKER_NAMES": TICKER_NAMES,
    }

    snapshot_path = os.path.join(out_dir, "snapshot.json")
    events_path = os.path.join(out_dir, "events.json")
    meta_path = os.path.join(out_dir, "meta.json")

    with open(snapshot_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=2)
    with open(events_path, "w", encoding="utf-8") as f:
        json.dump(events, f, ensure_ascii=False, indent=2)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("Wrote", snapshot_path, events_path, meta_path, "and charts in", charts_dir)

    print("Saving UK OHLCV for Lightweight Charts...")
    save_uk_ohlcv_json(out_dir)
    print("Building UK screener...")
    build_uk_screener(out_dir)


if __name__ == "__main__":
    main()
