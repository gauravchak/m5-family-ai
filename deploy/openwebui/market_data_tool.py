"""
title: Live Market & Macro Data (yfinance + FRED)
description: Fast, token-parsimonious US/global equity quotes, major indices, yields, commodities, crypto, and Federal Reserve (FRED) macro indicators without HTML scraping.
version: 1.0.0
requirements: yfinance, curl_cffi
"""

from __future__ import annotations

import asyncio
import csv
import datetime as dt
import io
import json
import math
import re
import threading
import time
from typing import Any, Callable

import curl_cffi.requests as creq
import yfinance as yf

_TICKER_RE = re.compile(r"^[A-Za-z0-9^.=_-]{1,20}$")
_FRED_RE = re.compile(r"^[A-Za-z0-9_]{1,32}$")
_NET_SEMAPHORE = threading.BoundedSemaphore(4)
_SNAPSHOT_LOCK = threading.Lock()
_SNAPSHOT_CACHE: tuple[float, str] | None = None
_SNAPSHOT_TTL_S = 60.0


def _safe_float(val: Any) -> float | None:
    try:
        if val is None:
            return None
        f = float(val)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def _fetch_snapshot_sync() -> str:
    global _SNAPSHOT_CACHE
    now = time.monotonic()
    with _SNAPSHOT_LOCK:
        if _SNAPSHOT_CACHE is not None and (now - _SNAPSHOT_CACHE[0]) < _SNAPSHOT_TTL_S:
            return _SNAPSHOT_CACHE[1]

    symbols = {
        "^GSPC": "S&P 500",
        "^IXIC": "Nasdaq Composite",
        "^DJI": "Dow 30",
        "^RUT": "Russell 2000",
        "^VIX": "VIX Volatility",
        "^TNX": "10Y Treasury Yield (%)",
        "CL=F": "WTI Crude Oil ($/bbl)",
        "GC=F": "Gold ($/oz)",
        "DX-Y.NYB": "US Dollar Index (DXY)",
        "BTC-USD": "Bitcoin (USD)",
    }
    with _NET_SEMAPHORE:
        df = yf.download(
            list(symbols.keys()),
            period="5d",
            interval="1d",
            progress=False,
            auto_adjust=False,
            timeout=10,
        )
    close = df["Close"]
    rows: list[dict[str, Any]] = []
    for sym, label in symbols.items():
        if sym not in close:
            continue
        series = close[sym].dropna()
        if series.empty:
            continue
        last = float(series.iloc[-1])
        prev = float(series.iloc[-2]) if len(series) >= 2 else last
        pct = ((last - prev) / prev * 100.0) if prev else 0.0
        rows.append(
            {
                "symbol": sym,
                "name": label,
                "price": round(last, 4 if sym == "^TNX" else 2),
                "change_1d_pct": round(pct, 2),
                "date": series.index[-1].strftime("%Y-%m-%d"),
            }
        )

    # Supplement with latest official FRED DGS10 & DGS2 yields for curve spread
    macro: dict[str, Any] = {}
    start_date = (dt.date.today() - dt.timedelta(days=45)).isoformat()
    for sid in ("DGS10", "DGS2", "FEDFUNDS"):
        try:
            url = (
                f"https://fred.stlouisfed.org/graph/fredgraph.csv"
                f"?id={sid}&cosd={start_date}"
            )
            with _NET_SEMAPHORE:
                resp = creq.get(url, impersonate="chrome", timeout=8)
            if resp.status_code == 200:
                valid = [
                    r
                    for r in csv.reader(io.StringIO(resp.text))
                    if len(r) == 2 and r[0] != "observation_date" and r[1] not in ("", ".")
                ]
                if valid:
                    v = _safe_float(valid[-1][1])
                    if v is not None:
                        macro[sid] = {"date": valid[-1][0], "value": v}
        except Exception:
            pass
    if "DGS10" in macro and "DGS2" in macro:
        macro["spread_10y_2y_bps"] = round(
            (macro["DGS10"]["value"] - macro["DGS2"]["value"]) * 100.0, 1
        )

    payload = json.dumps(
        {
            "source": "yfinance + FRED",
            "fetched_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "cache_ttl_seconds": int(_SNAPSHOT_TTL_S),
            "snapshot": rows,
            "fred_rates": macro,
        },
        indent=2,
    )
    with _SNAPSHOT_LOCK:
        _SNAPSHOT_CACHE = (time.monotonic(), payload)
    return payload


def _fetch_quotes_sync(symbols: str, period: str = "5d") -> str:
    raw = [s.strip().upper() for s in symbols.replace(";", ",").split(",") if s.strip()]
    if not raw:
        return json.dumps({"error": "Provide at least one ticker symbol, e.g. 'AAPL, NVDA'."})
    raw = raw[:15]
    valid_periods = {"1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "ytd"}
    eff_period = period if period in valid_periods else "5d"

    results: list[dict[str, Any]] = []
    for sym in raw:
        if not _TICKER_RE.fullmatch(sym):
            results.append({"symbol": sym, "error": "Invalid ticker symbol format"})
            continue
        try:
            with _NET_SEMAPHORE:
                tk = yf.Ticker(sym)
                hist = tk.history(period=eff_period, interval="1d", auto_adjust=False, timeout=10)
                fi = getattr(tk, "fast_info", None)
            last_price = _safe_float(getattr(fi, "last_price", None)) if fi else None
            prev_close = _safe_float(getattr(fi, "previous_close", None)) if fi else None
            if last_price is None and not hist.empty:
                last_price = _safe_float(hist["Close"].dropna().iloc[-1])
            if prev_close is None and len(hist["Close"].dropna()) >= 2:
                prev_close = _safe_float(hist["Close"].dropna().iloc[-2])

            chg_1d = (
                ((last_price - prev_close) / prev_close * 100.0)
                if (last_price is not None and prev_close)
                else None
            )
            period_start = (
                float(hist["Close"].dropna().iloc[0]) if not hist.empty else None
            )
            chg_period = (
                ((last_price - period_start) / period_start * 100.0)
                if (last_price is not None and period_start)
                else None
            )
            item: dict[str, Any] = {
                "symbol": sym,
                "price": round(last_price, 4) if last_price is not None else None,
                "change_1d_pct": round(chg_1d, 2) if chg_1d is not None else None,
                f"change_{eff_period}_pct": (
                    round(chg_period, 2) if chg_period is not None else None
                ),
            }
            if fi is not None:
                for attr, out_k in (
                    ("day_low", "day_low"),
                    ("day_high", "day_high"),
                    ("year_low", "52w_low"),
                    ("year_high", "52w_high"),
                    ("market_cap", "market_cap"),
                    ("currency", "currency"),
                ):
                    val = getattr(fi, attr, None)
                    if val is not None:
                        if isinstance(val, (int, float)):
                            fv = _safe_float(val)
                            if fv is not None:
                                item[out_k] = round(fv, 2)
                        else:
                            item[out_k] = str(val)
            if not hist.empty:
                item["latest_bar_date"] = hist.index[-1].strftime("%Y-%m-%d")
            results.append(item)
        except Exception as exc:
            results.append({"symbol": sym, "error": str(exc)})

    return json.dumps({"source": "yfinance", "period": eff_period, "quotes": results}, indent=2)


def _fetch_fred_sync(series_ids: str, lookback_days: int = 400) -> str:
    ids = [s.strip().upper() for s in series_ids.replace(",", " ").split() if s.strip()][:10]
    if not ids:
        return json.dumps({"error": "Provide at least one FRED series ID (e.g. DGS10, UNRATE)."})
    start = (dt.date.today() - dt.timedelta(days=max(30, min(lookback_days, 3650)))).isoformat()
    out: dict[str, Any] = {}
    for sid in ids:
        if not _FRED_RE.fullmatch(sid):
            out[sid] = {"error": "Invalid FRED series ID format"}
            continue
        try:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start}"
            with _NET_SEMAPHORE:
                resp = creq.get(url, impersonate="chrome", timeout=10)
            if resp.status_code != 200:
                out[sid] = {"error": f"HTTP {resp.status_code}"}
                continue
            valid = []
            for r in csv.reader(io.StringIO(resp.text)):
                if len(r) == 2 and r[0] != "observation_date" and r[1] not in ("", "."):
                    fv = _safe_float(r[1])
                    if fv is not None:
                        valid.append((r[0], fv))
            if not valid:
                out[sid] = {"error": "No recent observations found"}
                continue
            latest_dt, latest_val = valid[-1]
            prev_dt, prev_val = valid[-2] if len(valid) >= 2 else (latest_dt, latest_val)
            out[sid] = {
                "latest_date": latest_dt,
                "latest_value": latest_val,
                "prev_date": prev_dt,
                "prev_value": prev_val,
                "change": round(latest_val - prev_val, 4),
            }
        except Exception as exc:
            out[sid] = {"error": str(exc)}
    return json.dumps({"source": "FRED", "series": out}, indent=2)


class Tools:
    async def get_market_snapshot(
        self,
        __event_emitter__: Callable[[dict], Any] | None = None,
    ) -> str:
        """
        Fetch a fast, structured summary of major US stock indices (S&P 500, Nasdaq, Dow 30, Russell 2000), VIX, 10Y/2Y Treasury yields, WTI Crude Oil, Gold, DXY, Bitcoin, and FEDFUNDS via yfinance and FRED.
        Use this whenever the user asks how the stock market, bonds, oil, or macro markets did today without scraping webpages.
        """
        if __event_emitter__:
            await __event_emitter__(
                {"type": "status", "data": {"description": "Fetching live market snapshot (yfinance + FRED)...", "done": False}}
            )
        res = await asyncio.to_thread(_fetch_snapshot_sync)
        if __event_emitter__:
            await __event_emitter__(
                {"type": "status", "data": {"description": "Market snapshot ready", "done": True}}
            )
        return res

    async def get_ticker_quote(
        self,
        symbols: str,
        period: str = "5d",
        __event_emitter__: Callable[[dict], Any] | None = None,
    ) -> str:
        """
        Fetch structured price, 1-day and period percentage change, 52-week range, and market cap for one or more comma-separated stock, ETF, index, commodity, or crypto ticker symbols via yfinance.

        :param symbols: Comma-separated Yahoo Finance ticker symbols (e.g. "AAPL, NVDA, META, SPY, QQQ").
        :param period: Lookback window for period change (one of 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, ytd). Default "5d".
        """
        if __event_emitter__:
            await __event_emitter__(
                {"type": "status", "data": {"description": f"Fetching quotes for {symbols}...", "done": False}}
            )
        res = await asyncio.to_thread(_fetch_quotes_sync, symbols, period)
        if __event_emitter__:
            await __event_emitter__(
                {"type": "status", "data": {"description": "Quotes loaded", "done": True}}
            )
        return res

    async def get_fred_macro(
        self,
        series_ids: str = "DGS10,DGS2,FEDFUNDS,CPIAUCSL,UNRATE",
        lookback_days: int = 400,
        __event_emitter__: Callable[[dict], Any] | None = None,
    ) -> str:
        """
        Fetch official Federal Reserve Economic Data (FRED) macroeconomic series directly as structured observations (yields, Fed funds rate, CPI inflation, unemployment, GDP, mortgage rates).

        :param series_ids: Comma-separated FRED series IDs (common IDs: DGS10=10Y yield, DGS2=2Y yield, T10Y2Y=10Y-2Y spread, FEDFUNDS=Fed Funds, CPIAUCSL=CPI, UNRATE=Unemployment, MORTGAGE30US=30Y mortgage rate).
        :param lookback_days: How many trailing calendar days of observations to inspect (default 400).
        """
        if __event_emitter__:
            await __event_emitter__(
                {"type": "status", "data": {"description": f"Fetching FRED macro series ({series_ids})...", "done": False}}
            )
        res = await asyncio.to_thread(_fetch_fred_sync, series_ids, lookback_days)
        if __event_emitter__:
            await __event_emitter__(
                {"type": "status", "data": {"description": "FRED data loaded", "done": True}}
            )
        return res
