"""Live Market & Macro Data tools (yfinance + FRED) for the local M5 Pro harness.

Matches the Open WebUI `Market Data (yfinance + FRED)` toolset so `local_quick_ask`
and local agents can automatically decide when to fetch structured equity quotes,
major indices, yields, oil, gold, crypto, and Federal Reserve (FRED) macro data
without scraping webpages.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import urllib.request
from typing import Any


MARKET_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_market_snapshot",
            "description": (
                "Fetch a fast, structured summary of major US stock indices "
                "(S&P 500, Nasdaq Composite, Dow 30, Russell 2000), VIX, 10Y/2Y "
                "Treasury yields, WTI Crude Oil, Gold, DXY, Bitcoin, and FEDFUNDS "
                "via yfinance and FRED. Call this whenever the user asks how the "
                "stock market, bonds, oil, or macro markets did today."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ticker_quote",
            "description": (
                "Fetch structured price, 1-day and period percentage change, "
                "day/52-week range, and market cap for one or more comma-separated "
                "stock, ETF, index, commodity, or crypto ticker symbols via yfinance."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbols": {
                        "type": "string",
                        "description": (
                            "Comma-separated Yahoo Finance ticker symbols "
                            '(e.g. "AAPL, NVDA, META, GOOGL, INTU, SPY, QQQ").'
                        ),
                    },
                    "period": {
                        "type": "string",
                        "description": (
                            "Lookback window for period change "
                            "(one of 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, ytd). Default '5d'."
                        ),
                        "default": "5d",
                    },
                },
                "required": ["symbols"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_fred_macro",
            "description": (
                "Fetch official Federal Reserve Economic Data (FRED) macroeconomic "
                "series directly as structured observations (yields, Fed funds rate, "
                "CPI inflation, unemployment, GDP, mortgage rates)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "series_ids": {
                        "type": "string",
                        "description": (
                            "Comma-separated FRED series IDs (e.g. DGS10=10Y yield, "
                            "DGS2=2Y yield, T10Y2Y=10Y-2Y spread, FEDFUNDS=Fed Funds, "
                            "CPIAUCSL=CPI, UNRATE=Unemployment, MORTGAGE30US=30Y mortgage)."
                        ),
                        "default": "DGS10,DGS2,FEDFUNDS,CPIAUCSL,UNRATE",
                    },
                    "lookback_days": {
                        "type": "integer",
                        "description": "How many trailing calendar days to inspect (default 400).",
                        "default": 400,
                    },
                },
            },
        },
    },
]


def _safe_float(val: Any) -> float | None:
    try:
        if val is None:
            return None
        f = float(val)
        return f if f == f else None
    except Exception:
        return None


def _http_get_text(url: str, timeout: int = 10) -> tuple[int, str]:
    """Fetch a URL using curl_cffi (Chrome impersonation) when available, else urllib."""
    try:
        import curl_cffi.requests as creq  # type: ignore[import-untyped]

        resp = creq.get(url, impersonate="chrome", timeout=timeout)
        return int(resp.status_code), str(resp.text)
    except ImportError:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")


def fetch_market_snapshot() -> str:
    """Fetch major US indices, VIX, yields, oil, gold, DXY, BTC, and FRED rates."""
    try:
        import yfinance as yf  # type: ignore[import-untyped]
    except ImportError as exc:
        return json.dumps({"error": f"yfinance is not installed: {exc}"})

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
    rows: list[dict[str, Any]] = []
    yf_error = ""
    try:
        df = yf.download(
            list(symbols.keys()),
            period="5d",
            interval="1d",
            progress=False,
            auto_adjust=False,
        )
        close = df["Close"]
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
                    "previous_close": round(prev, 4 if sym == "^TNX" else 2),
                    "change_1d_pct": round(pct, 2),
                    "date": series.index[-1].strftime("%Y-%m-%d"),
                }
            )
    except Exception as exc:
        yf_error = str(exc)

    macro: dict[str, Any] = {}
    start_date = (dt.date.today() - dt.timedelta(days=45)).isoformat()
    for sid in ("DGS10", "DGS2", "FEDFUNDS"):
        try:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start_date}"
            status, text = _http_get_text(url, timeout=8)
            if status == 200:
                valid = [
                    r
                    for r in csv.reader(io.StringIO(text))
                    if len(r) == 2 and r[0] != "observation_date" and r[1] not in ("", ".")
                ]
                if valid:
                    macro[sid] = {"date": valid[-1][0], "value": float(valid[-1][1])}
        except Exception:
            pass
    if "DGS10" in macro and "DGS2" in macro:
        macro["spread_10y_2y_bps"] = round(
            (macro["DGS10"]["value"] - macro["DGS2"]["value"]) * 100.0, 1
        )

    payload: dict[str, Any] = {
        "source": "yfinance + FRED",
        "fetched_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "snapshot": rows,
        "fred_rates": macro,
    }
    if yf_error:
        payload["yfinance_error"] = yf_error
    return json.dumps(payload, indent=2)


def fetch_ticker_quote(symbols: str, period: str = "5d") -> str:
    """Fetch structured quotes for up to 15 comma-separated symbols via yfinance."""
    try:
        import yfinance as yf  # type: ignore[import-untyped]
    except ImportError as exc:
        return json.dumps({"error": f"yfinance is not installed: {exc}"})

    raw = [s.strip().upper() for s in str(symbols).replace(";", ",").split(",") if s.strip()]
    if not raw:
        return json.dumps({"error": "Provide at least one ticker symbol, e.g. 'AAPL, NVDA'."})
    raw = raw[:15]
    valid_periods = {"1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "ytd"}
    eff_period = period if period in valid_periods else "5d"

    results: list[dict[str, Any]] = []
    for sym in raw:
        try:
            tk = yf.Ticker(sym)
            hist = tk.history(period=eff_period, interval="1d", auto_adjust=False)
            fi = getattr(tk, "fast_info", None)
            last_price = _safe_float(getattr(fi, "last_price", None)) if fi else None
            prev_close = _safe_float(getattr(fi, "previous_close", None)) if fi else None
            if last_price is None and not hist.empty:
                last_price = float(hist["Close"].dropna().iloc[-1])
            if prev_close is None and len(hist["Close"].dropna()) >= 2:
                prev_close = float(hist["Close"].dropna().iloc[-2])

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
                "previous_close": round(prev_close, 4) if prev_close is not None else None,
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
                        item[out_k] = (
                            round(float(val), 2)
                            if isinstance(val, (int, float))
                            else str(val)
                        )
            if not hist.empty:
                item["latest_bar_date"] = hist.index[-1].strftime("%Y-%m-%d")
            results.append(item)
        except Exception as exc:
            results.append({"symbol": sym, "error": str(exc)})

    return json.dumps({"source": "yfinance", "period": eff_period, "quotes": results}, indent=2)


def fetch_fred_macro(
    series_ids: str = "DGS10,DGS2,FEDFUNDS,CPIAUCSL,UNRATE",
    lookback_days: int = 400,
) -> str:
    """Fetch official FRED CSV observations for one or more series IDs."""
    ids = [s.strip().upper() for s in str(series_ids).replace(",", " ").split() if s.strip()][:10]
    if not ids:
        return json.dumps({"error": "Provide at least one FRED series ID (e.g. DGS10, UNRATE)."})
    try:
        days = int(lookback_days)
    except Exception:
        days = 400
    start = (dt.date.today() - dt.timedelta(days=max(30, min(days, 3650)))).isoformat()
    out: dict[str, Any] = {}
    for sid in ids:
        try:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start}"
            status, text = _http_get_text(url, timeout=10)
            if status != 200:
                out[sid] = {"error": f"HTTP {status}"}
                continue
            valid = [
                (r[0], float(r[1]))
                for r in csv.reader(io.StringIO(text))
                if len(r) == 2 and r[0] != "observation_date" and r[1] not in ("", ".")
            ]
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


def execute_market_tool(name: str, args: dict[str, Any] | None = None) -> str:
    """Dispatch a Market Data tool call by function name."""
    params = args or {}
    if name == "get_market_snapshot":
        return fetch_market_snapshot()
    if name == "get_ticker_quote":
        return fetch_ticker_quote(
            symbols=str(params.get("symbols", "")),
            period=str(params.get("period", "5d")),
        )
    if name == "get_fred_macro":
        return fetch_fred_macro(
            series_ids=str(params.get("series_ids", "DGS10,DGS2,FEDFUNDS,CPIAUCSL,UNRATE")),
            lookback_days=int(params.get("lookback_days", 400)),
        )
    return json.dumps({"error": f"Unknown tool: {name}"})
