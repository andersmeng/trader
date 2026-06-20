from datetime import datetime, date

import yfinance as yf
import pandas as pd

from ..core.bar import Bar


def _parse_date(d: str | date | datetime | None) -> str:
    if d is None:
        return ""
    if isinstance(d, str):
        return d
    return d.strftime("%Y-%m-%d")


def fetch_bars(symbol: str, start: str | date | None = None,
               end: str | date | None = None,
               interval: str = "1d") -> list[Bar]:
    start_s = _parse_date(start) if start else None
    end_s = _parse_date(end) if end else None

    ticker = yf.Ticker(symbol)
    df = ticker.history(start=start_s, end=end_s, interval=interval)

    if df.empty:
        print(f"Warning: no data returned for {symbol}")
        return []

    bars = []
    for idx, row in df.iterrows():
        ts = idx.to_pydatetime() if hasattr(idx, "to_pydatetime") else idx
        bars.append(Bar(
            symbol=symbol,
            timestamp=ts,
            open=float(row["Open"]),
            high=float(row["High"]),
            low=float(row["Low"]),
            close=float(row["Close"]),
            volume=float(row["Volume"]),
        ))

    return bars


def fetch_bars_parallel(symbols: list[str], start: str | date | None = None,
                        end: str | date | None = None,
                        interval: str = "1d") -> dict[str, list[Bar]]:
    result = {}
    for sym in symbols:
        try:
            bars = fetch_bars(sym, start, end, interval)
            if bars:
                result[sym] = bars
        except Exception as e:
            print(f"Failed to fetch {sym}: {e}")
    return result


def bars_to_dataframe(bars: list[Bar]) -> pd.DataFrame:
    records = []
    for b in bars:
        records.append({
            "timestamp": b.timestamp,
            "open": b.open,
            "high": b.high,
            "low": b.low,
            "close": b.close,
            "volume": b.volume,
        })
    df = pd.DataFrame(records)
    if not df.empty:
        df.set_index("timestamp", inplace=True)
    return df


def dataframe_to_bars(df: pd.DataFrame, symbol: str) -> list[Bar]:
    bars = []
    for idx, row in df.iterrows():
        ts = idx.to_pydatetime() if hasattr(idx, "to_pydatetime") else idx
        bars.append(Bar(
            symbol=symbol,
            timestamp=ts,
            open=float(row.get("Open", row.get("open", 0))),
            high=float(row.get("High", row.get("high", 0))),
            low=float(row.get("Low", row.get("low", 0))),
            close=float(row.get("Close", row.get("close", 0))),
            volume=float(row.get("Volume", row.get("volume", 0))),
        ))
    return bars
