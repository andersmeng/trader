from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone


@dataclass(frozen=True)
class ExchangeConfig:
    """Trading session definition for a single exchange.

    All times are local to the exchange. DST is approximated by month:
    Apr–Oct uses ``utc_offset_summer``, Nov–Mar uses ``utc_offset_winter``.
    """
    name: str
    suffix: str                  # Yahoo Finance suffix (e.g. ".CO", ".ST")
    utc_offset_winter: int       # hours behind UTC (EST = -5, CET = +1)
    utc_offset_summer: int       # DST offset (EDT = -4, CEST = +2)
    open_hour: int
    open_minute: int
    close_hour: int
    close_minute: int
    weekdays_only: bool = True

    # ── time helpers ────────────────────────────────────────

    def _utc_offset_now(self) -> int:
        m = datetime.now(timezone.utc).month
        return self.utc_offset_summer if 4 <= m <= 10 else self.utc_offset_winter

    def now_local(self) -> datetime:
        return datetime.now(timezone.utc) + timedelta(hours=self._utc_offset_now())

    # ── market status ───────────────────────────────────────

    def is_open(self, now: datetime | None = None) -> bool:
        if now is None:
            now = self.now_local()
        if self.weekdays_only and now.weekday() >= 5:
            return False
        mins = now.hour * 60 + now.minute
        open_m = self.open_hour * 60 + self.open_minute
        close_m = self.close_hour * 60 + self.close_minute
        return open_m <= mins < close_m

    def time_until_open(self, now: datetime | None = None) -> timedelta | None:
        now = self.now_local() if now is None else now
        if self.is_open(now):
            return timedelta()
        open_t = now.replace(hour=self.open_hour, minute=self.open_minute,
                             second=0, microsecond=0)
        if now < open_t:
            return open_t - now
        # next day
        next_day = open_t + timedelta(days=1)
        while self.weekdays_only and next_day.weekday() >= 5:
            next_day += timedelta(days=1)
        return next_day - now

    def status_string(self, now: datetime | None = None) -> str:
        now = self.now_local() if now is None else now
        if self.is_open(now):
            remaining = self.close_hour * 60 + self.close_minute - (now.hour * 60 + now.minute)
            return f"{self.name} OPEN  ({remaining // 60}h{remaining % 60:02d} left)"
        if self.weekdays_only and now.weekday() >= 5:
            return f"{self.name} CLOSED ({now.strftime('%a')} — weekend)"
        open_m = self.open_hour * 60 + self.open_minute
        now_m = now.hour * 60 + now.minute
        if now_m < open_m:
            til = open_m - now_m
            return f"{self.name} CLOSED (opens in {til // 60}h{til % 60:02d})"
        return f"{self.name} CLOSED (after-hours)"


# ── registry ───────────────────────────────────────────────

EXCHANGES: dict[str, ExchangeConfig] = {
    "US": ExchangeConfig("US Market",  "",    -5, -4,  9, 30, 16,  0),
    "CO": ExchangeConfig("Copenhagen", ".CO",  1,  2,  9,  0, 17,  0),
    "ST": ExchangeConfig("Stockholm",  ".ST",  1,  2,  9,  0, 17, 30),
    "HE": ExchangeConfig("Helsinki",   ".HE",  2,  3, 10,  0, 18, 30),
    "OL": ExchangeConfig("Oslo",       ".OL",  1,  2,  9,  0, 17, 30),
}


def detect_exchange(symbol: str) -> ExchangeConfig:
    """Return the exchange that matches *symbol*'s suffix.  Defaults to US."""
    for cfg in EXCHANGES.values():
        if cfg.suffix and symbol.upper().endswith(cfg.suffix.upper()):
            return cfg
    return EXCHANGES["US"]


# ── aggregate status (multiple exchanges) ──────────────────

def aggregate_status(symbols: list[str]) -> str:
    """One-line summary of which exchanges are open/closed for the given symbols."""
    seen: set[str] = set()
    parts: list[str] = []
    for sym in symbols:
        ex = detect_exchange(sym)
        if ex.name not in seen:
            seen.add(ex.name)
            parts.append(ex.status_string())
    return "  |  ".join(parts)
