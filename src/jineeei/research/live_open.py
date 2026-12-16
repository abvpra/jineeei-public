"""Today's real open of a stock, from the market-data feeds (read-only prices: Groww's minute bars for India, Alpaca's IEX bars for the US).

The AI manager (src/jineeei/manager) never imports a market-data or broker client itself; it asks this module for a price."""
from __future__ import annotations

import datetime as dt
import logging
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)
_US_OPEN: dict[tuple[str, dt.date], float] = {}  # a US open never changes once seen


def session_open(conn, market: str, symbol: str, day: dt.date, now: dt.datetime) -> float | None:
    """IN = the 09:15 IST minute (bars_1m, else Groww's candle); US = the first IEX bar at 09:30 ET. None before the open or when not known yet.
    Never a close-only price. Never raises."""
    try:
        if market == "IN":
            from ..groww import live

            return live.session_open(conn, symbol, day, now)
        from .. import alpaca_live

        if (symbol, day) in _US_OPEN:
            return _US_OPEN[(symbol, day)]
        t0 = dt.datetime.combine(day, dt.time(9, 30), tzinfo=ZoneInfo("America/New_York"))
        if now < t0 + dt.timedelta(minutes=1) or not alpaca_live.enabled():
            return None
        bars = alpaca_live.bars_1m(symbol, t0, min(now, t0 + dt.timedelta(minutes=3)))
        if bars and bars[0]["ts"].astimezone(dt.UTC) == t0.astimezone(dt.UTC):
            _US_OPEN[(symbol, day)] = bars[0]["open"]
            return bars[0]["open"]
    except Exception:
        log.warning("live open lookup failed for %s", symbol, exc_info=True)
    return None
