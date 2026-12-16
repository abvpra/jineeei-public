"""FII/FPI and DII provisional cash-market flows (₹ crore) from NSE.

NSE's API only serves the latest day, so this must run every trading evening;
history accumulates from the first run. (Historical backfill needs another
source — e.g. NSDL FPI monthly data — and is a Phase 1 task.)
"""

from __future__ import annotations

import logging

import psycopg

from .. import runlog
from ..db import upsert
from ..http import NseClient
from ._parse import nse_date, num

log = logging.getLogger(__name__)

URL = "https://www.nseindia.com/api/fiidiiTradeReact"


def parse(payload: list[dict]) -> list[dict]:
    out = []
    for item in payload:
        cat = item.get("category", "").upper()
        if cat.startswith(("FII", "FPI")):
            category = "FII"
        elif cat.startswith("DII"):
            category = "DII"
        else:
            continue
        out.append(
            {
                "trade_date": nse_date(item["date"]),
                "category": category,
                "buy_cr": num(str(item.get("buyValue"))),
                "sell_cr": num(str(item.get("sellValue"))),
                "net_cr": num(str(item.get("netValue"))),
            }
        )
    return out


def collect(conn: psycopg.Connection, client: NseClient) -> None:
    with runlog.track(conn, "nse_fii_dii") as run:
        resp = client.get(URL, api=True)
        if resp is None:
            raise runlog.NotPublished("fii/dii endpoint returned 404")
        rows = parse(resp.json())
        if rows:
            run.target_date = rows[0]["trade_date"]
        run.rows = upsert(
            conn,
            "fii_dii_flows",
            ["trade_date", "category", "buy_cr", "sell_cr", "net_cr", "source"],
            ["trade_date", "category"],
            [
                (
                    r["trade_date"],
                    r["category"],
                    r["buy_cr"],
                    r["sell_cr"],
                    r["net_cr"],
                    "nse_fiidiiTradeReact",
                )
                for r in rows
            ],
        )
