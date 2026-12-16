"""Fixes found by the first research-check on real data (2026-10-17)."""

import datetime as dt
import io

import openpyxl
import pytest
from psycopg.types.numeric import FloatLoader

from jineeei import universes
from jineeei.collectors import nse_corp_actions, nse_eod, nse_reference, us_reference
from jineeei.db import InstrumentCache, upsert
from jineeei.research import check, data

D = dt.date(2026, 10, 16)


# ---------------------------------------------------------------- corporate actions
@pytest.mark.parametrize(
    "subject, expected",
    [
        ("Bonus 1:1", [("bonus", 0.5)]),
        ("Bonus 1:2", [("bonus", 2 / 3)]),
        ("BONUS 3 : 1", [("bonus", 0.25)]),
        (
            "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 1/- Per Share",
            [("split", 0.1)],
        ),
        (
            "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Re 1/- Per Share",
            [("split", 0.1)],
        ),
        ("Fv Split From Rs.10/- To Rs.2/-", [("split", 0.2)]),
        ("Stock Split From Rs.5/- to Rs.2.50/-", [("split", 0.5)]),
        (
            "Consolidation Of Shares From Rs 1/- Per Share To Rs 10/- Per Share",
            [("consolidation", 10.0)],
        ),
        ("Bonus 1:1 And Face Value Split From Rs 10/- To Rs 5/-", [("bonus", 0.5), ("split", 0.5)]),
        ("Interim Dividend - Rs 5 Per Share", [("dividend", None)]),
        ("Rights 1:5 @ Premium Rs 100/-", [("other", None)]),
    ],
)
def test_parse_subject(subject, expected):
    got = nse_corp_actions.parse_subject(subject)
    assert [k for k, _ in got] == [k for k, _ in expected]
    for (_, f), (_, e) in zip(got, expected, strict=True):
        assert f == pytest.approx(e) if e is not None else f is None


def test_parse_payload_tolerates_key_names():
    payload = {"data": [
        {"symbol": "NESTLEIND", "series": "EQ", "subject": "Face Value Split (Sub-Division) - "
         "From Rs 10/- Per Share To Re 1/- Per Share", "exDate": "05-Jan-2024"},
        {"SYMBOL": "TCS", "PURPOSE": "Bonus 1:1", "EX_DATE": "2018-05-31"},
        {"symbol": "X", "subject": "Dividend", "exDate": "-"},  # no ex-date -> skipped
    ]}  # fmt: skip
    rows = nse_corp_actions.parse_payload(payload)
    assert [(r["symbol"], r["ex_date"], r["kind"]) for r in rows] == [
        ("NESTLEIND", dt.date(2024, 1, 5), "split"),
        ("TCS", dt.date(2018, 5, 31), "bonus"),
    ]


def test_indian_split_is_adjusted_from_corporate_actions(conn):
    """NESTLEIND-style 1:10 split; bhavcopy PREV_CLOSE is unadjusted."""
    cache = InstrumentCache(conn)
    iid = cache.get("IN", "NEST", "EQ", currency="INR", asset_type="Stock")
    days = [dt.date(2024, 1, 2), dt.date(2024, 1, 3), dt.date(2024, 1, 4), dt.date(2024, 1, 5)]
    closes = [26000, 26500, 26700, 2660]
    upsert(conn, "ohlcv_daily",
           ["trade_date", "instrument_id", "close", "prev_close", "volume", "source"],
           ["instrument_id", "trade_date"],
           [(d, iid, c, p, 1000, "t") for d, c, p in zip(days, closes, [None, *closes[:-1]],
                                                          strict=True)])  # fmt: skip
    conn.commit()
    conn.adapters.register_loader("numeric", FloatLoader)
    px = data.prices("IN", "2024-01-01", "2024-01-10", conn=conn)
    assert px.ret.iloc[-1] == pytest.approx(2660 / 26700 - 1)  # no action loaded: -90%
    nse_corp_actions.store(conn, nse_corp_actions.parse_payload([
        {"symbol": "NEST", "subject": "Face Value Split (Sub-Division) - From Rs 10/- Per Share "
         "To Re 1/- Per Share", "exDate": "05-Jan-2024"}]))  # fmt: skip
    conn.commit()
    px = data.prices("IN", "2024-01-01", "2024-01-10", conn=conn)
    assert px.ret.iloc[-1] == pytest.approx(2660 / 2670 - 1)
    assert px.adj_close.iloc[0] == pytest.approx(2600)
    assert px.adj_close.iloc[-1] == pytest.approx(2660)


# ---------------------------------------------------------------- NSE files
def test_xlsx_price_file(fixture_text):
    text = fixture_text("sec_bhavdata_full_16102026.csv")
    wb = openpyxl.Workbook()
    ws = wb.active
    for i, line in enumerate(text.strip().splitlines()):
        cells = [c.strip() for c in line.split(",")]
        if i > 0:
            cells[2] = dt.datetime(2026, 10, 16)  # Excel stores DATE1 as a real date
            cells = [c if not isinstance(c, str) or not c.replace(".", "").isdigit() else float(c)
                     for c in cells]  # fmt: skip
        ws.append(cells)
    buf = io.BytesIO()
    wb.save(buf)
    resp = type("R", (), {"content": buf.getvalue(), "text": "garbage"})()
    assert nse_eod.parse_sec_bhavdata(nse_eod.response_text(resp), D) == nse_eod.parse_sec_bhavdata(
        text, D
    )


def _bhav(day: dt.date, rows: list[tuple[str, float, float]]) -> str:
    head = ("SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, "
            "CLOSE_PRICE, AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER")  # fmt: skip
    body = [f"{s}, EQ, {day:%d-%b-%Y}, {p}, {c}, {c}, {c}, {c}, {c}, {c}, 1000, 1.0, 10, 500, 50.00"
            for s, p, c in rows]  # fmt: skip
    return "\n".join([head, *body]) + "\n"


def test_special_session_is_discovered_and_fetched(conn):
    """Budget Sunday 2026-02-01: Friday stored, Sunday never fetched, Monday's PREV_CLOSE
    refers to Sunday."""
    fri, sun, mon = dt.date(2026, 1, 30), dt.date(2026, 2, 1), dt.date(2026, 2, 2)
    syms = [f"S{k}" for k in range(60)]
    files = {
        fri: _bhav(fri, [(s, 100, 100) for s in syms]),
        sun: _bhav(sun, [(s, 100, 90) for s in syms]),
        mon: _bhav(mon, [(s, 90, 95) for s in syms]),
    }

    class Nse:
        def get(self, url, api=False):
            for d, text in files.items():
                if f"{d:%d%m%Y}" in url and "sec_bhavdata" in url:
                    return type("R", (), {"text": text})()
            return None

    for d in (fri, mon):
        nse_eod.collect_day(conn, Nse(), d, ("eod",))
    assert nse_eod.missed_sessions(conn, fri, mon) == [(fri, mon)]
    assert nse_eod.fetch_special_sessions(conn, Nse(), fri, mon) == [sun]
    assert nse_eod.missed_sessions(conn, fri, mon) == []


# ---------------------------------------------------------------- classification
def test_us_test_tickers_are_not_stocks():
    row = {"symbol": "ZVZZT", "name": "NASDAQ TEST STOCK", "assetType": "Stock"}
    assert us_reference.classify(row) == "Other"
    assert us_reference.classify({"symbol": "ZXZZT", "name": "x", "assetType": "Stock"}) == "Other"
    assert (
        us_reference.classify({"symbol": "LINE", "name": "Lineage", "assetType": "Stock"})
        == "Stock"
    )


def test_nse_equity_list_marks_etfs(conn):
    cache = InstrumentCache(conn)
    ids = {s: cache.get("IN", s, "EQ", currency="INR", asset_type="Stock")
           for s in ("RELIANCE", "LIQUIDCASE", "OLDCO")}  # fmt: skip
    upsert(conn, "ohlcv_daily", ["trade_date", "instrument_id", "close", "source"],
           ["instrument_id", "trade_date"],
           [(D, ids["RELIANCE"], 1400, "t"), (D, ids["LIQUIDCASE"], 116, "t"),
            (dt.date(2022, 1, 3), ids["OLDCO"], 50, "t")])  # fmt: skip
    text = ("SYMBOL,NAME OF COMPANY, SERIES, DATE OF LISTING, PAID UP VALUE, MARKET LOT, "
            "ISIN NUMBER, FACE VALUE\nRELIANCE,Reliance Industries Limited,EQ,29-NOV-1995,10,1,"
            "INE002A01018,10\n")  # fmt: skip
    stocks = nse_reference.parse_equity_list(text)
    assert stocks[0]["listed_on"] == dt.date(1995, 11, 29)
    nse_reference.classify_in_instruments(conn, stocks)
    kinds = dict(conn.execute("SELECT symbol, asset_type FROM instruments").fetchall())
    # still-trading non-equity -> ETF; delisted old stock keeps 'Stock' (no survivorship bias)
    assert kinds == {"RELIANCE": "Stock", "LIQUIDCASE": "ETF", "OLDCO": "Stock"}


def test_bars_before_listing_are_ignored(conn, monkeypatch):
    """Reused ticker (LINE): an earlier company's bars must not enter universes or prices."""
    monkeypatch.setitem(universes.UNIVERSES, "US", universes.LiquidityUniverse(
        "US_LIQ", "US", 10, 1.0, lookback=2, eligibility_sql="i.asset_type = 'Stock'"))  # fmt: skip
    cache = InstrumentCache(conn)
    iid = cache.get("US", "LINE", "", currency="USD", asset_type="Stock",
                    listed_on=dt.date(2024, 7, 25))  # fmt: skip
    days = [dt.date(2024, 7, 22), dt.date(2024, 7, 23), dt.date(2024, 7, 25), dt.date(2024, 7, 26)]
    upsert(conn, "ohlcv_daily", ["trade_date", "instrument_id", "close", "adj_close", "volume",
                                 "source"], ["instrument_id", "trade_date"],
           [(d, iid, c, c, 1000, "t") for d, c in zip(days, [0.18, 0.18, 80.8, 82.0],
                                                       strict=True)])  # fmt: skip
    conn.commit()
    conn.adapters.register_loader("numeric", FloatLoader)
    px = data.prices("US", "2024-07-01", "2024-07-31", conn=conn)
    assert list(px.trade_date.dt.date) == days[2:]
    assert px.ret.dropna().abs().max() < 0.1
    universes.build(conn, "US", days[0], days[-1])
    assert conn.execute("SELECT min(as_of) FROM universe_snapshots").fetchone()[0] == days[-1]


def test_research_check_infers_bonuses_when_announcements_are_missing(conn):
    """With the corporate_actions table empty, the planted 1:1 bonuses are still found from
    the prices (round ratio, ordinary traded value) and reported as inferred."""
    from synthetic import populate

    populate(conn, n_in=40, n_us=8)
    conn.execute("DELETE FROM corporate_actions")
    conn.commit()
    text, problems = check.run(years=3, url=conn.test_url)
    assert "explained by corporate-action adjustment: 10" in text, text
    assert "inferred from prices: 10" in text, text
    assert problems == [], text


# ---------------------------------------------------------------- price-checked adjustments
def _frame(market, closes, turnover=None, actions=None, vendor=None, sym="X"):
    """One instrument, consecutive business days, run through add_adjustments."""
    import pandas as pd

    days = pd.bdate_range("2024-01-01", periods=len(closes))
    df = pd.DataFrame({
        "trade_date": days, "instrument_id": 1, "symbol": sym, "series": "EQ",
        "open": closes, "high": closes, "low": closes, "close": [float(c) for c in closes],
        "prev_close": [None, *closes[:-1]], "volume": 1000.0,
        "turnover": turnover if turnover is not None else [1e6] * len(closes),
        "vendor_adj_close": vendor if vendor is not None else [None] * len(closes),
    })  # fmt: skip
    acts = None
    if actions:
        acts = pd.DataFrame([{"symbol": sym, "ex_date": days[i], "factor": f} for i, f in actions])
    return data.add_adjustments(df, market, pd.Series(days), acts), days


FLAT = [100.0] * 30


def test_announcement_without_price_move_is_skipped():
    """TVSHLTD: a 'split' that belonged to another series; equity price never moved."""
    px, _ = _frame("IN", FLAT[:20] + [97.3] + FLAT[:9], actions=[(20, 0.021)])
    assert px.ret.abs().max() < 0.03
    assert len(px.attrs["adjustments"]["skipped"]) == 1


def test_announcement_one_day_off_is_applied_where_the_price_moved():
    """HEG: 1:5 split, but the announced ex-date is a day after the price adjusted."""
    closes = FLAT[:20] + [20.5] * 10
    px, _ = _frame("IN", closes, turnover=[1e6] * 30, actions=[(21, 0.2)])
    assert px.ret.abs().max() < 0.03, px.ret.abs().max()
    assert px.attrs["adjustments"]["moved"] == 1


def test_best_subset_of_same_week_announcements():
    """Split 1:10 and a bonus announced together; only the split shows in the price."""
    closes = FLAT[:20] + [10.2] * 10
    px, _ = _frame("IN", closes, actions=[(20, 0.1), (20, 0.5)])
    assert px.ret.iloc[20] == pytest.approx(0.02, abs=1e-6)
    assert px.attrs["adjustments"]["applied"] == 1


def test_unannounced_split_is_inferred_on_normal_turnover():
    closes = FLAT[:20] + [20.0] * 10  # 1:5, turnover unchanged (5x the shares at 1/5 price)
    px, _ = _frame("IN", closes, turnover=[1e6] * 30)
    assert px.ret.abs().max() < 1e-9
    assert px.attrs["adjustments"]["inferred"][0][2] == pytest.approx(0.2)


def test_us_reverse_split_missed_by_vendor_is_inferred():
    closes = [5.0] * 20 + [50.0] * 10  # 1-for-10 reverse split Alpaca didn't adjust
    px, _ = _frame("US", closes, turnover=[1e6] * 30, vendor=closes)
    assert px.ret.abs().max() < 1e-9
    assert px.attrs["adjustments"]["inferred"][0][2] == 10


def test_genuine_jump_on_huge_volume_is_not_inferred():
    closes = [5.0] * 20 + [15.0] * 10  # +200% biotech news: turnover 30x
    tv = [1e6] * 20 + [3e7] + [5e6] * 9
    px, _ = _frame("US", closes, turnover=tv, vendor=closes)
    assert px.ret.iloc[20] == pytest.approx(2.0)
    assert px.attrs["adjustments"]["inferred"] == []


def test_preference_share_actions_are_ignored():
    assert nse_corp_actions.parse_subject(
        "Bonus Issue Of Non-Convertible Redeemable Preference Shares 4:1"
    ) == [("other", None)]
    rows = nse_corp_actions.parse_payload(
        [{"symbol": "TVSHLTD", "series": "P1", "subject": "Face Value Split From Rs 10 To Rs 2",
          "exDate": "08-Sep-2026"},
         {"symbol": "HEG", "series": "EQ", "subject": "Face Value Split (Sub-Division) - From "
          "Rs 10/- Per Share To Rs 2/- Per Share", "exDate": "18-Oct-2024"}]
    )  # fmt: skip
    assert [r["symbol"] for r in rows] == ["HEG"]
