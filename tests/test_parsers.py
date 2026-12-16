import datetime as dt
import json
from decimal import Decimal

import pytest

from jineeei.checks.gaps import latest_published
from jineeei.collectors import nse_eod, nse_fii_dii, nse_reference, us_eod

D = dt.date(2026, 10, 16)


def test_sec_bhavdata_keeps_main_board_series(fixture_text):
    rows = nse_eod.parse_sec_bhavdata(fixture_text("sec_bhavdata_full_16102026.csv"), D)
    assert {(r["symbol"], r["series"]) for r in rows} == {
        ("RELIANCE", "EQ"),
        ("TCS", "EQ"),
        ("SOMEBE", "BE"),
        ("ILLIQ", "EQ"),
    }
    rel = next(r for r in rows if r["symbol"] == "RELIANCE")
    assert rel["close"] == Decimal("1427.60")
    assert rel["deliv_pct"] == Decimal("55.00")
    assert rel["deliv_qty"] == 5432109
    assert rel["turnover"] == Decimal("140461.23") * 100_000  # lakhs -> rupees
    illiq = next(r for r in rows if r["symbol"] == "ILLIQ")
    assert illiq["open"] is None and illiq["deliv_pct"] is None


def test_sec_bhavdata_rejects_wrong_date(fixture_text):
    with pytest.raises(ValueError):
        nse_eod.parse_sec_bhavdata(
            fixture_text("sec_bhavdata_full_16102026.csv"), dt.date(2026, 10, 15)
        )


def test_index_close(fixture_text):
    rows = nse_eod.parse_index_close(fixture_text("ind_close_all_16102026.csv"), D)
    by = {r["index_name"]: r for r in rows}
    assert by["NIFTY 100"]["close"] == Decimal("25990.75")
    assert by["INDIA VIX"]["pe"] is None


def test_constituents(fixture_text):
    rows = nse_reference.parse_index_constituents(fixture_text("ind_nifty100list.csv"))
    assert rows[0] == {
        "symbol": "RELIANCE",
        "series": "EQ",
        "name": "Reliance Industries Ltd.",
        "industry": "Oil Gas & Consumable Fuels",
        "isin": "INE002A01018",
    }


def test_fii_dii(fixture_text):
    rows = nse_fii_dii.parse(json.loads(fixture_text("fiidii.json")))
    by = {r["category"]: r for r in rows}
    assert by["FII"]["net_cr"] == Decimal("-2975.82")
    assert by["DII"]["trade_date"] == D


def test_holidays(fixture_text):
    hol = nse_reference.parse_holidays(json.loads(fixture_text("holidays.json")))
    assert (dt.date(2026, 1, 26), "Republic Day") in hol


def test_alpaca_merge(fixture_text):
    raw = json.loads(fixture_text("alpaca_raw.json"))["bars"]
    adj = json.loads(fixture_text("alpaca_adj.json"))["bars"]
    rows = us_eod.merge_bars(raw, adj)
    infy = next(r for r in rows if r["symbol"] == "INFY")
    assert infy["trade_date"] == D and infy["close"] == 18.4 and infy["adj_close"] == 18.1


def test_alpaca_bar_date_handles_dst():
    assert us_eod.bar_date("2026-10-16T04:00:00Z") == D  # EDT
    assert us_eod.bar_date("2026-12-01T05:00:00Z") == dt.date(2026, 12, 1)  # EST


def test_latest_published():
    from zoneinfo import ZoneInfo

    ist = ZoneInfo("Asia/Kolkata")
    assert latest_published("IN", dt.datetime(2026, 10, 16, 20, 0, tzinfo=ist)) == dt.date(
        2026, 10, 15
    )
    assert latest_published("IN", dt.datetime(2026, 10, 16, 21, 30, tzinfo=ist)) == D
    # 04:30 IST Saturday = 19:00 ET Friday
    assert latest_published("US", dt.datetime(2026, 10, 17, 4, 30, tzinfo=ist)) == D


def test_sec_bhavdata_tolerates_stray_carriage_returns(fixture_text):
    text = fixture_text("sec_bhavdata_full_16102026.csv")
    clean = nse_eod.parse_sec_bhavdata(text, D)
    mangled = text.replace("\r\n", "\n").replace("\n", "\r")  # bare-CR line endings
    assert nse_eod.parse_sec_bhavdata(mangled, D) == clean


def test_nse_date_formats():
    from jineeei.collectors._parse import nse_date

    for v in ("06-Apr-2023", "06-04-2023", "06/04/2023", "2023-04-06", "06-Apr-23",
              "06 Apr 2023", "06-April-2023", " 06-APR-2023 "):  # fmt: skip
        assert nse_date(v) == dt.date(2023, 4, 6), v


def test_index_close_blank_date_uses_file_date(fixture_text):
    text = fixture_text("ind_close_all_16102026.csv").replace("Nifty 50,16-10-2026", "Nifty 50,")
    rows = nse_eod.parse_index_close(text, D)
    assert {r["trade_date"] for r in rows} == {D}


def test_month_first_dates_accepted_only_when_they_match():
    text = "Index Name,Index Date,Closing Index Value\nNifty 100,04-06-2023,100\n"
    rows = nse_eod.parse_index_close(text, dt.date(2023, 4, 6))  # NSE wrote 6 April month-first
    assert rows[0]["trade_date"] == dt.date(2023, 4, 6)
    with pytest.raises(ValueError, match="expected"):
        nse_eod.parse_index_close(text, dt.date(2023, 4, 7))  # genuinely wrong file


def test_empty_price_file_is_an_error_that_says_why():
    with pytest.raises(ValueError, match="no EQ/BE/BZ rows"):
        nse_eod.parse_sec_bhavdata("<html>Resource not found</html>\n", D)
