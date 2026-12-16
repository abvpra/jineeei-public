# ruff: noqa: F811
"""Buy days fail closed (no lane info = experimental, no stage = "stage unknown"), show where a candidate came from, the check command
finds lists built by older code and wrong lock times, and the US lock is 09:30 New York on both sides of the DST change. Synthetic data."""

import datetime as dt
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_lanes import BEFORE_OPEN, BUY, pool_add
from test_trades import (  # noqa: F401  (fixtures)
    SYMS,
    acct,
    fixed_clock,
    mkt,
    no_diversify,
)

from jineeei import cli
from jineeei.research import paper, trades
from jineeei.web import services, trades_service
from jineeei.web.server import create_app

D = dt.date
UTC = dt.UTC
H = {"X-Jineeei-Action": "1"}


@pytest.fixture
def strict(acct, mkt):
    trades.update_account(mkt, "IN", {"slot_size": 100000, "lanes_allowed": ["trusted"], "exclude_stages": ["late"]})
    pool_add(mkt, SYMS[0], "algo", "momentum")  # trusted in India
    return mkt


def strip(monkeypatch, *, lanes=False, timing=False):
    """The Recommended rows as an older list saw them: no lane info and / or no stage chip."""
    real = trades._rank_rows

    def rows(*a, **k):
        r = real(*a, **k)
        for x in r["rows"]:
            if lanes:
                x.pop("lanes", None)
            if timing:
                x.pop("timing", None)
        return r

    monkeypatch.setattr(trades, "_rank_rows", rows)
    if timing:
        monkeypatch.setattr(trades.stage, "annotate", lambda *a, **k: {})


# ----------------------------------------------------------------------------- fail closed
def test_a_candidate_with_no_lane_info_counts_as_experimental(strict, monkeypatch):
    strip(monkeypatch, lanes=True)
    day = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)
    assert day["top"] == [] and day["buys"] == 0
    assert all(c["excluded_kind"] == "lane" and "lane experimental" in c["excluded"] for c in day["candidates"])
    assert all(c["lanes"]["status"] == "experimental" for c in day["candidates"])  # stored, so the page does not show a dash
    trades.update_account(strict, "IN", {"lanes_allowed": ["trusted", "experimental"]})
    strict.commit()
    again = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)
    assert len(again["top"]) == 5  # named explicitly, an unknown lane is taken like any experimental one


def test_a_candidate_with_no_stage_is_left_out_as_stage_unknown(strict, monkeypatch):
    trades.update_account(strict, "IN", {"lanes_allowed": ["trusted", "lead", "experimental"], "exclude_stages": []})
    strict.commit()
    strip(monkeypatch, timing=True)
    day = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)
    assert day["top"] == []
    assert all(c["excluded"] == "stage unknown" and c["excluded_kind"] == "stage" for c in day["candidates"])
    assert day["buys"] == 0


def test_lane_and_stage_reasons_are_both_given(strict, monkeypatch):
    strip(monkeypatch, lanes=True, timing=True)
    day = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)
    c = day["candidates"][0]
    assert "lane experimental" in c["excluded"] and "stage unknown" in c["excluded"] and c["excluded_kind"] == "lane"
    assert c["in_research_top"] or day["research_top"]  # the shadows still follow the research list


def test_a_stock_with_a_lane_and_a_stage_still_passes(strict):
    day = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)
    assert [c["symbol"] for c in day["top"]] == [SYMS[0]]
    assert (day["top"][0]["timing"] or {}).get("stage") and day["top"][0]["lanes"]["status"] == "trusted"
    assert day["audit"]["older_code"] is False and day["audit"]["lock_ok"] is True and not day["audit"]["exposed"]


# ----------------------------------------------------------------------------- origin on the screen
def test_candidates_carry_their_origin_and_the_screen_shows_it(acct, mkt):
    day = trades.build_buy_day(mkt, "IN", BUY, now=BEFORE_OPEN)
    origin = {c["symbol"]: c["origin"] for c in day["candidates"]}
    assert [origin[s] for s in SYMS[:3]] == ["chosen"] * 3 and {origin[s] for s in SYMS[3:8]} == {"top"}
    js = (Path(__file__).parent.parent / "src/jineeei/web/static/app.js").read_text()
    assert "Chosen pool" in js and "Universe top" in js and "New listings wildcard" in js and js.count("trOriginTag(c, bd)") == 2
    assert "Built by older code: lane/stage filters not applied" in js


# ----------------------------------------------------------------------------- the check
def old_list(conn, day):
    """Turns a stored list into one an older build would have made: eligible rows with no lane or stage, and a wrong lock time."""
    conn.execute("UPDATE buy_days SET candidates = (SELECT jsonb_agg((c - 'lanes') - 'timing') FROM jsonb_array_elements(candidates) c), "
                 "locked_at = %s WHERE id = %s", (dt.datetime(2026, 10, 19, 0, 0, tzinfo=UTC), day["id"]))  # fmt: skip
    conn.commit()


def test_the_check_finds_old_rows_and_keeps_a_locked_list_frozen(acct, mkt):
    day = trades.build_buy_day(mkt, "IN", BUY, now=BEFORE_OPEN)
    old_list(mkt, day)
    after = paper.opens_at("IN", BUY) + dt.timedelta(hours=1)
    r = trades.check_buy_days(mkt, "IN", now=after)
    d = r["days"][0]
    assert d["locked"] and d["action"] == "frozen" and "after" not in d
    b = d["before"]
    assert set(b["missing_lanes"]) == set(b["missing_stage"]) == {c["symbol"] for c in day["candidates"]}
    assert b["older_code"] and set(b["exposed"]) == {c["symbol"] for c in day["candidates"] if c["eligible"]}
    assert b["lock_ok"] is False and b["lock_expected"] == paper.opens_at("IN", BUY)
    stored = trades.buy_day_row(mkt, trades.get_account(mkt, "IN")["id"], BUY)
    assert all("lanes" not in c for c in stored["candidates"])  # still frozen
    view = trades.buy_day_view(mkt, "IN", day["id"], now=after)
    assert view["audit"]["older_code"]


def test_the_check_rebuilds_a_list_that_is_not_locked_yet(strict, monkeypatch):
    day = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)
    old_list(strict, day)
    r = trades.check_buy_days(strict, "IN", now=BEFORE_OPEN)
    d = r["days"][0]
    assert d["action"] == "rebuilt" and d["before"]["older_code"] and d["before"]["lock_ok"] is False
    assert not d["after"]["older_code"] and d["after"]["lock_ok"] is True and not d["after"]["missing_lanes"]
    assert [c["symbol"] for c in trades.buy_day_row(strict, trades.get_account(strict, "IN")["id"], BUY)["candidates"] if c["eligible"]] == [SYMS[0]]


def test_the_command_reports_and_exits_non_zero_on_problems(acct, mkt, monkeypatch, capsys):
    day = trades.build_buy_day(mkt, "IN", BUY, now=BEFORE_OPEN)
    old_list(mkt, day)
    monkeypatch.setenv("DATABASE_URL", mkt.test_url)
    monkeypatch.setattr(paper, "now_utc", lambda: paper.opens_at("IN", BUY) + dt.timedelta(hours=2))
    assert cli.main(["buy-day", "--check", "--market", "IN"]) == 1
    out = capsys.readouterr().out
    assert "built by older code: lane/stage filters not applied" in out and "locked, stays frozen" in out and "locked_at" in out
    assert cli.main(["buy-day", "--market", "IN"]) == 2  # --check is required
    assert cli.main(["buy-day", "--check", "--market", "US"]) == 0  # no US account here
    assert "no Trades account" in capsys.readouterr().out


def test_a_clean_book_reports_all_clean(strict, monkeypatch, capsys):
    trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)
    monkeypatch.setenv("DATABASE_URL", strict.test_url)
    assert cli.main(["buy-day", "--check", "--market", "IN"]) == 0
    assert "all clean" in capsys.readouterr().out


# ----------------------------------------------------------------------------- the lock time
@pytest.mark.parametrize(("day", "utc"), [
    (D(2026, 3, 6), (14, 30)),   # Friday before the US clocks change: 09:30 EST
    (D(2026, 3, 9), (13, 30)),   # Monday after: 09:30 EDT
    (D(2026, 10, 30), (13, 30)),  # EDT
    (D(2026, 11, 2), (14, 30)),  # the Monday after the clocks went back: EST
])  # fmt: skip
def test_the_us_lock_is_0930_new_york_across_the_dst_change(day, utc):
    t = paper.opens_at("US", day)
    assert (t.astimezone(UTC).hour, t.astimezone(UTC).minute) == utc
    assert t.astimezone(paper.ZoneInfo("America/New_York")).strftime("%H:%M") == "09:30"


def test_in_lock_is_0915_india():
    assert paper.opens_at("IN", D(2026, 11, 2)).astimezone(UTC).strftime("%H:%M") == "03:45"


def test_the_page_data_keeps_the_time_of_the_lock(acct, mkt):
    """The 05:30 bug: the JSON cleaner turned every timestamp into a bare date, which a browser reads as 00:00 UTC (05:30 in India)."""
    day = trades.build_buy_day(mkt, "IN", BUY, now=BEFORE_OPEN)
    out = trades_service._clean_all({"bd": trades.buy_day_view(mkt, "IN", day["id"], now=BEFORE_OPEN)})["bd"]
    got = dt.datetime.fromisoformat(out["locked_at"])
    assert "T" in out["locked_at"] and got == paper.opens_at("IN", BUY)
    assert dt.datetime.fromisoformat(out["audit"]["lock_expected"]) == paper.opens_at("IN", BUY)
    assert trades_service._clean_all({"x": D(2026, 11, 2), "y": dt.datetime(2026, 11, 2, 1, 2)}) == {"x": "2026-11-02", "y": "2026-11-02"}  # naive and dates as before


def test_the_buy_day_api_returns_the_lock_time_origin_and_audit(acct, mkt, monkeypatch):
    monkeypatch.setenv("RESEARCH_DATABASE_URL", mkt.test_url)
    monkeypatch.setenv("DATABASE_URL", mkt.test_url)
    services.CACHE.clear()
    api = TestClient(create_app())
    trades.build_buy_day(mkt, "IN", BUY, now=BEFORE_OPEN)
    mkt.commit()
    d = api.get("/api/trades/IN/buy-day").json()["buy_day"]
    assert dt.datetime.fromisoformat(d["locked_at"]) == paper.opens_at("IN", BUY)
    assert d["audit"]["lock_ok"] is True and d["top"][0]["origin"] == "chosen"
    json.dumps(d)
