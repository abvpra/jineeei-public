"""One price book (17 Dec): every page and tile gets the same price with the same label. Fake Groww / IEX / NSE, fixed clock, no database."""
import datetime as dt
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from jineeei.research import paper
from jineeei.web import live, pricebook, trades_service

JS = Path(__file__).resolve().parents[1] / "src/jineeei/web/static/js"
NOW = dt.datetime(2026, 12, 3, 15, 0, 5, tzinfo=dt.UTC)  # 10:00:05 New York, 20:30:05 Kolkata


@pytest.fixture
def book(monkeypatch):
    state = {"open": True, "groww": {}, "iex": {}, "nse": [], "pts": {}}
    monkeypatch.setattr(paper, "float_numeric", lambda conn: None)
    monkeypatch.setattr(trades_service, "market_hours", lambda c, m, now: {"open": state["open"], "session_today": True})
    monkeypatch.setattr(trades_service.trades, "last_close", lambda c, m, s: (dt.date(2026, 12, 2), 100.0))
    monkeypatch.setattr(trades_service, "groww_prices", lambda c, syms, now: {s: v for s, v in state["groww"].items() if s in syms})
    monkeypatch.setattr(trades_service, "iex_prices", lambda syms, now: ({s: v for s, v in state["iex"].items() if s in syms}, None))

    def nse(m, s):
        state["nse"].append(s)
        return {"date": "2026-12-03", "source": "NSE", "points": state["pts"].get(s, [["09:55", 50.0, None]])}

    monkeypatch.setattr(live, "intraday", nse)
    return state


def groww_row(px, as_of=NOW):
    return {"price": px, "source": "Groww live", "as_of": as_of.isoformat(), "age_min": 0, "label": "live 0m"}


def test_two_quotes_inside_15_seconds_are_identical_and_a_later_one_reads_again(book):
    book["groww"] = {"AAA": groww_row(10.0)}
    a = pricebook.quote(None, "IN", ["AAA"], NOW)["prices"]["AAA"]
    book["groww"] = {"AAA": groww_row(11.0)}
    b = pricebook.quote(None, "IN", ["AAA"], NOW + dt.timedelta(seconds=14))["prices"]["AAA"]
    assert b == a and b["price"] == 10.0
    c = pricebook.quote(None, "IN", ["AAA"], NOW + dt.timedelta(seconds=16))["prices"]["AAA"]
    assert c["price"] == 11.0
    for k in ("price", "source", "label", "as_of", "age_s", "close", "close_date", "age_min"):
        assert k in c
    assert c["close"] == 100.0 and c["close_date"] == "2026-12-02" and c["age_s"] == 16


def test_a_close_row_has_the_same_keys(book):
    book["open"] = False
    r = pricebook.quote(None, "US", ["AAA"], NOW)["prices"]["AAA"]
    assert r["source"] == "close" and r["price"] == 100.0 and r["as_of"] is None and r["age_s"] is None


def test_nse_backup_rotates_so_three_calls_cover_25_unpriced_symbols(book):
    book["groww"] = {"PRICED": groww_row(10.0)}
    syms = [f"S{i:02d}" for i in range(25)]
    for _ in range(3):
        pricebook.quote(None, "IN", [*syms, "PRICED"], NOW)
    assert sorted(book["nse"]) == syms and len(book["nse"]) == 25  # each looked up once: the first 10 are not asked again


def test_trades_service_prices_keeps_its_shape(book):
    book["iex"] = {"AAA": {"price": 9.0, "source": "Alpaca IEX", "age_min": 0, "label": "live (IEX)", "as_of": NOW.isoformat()}}
    out = trades_service.prices(None, "US", ["aaa", "BBB"], NOW)
    assert set(out) == {"market", "hours", "prices"} and out["market"] == "US" and sorted(out["prices"]) == ["AAA", "BBB"]
    assert out["prices"]["AAA"]["label"] == "live (IEX)" and out["prices"]["BBB"]["label"].startswith("15+")


def test_intraday_last_point_is_the_quote_while_open_and_unchanged_when_closed(book):
    book["groww"] = {"AAA": groww_row(12.5, dt.datetime(2026, 12, 3, 15, 0, 5, tzinfo=dt.UTC))}
    d = {"date": "2026-12-03", "source": "Groww", "tz": "IST", "points": [["20:28", 12.0, 5], ["20:29", 12.1, 5]]}
    out = pricebook.stitch_intraday(None, "IN", "AAA", d, NOW)
    assert out["points"][-1] == ["20:30", 12.5, None] and out["points"][:2] == d["points"] and len(d["points"]) == 2  # newer minute: appended, the input untouched
    d2 = {**d, "points": [["20:28", 12.0, 5], ["20:30", 12.1, 5]]}
    assert pricebook.stitch_intraday(None, "IN", "AAA", d2, NOW)["points"][-1][1] == 12.5  # same minute: replaced
    book["open"] = False
    pricebook.MEMO.clear()
    assert pricebook.stitch_intraday(None, "IN", "AAA", d, NOW) is d


def _tag_js(script: str) -> str:
    core = (JS / "00-core.js").read_text(encoding="utf-8")
    a, b = core.index("function priceTag("), core.index("function head(")
    ce = core.index("const cacheable")
    cache_line = core[ce : core.index("\n", ce)]
    pre = 'const ESC={"&":"&amp;","<":"&lt;",">":"&gt;",\'"\':"&quot;","\'":"&#39;"};const esc=(s)=>String(s??"").replace(/[&<>"\']/g,(c)=>ESC[c]);\n'
    pre += 'const fmt={price:(v,m)=>(m==="IN"?"₹":"$")+v.toFixed(2)};\n'
    return pre + cache_line + "\n" + core[a:b] + script


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_cacheable_excludes_live_prices_and_intraday():
    out = subprocess.run(["node", "-e", _tag_js('console.log(JSON.stringify(["/api/live/IN","/api/live/US/movers","/api/stock/IN/X/intraday","/api/trades/IN/prices","/api/stock/IN/X"].map(cacheable)))')],
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()
    assert json.loads(out) == [False, False, False, False, True]


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_price_tag_cases():
    script = r"""
const t = new Date("2026-12-16T09:02:05Z");  // 14:32:05 Kolkata, 04:02:05 New York
const iex = new Date("2026-12-16T14:31:10Z"); // 09:31:10 New York
console.log(JSON.stringify([
  priceTag({ price: 312.4, source: "Groww live", as_of: t.toISOString(), label: "live 0m" }, "IN"),
  priceTag({ price: 41.2, source: "Alpaca IEX", as_of: iex.toISOString(), label: "live (IEX)" }, "US"),
  priceTag({ price: 41.2, source: "Alpaca", as_of: iex.toISOString(), label: "15+ min late" }, "US"),
  priceTag({ price: 100, source: "close", close_date: "2026-12-16" }, "US"),
  priceTag({ price: 1, source: "NSE", as_of: t.toISOString(), label: "<b>NSE 3m</b>" }, "IN"),
  priceTag({ price: 312.4, source: "Groww live", as_of: t.toISOString() }, "IN", { noPrice: true }),
]));"""
    out = subprocess.run(["node", "-e", _tag_js(script)], capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()
    assert json.loads(out) == ["₹312.40 · Groww live · 14:32:05", "$41.20 · IEX live · 09:31:10", "$41.20 · 15+ min late", "Close 16 Dec",
                               "₹1.00 · &lt;b&gt;NSE 3m&lt;/b&gt; · 14:32:05", "Groww live · 14:32:05"]


def test_a_caller_editing_its_row_does_not_change_the_memo(monkeypatch):
    """Each caller gets its own copy of the memo row."""
    import datetime as dt

    from jineeei.web import pricebook

    now = dt.datetime(2026, 12, 17, 5, 0, tzinfo=dt.UTC)
    row = {"price": 10.0, "source": "close", "label": "close", "as_of": None, "age_s": None, "close": 10.0, "close_date": "2026-12-16"}
    pricebook.MEMO[("IN", "AAA")] = (now, row)
    monkeypatch.setattr("jineeei.web.trades_service.market_hours", lambda conn, m, n=None: {"open": False})
    monkeypatch.setattr(pricebook, "memo_seconds", lambda: 15.0)
    monkeypatch.setattr(pricebook.paper, "float_numeric", lambda conn: None)
    first = pricebook.quote(None, "IN", ["AAA"], now)["prices"]["AAA"]
    first["price"] = 99.0
    assert pricebook.quote(None, "IN", ["AAA"], now)["prices"]["AAA"]["price"] == 10.0
