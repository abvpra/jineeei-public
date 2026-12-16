"""Results nowcast: the parser on real filing wording, the arithmetic, point-in-time use, planted
effects that must be found, no edge in noise, the collector, the review queue and the pool."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest
from test_results_study import _ends, _q, market

from jineeei.collectors import business_updates as bu
from jineeei.research import nowcast as nc
from jineeei.research import results_study as rs
from jineeei.research import strong_results as sr

IST = bu.IST

# SSWL's two filing styles (NSE, 1 Sep and 1 Oct 2026), as the PDFs read.
SEPT = """Date: 01.10.2026
Subject: September 2026 Marks Highest-Ever Monthly Revenue for SSWL as Net Turnover Hits Rs. 625.81 Cr
Dear Sir/Ma'am,
Steel Strips Wheels (SSWL) achieved its highest-ever monthly sales turnover by both value and volume in September 2026. Monthly net turnover rose 52.41% Year-on-Year (YoY) to Rs. 625.81 Cr from Rs. 410.60 Cr in September 2025, anchoring the company's highest-ever quarterly (Q2 FY27) and half-yearly (H1 FY27) sales.
Core Performance Metrics
Gross Turnover: Reached Rs. 728.18 Cr, representing a 46.90% YoY increase.
Volume Expansion: Record total volume grew 22% YoY during the month.
Exports (Overall) 154% 33%
"""
AUG = """Subject: SSWL Reports Highest Ever Monthly Turnover in August 2026, Marking Second Consecutive Record Month (Grew by 54% YOY) ; Highest ever Monthly Aluminum Segment Sales - (Grew by 73 % YOY)
SSWL has recorded Highest Ever Monthly Net turnover of Rs. 592.92 Crs in August 2026 as against Rs. 385.98 Crs in August 2025, recording a growth of 53.62 % YOY, and a Gross turnover of Rs. 687.51 Crs in August 2026 as against Rs. 475.06 Crs in August 2025, thereby recording a growth of 44.72 % YOY.
"""
BANK = """Provisional business update for the quarter ended 30th September 2026.
Total deposits grew 12.5% YoY to Rs. 5.4 lakh crore. Gross advances rose 15.2% YoY to ₹ 4,12,000 crore. CASA ratio stood at 34.5% at quarter end.
"""


# ----------------------------------------------------------------------------- the parser


def _by(rows):
    return {(r["metric"], r["segment"]): r for r in rows}


def test_parser_reads_sswl_style_updates():
    r = _by(bu.extract(SEPT))
    net = r[("revenue", "net")]
    assert (net["value"], net["prior_value"], net["yoy_pct"], net["unit"]) == (625.81, 410.6, 52.41, "cr")
    assert net["confidence"] == 0.95  # amount, year-ago amount and the stated change agree
    assert r[("revenue", "gross")]["value"] == 728.18 and r[("revenue", "gross")]["yoy_pct"] == 46.9
    r = _by(bu.extract(AUG))
    assert r[("revenue", "net")]["value"] == 592.92 and r[("revenue", "net")]["prior_value"] == 385.98
    assert r[("revenue", "gross")]["value"] == 687.51 and r[("revenue", "gross")]["confidence"] == 0.95
    # a headline's rounded segment growth ("Aluminum Segment Sales (Grew by 73%)") is not a row
    assert ("revenue", "total") not in r


def test_parser_reads_bank_updates_and_converts_units():
    r = _by(bu.extract(BANK))
    assert r[("deposits", "total")]["value"] == pytest.approx(540000)  # lakh crore -> crore
    assert r[("deposits", "total")]["yoy_pct"] == 12.5
    assert r[("advances", "total")]["value"] == pytest.approx(412000) and r[("advances", "total")]["yoy_pct"] == 15.2
    assert r[("casa", "total")]["value"] == 34.5 and r[("casa", "total")]["unit"] == "pct"
    units = _by(bu.extract("Total sales volume rose 18% YoY to 1,23,456 units from 1,04,624 units."))
    assert units[("units", "total")]["value"] == 123456 and units[("units", "total")]["prior_value"] == 104624
    cut = _by(bu.extract("Net sales declined 8.5% YoY to Rs. 220 Cr from Rs. 240.4 Cr."))
    assert cut[("revenue", "net")]["yoy_pct"] == pytest.approx(-8.5)


def test_period_and_classification():
    f = dt.datetime(2026, 10, 1, 9, 40, tzinfo=IST)
    assert bu.month_period(SEPT, f) == (dt.date(2026, 9, 1), dt.date(2026, 9, 30))
    assert bu.month_period("Monthly Business Updates for the month of Sept", f) == (dt.date(2026, 9, 1), dt.date(2026, 9, 30))
    assert bu.month_period("sales in the market 2026 were", f) is None  # "mar" inside "market" is not March
    assert bu.quarter_period("update for the quarter ended 30th September 2026") == (dt.date(2026, 7, 1), dt.date(2026, 9, 30))
    assert bu.quarter_period("Q2 FY27 business update") == (dt.date(2026, 7, 1), dt.date(2026, 9, 30))
    assert bu.quarter_period("Q4FY2026-27 update") == (dt.date(2027, 1, 1), dt.date(2027, 3, 31))
    assert bu.quarter_period("quarter ended 31.03.2026") == (dt.date(2026, 1, 1), dt.date(2026, 3, 31))
    assert bu.classify("Monthly Business Updates", "SSWL has informed ...") == "monthly"
    assert bu.classify("General Updates", "Provisional business update Q2FY27 deposits and advances") == "quarterly"
    assert bu.classify("Updates", "Pursuant to Regulation 30 ... Credit Rating") is None
    assert bu.classify("Analysts/Institutional Investor Meet/Con. Call Updates", "Schedule of meet") is None


# ----------------------------------------------------------------------------- arithmetic and timing


def _monthly(sym, rows):
    """rows: (month_end, value_cr, prior_cr, filed) -> business_updates frame as load_updates returns it."""
    out = []
    for me, v, pr, filed in rows:
        me = pd.Timestamp(me)
        out.append({"symbol": sym, "kind": "monthly", "period_start": me.replace(day=1), "period_end": me, "metric": "revenue",
                    "segment": "net", "value": v, "unit": "cr", "prior_value": pr, "yoy_pct": (v / pr - 1) * 100,
                    "confidence": 0.95, "reviewed": False, "source_url": "x", "filed": pd.Timestamp(filed)})  # fmt: skip
    return pd.DataFrame(out)


def test_nowcast_builds_up_month_by_month_and_weights_by_value():
    u = _monthly("A", [("2026-07-31", 100, 80, "2026-08-01 09:40"), ("2026-08-31", 110, 100, "2026-09-01 09:40"),
                       ("2026-09-30", 120, 100, "2026-10-01 09:40")])  # fmt: skip
    prog = nc.progress(nc.pick_series(u))
    assert list(prog["k"]) == [1, 2, 3] and set(prog["quarter_end"]) == {pd.Timestamp("2026-09-30")}
    assert list(prog["growth"]) == pytest.approx([100 / 80 - 1, 210 / 180 - 1, 330 / 280 - 1])
    assert prog["filed"].iloc[-1] == pd.Timestamp("2026-10-01 09:40")


def test_entry_session_follows_the_filing_time():
    idx = pd.bdate_range("2026-10-12", periods=10)  # Mon 12 .. Fri 23 Oct
    at = lambda s: idx[nc.entry_session(idx, pd.Timestamp(s))]
    assert at("2026-10-14 09:40") == pd.Timestamp("2026-10-14")  # before the close: that day's close prices it
    assert at("2026-10-14 17:41") == pd.Timestamp("2026-10-15")  # after hours: the next session
    assert at("2026-10-14 15:20") == pd.Timestamp("2026-10-15")  # too late to trade on
    assert at("2026-10-17 10:00") == pd.Timestamp("2026-10-19")  # Saturday -> Monday


def test_context_uses_only_what_was_reported_before_the_decision():
    ends = _ends(7)  # quarters to 2026-06-30
    rows = []
    for e, pr in zip(ends, [100, 102, 98, 101, 100, 104, 150], strict=True):
        rows.append(("A", e, True, pr * 8e7, pr * 1e7, e + dt.timedelta(days=40), "x"))
    qt = sr.quarter_table(_q(rows), None, "IN")
    u = _monthly("A", [("2026-07-31", 100, 80, "2026-08-01 09:40"), ("2026-08-31", 110, 100, "2026-09-01 09:40"),
                       ("2026-09-30", 120, 100, "2026-10-01 09:40")])  # fmt: skip
    ctx = nc._context(nc.progress(nc.pick_series(u)), qt)
    last = qt.loc[qt["period_end"] == pd.Timestamp("2026-06-30")].iloc[0]
    # the June quarter was filed on 9 Aug: the 1 Aug decision can't use it, the 1 Sep one can
    assert ctx["prev_rev_yoy"].iloc[0] == pytest.approx(qt.loc[qt["period_end"] == pd.Timestamp("2026-03-31"), "rev_yoy"].iloc[0])
    assert ctx["prev_rev_yoy"].iloc[1] == pytest.approx(last["rev_yoy"])
    assert ctx["res_date"].isna().all()  # September's own results aren't out
    assert ctx["accel"].iloc[2] == pytest.approx(ctx["growth"].iloc[2] - last["rev_yoy"])
    assert bool(ctx["margin_ok"].iloc[1]) and ctx["prev_profit"].iloc[1] > 0


# ----------------------------------------------------------------------------- planted effects


def make_updates(q: pd.DataFrame, noise: float = 0.04, seed: int = 3) -> pd.DataFrame:
    """Monthly updates for every synthetic quarter filed on the 1st after each month. A quarter whose
    profit stepped up 60% shows +60% revenue growth; the others about +5%."""
    rng = np.random.default_rng(seed)
    rows = []
    for sym, g in q.groupby("symbol"):
        g = g.sort_values("period_end").reset_index(drop=True)
        for j, r in g.iterrows():
            if j == 0:
                continue
            jump = r["net_profit"] / g.loc[j - 1, "net_profit"] > 1.4
            growth = 0.6 if jump else float(rng.normal(0.05, noise))
            e = pd.Timestamp(r["period_end"])
            for back in (2, 1, 0):
                me = (e - pd.DateOffset(months=back)) + pd.offsets.MonthEnd(0)
                v = r["revenue"] / 3 / 1e7 * float(rng.uniform(0.98, 1.02))
                rows += _monthly(sym, [(me, v, v / (1 + growth), me + pd.Timedelta(days=1, hours=9, minutes=40))]).to_dict("records")
    return pd.DataFrame(rows)


def _nowcast(px, q, ev, p=None):
    p = (p or nc.NParams()).resolved("IN")
    panel = rs.Panel(px)
    qt = sr.quarter_table(q, ev, "IN")
    ctx = nc._context(nc.progress(nc.pick_series(make_updates(q))), qt)
    acc = nc.accuracy(ctx)
    events = nc.build_events(panel, ctx, qt, p)
    return nc.study(panel, events, acc, "IN", p), ctx, events


@pytest.fixture(scope="module")
def planted():
    return _nowcast(*market(good_drift=0.012))


def test_planted_results_gap_is_guessed_by_the_nowcast(planted):
    r, _ctx, _ = planted
    assert r["ok"], r.get("reason")
    s = r["sets"]["strong"]
    assert s["events"] >= rs.MIN_EVENTS
    gap = r["gap"]
    assert gap["strong"]["check"]["verdict"] == "above", gap["strong"]["check"]
    assert gap["strong"]["all"]["avg"] > gap["all"]["all"]["avg"] + 0.01
    assert gap["strong"]["all"]["positive"] > 0.7  # the +3% gap shows up in most strong quarters
    assert r["sets"]["strong"]["windows"]["r3_20"]["all"]["avg"] > r["sets"]["all"]["windows"]["r3_20"]["all"]["avg"]
    # the update itself was filed weeks before: the market hasn't priced it on the day
    assert abs(s["windows"]["react_u"]["all"]["avg"]) < 0.01
    # the nowcast was accurate here, so every company passes the trust gate
    acc = r["accuracy"]
    assert acc["quarters"] > 100 and len(acc["trusted"]) == len(acc["companies"]) == 80
    assert acc["overall"]["level_err"] < 0.01
    text = nc.text_report(r | {"coverage": {}, "current": []})
    assert "results-day gap" in text and "Can the nowcast guess" in text


def test_nowcast_without_a_gap_is_noise():
    r, _, _ = _nowcast(*market(seed=9))
    assert r["ok"], r.get("reason")
    for key in ("strong", "strong_trusted"):
        w = r["sets"][key]["windows"]
        assert w["react_r"]["check"]["verdict"] in ("inside", "too_few"), w["react_r"]["check"]
        assert w["r1"]["check"]["verdict"] in ("inside", "too_few", "below"), w["r1"]["check"]


def test_only_what_was_filed_before_the_decision_is_used(planted):
    _, ctx, ev = planted
    # entry is never before the filing, and the update-day reaction is the one session at entry
    assert (ev["entry_date"] >= ev["filed"].dt.normalize()).all()
    first = ctx.groupby(["symbol", "quarter_end"])["filed"].min()
    assert (ctx.groupby(["symbol", "quarter_end"])["k"].min() == 1).all() and len(first)
    # a decision with k months uses only those months: growth at k=1 equals that month's own growth
    one = ctx.loc[ctx["k"] == 1].iloc[0]
    assert len(one["months"]) == 1 and one["growth"] == pytest.approx(one["months"][0][2])


# ----------------------------------------------------------------------------- collector and review


def make_pdf(lines: list[str]) -> bytes:
    esc = lambda s: s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    body = "BT /F1 10 Tf 40 800 Td 12 TL " + " ".join(f"({esc(line)}) Tj T*" for line in lines) + " ET"
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            f"<< /Length {len(body)} >>\nstream\n{body}\nendstream", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]  # fmt: skip
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    x = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
    return out + f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF".encode()


class _Resp:
    def __init__(self, content):
        self.content = content


class FakeClient:
    def __init__(self, files):
        self.files, self.asked = files, []

    def get(self, url):
        self.asked.append(url)
        if self.files.get(url) is RuntimeError:
            raise RuntimeError("blocked")
        return _Resp(self.files[url]) if url in self.files else None


def _news(conn, i, sym, when, head, summ, url):
    conn.execute("INSERT INTO news_items (id, market, symbol, published_at, headline, summary, url, source, kind) "
                 "VALUES (%s,'IN',%s,%s,%s,%s,%s,'NSE filing','filing')", (i, sym, when, head, summ, url))  # fmt: skip


def test_pdf_text_and_collect_reads_new_announcements_once(conn):
    pdf = make_pdf([ln for ln in SEPT.splitlines() if ln.strip()])
    assert "625.81" in bu.pdf_text(pdf)
    _news(conn, "a", "SSWL", "2026-10-01 04:10+00", "Monthly Business Updates",
          "SSWL has informed the Exchange regarding Monthly Business Updates for the month of September 2026", "https://x/a.pdf")  # fmt: skip
    _news(conn, "b", "SSWL", "2026-10-16 07:00+00", "Updates", "Credit Rating Signed", "https://x/b.pdf")
    _news(conn, "c", "XYZ", "2026-10-02 04:10+00", "Monthly Business Updates", "month of September 2026", "https://x/c.pdf")
    conn.commit()
    client = FakeClient({"https://x/a.pdf": pdf})  # c.pdf is missing on NSE's side
    st = bu.collect(conn, client, budget=10)
    assert st["candidates"] == 2 and st["read"] == 1 and st["failed"] == 1 and st["rows"] >= 2
    assert "https://x/b.pdf" not in client.asked  # a credit-rating notice isn't a business update
    row = conn.execute("SELECT value, prior_value, yoy_pct, period_end, kind, filed_at, confidence FROM business_updates "
                       "WHERE symbol='SSWL' AND metric='revenue' AND segment='net'").fetchone()  # fmt: skip
    assert row[:5] == (625.81, 410.6, 52.41, dt.date(2026, 9, 30), "monthly")
    assert row[5] == dt.datetime(2026, 10, 1, 4, 10, tzinfo=dt.UTC) and row[6] == pytest.approx(0.95)
    again = bu.collect(conn, client, budget=10)  # the read file isn't read again; the failed one is retried
    assert again["candidates"] == 1 and client.asked.count("https://x/a.pdf") == 1
    s = bu.status(conn)
    assert s["rows"] >= 2 and s["companies"] == 1 and s["files"]["ok"] == 1


def test_two_failures_in_a_row_end_the_run(conn):
    for i in range(4):
        _news(conn, f"n{i}", f"S{i}", "2026-10-01 04:10+00", "Monthly Business Updates", "month of September 2026", f"https://x/{i}.pdf")
    conn.commit()
    st = bu.collect(conn, FakeClient({f"https://x/{i}.pdf": RuntimeError for i in range(4)}), budget=10)
    assert st["failed"] == 2 and st["stopped"]


def test_review_queue_confirm_edit_and_reject(conn):
    pdf = make_pdf(["Monthly turnover for September 2026 grew by 40% YoY."])  # growth only: low confidence
    _news(conn, "a", "SSWL", "2026-10-01 04:10+00", "Monthly Business Updates", "month of September 2026", "https://x/a.pdf")
    conn.commit()
    bu.collect(conn, FakeClient({"https://x/a.pdf": pdf}), budget=5)
    q = bu.review_queue(conn)
    assert len(q) == 1 and q[0]["confidence"] < bu.MIN_CONFIDENCE and q[0]["yoy_pct"] == 40.0
    assert nc.load_updates(conn, "IN").empty  # not used until confirmed
    assert bu.review(conn, "IN", "sswl", "monthly", dt.date(2026, 9, 30), "revenue", "total", value=600.0, yoy_pct=42.0) == 1
    conn.commit()
    u = nc.load_updates(conn, "IN")
    assert len(u) == 1 and u["value"].iloc[0] == 600.0 and u["yoy_pct"].iloc[0] == 42.0 and bool(u["reviewed"].iloc[0])
    bu.collect(conn, FakeClient({"https://x/a.pdf": pdf}), budget=5)  # a re-read never overwrites a confirmed row
    assert nc.load_updates(conn, "IN")["value"].iloc[0] == 600.0
    assert bu.review(conn, "IN", "SSWL", "monthly", dt.date(2026, 9, 30), "revenue", "total", reject=True) == 1


def test_nightly_read_takes_recent_first_then_a_capped_slice_of_the_backlog(conn):
    pdf = make_pdf([ln for ln in SEPT.splitlines() if ln.strip()])
    today = dt.date(2026, 11, 24)
    files = {}
    # 2 recent announcements and 5 old ones (filed long before the nightly job existed)
    for i, when in enumerate(["2026-11-20", "2026-11-02", "2026-03-01", "2026-02-01", "2026-01-01", "2025-12-01", "2025-11-01"]):
        _news(conn, f"n{i}", f"S{i}", f"{when} 04:10+00", "Monthly Business Updates", "month of September 2026", f"https://x/{i}.pdf")
        files[f"https://x/{i}.pdf"] = pdf
    conn.commit()
    client = FakeClient(files)
    r = bu.collect_nightly(conn, client, recent=1, backlog=3, today=today, sleep=lambda s: None)
    assert r["recent"]["read"] == 1 and r["backlog"]["read"] == 3 and not r["stopped"]
    # the newest one first, then the backlog newest-first; the rest waits for tomorrow
    assert client.asked == ["https://x/0.pdf", "https://x/1.pdf", "https://x/2.pdf", "https://x/3.pdf"]
    assert len(bu.candidates(conn, "IN")) == 3
    r2 = bu.collect_nightly(conn, client, recent=1, backlog=3, today=today, sleep=lambda s: None)
    assert r2["backlog"]["read"] == 3 and len(bu.candidates(conn, "IN")) == 0  # drained after the second night


def test_nightly_backlog_is_skipped_when_nse_stops_answering(conn):
    for i in range(3):
        _news(conn, f"n{i}", f"S{i}", f"2026-11-2{i} 04:10+00", "Monthly Business Updates", "month of September 2026", f"https://x/{i}.pdf")
    _news(conn, "old", "S9", "2026-01-01 04:10+00", "Monthly Business Updates", "month of September 2026", "https://x/old.pdf")
    conn.commit()
    client = FakeClient({f"https://x/{i}.pdf": RuntimeError for i in range(3)})
    r = bu.collect_nightly(conn, client, recent=5, backlog=5, today=dt.date(2026, 11, 24), sleep=lambda s: None)
    assert r["stopped"] and r["backlog"] is None and "https://x/old.pdf" not in client.asked


def test_review_digest_announces_low_confidence_numbers(conn):
    assert bu.review_digest(conn, 0) is None
    pdf = make_pdf(["Monthly turnover for September 2026 grew by 40% YoY."])
    _news(conn, "a", "SSWL", "2026-10-01 04:10+00", "Monthly Business Updates", "month of September 2026", "https://x/a.pdf")
    conn.commit()
    r = bu.collect_nightly(conn, FakeClient({"https://x/a.pdf": pdf}), recent=5, backlog=0, today=dt.date(2026, 11, 24), sleep=lambda s: None)
    assert r["review_new"] == 1 and r["review_total"] == 1
    msg = bu.review_digest(conn, r["review_new"])
    assert "1 number(s) wait" in msg and "1 new tonight" in msg and "SSWL" in msg


# ----------------------------------------------------------------------------- pool and API


def _seed_now(conn):
    """A stock whose three September updates (+60%) are filed, results not out; a flat one."""
    from synthetic import populate

    from jineeei.research import paper

    populate(conn, n_in=40, n_us=10)
    last = conn.execute("SELECT max(trade_date) FROM ohlcv_daily").fetchone()[0]  # Fri 16 Oct 2026
    sym = conn.execute("SELECT symbol FROM v_universe_latest WHERE universe = 'IN_LIQ' ORDER BY rank LIMIT 1").fetchone()[0]
    rows = []
    for k in range(8):  # reported quarters to June 2026, margin steady, revenue growing ~10% y/y
        e = (pd.Timestamp("2026-06-30") - pd.DateOffset(months=3 * k) + pd.offsets.MonthEnd(0)).date()
        for s in (sym, "IN039"):
            rows.append(("IN", s, e, True, 1e9 * (1.03 ** (8 - k)), 1e8 * (1.03 ** (8 - k)), e + dt.timedelta(days=40), "test"))
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO quarterly_results (market, symbol, period_end, consolidated, revenue, net_profit, "
                        "available_on, source) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)", rows)  # fmt: skip
        for s, g in ((sym, 0.6), ("IN039", 0.05)):
            for me, filed in (("2026-07-31", "2026-08-01"), ("2026-08-31", "2026-09-01"), ("2026-09-30", "2026-10-01")):
                cur.execute("INSERT INTO business_updates (market, symbol, kind, period_start, period_end, metric, segment, value, unit, "
                            "prior_value, yoy_pct, filed_at, source_url, parse_method, confidence) VALUES "
                            "('IN',%s,'monthly',%s,%s,'revenue','net',%s,'cr',%s,%s,%s,'x','regex',0.95)",
                            (s, me[:8] + "01", me, 100.0, 100 / (1 + g), g * 100, f"{filed} 04:10+00"))  # fmt: skip
    conn.commit()
    paper.float_numeric(conn)
    return sym, last


def test_strong_nowcast_goes_into_the_recommended_pool_on_request(conn):
    from jineeei.research import pool

    sym, last = _seed_now(conn)
    got = nc.current(conn, "IN")
    assert [x["symbol"] for x in got] == [sym] and got[0]["complete"] and got[0]["k"] == 3
    assert got[0]["growth"] == pytest.approx(0.6) and len(got[0]["months"]) == 3 and got[0]["accel"] > 0
    assert "Nowcast +60% y/y" in nc.pool_note(got[0])
    r = pool.add_nowcast(conn, "IN")
    assert r["added"] == 1 and r["symbols"] == [sym]
    assert pool.add_nowcast(conn, "IN")["added"] == 0  # never twice
    assert pool.refresh(conn, "IN")["added"].get("nowcast") is None  # the nightly refresh doesn't add it (study first)
    assert any(e["symbol"] == sym and "nowcast" in e["sources"] for e in pool.active(conn, "IN", last))


def test_api_nowcast_and_review(conn, monkeypatch):
    from fastapi.testclient import TestClient

    from jineeei.web import services
    from jineeei.web.server import create_app

    _seed_now(conn)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    services.CACHE.clear()
    c = TestClient(create_app())
    from studyhelp import store

    store(conn, "nowcast", "IN", years=3)
    r = c.get("/api/research/nowcast/IN?years=3")
    assert r.status_code in (200, 404, 409), r.text
    d = r.json()
    assert "coverage" in d and d["coverage"]["rows"] == 6
    h = {"X-Jineeei-Action": "1"}
    r = c.post("/api/pool/IN/nowcast", headers=h)
    assert r.status_code == 200 and r.json()["added"] == 1, r.text
    assert c.get("/api/pool/IN").json()["labels"]["nowcast"] == "Nowcast"
    conn.execute("INSERT INTO business_updates (market, symbol, kind, period_start, period_end, metric, segment, yoy_pct, filed_at, "
                 "source_url, parse_method, confidence) VALUES ('IN','IN001','monthly','2026-08-01','2026-08-31','revenue','total',"
                 "30,'2026-09-01 04:10+00','x','regex',0.5)")  # fmt: skip
    conn.commit()
    q = c.get("/api/nowcast/IN/review").json()
    assert [x["symbol"] for x in q["rows"]] == ["IN001"]
    body = {"symbol": "IN001", "kind": "monthly", "period_end": "2026-08-31", "metric": "revenue", "segment": "total", "value": 500, "yoy_pct": 31}
    assert c.post("/api/nowcast/IN/review", json=body).status_code == 403  # needs the action header like every write
    r = c.post("/api/nowcast/IN/review", json=body, headers=h)
    assert r.status_code == 200 and r.json()["changed"] == 1
    assert c.get("/api/nowcast/IN/review").json()["rows"] == []
    assert c.get("/api/research/nowcast/US").status_code == 422  # India only for now
