"""Dashboard API on synthetic data: every page's endpoint, the localhost guards, and a
whitelisted job run end to end."""

import time

import pytest
from fastapi.testclient import TestClient

from jineeei.web import services
from jineeei.web.server import create_app


@pytest.fixture
def client(conn, monkeypatch):
    from studyhelp import store
    from synthetic import populate

    populate(conn, n_in=12, n_us=12)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)  # for jobs started by the app
    services.CACHE.clear()
    store(conn, "event-study", "US", years=2, vol=1.5, horizon=10)  # the page reads stored runs only
    store(conn, "event-study", "IN", years=1, vol=6, horizon=20, deliv=30)
    store(conn, "event-study", "US", years=2, vol=1, horizon=5)
    from jineeei.web.jobs import JobRunner

    return TestClient(create_app(JobRunner()))  # the local runner: the real-job test below runs a whitelisted command


@pytest.mark.parametrize(
    "path",
    [
        "/", "/static/app.js", "/static/app.css", "/api/overview", "/api/market/IN",
        "/api/market/US", "/api/symbols/IN?q=IN0", "/api/stock/IN/IN000", "/api/stock/US/US004",
        "/api/stock/IN/IN000/fundamentals", "/api/stock/US/US004/fundamentals",
        "/api/research/event-study/US?years=2&vol=1.5&horizon=10", "/api/ops", "/api/signals/US",
        "/api/orders", "/api/jobs", "/api/research/report", "/api/prediction/IN",
    ],
)  # fmt: skip
def test_pages_load(client, path):
    r = client.get(path)
    assert r.status_code == 200, r.text[:300]
    assert "default-src 'self'" in r.headers["content-security-policy"]


def test_payload_shapes(client):
    ov = client.get("/api/overview").json()
    assert set(ov["markets"]) == {"IN", "US"}
    assert ov["markets"]["IN"]["gate"]["required"] == 10
    st = client.get("/api/stock/IN/IN000").json()
    assert st["bars"] and len(st["bars"][0]) == 8 and st["actions"][0]["kind"] == "bonus"
    assert client.get("/api/stock/IN/NOPE").status_code == 404
    assert client.get("/api/market/XX").status_code == 404
    assert client.get("/api/orders").json()["enabled"] is False


def test_localhost_guards(client):
    assert client.get("/api/overview", headers={"host": "evil.example"}).status_code == 400
    assert client.post("/api/jobs/check-gaps").status_code == 403  # no action header
    bad_origin = {"x-jineeei-action": "1", "origin": "https://evil.example"}
    assert client.post("/api/jobs/check-gaps", headers=bad_origin).status_code == 403
    ok = {"x-jineeei-action": "1"}
    assert client.post("/api/jobs/rm -rf", headers=ok).status_code == 404  # whitelist only


def test_job_runs_and_streams_log(client):
    hdr = {"x-jineeei-action": "1", "origin": "http://localhost:8080"}
    job = client.post("/api/jobs/check-gaps", headers=hdr).json()
    assert job["status"] == "running"
    again = client.post("/api/jobs/check-gaps", headers=hdr).json()
    assert again["id"] == job["id"]  # no second copy while running
    deadline = time.time() + 90
    while time.time() < deadline:
        j = next(x for x in client.get("/api/jobs").json()["jobs"] if x["id"] == job["id"])
        if j["status"] != "running":
            break
        time.sleep(0.5)
    assert j["exit_code"] is not None
    assert any("IN data" in line for line in j["log"]), j["log"]


# ------------------------------------------------------------------ stock page sections
def test_stock_sections(client):
    st = client.get("/api/stock/IN/IN000?years=0.1").json()
    assert [r["window"] for r in st["performance"]][:3] == ["1D", "1W", "2W"]
    one_m = next(r for r in st["performance"] if r["window"] == "1M")
    assert one_m["ret"] is not None and one_m["bench"] is not None and one_m["pctile"] is not None
    assert 0 <= one_m["pctile"] <= 1
    assert len(st["bars"]) < 60  # ~5 weeks shown, though 6 years were loaded for the outlook
    o = st["outlook"]
    assert o["ok"] and [h["label"] for h in o["horizons"]] == ["1W", "1M", "3M"]
    h = o["horizons"][1]
    assert h["prices"]["p10"] < o["last"] < h["prices"]["p90"]
    assert h["calibration"]["n"] > 0
    liq = st["liquidity"]
    assert liq["series"] and liq["avg_20d"] > 0 and "deliv_today" in liq
    assert st["risk"]["vol_1y"] > 0
    us = client.get("/api/stock/US/US004?years=5").json()
    assert "deliv_today" not in us["liquidity"]


def test_event_study_explains_too_few_events(client):
    d = client.get("/api/research/event-study/IN?years=1&vol=6&horizon=20&deliv=30").json()
    assert d["status"] == "too_few"
    steps = [f["n"] for f in d["funnel"]]
    assert steps == sorted(steps, reverse=True) and len(steps) == 5
    assert d["suggestions"] and all("label" in s and "change" in s for s in d["suggestions"])
    assert d["min_events"] == 30


def test_event_study_ok_has_status_and_funnel(client):
    d = client.get("/api/research/event-study/US?years=2&vol=1&horizon=5").json()
    assert d["status"] in ("ok", "too_few") and d["funnel"][0]["n"] > 0


def test_errors_have_message_and_hint(client, monkeypatch):
    r = client.get("/api/research/event-study/IN?deliv=1000")
    assert r.status_code == 422 and "deliv" in r.json()["error"]
    r = client.get("/api/stock/IN/NOPE")
    assert r.status_code == 404 and r.json()["hint"]
    r = client.get("/api/stock/IN/IN000/analysts")
    assert r.status_code == 404 and r.json()["code"] == "not_available"
    monkeypatch.setenv("RESEARCH_DATABASE_URL", "postgresql://x:y@127.0.0.1:1/none")
    r = client.get("/api/overview")
    assert r.status_code == 503 and r.json()["code"] == "db_down" and "docker" in r.json()["hint"]


def test_live_sources(client, monkeypatch):
    from jineeei.web import live

    live.CACHE._d.clear()
    t0 = 1792055100000  # 2026-10-15 09:05 as IST wall-clock encoded as UTC
    monkeypatch.setattr(
        live, "_nse_json", lambda url: {"grapthData": [[t0, 100.0], [t0 + 600000, 101.5]]}
    )
    d = client.get("/api/stock/IN/IN000/intraday").json()
    assert d["points"][0][:2] == ["09:05", 100.0] and d["date"] == "2026-10-15"
    monkeypatch.setattr(live, "_alpaca", lambda url, p: (_ for _ in ()).throw(
        live.LiveError("Alpaca keys aren't set", "Set them", 503)))  # fmt: skip
    r = client.get("/api/stock/US/US004/intraday")
    assert r.status_code == 503 and r.json()["code"] == "source" and r.json()["hint"] == "Set them"

    last = client.get("/api/stock/IN/IN000").json()["bars"][-1][0]
    items = [{"time": f"{last}T18:30:00+05:30", "headline": "After hours", "kind": "filing",
              "url": "javascript:alert(1)", "source": "NSE filing", "summary": ""},
             {"time": f"{last}T11:00:00+05:30", "headline": "Midday", "kind": "filing",
              "url": None, "source": "NSE filing", "summary": ""}]  # fmt: skip
    monkeypatch.setattr(live, "news", lambda m, s: items)
    n = client.get("/api/stock/IN/IN000/news").json()["items"]
    assert n[1]["reaction"]["date"] == last  # during market hours: same session
    assert n[0]["reaction"] is None  # after the close of the last session: not yet traded


def test_parsers_for_live_sources():
    from jineeei.web import live

    real_utc = 1792035900000  # 2026-10-15 03:45 UTC = 09:15 IST
    assert live.parse_nse_chart({"grapthData": [[real_utc, 5.0]]})[0][0].endswith("09:15")
    rows = live.parse_nse_announcements([
        {"desc": "Outcome of Board Meeting", "sort_date": "2026-10-15 17:02:11",
         "attchmntFile": "https://nsearchives.nseindia.com/x.pdf", "attchmntText": "Results"},
        {"desc": "", "sort_date": "2026-10-15 17:02:11"},
        {"desc": "Bad link", "an_dt": "14-Oct-2026 10:00:00", "attchmntFile": "javascript:x"},
    ])  # fmt: skip
    assert [r["headline"] for r in rows] == ["Outcome of Board Meeting", "Bad link"]
    assert rows[1]["url"] is None
    ov = live.parse_overview({"AnalystTargetPrice": "120.5", "AnalystRatingBuy": "10",
                              "AnalystRatingHold": "3", "PERatio": "None"}, cached=None)  # fmt: skip
    assert ov["target"] == 120.5 and ov["analysts"] == 13 and ov["pe"] is None


def test_report_findings_and_job_status(client, tmp_path, monkeypatch):
    import json

    from jineeei.web import jobs, server

    rep, find = tmp_path / "r.txt", tmp_path / "r.json"
    rep.write_text("report\nProblems: 1\n  - US: something\n")
    monkeypatch.setattr(server, "RESEARCH_REPORT", rep)
    monkeypatch.setattr(server, "RESEARCH_FINDINGS", find)
    d = client.get("/api/research/report").json()
    assert d["problems"] == [{"text": "US: something", "fix": None}]  # parsed from old text
    find.write_text(json.dumps({"problems": [{"text": "x", "fix": "do y"}]}))
    assert client.get("/api/research/report").json()["problems"][0]["fix"] == "do y"

    j = jobs.Job("a", "research-check", __import__("datetime").datetime.now())
    j.log.extend(["Traceback (most recent call last):", '  File "x.py", line 1',
                  "psycopg.OperationalError: connection refused"])  # fmt: skip
    j.exit_code, j.finished = 1, j.started
    assert j.as_dict()["status"] == "failed"
    assert j.as_dict()["summary"].startswith("psycopg.OperationalError")
    j.exit_code = 2
    assert j.as_dict()["status"] == "problems" and j.as_dict()["summary"] is None


def test_index_stamps_static_files_and_disables_stale_cache(client):
    import hashlib
    from pathlib import Path

    import jineeei.web.server as srv

    r = client.get("/")
    js = hashlib.sha256((Path(srv.STATIC) / "app.js").read_bytes()).hexdigest()[:10]
    assert f"/static/app.js?v={js}" in r.text and "/static/app.css?v=" in r.text
    assert r.headers["cache-control"] == "no-cache"
    assert client.get(f"/static/app.js?v={js}").headers["cache-control"] == "no-cache"


def test_ops_is_reused_for_a_moment_and_says_where_its_time_goes(client):
    a = client.get("/api/ops").json()
    assert a["timing_ms"]["total"] >= 0 and {"coverage", "runs+gaps", "fundamentals", "expected"} <= set(a["timing_ms"])
    assert client.get("/api/ops").json() == a  # the second visit gets the stored answer, not a new 9 s computation


def test_opening_range_is_above_inside_or_below_the_first_15_minutes(conn, client):
    import datetime as dt
    from zoneinfo import ZoneInfo

    from jineeei.web import live_pages

    ist = ZoneInfo("Asia/Kolkata")
    day = dt.date(2026, 12, 11)

    def plant(sym, last, minutes=15, hi=102.0, lo=98.0):
        t0 = dt.datetime.combine(day, dt.time(9, 15), tzinfo=ist)
        for k in range(minutes):  # the first 15 minutes trade 98 to 102
            conn.execute("INSERT INTO bars_1m (market, symbol, ts, open, high, low, close, volume) VALUES ('IN',%s,%s,100,%s,%s,100,10)", (sym, t0 + dt.timedelta(minutes=k), hi, lo))
        conn.execute("INSERT INTO bars_1m (market, symbol, ts, open, high, low, close, volume) VALUES ('IN',%s,%s,%s,%s,%s,%s,10)",
                     (sym, dt.datetime.combine(day, dt.time(9, 15), tzinfo=ist) + dt.timedelta(minutes=minutes + 10 if minutes >= 15 else minutes), last, last, last, last))  # a short run's last bar is still inside the 15 minutes

    plant("UPP", 105.0)
    plant("INS", 100.0)
    plant("DWN", 95.0)
    plant("EDGE", 102.0)  # exactly at the high is not above it
    plant("FRM", 105.0, minutes=5)  # the 09:30 mark has not come: the range is still forming
    conn.commit()
    now = dt.datetime.combine(day, dt.time(11, 0), tzinfo=ist).astimezone(dt.UTC)
    r = live_pages.opening_range(conn, ["upp", "INS", "DWN", "EDGE", "FRM", "NOBARS"], now)["range"]
    assert {k: v["state"] for k, v in r.items()} == {"UPP": "above", "INS": "inside", "DWN": "below", "EDGE": "inside", "FRM": "forming"}  # no bars: left out
    assert (r["UPP"]["high"], r["UPP"]["low"], r["UPP"]["last"]) == (102.0, 98.0, 105.0)
    assert client.get("/api/live/IN/range?symbols=").json() == {"market": "IN", "range": {}}
    b = client.get("/api/live/IN/books")
    assert b.status_code == 200 and set(b.json()["books"]) == {"mybook", "trades", "jineeei"}
