"""Paper picks: weekly next-buy list, the owner's subset, the lock at the market open,
outcome tracking and the comparison record."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jineeei.research import data, paper

# The synthetic market ends on Fri 16 Oct 2026; tests run on Sat 17 Oct, 12:00 IST, so the 16 Oct
# lists (bought at the Mon 19 Oct open) are still open for picks whatever today's date is.
FIXED = dt.datetime(2026, 10, 17, 6, 30, tzinfo=dt.UTC)


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    monkeypatch.setattr(paper, "now_utc", lambda: FIXED)


def before_open(day: dt.date) -> dt.datetime:
    return paper.opens_at("IN", day) - dt.timedelta(hours=1)


def test_outcome_take_profit_stop_time_and_open():
    o = np.array([100.0, 101, 102, 103, 104])
    # target hit on the 3rd close
    r = paper.outcome(o, np.array([103.0, 105, 111, 90, 90]), 0.10, 0.05, 5, 0.0)
    assert r["status"] == "closed" and r["exit_reason"] == "target" and r["days_held"] == 3
    assert r["ret_net"] == pytest.approx(0.11)
    # stop on the 2nd close, booked at the gapped close, costs deducted
    r = paper.outcome(o, np.array([99.0, 92, 120, 120, 120]), 0.10, 0.05, 5, 0.0035)
    assert r["exit_reason"] == "stop" and r["ret_net"] == pytest.approx(-0.08 - 0.0035)
    # neither: exit after the horizon (entry session counts as day 1)
    r = paper.outcome(o, np.array([101.0, 102, 103, 104, 109]), 0.10, 0.05, 4, 0.0)
    assert (
        r["exit_reason"] == "time" and r["days_held"] == 4 and r["ret_net"] == pytest.approx(0.04)
    )
    # still running: open, marked to the last close
    r = paper.outcome(o[:2], np.array([101.0, 103]), 0.10, 0.05, 20, 0.0)
    assert r["status"] == "open" and r["ret_net"] == pytest.approx(0.03) and r["days_held"] == 2
    assert paper.outcome(np.array([np.nan]), np.array([100.0]), 0.1, 0.05, 20, 0) is None


@pytest.fixture
def mkt(conn):
    from synthetic import populate, populate_fundamentals

    populate(conn, n_in=40, n_us=40)
    populate_fundamentals(conn)
    return paper.float_numeric(conn)


def test_batch_owner_subset_lock_and_tracking(mkt):
    conn = mkt
    sig = dt.date(2026, 8, 14)  # a Friday with two months of prices after it
    assert paper.week_end(conn, "IN", sig)
    r = paper.create_batch(conn, "IN", sig, now=before_open(dt.date(2026, 8, 17)))
    assert r["created"] and r["entry_date"] == dt.date(2026, 8, 17)
    assert r["control"] == r["algo"] and 5 <= r["algo"] <= 15
    assert (
        paper.create_batch(conn, "IN", sig, now=before_open(dt.date(2026, 8, 17)))["reason"]
        == "exists"
    )
    rows = data.query("SELECT * FROM paper_picks WHERE signal_date = %(s)s", {"s": sig}, conn)
    algo = rows[rows.kind == "algo"]
    assert not set(algo.symbol) & set(rows[rows.kind == "control"].symbol)
    assert all("momentum" in rs or rs for rs in algo.rules)
    assert all("mom12_1" in x for x in algo.reasons)

    # owner's subset: only algo picks, only before the entry session opens
    lock = paper.opens_at("IN", dt.date(2026, 8, 17))
    before, after = lock - dt.timedelta(minutes=1), lock + dt.timedelta(minutes=1)
    mine = list(algo.symbol[:2])
    for s in mine:
        paper.set_owner_pick(conn, "IN", sig, s, True, "looked at results", now=before)
    with pytest.raises(paper.Locked):
        paper.set_owner_pick(conn, "IN", sig, algo.symbol.iloc[2], True, now=after)
    ctrl_sym = rows[rows.kind == "control"].symbol.iloc[0]
    with pytest.raises(KeyError):
        paper.set_owner_pick(conn, "IN", sig, ctrl_sym, True, now=before)
    paper.set_note(conn, "IN", sig, mine[0], "updated after the lock: notes stay editable")

    t = paper.track(conn, "IN")
    assert t["updated"] == len(rows) and t["baselines"] == 1
    got = data.query("SELECT * FROM paper_picks WHERE signal_date = %(s)s", {"s": sig}, conn)
    assert set(got.status) == {"closed"}  # 20 sessions have passed
    # check one pick against the stored prices
    p0 = got[got.symbol == mine[0]].iloc[0]
    px = data.prices("IN", "2026-08-17", "2026-10-16", symbols=[mine[0]], conn=conn)
    px = px.sort_values("trade_date")
    exp = paper.outcome((px.open * px.adj_factor).to_numpy(), px.adj_close.to_numpy(),
                        0.10, 0.05, 20, 0.0035)  # fmt: skip
    assert p0.ret_net == pytest.approx(exp["ret_net"], abs=1e-6)
    assert p0.entry_date == dt.date(2026, 8, 17) and p0.entry_price == pytest.approx(
        px.open.iloc[0]
    )

    rec = paper.record(conn, "IN")
    g = rec["groups"]
    assert g["mine"]["closed"] == 2 and g["skipped"]["closed"] == len(algo) - 2
    assert g["algo"]["closed"] == len(algo) and g["control"]["closed"] == len(algo)
    assert g["universe"]["batches"] == 1 and g["universe"]["avg"] is not None
    assert rec["paired"]["batches"] == 1
    assert rec["batches"][0]["signal_date"] == "2026-08-14"


def test_pending_until_the_entry_session_has_prices(mkt):
    conn = mkt
    r = paper.create_batch(conn, "US")  # last stored session: no later bars yet
    assert r["created"]
    paper.track(conn, "US")
    st = data.query("SELECT status FROM paper_picks WHERE market = 'US'", None, conn)
    assert set(st.status) == {"pending"}


def test_api_and_cli(mkt, conn, monkeypatch, capsys):
    from fastapi.testclient import TestClient

    from jineeei.web import services
    from jineeei.web.server import create_app

    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    services.CACHE.clear()
    c = TestClient(create_app())
    hdr = {"x-jineeei-action": "1"}
    d = c.get("/api/paper/IN").json()
    assert d["can_create"] and d["detail"] is None and d["last_session"] == "2026-10-16"
    assert d["next_session"] == "2026-10-19" and d["week_end"]
    r = c.post("/api/paper/IN/create", headers=hdr)
    assert r.status_code == 200 and r.json()["created"]
    conn.execute(
        "UPDATE paper_batches SET lock_at = %s", (FIXED + dt.timedelta(days=1),)
    )  # keep it open
    conn.commit()
    d = c.get("/api/paper/IN").json()
    assert not d["can_create"] and d["selected"]["signal_date"] == "2026-10-16"
    assert d["selected"]["list_key"] == "weekly" and d["lists"][0]["label"].startswith("Weekly")
    algo = [p for p in d["detail"]["picks"] if p["kind"] == "algo"]
    assert algo[0]["target_price"] == pytest.approx(algo[0]["signal_close"] * 1.10)
    sym = algo[0]["symbol"]
    body = {"date": "2026-10-16", "symbol": sym, "pick": True, "note": "strong order book"}
    assert c.post("/api/paper/IN/pick", json=body, headers=hdr).status_code == 200
    d = c.get("/api/paper/IN").json()
    p = next(x for x in d["detail"]["picks"] if x["symbol"] == sym and x["kind"] == "algo")
    assert p["owner_pick"] and p["owner_note"] == "strong order book"
    bad = {"date": "2026-10-16", "symbol": "NOPE", "pick": True}
    assert c.post("/api/paper/IN/pick", json=bad, headers=hdr).status_code == 404
    conn.execute("UPDATE paper_batches SET lock_at = %s", (FIXED - dt.timedelta(minutes=1),))
    conn.commit()
    r = c.post("/api/paper/IN/pick", json=body | {"pick": False}, headers=hdr)
    assert r.status_code == 409 and r.json()["code"] == "locked"
    assert c.post("/api/paper/IN/pick", json={"date": "2026-10-16", "symbol": sym,
                                              "note": "after lock"}, headers=hdr).status_code == 200  # fmt: skip
    assert c.post("/api/paper/IN/track", headers=hdr).status_code == 200
    assert c.post("/api/paper/IN/create").status_code == 403  # action header required

    from jineeei.cli import main

    assert main(["paper", "--market", "US", "--create", "now"]) == 0
    out = capsys.readouterr().out
    assert "US: list for 2026-10-16: saved" in out and "outcomes updated" in out
    assert pd.notna(
        conn.execute("SELECT count(*) FROM paper_batches WHERE market='US'").fetchone()[0]
    )


def test_send_study_picks_to_paper_lists(mkt, conn, monkeypatch):
    """Movers study → Next buy: all rules' picks, or one rule's, saved as a list tracked with
    that run's exits; same settings merge, other settings make another list."""
    from fastapi.testclient import TestClient

    from jineeei.web import services
    from jineeei.web.server import create_app

    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    services.CACHE.clear()
    c = TestClient(create_app())
    hdr = {"x-jineeei-action": "1"}
    q = {"years": 3, "target": 0.10, "stop": 0.03, "top": 2, "horizon": 10}
    from studyhelp import store

    store(conn, "movers", "IN", **q)
    study = c.get("/api/research/movers/IN", params=q).json()
    want = {s for syms in study["latest"]["picks"].values() for s in syms}
    assert want

    r = c.post("/api/paper/IN/from-study", json=q | {"rules": ["momentum"]}, headers=hdr)
    assert r.status_code == 200, r.text
    r = r.json()
    assert r["created"] and r["list_key"] == "t10-s3-h10" and r["label"].startswith("From Movers")
    assert r["algo"] == len(study["latest"]["picks"]["momentum"]) and r["control"] == r["algo"]

    r = c.post("/api/paper/IN/from-study", json=q, headers=hdr).json()  # all rules: merged
    assert not r["created"] and r["algo"] == len(want)
    rows = data.query("SELECT symbol, kind, rules FROM paper_picks WHERE list_key = 't10-s3-h10'",
                      None, conn)  # fmt: skip
    algo = rows[rows.kind == "algo"]
    assert set(algo.symbol) == want and (rows.kind == "control").sum() == len(want)
    for rule, syms in study["latest"]["picks"].items():
        for s in syms:
            assert rule in algo.set_index("symbol").rules[s]
    b = conn.execute("SELECT target, stop, horizon, source FROM paper_batches "
                     "WHERE list_key = 't10-s3-h10'").fetchone()  # fmt: skip
    assert (float(b[0]), float(b[1]), b[2], b[3]) == (0.10, 0.03, 10, "study")

    store(conn, "movers", "IN", **(q | {"stop": 0.0}))
    r = c.post("/api/paper/IN/from-study", json=q | {"stop": 0.0}, headers=hdr).json()
    assert r["created"] and r["list_key"] == "t10-s0-h10" and "no stop" in r["label"]
    assert (
        c.post("/api/paper/IN/from-study", json=q | {"rules": ["nope"]}, headers=hdr).status_code
        == 422
    )

    d = c.get("/api/paper/IN", params={"date": "2026-10-16", "key": "t10-s3-h10"}).json()
    assert d["selected"]["list_key"] == "t10-s3-h10" and d["detail"]["batch"]["horizon"] == 10
    assert len(d["lists"]) == 2 and d["can_create"]  # no weekly list yet
    sym = next(p["symbol"] for p in d["detail"]["picks"] if p["kind"] == "algo")
    conn.execute("UPDATE paper_batches SET lock_at = %s", (FIXED + dt.timedelta(days=1),))
    conn.commit()
    body = {"key": "t10-s3-h10", "date": "2026-10-16", "symbol": sym, "pick": True}
    assert c.post("/api/paper/IN/pick", json=body, headers=hdr).status_code == 200
    assert conn.execute("SELECT owner_pick FROM paper_picks WHERE list_key = 't10-s3-h10' "
                        "AND symbol = %s AND kind = 'algo'", (sym,)).fetchone()[0]  # fmt: skip
    conn.execute("UPDATE paper_batches SET lock_at = %s", (FIXED - dt.timedelta(minutes=1),))
    conn.commit()
    r = c.post("/api/paper/IN/from-study", json=q, headers=hdr)
    assert r.status_code == 409 and r.json()["code"] == "locked"
    rec = paper.record(conn, "IN")
    assert {b["list_key"] for b in rec["batches"]} == {"t10-s3-h10", "t10-s0-h10"}
    assert rec["groups"]["mine"]["picks"] == 1


def test_study_from_an_older_close_is_refused(mkt):
    study = {"latest": {"date": "2026-10-15", "picks": {"momentum": ["IN000"]}},
             "params": {"target": 0.1, "stop": 0.05, "horizon": 20}}  # fmt: skip
    with pytest.raises(ValueError, match="Run the study again"):
        paper.from_study(mkt, "IN", study)


def test_delete_list_only_until_it_locks_and_record_counts_every_list(mkt):
    conn = mkt
    p1 = {"target": 0.10, "stop": 0.03, "horizon": 10}
    sig = dt.date(2026, 8, 14)
    got = paper.latest_picks(conn, "IN", sig, top=2)
    paper.save_list(conn, "IN", sig, paper.list_key(p1), paper.list_label("study", p1), "study",
                    p1, got["picks"], got["eligible"],
                    now=paper.opens_at("IN", dt.date(2026, 8, 17)) - dt.timedelta(hours=1))  # fmt: skip
    paper.create_batch(conn, "IN", sig, now=before_open(dt.date(2026, 8, 17)))
    lock = paper.opens_at("IN", dt.date(2026, 8, 17))
    # the study list: owner picks one stock; weekly list: no picks of his
    sym = conn.execute("SELECT symbol FROM paper_picks WHERE list_key = 't10-s3-h10' "
                       "AND kind = 'algo' LIMIT 1").fetchone()[0]  # fmt: skip
    paper.set_owner_pick(conn, "IN", sig, sym, True, now=lock - dt.timedelta(minutes=5),
                         key="t10-s3-h10")  # fmt: skip
    paper.track(conn, "IN")
    rec = paper.record(conn, "IN")
    n_algo = conn.execute("SELECT count(*) FROM paper_picks WHERE kind = 'algo'").fetchone()[0]
    n_study = conn.execute("SELECT count(*) FROM paper_picks WHERE kind = 'algo' "
                           "AND list_key = 't10-s3-h10'").fetchone()[0]  # fmt: skip
    g = rec["groups"]
    assert g["algo"]["picks"] == n_algo  # every list, not only the ones I picked from
    assert g["skipped"]["picks"] == n_study - 1  # same list as my pick
    assert g["mine"]["picks"] == 1 and g["universe"]["batches"] == 2
    assert {"waiting", "no_entry"} <= set(g["algo"])

    with pytest.raises(paper.Locked):
        paper.delete_list(conn, "IN", sig, "t10-s3-h10", now=lock)
    r = paper.delete_list(conn, "IN", sig, paper.WEEKLY, now=lock - dt.timedelta(seconds=1))
    assert r["deleted"] and r["picks"] > 0
    left = {r[0] for r in conn.execute("SELECT DISTINCT list_key FROM paper_picks")}
    assert left == {"t10-s3-h10"}
    with pytest.raises(KeyError):
        paper.delete_list(conn, "IN", sig, paper.WEEKLY)


def test_delete_api(mkt, conn, monkeypatch):
    from fastapi.testclient import TestClient

    from jineeei.web import services
    from jineeei.web.server import create_app

    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    services.CACHE.clear()
    c = TestClient(create_app())
    hdr = {"x-jineeei-action": "1"}
    assert c.post("/api/paper/IN/create", headers=hdr).status_code == 200
    conn.execute("UPDATE paper_batches SET lock_at = %s", (FIXED - dt.timedelta(minutes=1),))
    conn.commit()
    body = {"key": "weekly", "date": "2026-10-16"}
    r = c.post("/api/paper/IN/delete", json=body, headers=hdr)
    assert r.status_code == 409 and r.json()["code"] == "locked"
    conn.execute("UPDATE paper_batches SET lock_at = %s", (FIXED + dt.timedelta(days=1),))
    conn.commit()
    assert c.post("/api/paper/IN/delete", json=body, headers=hdr).json()["deleted"]
    assert c.post("/api/paper/IN/delete", json=body, headers=hdr).status_code == 404
    assert c.get("/api/paper/IN").json()["lists"] == []


# ----------------------------------------------------------------------------- my exits

LOCK = paper.opens_at("IN", dt.date(2026, 8, 17))


def _bars(closes, start="2026-08-17"):
    d = pd.bdate_range(start, periods=len(closes))
    return pd.DataFrame({"trade_date": d, "close": closes, "adj_factor": 1.0})


def _mine(bars, auto=None, close=None, entry=100.0, horizon=5, stop=0.05):
    cd, cp = close if close else (None, None)
    return paper.my_outcome(bars, entry, 0.10, stop, horizon, 0.0, auto or {}, cd, cp, LOCK, "IN")


def test_my_outcome_auto_manual_and_switches():
    b = _bars([101, 104, 111, 95, 120, 98, 97])
    assert _mine(b)["reason"] == "target" and _mine(b)["days"] == 3
    # target on Manual from the start: rides past +10%; stop still on Auto
    off = {"target": {"on": False, "since": None}}
    r = _mine(b, off)
    assert r["reason"] == "stop" and r["date"] == dt.date(2026, 8, 20)
    # all Manual and no close: still open after the holding period, marked to the last close
    r = _mine(b, {k: {"on": False} for k in paper.MY_EXITS})
    assert r["status"] == "open" and r["ret"] == pytest.approx(-0.03)
    # a manual close on a day beats that day's close-based exit
    r = _mine(b, close=(dt.date(2026, 8, 19), 108.0))
    assert r["reason"] == "manual" and r["ret"] == pytest.approx(0.08) and r["days"] == 3
    # own buy price
    assert _mine(b, entry=104.0)["reason"] == "stop"  # 95/104 = -8.7% on day 4
    r = _mine(b, entry=104.0, stop=0.10)
    assert r["reason"] == "target" and r["days"] == 5  # 120/104 on day 5
    # switching target to Manual AFTER it fired doesn't undo it
    late = {"target": {"on": False, "since": "2026-08-21T10:00:00+05:30"}}
    assert _mine(b, late)["reason"] == "target" and _mine(b, late)["days"] == 3
    # switching target to Manual before it fires: from the next session on
    early = {"target": {"on": False, "since": "2026-08-18T12:00:00+05:30"}}
    assert _mine(b, early)["reason"] == "stop"
    # pending until the entry session has a price
    assert (
        paper.my_outcome(b.iloc[:0], 100.0, 0.1, 0.05, 5, 0, {}, None, None, LOCK, "IN")["status"]
        == "pending"
    )


def test_set_my_trade_end_to_end(mkt):
    conn = mkt
    sig = dt.date(2026, 8, 14)
    paper.create_batch(conn, "IN", sig, now=before_open(dt.date(2026, 8, 17)))
    syms = [r[0] for r in conn.execute(
        "SELECT symbol FROM paper_picks WHERE kind = 'algo' ORDER BY symbol LIMIT 3")]  # fmt: skip
    for s in syms:
        paper.set_owner_pick(conn, "IN", sig, s, True, now=LOCK - dt.timedelta(hours=1))
    paper.track(conn, "IN")
    a, b, c = syms
    # a: closed by hand on the 2nd session at a typed price, with my own buy price
    px = data.prices("IN", "2026-08-17", "2026-08-31", symbols=[a], conn=conn).sort_values(
        "trade_date"
    )
    open_, d2 = float(px.open.iloc[0]), px.trade_date.iloc[1].date()
    r = paper.set_my_trade(conn, "IN", sig, a, entry_price=open_ * 1.01,
                           close_date=d2, close_price=open_ * 1.05)  # fmt: skip
    assert r["status"] == "closed" and r["reason"] == "manual"
    assert float(r["ret"]) == pytest.approx(1.05 / 1.01 - 1 - 0.0035, abs=1e-4)
    # b: every exit Manual (set before the buying day) -> still open after 20 sessions
    r = paper.set_my_trade(conn, "IN", sig, b, auto={"target": False, "stop": False, "time": False},
                           now=LOCK - dt.timedelta(minutes=30))  # fmt: skip
    assert r["status"] == "open"
    # c: default Auto everywhere -> same as the rule-based outcome
    row = conn.execute("SELECT ret_net, my_ret_net, exit_reason, my_exit_reason FROM paper_picks "
                       "WHERE symbol = %s AND kind = 'algo'", (c,)).fetchone()  # fmt: skip
    assert row[1] == pytest.approx(row[0]) and row[2] == row[3]

    with pytest.raises(ValueError, match="can't close before"):
        paper.set_my_trade(conn, "IN", sig, b, close_date=dt.date(2026, 8, 10), close_price=10)
    with pytest.raises(ValueError, match="future"):
        paper.set_my_trade(conn, "IN", sig, b, close_date=dt.date(2099, 1, 1), close_price=10)
    with pytest.raises(KeyError):
        other = conn.execute("SELECT symbol FROM paper_picks WHERE kind = 'algo' AND NOT owner_pick "
                             "LIMIT 1").fetchone()[0]  # fmt: skip
        paper.set_my_trade(conn, "IN", sig, other, entry_price=5)
    # c closed automatically: a manual close dated after that is refused, before it is allowed
    ex = conn.execute("SELECT my_exit_date FROM paper_picks WHERE symbol = %s AND kind = 'algo'",
                      (c,)).fetchone()[0]  # fmt: skip
    with pytest.raises(paper.Locked):
        paper.set_my_trade(conn, "IN", sig, c, close_date=ex + dt.timedelta(days=3), close_price=1)
    assert paper.set_my_trade(conn, "IN", sig, a, reopen=True)["reason"] != "manual"

    rec = paper.record(conn, "IN")
    me = rec["groups"]["mine_exits"]
    assert me["picks"] == 3 and me["open"] == 1 and rec["groups"]["mine"]["closed"] == 3


def test_my_trade_api(mkt, conn, monkeypatch):
    from fastapi.testclient import TestClient

    from jineeei.web import services
    from jineeei.web.server import create_app

    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    services.CACHE.clear()
    sig = dt.date(2026, 8, 14)
    paper.create_batch(conn, "IN", sig, now=before_open(dt.date(2026, 8, 17)))
    sym = conn.execute("SELECT symbol FROM paper_picks WHERE kind = 'algo' LIMIT 1").fetchone()[0]
    paper.set_owner_pick(conn, "IN", sig, sym, True, now=LOCK - dt.timedelta(hours=1))
    c, hdr = TestClient(create_app()), {"x-jineeei-action": "1"}
    base = {"key": "weekly", "date": "2026-08-14", "symbol": sym}
    r = c.post("/api/paper/IN/my-trade", json=base | {"auto": {"target": False}}, headers=hdr)
    assert r.status_code == 200 and r.json()["auto"]["target"]["on"] is False
    r = c.post("/api/paper/IN/my-trade", json=base | {"close_date": "2026-08-18", "close_price": 123.4},
               headers=hdr)  # fmt: skip
    assert r.status_code == 200 and r.json()["reason"] == "manual"
    assert (
        c.post(
            "/api/paper/IN/my-trade", json=base | {"auto": {"nope": True}}, headers=hdr
        ).status_code
        == 422
    )
    assert c.post("/api/paper/IN/my-trade", json=base | {"symbol": "ZZZ", "entry_price": 1},
                  headers=hdr).status_code == 404  # fmt: skip
    d = c.get("/api/paper/IN", params={"date": "2026-08-14", "key": "weekly"}).json()
    p = next(x for x in d["detail"]["picks"] if x["symbol"] == sym and x["kind"] == "algo")
    assert p["my_exit_reason"] == "manual" and p["my_close_price"] == pytest.approx(123.4)
    assert d["record"]["groups"]["mine_exits"]["manual"] == 1


def test_no_new_list_after_its_buying_open(mkt, conn, monkeypatch):
    """Monday 09:30 IST with Friday's data still the latest: the Friday picks were for the
    09:15 open, so neither the weekly list nor a study list may be created from them."""
    from fastapi.testclient import TestClient

    from jineeei.web import services
    from jineeei.web.server import create_app

    late = paper.opens_at("IN", dt.date(2026, 10, 19)) + dt.timedelta(minutes=15)
    monkeypatch.setattr(paper, "now_utc", lambda: late)
    r = paper.create_batch(conn, "IN")
    assert not r["created"] and "has passed" in r["reason"]
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    services.CACHE.clear()
    c, hdr = TestClient(create_app()), {"x-jineeei-action": "1"}
    d = c.get("/api/paper/IN").json()
    assert d["stale"] and not d["can_create"]
    assert c.post("/api/paper/IN/create", headers=hdr).status_code == 409
    q = {"years": 3, "target": 0.10, "stop": 0.03, "top": 2, "horizon": 10}
    from studyhelp import store

    store(conn, "movers", "IN", **q)
    r = c.post("/api/paper/IN/from-study", json=q, headers=hdr)
    assert r.status_code == 409 and "already passed" in r.json()["error"]
    assert conn.execute("SELECT count(*) FROM paper_batches").fetchone()[0] == 0


def test_picks_show_pe_vs_peers_from_marks(mkt, conn, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from jineeei import cli
    from jineeei.web import jobs, services
    from jineeei.web.server import create_app

    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setattr(jobs, "REPORT_DIR", tmp_path)
    assert cli.main(["marks", "--market", "IN", "--no-backtest"]) == 0
    paper.create_batch(conn, "IN")
    services.CACHE.clear()
    d = TestClient(create_app()).get("/api/paper/IN").json()
    picks = [p for p in d["detail"]["picks"] if p["kind"] == "algo"]
    vals = [p["valuation"] for p in picks if p["valuation"]]
    assert vals and all(v["as_of"] == "2026-10-16" for v in vals)
    # check one against the stored marks: same P/E and score, median of its profitable peers
    v = next(x for x in vals if x["pe"] is not None)
    rows = conn.execute("SELECT components FROM marks_daily WHERE market = 'IN'").fetchall()
    comp = {r[0]["detail"]["peer_group"]: [] for r in rows}
    for (c,) in rows:
        dd = c["detail"]
        if dd.get("pe") and dd["pe"] > 0 and not dd.get("loss_making"):
            comp[dd["peer_group"]].append(dd["pe"])
    assert v["peer_median"] == pytest.approx(float(np.median(comp[v["group"]])))
    assert v["peers"] == len(comp[v["group"]]) and 0 <= v["score"] <= 100
    loss = [x for x in vals if x["loss"]]
    assert all(x["pe"] is None for x in loss)
