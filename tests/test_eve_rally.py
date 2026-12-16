"""Rally the day before results: release timing (T0 / T-1 from the filing timestamp), no look-ahead, a planted effect against random
data, factor filters as of T-1, fit/check discipline, release-time matching (NSE announcements, SEC acceptance times), the verdict
row, the command and the API. Synthetic data."""

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from jineeei import cli
from jineeei.collectors import us_events
from jineeei.research import eve_rally as er
from jineeei.research import verdicts
from jineeei.web import services
from jineeei.web.server import create_app

CFG = er.load_config()
SESS = CFG["sessions"]["IN"]
TIMES = ("08:30", "11:00", "17:00")  # pre-open, market hours, after close (IST)


def build(n=60, days=900, seed=3, planted=0.0, eve=0.04, p_eve=0.12, no_time=0.0):
    """Prices, filings (with release time) and quarters. A share `p_eve` of events rally `eve` on 3x volume at T-1, and `planted`
    is added to T0. Release times are spread over the three timings."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=days)
    rows, fl, qs = [], [], []
    for k in range(n):
        sym = f"S{k:03d}"
        r = rng.normal(0.0003, 0.015, days)
        vol = rng.uniform(0.8, 1.2, days) * 1e6
        t = 70 + (k % 20)
        while t < days - 30:
            tm = TIMES[rng.integers(0, 3)]
            fdate = dates[t]
            at = pd.Timestamp(f"{fdate.date()} {tm}", tz="Asia/Kolkata").tz_convert("UTC")
            t0 = t + 1 if tm == "17:00" else t
            if rng.random() < p_eve:
                r[t0 - 1] += eve
                vol[t0 - 1] *= 3
                r[t0] += planted
            fl.append((sym, fdate, "filing", pd.NaT if rng.random() < no_time else at))
            qs.append((sym, fdate, rng.normal(0.1, 0.2)))
            t += 63
        close = 100 * np.cumprod(1 + r)
        for i, d in enumerate(dates):
            rows.append((d, k, sym, close[i] / (1 + r[i] / 2), close[i], vol[i], True))
    px = pd.DataFrame(rows, columns=["trade_date", "instrument_id", "symbol", "open", "close", "volume", "in_universe"])
    px["adj_close"], px["adj_factor"] = px["close"], 1.0
    filings = pd.DataFrame(fl, columns=["symbol", "filing_date", "source", "released_at"])
    quarters = pd.DataFrame(qs, columns=["symbol", "filing_date", "np_yoy"])
    return px, filings, quarters


def prepare(**kw):
    px, filings, quarters = build(**kw)
    panel = er.EvePanel(px)
    timed, counts = er.time_filings(filings.drop(columns="released_at"), filings["released_at"], panel.index, SESS)
    ev = er.event_frame(panel, timed, CFG, quarters, None, None, None)
    return px, filings, quarters, panel, timed, counts, ev


# ----------------------------------------------------------------------------- timing
IDX = pd.bdate_range("2026-03-02", periods=10)  # Mon 2 Mar ... Fri 13 Mar


def at(day, hm):
    return pd.Timestamp(f"{day} {hm}", tz="Asia/Kolkata").tz_convert("UTC")


@pytest.mark.parametrize(("day", "hm", "t0", "timing"), [
    ("2026-03-04", "09:00", 2, "pre_open"),       # before 09:15 on F: T0 = F, T-1 = F-1
    ("2026-03-04", "11:00", 2, "market_hours"),   # during hours on F: T0 = F
    ("2026-03-04", "15:30", 3, "after_close"),    # at or after the close on F: T0 = F+1, T-1 = F
    ("2026-03-04", "21:00", 3, "after_close"),
    ("2026-03-07", "11:00", 5, "pre_open"),       # Saturday: out before Monday's open
])  # fmt: skip
def test_t0_and_t_minus_1_follow_the_release_time(day, hm, t0, timing):
    pos, got = er.locate(IDX, at(day, hm), SESS)
    assert (pos, got) == (t0, timing)


def test_us_release_times_use_new_york_hours():
    us = CFG["sessions"]["US"]
    idx = pd.bdate_range("2026-03-02", periods=10)
    t = pd.Timestamp("2026-03-04 21:05", tz="UTC")  # 16:05 New York (EST in early March): after the close
    assert er.locate(idx, t, us) == (3, "after_close")
    t = pd.Timestamp("2026-03-04 13:00", tz="UTC")  # 08:00 New York
    assert er.locate(idx, t, us) == (2, "pre_open")


def test_events_without_a_release_time_are_dropped_and_counted():
    *_, counts, ev = prepare(no_time=0.2)[3:]
    assert counts["no_release_time"] > 0
    assert counts["filings"] == counts["with_release_time"] + counts["no_release_time"]
    assert len(ev) <= counts["with_release_time"]
    assert sum(counts["timing_share"].values()) == pytest.approx(1.0)


def test_release_timing_shares_are_reported():
    *_, panel, _timed, counts, ev = prepare()
    r = er.study(panel, ev, "IN", CFG, counts)
    assert set(r["timing"]) == set(er.TIMINGS) and abs(sum(v["share"] for v in r["timing"].values()) - 1) < 1e-9
    assert all(0.2 < v["share"] < 0.5 for v in r["timing"].values())
    assert r["events"] == len(ev) and r["counts"]["no_release_time"] == 0


def test_t_minus_1_is_the_session_before_t0():
    *_, timed, _, _ev = prepare()[3:]
    assert (timed["pre_i"] == timed["t0_i"] - 1).all()


# ----------------------------------------------------------------------------- no look-ahead
def test_the_signal_and_factors_ignore_everything_from_t0_on():
    px, _filings, quarters, panel, timed, _counts, ev = prepare(planted=0.03)
    px2 = px.copy()
    # perturb only the sessions right after T0 of one chosen event, then compare that event's signal and factors
    sym, i0 = timed.iloc[10]["symbol"], int(timed.iloc[10]["t0_i"])
    day0 = panel.index[i0]
    m = (px2["symbol"] == sym) & (px2["trade_date"] >= day0)
    px2.loc[m, ["open", "close", "adj_close"]] *= 1.37
    px2.loc[m, "volume"] *= 9
    panel2 = er.EvePanel(px2)
    ev2 = er.event_frame(panel2, timed, CFG, quarters, None, None, None)
    key = ["symbol", "pre_date"]
    a = ev.set_index(key).loc[(sym, panel.index[i0 - 1])]
    b = ev2.set_index(key).loc[(sym, panel.index[i0 - 1])]
    for col in ("eve_ret", "eve_ex", "eve_volr", "f_200", "f_mom", "mom_rank", "runup10"):
        assert a[col] == pytest.approx(b[col], nan_ok=True), col
    assert a["react"] != pytest.approx(b["react"])  # the outcome did move


# ----------------------------------------------------------------------------- planted effect vs random data
def test_a_planted_effect_is_above_the_luck_band_and_random_data_is_not():
    _, _, _, panel, _, counts, ev = prepare(planted=0.04)
    r = er.study(panel, ev, "IN", CFG, counts)
    rally = next(c for c in r["controls"] if c["kind"] == "rally")
    assert rally["react"]["check"]["verdict"] == "above" and rally["react"]["check"]["avg"] > 0.02
    _, _, _, panel0, _, counts0, ev0 = prepare(planted=0.0, seed=11)
    r0 = er.study(panel0, ev0, "IN", CFG, counts0)
    rally0 = next(c for c in r0["controls"] if c["kind"] == "rally")
    assert rally0["react"]["check"]["verdict"] != "above"
    assert r0["cell_counts"]["above_both"] <= max(3, r0["cell_counts"]["expected_above_one_period"])


def test_the_planted_effect_adds_to_the_run_up_model():
    _, _, _, panel, _, counts, ev = prepare(planted=0.04)
    r = er.study(panel, ev, "IN", CFG, counts)
    m = r["incremental"]["model"]
    assert m["adds"] and m["with"]["auc"] > m["without"]["auc"]
    assert r["incremental"]["fifths"] and len(r["incremental"]["fifths"]) == 5


def test_no_verdict_below_thirty_events_and_the_cell_count_is_reported():
    _, _, _, panel, _, counts, ev = prepare(n=20, days=300)
    small = ev.iloc[:25].copy()
    r = er.study(panel, small, "IN", CFG, counts)
    assert r["ok"] is False and "30" in r["reason"]
    _, _, _, panel, _, counts, ev = prepare(planted=0.04)
    r = er.study(panel, ev, "IN", CFG, counts)
    cc = r["cell_counts"]
    assert cc["tested"] == 3 * 2 * 7 * len(er.outcomes(CFG["drifts"])) == 378
    assert cc["thin"] + len(r["cells"]) == cc["tested"] and cc["expected_above_one_period"] == round(0.025 * cc["with_both_periods"], 1)
    for c in r["cells"]:
        for per in ("fit", "check"):
            if c[per]["n"] < 30:
                assert c[per]["verdict"] == "too_few"


def test_the_cell_is_chosen_on_the_fit_period_only():
    _, _, _, panel, _, counts, ev = prepare(planted=0.04)
    r = er.study(panel, ev, "IN", CFG, counts)
    assert r["chosen"] is None or next(c for c in r["cells"] if c["key"] == r["chosen"])["tradable"]
    fit, _split = er._split(ev, CFG["fit_share"])
    ev2 = ev.copy()
    chk = ~fit
    for col in [c for c in ev2.columns if c.startswith(("react", "drift", "b1", "b2_", "b3_"))]:
        ev2.loc[chk, col] = -ev2.loc[chk, col]  # turn every outcome of the check period upside down
    r2 = er.study(panel, ev2, "IN", CFG, counts)
    assert r2["chosen"] == r["chosen"] and r2["reference"] == r["reference"]


def test_only_after_news_releases_can_be_traded_at_the_t0_open():
    outs = er.outcomes(CFG["drifts"])
    assert outs["B3_0"]["tradable"] and outs["B3_0"]["after_news"]
    assert not outs["B1"]["tradable"] and not outs["B2_5"]["tradable"]
    _, _, _, panel, _, counts, ev = prepare(planted=0.04)
    r = er.study(panel, ev, "IN", CFG, counts)
    assert all(c["tradable"] == (c["outcome"].startswith("B3")) for c in r["cells"])


def test_factor_filters_are_known_at_t_minus_1_and_combine():
    _, _, _, panel, _, counts, ev = prepare(planted=0.04)
    assert {"f_200", "f_mom", "f_profit"} <= set(ev.columns)
    prof = ev.set_index(["symbol", "pre_date"])
    # profit up y/y comes from the quarter reported at or before the filing (np_yoy of the same filing)
    assert prof["f_profit"].dtype == bool
    r = er.study(panel, ev, "IN", CFG, counts)
    assert {c["filter"] for c in r["cells"]} <= set(er.FILTERS)
    sig = {(s["x"], s["v"]): s for s in r["signal_events"]}
    assert all(s["combined"] <= s["events"] for s in sig.values())
    n_none = {(c["x"], c["v"]): c["fit"]["n"] + c["check"]["n"] for c in r["cells"] if c["filter"] == "none" and c["outcome"] == "react"}
    n_comb = {(c["x"], c["v"]): c["fit"]["n"] + c["check"]["n"] for c in r["cells"] if c["filter"] == "combined" and c["outcome"] == "react"}
    assert all(n_comb.get(k, 0) <= n for k, n in n_none.items())


def test_evaluator_factors_use_the_stored_evaluation_of_the_t_minus_1_day(conn):
    _, _, _, _panel, _, _counts, ev = prepare(planted=0.04)
    cand = ev[(ev["eve_ex"] >= 0.02) & (ev["eve_volr"] >= 1.5)]
    a, b, c = cand.iloc[0], cand.iloc[1], cand.iloc[2]
    ins = ("INSERT INTO evaluations (market, as_of, symbol, context, hold_sessions, verdict, mark, n_red, n_amber, n_support, n_unknown, checks, evaluator_version) "
           "VALUES ('IN', %s, %s, 'manual', 10, %s, 50, 0, 0, 0, 0, %s::jsonb, 1)")  # fmt: skip
    conn.execute(ins, (a["pre_date"].date(), a["symbol"], "green", json.dumps([{"id": "D1", "status": "ok"}])))
    conn.execute(ins, (b["pre_date"].date(), b["symbol"], "red", json.dumps([])))
    conn.execute(ins, (c["pre_date"].date(), c["symbol"], "amber", json.dumps([{"id": "D1", "status": "amber"}])))
    conn.commit()
    cfg = json.loads(json.dumps(CFG)) | {"evaluator": {"recompute": False, "max_dates": 10}}
    out = er.add_evaluator_flags(conn, "IN", ev, cfg)
    assert out["stored"] == 3 and out["not_evaluated"] == out["candidates"] - 3
    row = lambda r: ev[(ev["symbol"] == r["symbol"]) & (ev["pre_date"] == r["pre_date"])].iloc[0]
    assert row(a)["f_ev"] and row(a)["f_dil"]
    assert not row(b)["f_ev"] and row(b)["ev_status"] == "red"
    assert row(c)["f_ev"] and not row(c)["f_dil"]  # pending dilution
    unjudged = ev.loc[cand.index.difference([a.name, b.name, c.name])]
    assert len(unjudged) and not unjudged["f_ev"].any() and not unjudged["f_dil"].any()  # an unjudged event fails both factors


# ----------------------------------------------------------------------------- release times from the stored data
def put_news(conn, sym, when, headline):
    conn.execute("INSERT INTO news_items (id, market, symbol, published_at, headline, summary, source, kind) VALUES (%s,'IN',%s,%s,%s,NULL,'nse','filing')",
                 (f"{sym}-{when}-{headline[:8]}", sym, when, headline))  # fmt: skip


def test_india_release_time_is_the_earliest_results_announcement_near_the_stored_date(conn):
    fl = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC"], "filing_date": [pd.Timestamp("2026-03-04")] * 3})
    put_news(conn, "AAA", at("2026-03-04", "16:10"), "Outcome of Board Meeting")
    put_news(conn, "AAA", at("2026-03-04", "17:45"), "Financial Results for the quarter")  # a later copy: the earliest wins
    put_news(conn, "AAA", at("2026-03-04", "08:00"), "Intimation of Board Meeting to consider results")  # excluded
    put_news(conn, "BBB", at("2026-03-04", "10:00"), "Newspaper Publication of Financial Results")  # excluded
    put_news(conn, "BBB", at("2026-03-04", "10:30"), "Analysts/Institutional Investor Meet/Con. Call Updates")  # excluded
    conn.commit()
    got = er.release_times_india(conn, fl, CFG)
    assert got.iloc[0] == at("2026-03-04", "16:10") and pd.isna(got.iloc[1]) and pd.isna(got.iloc[2])
    # the day after the stored date still matches; three days away does not
    put_news(conn, "CCC", at("2026-03-05", "10:00"), "Integrated Filing- Financial")
    conn.commit()
    assert er.release_times_india(conn, fl, CFG).iloc[2] == at("2026-03-05", "10:00")
    conn.execute("DELETE FROM news_items WHERE symbol = 'CCC'")
    put_news(conn, "CCC", at("2026-03-09", "10:00"), "Outcome of Board Meeting")
    conn.commit()
    assert pd.isna(er.release_times_india(conn, fl, CFG).iloc[2])


SUB = {"filings": {"recent": {
    "form": ["8-K", "10-Q", "8-K", "6-K", "8-K"],
    "items": ["2.02,9.01", "", "5.02", "", "2.02"],
    "filingDate": ["2026-02-05", "2026-02-20", "2026-02-10", "2026-02-12", "2026-02-05"],
    "acceptanceDateTime": ["2026-02-05T21:15:03.000Z", "2026-02-20T12:00:00.000Z", "2026-02-10T13:00:00.000Z", "2026-02-12T11:00:00.000Z", "2026-02-05T12:30:00.000Z"],
    "primaryDocDescription": ["Earnings", "10-Q", "Officer", "Quarterly results", "Earnings"],
}}}  # fmt: skip


def test_sec_acceptance_times_come_from_the_results_filings_only():
    got = us_events.parse_sec_release_times(SUB)
    assert got == {dt.date(2026, 2, 5): dt.datetime(2026, 2, 5, 12, 30, tzinfo=dt.UTC),  # the earliest of that day's two
                   dt.date(2026, 2, 12): dt.datetime(2026, 2, 12, 11, 0, tzinfo=dt.UTC)}  # fmt: skip
    assert us_events.parse_sec_release_times(None) == {}
    assert us_events.parse_sec_results(SUB) == [dt.date(2026, 2, 5)]  # the existing parser is unchanged


def test_the_collector_stores_the_acceptance_time_and_the_study_reads_it(conn):
    class Client:
        def get(self, url):
            return {"0": {"ticker": "AAA", "cik_str": 1}} if "tickers" in url else SUB

    assert us_events.collect_sec(conn, Client(), {"AAA"}) >= 1
    rows = conn.execute("SELECT event_date, released_at FROM event_dates WHERE market = 'US' AND symbol = 'AAA' ORDER BY event_date").fetchall()
    assert rows[0][1] == dt.datetime(2026, 2, 5, 12, 30, tzinfo=dt.UTC)
    fl = pd.DataFrame({"symbol": ["AAA", "AAA"], "filing_date": [pd.Timestamp("2026-02-05"), pd.Timestamp("2026-03-05")]})
    got = er.release_times_us(conn, fl)
    assert got.iloc[0] == pd.Timestamp("2026-02-05 12:30", tz="UTC") and pd.isna(got.iloc[1])


# ----------------------------------------------------------------------------- the report, the verdict row, the command and the page
def fake_run(planted=0.04):
    *_, panel, _timed, counts, ev = prepare(planted=planted)
    r = er.study(panel, ev, "IN", CFG, counts)
    return r | {"years": 5, "computed": "2026-11-02T12:00:00"}


def test_the_text_report_names_counts_controls_and_the_proposal():
    r = fake_run()
    t = er.text_report(r)
    for w in ("Rally the day before results", "cells", "Controls", "Chosen on the fit period", "Incremental", "Proposal"):
        assert w in t
    assert "dropped" in t and "Eve flat" in t
    assert "not ok" not in er.text_report({"ok": False, "market": "IN", "reason": "x", "counts": {"filings": 5, "no_release_time": 5}})


def test_the_verdict_row_is_above_only_when_the_chosen_cell_is_above_in_both_periods():
    r = fake_run()
    rows = verdicts.rows_eve_rally("IN", r)
    assert len(rows) == 1 and rows[0]["lane"] == "results:eve_rally" and rows[0]["study"] == "eve_rally"
    passed = r["proposal"]["passed"]
    assert (rows[0]["verdict"] == "above") == passed
    assert ("would propose lane results:eve_rally" in rows[0]["changed"]) == passed
    if not passed:
        assert rows[0]["changed"] == "nothing changed"
    # force each case
    cell = next(c for c in r["cells"] if c["fit"].get("avg") is not None and c["check"].get("avg") is not None)

    def forced(fit_v, check_v):
        c = cell | {"fit": cell["fit"] | {"verdict": fit_v}, "check": cell["check"] | {"verdict": check_v}}
        return r | {"cells": [c], "proposal": er.proposal(c, r["cell_counts"])}

    good = forced("above", "above")
    assert good["proposal"]["passed"] and verdicts.rows_eve_rally("IN", good)[0]["verdict"] == "above"
    half = forced("above", "inside")
    row = verdicts.rows_eve_rally("IN", half)[0]
    assert not half["proposal"]["passed"] and row["verdict"] != "above" and row["changed"] == "nothing changed"
    none = r | {"proposal": er.proposal(None, r["cell_counts"])}
    assert verdicts.rows_eve_rally("IN", none)[0]["verdict"] == "too_few"
    sk = verdicts.rows_eve_rally("US", {"ok": False, "reason": "no times", "counts": {"filings": 40, "no_release_time": 40}})
    assert sk[0]["status"] == "skipped" and "40 of 40" in sk[0]["headline"]


def test_the_study_is_on_the_board_after_the_results_study():
    names = list(verdicts.STUDIES)
    assert names.index("eve_rally") == names.index("results_study") + 1
    assert verdicts.STUDIES["eve_rally"]["link"] == "research:results" and "eve_rally" in verdicts.load_config()["steps"]


def test_the_command_stores_the_run_and_the_page_reads_it(conn, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    r = fake_run()
    monkeypatch.setattr(er, "run", lambda c, m, years=None, **k: r | {"market": m})
    assert cli.main(["eve-rally", "--market", "IN", "--save", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Stored as run" in out and (tmp_path / "eve-rally-IN.json").exists()
    assert conn.execute("SELECT count(*) FROM eve_rally_runs WHERE market = 'IN'").fetchone()[0] == 1
    assert cli.main(["eve-rally", "--market", "US", "--no-store"]) == 0
    assert conn.execute("SELECT count(*) FROM eve_rally_runs WHERE market = 'US'").fetchone()[0] == 0
    services.CACHE.clear()
    api = TestClient(create_app())
    d = api.get("/api/research/eve-rally/IN")
    assert d.status_code == 200 and d.json()["cell_counts"]["tested"] == 378 and d.json()["stored_at"]
    json.dumps(d.json())
    miss = api.get("/api/research/eve-rally/US")
    assert miss.status_code == 409 and "us-events" in json.dumps(miss.json())
    assert api.get("/static/app.js").text.count("/api/research/eve-rally/") == 1


def test_the_verdict_step_runs_and_stores_the_study(conn, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    r = fake_run()
    monkeypatch.setattr(er, "run", lambda c, m, years=None, **k: r | {"market": m})
    rows = verdicts.run_step("IN", "eve_rally")
    assert rows[0]["lane"] == "results:eve_rally"
    assert conn.execute("SELECT count(*) FROM eve_rally_runs").fetchone()[0] == 1
