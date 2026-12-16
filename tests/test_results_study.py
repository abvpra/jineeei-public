"""Results studies and the Strong-results rule: timing, the rule's arithmetic, planted effects that
must be found, no edge in noise, J&K-style flags, the new Movers rules and the Recommended pool."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jineeei.research import movers
from jineeei.research import results_study as rs
from jineeei.research import strong_results as sr


def _quarter_ends(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    return [d for d in pd.date_range(start, end, freq="QE")]


def market(n=80, days=1000, seed=4, good_drift=0.0, runup=0.0, good_share=0.12, bad_share=0.0):
    """Random walks with quarterly results filed 20-43 days after each quarter end (a real date,
    not the SEBI deadline). Some quarters are a profit step-up of +60% ("good results"). With
    `good_drift`, the stock then drifts up that much per session for 15 sessions after the
    reaction day; with `runup`, every stock rises that much per session over the 10 sessions
    before each filing."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=days)
    qends = _quarter_ends(dates[0] - pd.Timedelta(days=500), dates[-1])
    rows, qrows, evrows = [], [], []
    for k in range(n):
        sym = f"S{k:03d}"
        r = rng.normal(0.0003, 0.017, days)
        vol = rng.uniform(0.8, 1.2, days) * 1e6
        level = float(rng.uniform(2e8, 5e9))
        for j, e in enumerate(qends):
            good = j >= 7 and rng.random() < good_share
            if good:
                level *= 1.6
            profit = level * float(rng.uniform(0.97, 1.03))
            filed = e + pd.Timedelta(days=20 + k % 24)  # stocks file on different days
            qrows.append((sym, e.date(), True, profit * 8, profit, filed.date(), "synthetic"))
            evrows.append((sym, filed, "results", "filing"))
            t = int(np.searchsorted(dates.values, np.datetime64(filed), side="right"))  # t0
            if runup and t - 11 >= 0:
                r[max(0, t - 11) : t - 1] += runup
            if not good and t < days and rng.random() < bad_share:  # sold off on heavy volume
                r[t] = -0.08
                vol[t] *= 3
            if good and good_drift and t + 16 < days:
                r[t] = 0.03
                vol[t] *= 3
                r[t + 1 : t + 16] += good_drift
        close = 100 * np.cumprod(1 + r)
        for t, d in enumerate(dates):
            rows.append((d, k, sym, close[t] / (1 + r[t] / 2), close[t], vol[t], t >= 260))
    px = pd.DataFrame(rows, columns=["trade_date", "instrument_id", "symbol", "open", "close",
                                     "volume", "in_universe"])  # fmt: skip
    px["adj_close"], px["adj_factor"] = px["close"], 1.0
    q = pd.DataFrame(qrows, columns=["symbol", "period_end", "consolidated", "revenue", "net_profit",
                                     "available_on", "source"])  # fmt: skip
    ev = pd.DataFrame(evrows, columns=["symbol", "event_date", "kind", "source"])
    return px, q, ev


def _strong(px, q, ev, p=None):
    p = (p or sr.SParams()).resolved("IN")
    panel = rs.Panel(px)
    qt = sr.quarter_table(q, ev, "IN")
    events = sr.build_events(panel, qt, p, None, movers.results_dates(ev))
    return sr.study(panel, events, qt, "IN", p), qt


# ----------------------------------------------------------------------------- timing


def test_filing_sessions_pre_is_before_and_t0_after_the_filing_date():
    idx = pd.bdate_range("2026-10-12", periods=10)  # Mon 12 .. Fri 23 Oct
    pre, t0 = movers.filing_sessions(idx, ["2026-10-14", "2026-10-17"])  # Wed; Sat
    assert idx[pre[0]] == pd.Timestamp("2026-10-13") and idx[t0[0]] == pd.Timestamp("2026-10-15")
    assert idx[pre[1]] == pd.Timestamp("2026-10-16") and idx[t0[1]] == pd.Timestamp("2026-10-19")


def test_results_dates_merge_a_notice_with_its_filing():
    ev = pd.DataFrame([("A", pd.Timestamp("2026-10-20"), "results", "notice"),
                       ("A", pd.Timestamp("2026-10-21"), "results", "filing"),
                       ("A", pd.Timestamp("2026-10-20"), "dividend", "corporate_actions"),
                       ("A", pd.Timestamp("2027-01-20"), "results", "notice")],
                      columns=["symbol", "event_date", "kind", "source"])  # fmt: skip
    d = movers.results_dates(ev)
    assert list(d["filing_date"]) == [pd.Timestamp("2026-10-21"), pd.Timestamp("2027-01-20")]


# ----------------------------------------------------------------------------- the rule


def _q(rows):
    return pd.DataFrame(rows, columns=["symbol", "period_end", "consolidated", "revenue", "net_profit",
                                       "available_on", "source"])  # fmt: skip


def _ends(n=7):
    e = pd.Timestamp("2026-06-30")
    return [(e - pd.DateOffset(months=3 * k) + pd.offsets.MonthEnd(0)).date() for k in range(n)][
        ::-1
    ]


def test_rule_on_hand_made_quarters():
    ends = _ends()
    cases = {
        "GOOD": [100, 102, 98, 101, 100, 104, 150],  # +44% q/q, +53% y/y, steady before
        "LOSSBASE": [100, 102, -5, 101, 100, 104, 150],  # a loss in q-4: G3/G5 fail
        "TINY": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.8],  # +60% but below the size floor
        "DROPPED": [100, 102, 100, 70, 100, 104, 150],  # q-3 fell 30% q/q: G5 fails
        "SEASONAL": [100, 102, 140, 101, 100, 104, 150],  # y/y only +7%: G2 fails
        "TURN": [100, 102, 98, 101, 100, -20, 150],  # loss last quarter -> turnaround
    }
    rows = []
    for sym, ps in cases.items():
        for e, pr in zip(ends, ps, strict=True):
            rows.append((sym, e, True, pr * 1e7 * 10, pr * 1e7, e + dt.timedelta(days=40), "x"))
    qt = sr.quarter_table(_q(rows), None, "IN")
    p = sr.SParams().resolved("IN")
    s = sr.screen(qt.loc[qt["period_end"] == pd.Timestamp(ends[-1])], p).set_index("symbol")
    assert s.loc["GOOD", "good"] and s.loc["GOOD", "date_real"]
    assert s.loc["GOOD", "qoq"] == pytest.approx(150 / 104 - 1) and s.loc[
        "GOOD", "yoy"
    ] == pytest.approx(150 / 98 - 1)
    assert not s.loc["LOSSBASE", "good"] and not s.loc["LOSSBASE", "g3"]
    assert not s.loc["TINY", "good"] and not s.loc["TINY", "g4"]
    assert not s.loc["DROPPED", "good"] and not s.loc["DROPPED", "g5"]
    assert not s.loc["SEASONAL", "good"] and not s.loc["SEASONAL", "g2"]
    assert not s.loc["TURN", "good"] and s.loc["TURN", "turnaround"]
    assert s.loc["GOOD", "q1"]  # revenue moved with profit


def test_consolidated_first_and_estimated_dates_left_out():
    ends = _ends()
    rows = []
    for e, pr in zip(ends, [100, 102, 98, 101, 100, 104, 150], strict=True):
        rows.append(("A", e, True, 1e10, pr * 1e7, e + dt.timedelta(days=40), "x"))
        rows.append(
            ("A", e, False, 1e10, 50 * 1e7, e + dt.timedelta(days=40), "x")
        )  # standalone flat
    # B: the stored date is the SEBI deadline (an estimate) and no results date is known
    for e, pr in zip(ends, [100, 102, 98, 101, 100, 104, 150], strict=True):
        dl = e + dt.timedelta(days=60 if e.month == 3 else 45)
        rows.append(("B", e, True, 1e10, pr * 1e7, dl, "x"))
    qt = sr.quarter_table(_q(rows), None, "IN")
    last = qt.loc[qt["period_end"] == pd.Timestamp(ends[-1])].set_index("symbol")
    assert last.loc["A", "basis"] == "consolidated" and last.loc["A", "qoq"] > 0.4
    assert not last.loc["B", "date_real"] and last.loc["B", "date_source"].startswith("estimated")
    # a board-meeting notice gives B a real date
    ev = pd.DataFrame([("B", pd.Timestamp(ends[-1]) + pd.Timedelta(days=33), "results", "notice")],
                      columns=["symbol", "event_date", "kind", "source"])  # fmt: skip
    qt2 = sr.quarter_table(_q(rows), ev, "IN").set_index(["symbol", "period_end"])
    b = qt2.loc[("B", pd.Timestamp(ends[-1]))]
    assert b["date_real"] and b["filing_date"] == pd.Timestamp(ends[-1]) + pd.Timedelta(days=33)


def test_dilution_flag_needs_no_completion_after_it():
    ev = pd.DataFrame(
        {"symbol": ["A", "B", "C"], "filing_date": pd.to_datetime(["2026-10-21"] * 3)}
    )
    news = pd.DataFrame([
        ("A", "2026-08-11 10:00", "Board approves raising Rs 1,000 cr through QIP"),
        ("B", "2026-08-11 10:00", "Board approves raising funds through QIP"),
        ("B", "2026-09-02 10:00", "Allotment of equity shares under QIP; closure of issue"),
        ("C", "2025-12-01 10:00", "Preferential issue approved"),  # older than 180 days
    ], columns=["symbol", "published_at", "text"])  # fmt: skip
    f = sr.dilution_flags(ev, news)
    assert list(f) == [True, False, False]


# ----------------------------------------------------------------------------- the studies


@pytest.fixture(scope="module")
def planted():
    return _strong(*market(good_drift=0.012))


def test_planted_post_results_drift_is_found(planted):
    r, qt = planted
    assert r["ok"], r.get("reason")
    good, allr = r["sets"]["good"], r["sets"]["all"]
    assert good["check"]["n"] >= rs.MIN_EVENTS
    assert good["check"]["verdict"] == "above", good["check"]
    assert good["all"]["hit_target"] > allr["all"]["hit_target"] + 0.15
    assert good["all"]["avg"] > allr["all"]["avg"]
    assert r["coverage"]["stocks"] == 80 and r["funnel"][0]["n"] == len(qt)
    assert r["grid"]["cells"] and len(r["grid"]["cells"]) == 3 * 3 * 4 * 3
    assert {b["group"] for b in r["breakdowns"]["confirmed"]} >= {"confirmed (≥0% on ≥1.5× vol)"}
    text = sr.text_report(r)
    assert "Good results" in text and "Funnel" in text


def test_no_edge_without_the_drift():
    r, _ = _strong(*market(seed=9))
    assert r["ok"]
    assert r["sets"]["good"]["check"]["verdict"] in ("inside", "too_few"), r["sets"]["good"][
        "check"
    ]


def test_entries_differ_and_confirmation_trades_fewer(planted):
    px, q, ev = market(good_drift=0.012)
    out = {}
    for entry in sr.ENTRIES:
        r, _ = _strong(px, q, ev, sr.SParams(entry=entry))
        out[entry] = r["sets"]["good"]["all"]
    assert out["confirm"]["n"] <= out["close_t0"]["n"]
    assert out["open_t1"]["avg"] != out["close_t0"]["avg"]


def test_results_study_finds_a_planted_runup():
    px, q, ev = market(runup=0.006, seed=5)
    panel = rs.Panel(px)
    events = rs.event_table(panel, movers.results_dates(ev), None, sr.quarter_table(q, ev, "IN"))
    r = rs.study(panel, events, "IN")
    assert r["ok"], r.get("reason")
    assert r["runup"]["runup10"]["check"]["verdict"] == "above"
    assert r["runup"]["runup10"]["all"]["avg"] > 0.04
    assert "Run-up" in rs.text_report(r)
    # the reaction itself has nothing planted: inside (or close to) the band
    assert r["react"]["check"]["verdict"] in ("inside", "too_few", "below")


def test_results_study_noise_is_quiet():
    px, _q, ev = market(seed=13)
    panel = rs.Panel(px)
    r = rs.study(panel, rs.event_table(panel, movers.results_dates(ev)), "IN")
    verdicts = [r["runup"][k]["check"]["verdict"] for k in r["runup"]]
    verdicts += [x["check"]["verdict"] for b in r["after"].values() for x in b["drifts"].values()]
    assert sum(v == "above" for v in verdicts) <= 1, verdicts


def test_reaction_uses_only_sessions_after_the_filing():
    px, _q, ev = market(n=30, days=700, seed=2)
    panel = rs.Panel(px)
    t = rs.event_table(panel, movers.results_dates(ev))
    row = t.iloc[len(t) // 2]
    assert row["pre_date"] < row["filing_date"] < row["t0_date"]
    k = row["col"]
    assert row["react"] == pytest.approx(panel.C[row["t0"], k] / panel.C[row["pre"], k] - 1)


# ----------------------------------------------------------------------------- Movers rules


def test_new_movers_rules_and_exit_before_results():
    px, _q, ev = market(n=60, days=760, seed=6, bad_share=0.3)
    r = movers.study(px, "IN", events=ev)
    rules = {x["rule"]: x for x in r["rules"]}
    for k in ("results_runup", "post_results_weak"):
        assert not rules[k].get("unavailable"), k
    assert rules["post_results_weak"]["avoid"] and r["best"] != "post_results_weak"
    assert {"results_ahead", "results_react", "results_since"} <= set(r["features"])
    r2 = movers.study(px, "IN", movers.Params(exit_before_event=True), events=ev)
    rr = {x["rule"]: x for x in r2["rules"]}["results_runup"]
    # before results the holding period always contains the filing: sold at the close before it
    assert rr["fit"]["avg_held"] < rules["results_runup"]["fit"]["avg_held"]
    assert rr["fit"]["avg_held"] <= 10


def test_capped_outcome_sells_at_the_cap():
    paths = np.array([[0.01, 0.02, 0.00], [0.03, 0.20, -0.02], [0.05, 0.30, -0.10]])
    ret, held = movers.trade_outcome_capped(paths, 0.10, 0.05, np.array([2, 3, 0]))
    np.testing.assert_allclose(ret, [0.03, 0.20, 0.0])
    assert list(held) == [2, 2, 0]


# ----------------------------------------------------------------------------- Recommended pool


def test_strong_results_go_into_the_recommended_pool(conn):
    from synthetic import populate

    from jineeei.research import paper, pool

    populate(conn, n_in=40, n_us=10)
    last = conn.execute("SELECT max(trade_date) FROM ohlcv_daily").fetchone()[0]  # Fri 16 Oct 2026
    sym = conn.execute(
        "SELECT symbol FROM v_universe_latest WHERE universe = 'IN_LIQ' ORDER BY rank LIMIT 1"
    ).fetchone()[0]
    filed = last - dt.timedelta(days=3)
    rows = []
    for k, pr in enumerate([150, 104, 100, 101, 98, 102, 100]):  # newest first
        e = (
            pd.Timestamp("2026-09-30") - pd.DateOffset(months=3 * k) + pd.offsets.MonthEnd(0)
        ).date()
        f = filed if k == 0 else e + dt.timedelta(days=40)
        rows.append(("IN", sym, e, True, pr * 1e8, pr * 1e7, f, "test"))
        rows.append(("IN", "IN039", e, True, 1e9, 1e8, f, "test"))  # flat: never qualifies
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO quarterly_results (market, symbol, period_end, consolidated, revenue, "
                        "net_profit, available_on, source) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)", rows)  # fmt: skip
    conn.commit()
    paper.float_numeric(conn)
    cur_ = sr.current(conn, "IN")
    assert [x["symbol"] for x in cur_] == [sym]
    assert cur_[0]["qoq"] == pytest.approx(150 / 104 - 1)
    r = pool.refresh(conn, "IN")
    assert r["added"]["results"] == 1
    got = conn.execute(
        "SELECT symbol, source, detail, note FROM recommended_pool WHERE source = 'results'"
    ).fetchall()
    assert got[0][0] == sym and "q/q" in got[0][3]
    assert any(
        e["symbol"] == sym and "results" in e["sources"] for e in pool.active(conn, "IN", last)
    )
    assert pool.refresh(conn, "IN")["added"]["results"] == 0  # the same signal is never added twice


def test_api_results_strong_and_pool_button(conn, monkeypatch):
    from fastapi.testclient import TestClient
    from synthetic import populate, populate_fundamentals

    from jineeei.web import services
    from jineeei.web.server import create_app

    populate(conn, n_in=40, n_us=20)
    populate_fundamentals(conn)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    services.CACHE.clear()
    c = TestClient(create_app())
    from studyhelp import store

    store(conn, "results", "IN", years=3)
    store(conn, "strong-results", "IN", years=3, growth=0.2, entry="open_t1")
    store(conn, "movers", "IN", years=3, exit_before=True)
    r = c.get("/api/research/results/IN?years=3")
    assert r.status_code in (200, 404, 409), r.text
    if r.status_code == 200:
        d = r.json()
        assert d["ok"] and set(d["after"]) == {"gain", "weak", "drop", "middle", "all"}
    r = c.get("/api/research/strong-results/IN?years=3&growth=0.2&entry=open_t1")
    assert r.status_code == 200, r.text
    d = r.json()
    assert "coverage" in d and "current" in d and d["coverage"]["stocks"] > 0
    assert c.get("/api/research/strong-results/IN?entry=bogus").status_code == 422
    r = c.post("/api/pool/IN/strong-results", headers={"X-Jineeei-Action": "1"})
    assert r.status_code == 200 and "added" in r.json(), r.text
    r = c.get("/api/research/movers/IN?years=3&exit_before=true")
    assert r.status_code == 200, r.text
    assert r.json()["params"]["exit_before_event"] is True
    assert c.get("/api/pool/IN").json()["labels"]["results"] == "Strong results"


def test_stock_page_lists_results_release_dates(conn, monkeypatch):
    from fastapi.testclient import TestClient
    from synthetic import populate, populate_fundamentals

    from jineeei.web import services
    from jineeei.web.server import create_app

    populate(conn, n_in=20, n_us=10)
    populate_fundamentals(conn)
    sym = conn.execute(
        "SELECT symbol FROM v_universe_latest WHERE universe = 'IN_LIQ' ORDER BY rank LIMIT 1"
    ).fetchone()[0]
    conn.execute("INSERT INTO news_items (id, market, symbol, published_at, headline, url, source, kind) VALUES "
                 "('bm', 'IN', %s, '2026-10-14 10:00+00', 'Board Meeting Intimation for Financial Results on 22 October 2026', "
                 "'x', 'test', 'filing')", (sym,))  # fmt: skip
    conn.commit()
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    services.CACHE.clear()
    d = TestClient(create_app()).get(f"/api/stock/IN/{sym}").json()
    rd = d["results_dates"]
    assert len(rd["quarters"]) == 6  # synthetic: 6 quarters stored
    q0 = rd["quarters"][0]
    assert q0["period_end"] == "2026-06-30" and q0["released"] == "2026-08-09" and q0["real"]
    assert q0["react"] is not None
    assert rd["upcoming"] == {"date": "2026-10-22", "source": "notice"}


# ----------------------------------------------------------------------------- results-day direction


def _direction_events(n=900, seed=1, planted=True):
    """Synthetic results events. With `planted`, a big run-up before the report makes a negative T0 likely
    (sell the news); otherwise T0 is independent of everything known before."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n)
    run = rng.normal(0.02, 0.10, n)
    other = rng.normal(0, 1, n)
    react = rng.normal(0.0, 0.04, n) - (0.45 * run if planted else 0.0)
    return pd.DataFrame({
        "t0_date": dates, "react": react, "past_abs": rng.uniform(0.02, 0.06, n),
        "prerun20": run, "ma200_dist": rng.normal(0, 0.2, n), "last_react1": rng.normal(0, 0.04, n),
        "last_react2": rng.normal(0, 0.04, n), "past_react": rng.normal(0, 0.03, n),
        "mom12_1": other * 0.2, "size_rank": rng.uniform(0, 1, n),
    })  # fmt: skip


def test_cashflow_inputs_are_point_in_time_and_empty_without_quarters():
    q = lambda e, a, ocf, capex: {"symbol": "A", "period_end": pd.Timestamp(e), "available_on": pd.Timestamp(a),
                                  "ocf": ocf, "capex": capex, "fcf": ocf - capex}
    cash = pd.DataFrame([q("2025-03-31", "2025-05-01", 100, 40), q("2025-06-30", "2025-08-01", 120, 50),
                         q("2025-09-30", "2025-11-01", 90, 60), q("2025-12-31", "2026-02-01", 110, 80),
                         q("2026-03-31", "2026-05-01", 100, 100)])  # fmt: skip
    f = rs._cashflow_lookup(cash)
    # before the 2026-05-01 filing only four quarters are public: latest 110-80=30 vs 90-60=30 -> flat
    t, c = f("A", pd.Timestamp("2026-04-30"))
    assert t == 0 and np.isnan(c)  # no quarter a year before the latest (2025-12-31 has none): not guessed
    # after it: FCF falls 30 -> 0 (-2.0 over the average size of 15 would clip to -2); capex 100 vs 40 a year ago (+1.5), ocf 100 vs 100 (0)
    t, c = f("A", pd.Timestamp("2026-05-02"))
    assert abs(t - (-2.0)) < 1e-9 and abs(c - 1.5) < 1e-9, (t, c)
    assert np.isnan(f("B", pd.Timestamp("2026-05-02"))).all()
    assert np.isnan(rs._cashflow_lookup(None)("A", pd.Timestamp("2026-05-02"))).all()


def test_direction_finds_a_planted_sell_the_news_effect_and_is_quiet_in_noise():
    ev = _direction_events()
    fit = (np.arange(len(ev)) < int(len(ev) * 0.6))
    d = rs.direction(ev, fit)
    runup = next(i for i in d["inputs"] if i["feature"] == "prerun20")
    assert runup["gap_neg_check"] > 0.2 and runup["verdict"] == "above", runup
    assert d["models"]["neg"]["verdict"] == "above" and d["models"]["neg"]["auc"] > 0.6
    assert d["models"]["neg"]["drivers"][0]["feature"] == "prerun20"
    # the cash-flow inputs are not stored yet: said so, not guessed
    assert set(d["pending_inputs"]) == {"fcf_trend", "capex_vs_ocf"}
    assert next(i for i in d["inputs"] if i["feature"] == "fcf_trend")["missing"]

    quiet = rs.direction(_direction_events(seed=5, planted=False), fit)
    for i in quiet["inputs"]:
        assert i.get("verdict") != "above", i["feature"]
    assert quiet["models"]["neg"]["verdict"] in ("inside", "below")
    assert 0.4 < quiet["base"]["all"]["share_neg"] < 0.6


def test_direction_gives_no_verdict_with_too_few_events():
    ev = _direction_events(n=120)
    fit = (np.arange(len(ev)) < 72)
    d = rs.direction(ev, fit)
    assert all(m["verdict"] == "too_few" for m in d["models"].values())
    assert all(i.get("verdict", "too_few") == "too_few" for i in d["inputs"])


def test_direction_inputs_use_only_earlier_results_and_flow_through_the_study():
    px, q, ev = market(n=60, days=1000, seed=7, bad_share=0.2)
    panel = rs.Panel(px)
    events = rs.event_table(panel, movers.results_dates(ev), None, sr.quarter_table(q, ev, "IN"))
    # each event sees only the reactions of the filings before it: the first has none, later ones the earlier values
    e = events.sort_values("filing_date")
    g = e.groupby("symbol")
    assert e.loc[g.head(1).index, ["last_react1", "past_abs"]].isna().all().all()
    prev = g["react"].shift(1)
    ok = prev.notna() & e["last_react1"].notna()
    assert ok.sum() > 100
    prev_ex = g["react_ex"].shift(1)
    np.testing.assert_allclose(e.loc[ok, "last_react1"], prev_ex[ok])
    np.testing.assert_allclose(e.loc[ok, "last_react2"].dropna(), g["react_ex"].shift(2)[ok].dropna())
    r = rs.study(panel, events, "IN")
    assert r["direction"]["base"]["all"]["n"] == r["events"]
    assert "Results-day direction" in rs.text_report(r)


# ----------------------------------------------------------------------------- Q2 / Q3 flags from the quarterly lines


def _qx(rows):
    """Like _q, with the earnings-quality columns: (symbol, end, profit, other_income, exceptional, interest_earned,
    interest_expended, advances, gnpa)."""
    out = []
    for sym, e, p, oi, ex, ie, ix, ad, gn in rows:
        out.append((sym, e, True, p * 1e8, p * 1e7, e + dt.timedelta(days=40), "x", oi, ex, ie, ix, ad, gn))
    cols = ["symbol", "period_end", "consolidated", "revenue", "net_profit", "available_on", "source", "other_income",
            "exceptional", "interest_earned", "interest_expended", "advances", "gnpa_pct"]  # fmt: skip
    return pd.DataFrame(out, columns=cols)


def test_q2_q3_flags_one_offs_and_a_jk_bank_like_core_income():
    ends = _ends()
    rows = []
    n = np.nan
    for e in ends[:-1]:  # six steady quarters for everyone
        rows += [("CLEAN", e, 100, 5e7, 0, n, n, n, n), ("ONEOFF", e, 100, 5e7, 0, n, n, n, n),
                 ("JKB", e, 100, 300, n, 2000, 1200, 100_000, 3.0)]  # fmt: skip
    last = ends[-1]
    # profit +50%: CLEAN's other income is flat; ONEOFF's other income explains it all
    rows += [("CLEAN", last, 150, 5e7, 0, n, n, n, n), ("ONEOFF", last, 150, 55e7, 0, n, n, n, n)]
    # JK Bank: profit up 50% on exceptional-looking income; net interest income +3% against loans +25%, NPAs up 1 point
    rows += [("JKB", last, 150, 900, n, 2100, 1250, 125_000, 4.0)]
    qt = sr.quarter_table(_qx(rows), None, "IN")
    cur = qt.loc[qt["period_end"] == pd.Timestamp(last)].set_index("symbol")
    oneoff, bank, lines = sr.quality_flags(cur.reset_index())
    f = pd.DataFrame({"oneoff": oneoff.to_numpy(), "bank": bank.to_numpy(), "lines": lines.to_numpy()},
                     index=cur.index)  # fmt: skip
    assert not f.loc["CLEAN", "oneoff"] and not f.loc["CLEAN", "bank"]
    assert f.loc["ONEOFF", "oneoff"] and not f.loc["ONEOFF", "lines"]
    assert f.loc["JKB", "bank"] and f.loc["JKB", "lines"] and not f.loc["JKB", "oneoff"]  # a bank is judged by Q3, not Q2


def test_filings_without_the_new_lines_raise_no_flags():
    ends = _ends()
    rows = [("A", e, p, n, n, n, n, n, n) for n in [np.nan] for e, p in zip(ends, [100, 102, 98, 101, 100, 104, 150], strict=True)]
    qt = sr.quarter_table(_qx(rows), None, "IN")
    oneoff, bank, lines = sr.quality_flags(qt)
    assert not oneoff.any() and not bank.any() and not lines.any()
    qt2 = sr.quarter_table(_q([("A", e, True, 1e10, 1e9, e + dt.timedelta(days=40), "x") for e in ends]), None, "IN")
    assert not any(s.any() for s in sr.quality_flags(qt2))  # stored before the lines existed


def test_the_luck_band_survives_a_stock_that_stopped_trading_after_the_entry():
    """One stock that stopped trading gave the pool a NaN, every draw became NaN and the page showed the band as "— … —"."""
    from types import SimpleNamespace

    n, k = 30, 6
    C = np.full((n, k), 100.0) * (1 + 0.001 * np.arange(n))[:, None]
    C[11:, 0] = np.nan  # stock 0 stopped trading right after the entry close (row 10): an all-NaN path of full length
    panel = SimpleNamespace(n=n, C=C, A=C.copy(), M=np.ones((n, k), bool))
    luck = sr.Luck(panel, sr.SParams(cost=0.004), "close_t")
    pool = luck.pool(10, 0.10, 0.05, 5)
    assert len(pool) >= 1 and np.isfinite(pool).all()
    band = luck.band(np.array([10, 12]), 0.10, 0.05, 5, np.random.default_rng(1), reps=50)
    assert band is not None and all(np.isfinite(band)) and band[0] <= band[1] <= band[2]
