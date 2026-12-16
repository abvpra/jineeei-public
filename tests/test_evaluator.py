"""Stock Evaluator: each check on synthetic prices, the four cases from the spec (J&K Bank, eMudhra,
Steel Strips Wheels, Timex), the verdict and mark, missing data, immutable storage, the API."""

import numpy as np
import pandas as pd

from jineeei.research import evaluator as ev

CFG = ev.load_config()
AS_OF = pd.Timestamp("2026-10-23")  # a Friday


def mk(closes, vols=None, *, market="IN", filings=None, quarters=None, news=None, holding=None, actions=None,
       feat=None, pool=None, run=None, hold=20, high=None, low=None):  # fmt: skip
    """A Ctx on a made-up price path ending on AS_OF."""
    n = len(closes)
    idx = pd.bdate_range(end=AS_OF, periods=n)
    c = np.asarray(closes, float)
    vols = np.full(n, 1e6) if vols is None else np.asarray(vols, float)
    px = pd.DataFrame({"open": c, "high": c * 1.001 if high is None else high, "low": c * 0.999 if low is None else low,
                       "close": c, "adj": c, "prev_close": np.r_[np.nan, c[:-1]], "volume": vols,
                       "turnover": c * vols}, index=idx)  # fmt: skip
    f = pd.DataFrame({"symbol": "X", "filing_date": pd.to_datetime(filings or []), "source": "filing"})
    q = quarters if quarters is not None else pd.DataFrame()
    nw = pd.DataFrame(news or [], columns=["symbol", "t", "headline", "summary", "url", "kind"])
    if len(nw):
        nw["t"] = pd.to_datetime(nw["t"])
    sh = holding if holding is not None else pd.DataFrame(columns=["symbol", "period_end", "promoter_pct"])
    ac = actions if actions is not None else pd.DataFrame(columns=["symbol", "ex_date", "kind", "subject"])
    feat = {"mk_valuation": None, "mk_momentum": None, "mk_news_neg": None, "marks_total": None} | (feat or {})
    return ev.Ctx(market, "X", AS_OF, hold, px, f, q, nw, sh, ac, feat, pool or {}, run or {}, CFG)


def steady(n=260, start=100.0, drift=0.0003):
    return start * np.cumprod(np.full(n, 1 + drift))


def news(days_ago, headline, summary="", url="https://x/y"):
    return ("X", AS_OF - pd.Timedelta(days=days_ago), headline, summary, url, "filing")


def by_id(res):
    return {c["id"]: c for c in res["checks"]}


# ----------------------------------------------------------------------------- the cases in the spec


def test_emudhra_is_red_with_news_shock_circuit_falling_knife_and_untested_rule():
    p = steady()
    p = np.r_[p[:-4], p[-5] * np.cumprod([0.86, 0.86, 0.88, 0.80])]  # -34% in 3 sessions, then a -20% lower circuit
    low = p * 0.999
    low[-1] = p[-1]  # closed at the lowest price: locked
    c = mk(p, low=low, news=[news(5, "Mozilla report: compromise of intermediate CA keys", "revocation risk")],
           pool={"sources": ["movers"], "entries": [{"source": "movers", "detail": "rebound"}], "chosen": True})  # fmt: skip
    r = ev.evaluate_ctx(c)
    k = by_id(r)
    assert r["verdict"] == "red" and r["mark"] <= 39
    assert k["C1"]["status"] == "red" and "hasn't recovered" in k["C1"]["evidence"]
    assert k["C2"]["status"] == "amber" and "lower circuit" in k["C2"]["evidence"]
    assert k["C3"]["status"] == "red"  # warning words, and together with the shock
    assert k["E1"]["status"] == "red"  # falling knife + news shock
    assert k["F1"]["status"] == "amber"  # an exit may not be possible
    assert k["A2"]["status"] == "amber"  # results date not announced, the SEBI deadline falls inside the hold
    assert k["G1"]["status"] == "red"  # the source rule tested below luck
    assert k["G3"]["status"] == "amber"  # the models chose it despite a fresh collapse


def test_jk_bank_falls_on_results_pending_qip_and_results_due():
    p = steady()
    p[-13:] = p[-14]  # flat after the results
    p[-13] = p[-14] * 0.87  # results day -13%
    p[-12:] = p[-14] * 0.87 * 0.84 * np.cumprod(np.full(12, 1.001))  # next day -16%
    vols = np.full(len(p), 1e6)
    vols[-13:-11] = 4e6
    c = mk(p, vols, filings=[AS_OF - pd.Timedelta(days=17), AS_OF + pd.Timedelta(days=12)],
           news=[news(100, "Board approves raising Rs 1,000 crore through QIP", "qualified institutions placement")])  # fmt: skip
    r = ev.evaluate_ctx(c)
    k = by_id(r)
    assert k["B2"]["status"] == "red" and "×" in k["B2"]["evidence"]
    assert k["B1"]["status"] == "amber"
    assert k["A1"]["status"] == "amber" and "inside" in k["A1"]["evidence"]
    assert k["D1"]["status"] == "amber"
    assert r["verdict"] == "red"


def test_steel_strips_wheels_upper_circuit_blocks_entry_but_supports_show():
    p = steady()
    p[-1] = p[-2] * 1.20
    high = p * 1.001
    high[-1] = p[-1]  # closed at the high: upper circuit
    vols = np.full(len(p), 1e6)
    vols[-1] = 6e6
    q = pd.DataFrame([{"symbol": "X", "period_end": pd.Timestamp("2026-09-30"), "filing_date": AS_OF, "date_real": True,
                       "good": True, "q1": True, "qoq": 1.1, "yoy": 2.0, "rev_yoy": 0.4, "np_yoy": 2.0,
                       "P0": 3.0, "P1": 1.4, "P2": 1.2, "P3": 1.0}])  # fmt: skip
    c = mk(p, vols, high=high, filings=[AS_OF - pd.Timedelta(days=1)], quarters=q,
           pool={"sources": ["results", "nowcast"], "entries": []})  # fmt: skip
    r = ev.evaluate_ctx(c)
    k = by_id(r)
    assert k["F1"]["status"] == "red" and "upper circuit" in k["F1"]["evidence"]
    assert {"H1", "H2", "H3"} <= {i for i, x in k.items() if x["status"] == "support"}
    assert r["n_support"] >= 3 and r["verdict"] == "red"
    assert r["checks"][0]["status"] == "support"  # supports are listed first


def test_timex_results_in_hold_with_an_old_ofs_is_amber():
    p = steady(start=400)
    c = mk(p, filings=[AS_OF + pd.Timedelta(days=11)],
           news=[news(150, "Promoter offer for sale at Rs 275 per share opens", "OFS"),
                 news(145, "OFS completed; allotment to investors done", "")])  # fmt: skip
    r = ev.evaluate_ctx(c)
    k = by_id(r)
    assert k["A1"]["status"] == "amber"
    assert k["D1"]["status"] == "green"  # completed, nothing pending
    assert k["D2"]["status"] == "info" and "275" in k["D2"]["evidence"]
    assert r["verdict"] == "amber"


# ----------------------------------------------------------------------------- single checks


def test_results_after_the_hold_are_green_and_inside_are_amber():
    out = {}
    for days in (45, 10):
        out[days] = by_id(ev.evaluate_ctx(mk(steady(), filings=[AS_OF + pd.Timedelta(days=days)])))["A1"]["status"]
    assert out == {45: "green", 10: "amber"}


def test_missing_data_is_unknown_never_green():
    r = ev.evaluate_ctx(mk(steady(20)))  # 20 sessions of prices, nothing else
    k = by_id(r)
    for cid in ("B1", "B4", "B7", "C3", "C4", "D1", "E1", "E2"):
        assert k[cid]["status"] == "unknown", cid
    assert r["n_unknown"] >= 8 and r["mark"] < CFG["mark"]["start"]


def test_profit_without_sales_and_losses():
    q = pd.DataFrame([{"symbol": "X", "period_end": pd.Timestamp("2026-09-30"), "filing_date": AS_OF - pd.Timedelta(days=5),
                       "date_real": True, "good": False, "q1": False, "qoq": 0.3, "yoy": 0.4, "rev_yoy": 0.01, "np_yoy": 0.4,
                       "P0": 5.0, "P1": 4.0, "P2": 3.0, "P3": 2.0}])  # fmt: skip
    assert by_id(ev.evaluate_ctx(mk(steady(), quarters=q)))["B4"]["status"] == "amber"
    q2 = q.assign(P0=-1.0, P1=-2.0, P2=-1.0, P3=-1.0, np_yoy=np.nan)
    k = by_id(ev.evaluate_ctx(mk(steady(), quarters=q2)))
    assert k["B7"]["status"] == "info" and k["B4"]["status"] == "unknown"


def test_promoter_selling_and_buying():
    sh = lambda a, b: pd.DataFrame({"symbol": "X", "period_end": pd.to_datetime(["2026-03-31", "2026-06-30"]), "promoter_pct": [a, b]})
    assert by_id(ev.evaluate_ctx(mk(steady(), holding=sh(52.0, 50.5), news=[news(300, "x")])))["D3"]["status"] == "amber"
    k = by_id(ev.evaluate_ctx(mk(steady(), holding=sh(50.0, 51.0), news=[news(300, "x")])))
    assert k["D4"]["status"] == "support" and k["D3"]["status"] == "green"


def test_circuit_detection_needs_a_band_move_closed_at_the_extreme():
    p = steady(60)
    p[-1] = p[-2] * 1.10
    hi = p * 1.001
    hi[-1] = p[-1]
    assert ev.circuit(mk(p, high=hi), 59) == "upper"
    assert ev.circuit(mk(p), 59) is None  # same move but not at the day's high
    q = steady(60)
    q[-1] = q[-2] * 1.07  # +7% is not a band
    hq = q * 1.001
    hq[-1] = q[-1]
    assert ev.circuit(mk(q, high=hq), 59) is None
    assert ev.circuit(mk(p, high=hi, market="US"), 59) is None  # no bands in the US


def test_liquidity_and_overextension():
    thin = mk(steady(), np.full(260, 1000.0))  # ~Rs 1 lakh a day
    assert by_id(ev.evaluate_ctx(thin))["F2"]["status"] == "amber"
    run = 100 * np.cumprod(np.full(260, 1.006))  # ~4.7x in a year
    k = by_id(ev.evaluate_ctx(mk(run)))
    assert k["E3"]["status"] == "amber"


def test_momentum_leader_and_cheap_with_rising_trend_are_supports():
    p = steady(drift=0.001)
    k = by_id(ev.evaluate_ctx(mk(p, feat={"mk_momentum": 95.0, "mk_valuation": 80.0})))
    assert k["H4"]["status"] == "support" and k["H6"]["status"] == "support"
    weak = by_id(ev.evaluate_ctx(mk(steady(drift=-0.001), feat={"mk_momentum": 10.0, "mk_valuation": 85.0})))
    assert weak["E2"]["status"] == "amber"


# ----------------------------------------------------------------------------- verdict and mark


def test_mark_formula_and_caps():
    cs = lambda **n: [{"status": s} for s, k in n.items() for _ in range(k)]
    v = ev.verdict(cs(support=3), CFG)
    assert v["verdict"] == "green" and v["mark"] == 70 + 18
    v = ev.verdict(cs(support=5, amber=1), CFG)  # 70 + 30 - 12 = 88, capped at 79 by the caution
    assert v["verdict"] == "amber" and v["mark"] == 79
    v = ev.verdict(cs(support=6, red=1), CFG)  # capped at 39 by the red
    assert v["verdict"] == "red" and v["mark"] == 39
    v = ev.verdict(cs(amber=8, red=3), CFG)
    assert v["mark"] == 0  # never below zero
    v = ev.verdict(cs(unknown=9), CFG)
    assert v["mark"] == 70 - 2 * 5  # the unknown penalty is capped
    assert "Amber · 2 cautions · 1 support" == ev.summary_line({"verdict": "amber", "n_red": 0, "n_amber": 2, "n_support": 1, "n_unknown": 0})


def test_one_price_crash_is_counted_once_in_the_mark_but_every_check_still_shows():
    """KMEW / EBGNG / DELL showed 0: C1 red + E1 (made red by C1) + C2 amber + G3 amber is one crash, 70 - 30 - 30 - 12 clipped to 0."""
    crash = [{"id": "C1", "status": "red"}, {"id": "E1", "status": "red"}, {"id": "C2", "status": "amber"}, {"id": "G3", "status": "amber"}]
    v = ev.verdict(crash, CFG)
    assert v["n_red"] == 2 and v["n_amber"] == 2 and v["verdict"] == "red"  # the check counts stay honest
    assert v["mark"] == 39 == min(70 - 30, CFG["mark"]["red_cap"])  # one red in the mark, then the red cap
    assert ev.mark_counts(crash, CFG) == {"red": 1, "amber": 0, "support": 0, "unknown": 0}
    other = crash + [{"id": "B2", "status": "red"}, {"id": "D1", "status": "amber"}, {"id": "F2", "status": "amber"}]  # independent problems still add up
    assert ev.verdict(other, CFG)["mark"] == 0  # 70 - 30 - 30 - 12 - 12 = -14: a real 0, with reasons on the card
    amber_only = [{"id": "C2", "status": "amber"}, {"id": "G3", "status": "amber"}]
    assert ev.mark_counts(amber_only, CFG)["amber"] == 1


def test_a_stock_whose_checks_mostly_have_no_data_gets_no_mark_not_a_zero():
    unknown = [{"id": f"X{k}", "status": "unknown"} for k in range(7)] + [{"id": "A", "status": "green"}, {"id": "B", "status": "green"}]
    assert not ev.computable(unknown, CFG)
    assert ev.computable([{"status": "unknown"}] * 2 + [{"status": "green"}] * 4, CFG)
    c = mk(steady(30), market="US")
    r = ev.evaluate_ctx(c)
    assert r["verdict"] is not None and r["mark"] is not None  # an ordinary stock is still evaluated
    assert r["mark"] > 0
    orig = ev.computable
    try:
        ev.computable = lambda checks, cfg: False
        r = ev.evaluate_ctx(c)
    finally:
        ev.computable = orig
    assert r["verdict"] is None and r["mark"] is None and "Not computed" in r["text"]


# ----------------------------------------------------------------------------- database and API


def _seed(conn):
    from synthetic import populate

    from jineeei.research import paper, pool

    populate(conn, n_in=40, n_us=10)
    paper.float_numeric(conn)
    sym = conn.execute("SELECT symbol FROM v_universe_latest WHERE universe = 'IN_LIQ' ORDER BY rank LIMIT 1").fetchone()[0]
    pool.add_manual(conn, "IN", sym, "test")
    return sym


def test_evaluations_are_stored_and_never_changed(conn):
    sym = _seed(conn)
    a = ev.run_pool(conn, "IN")
    assert a["ok"] and a["stocks"] == 1 and a["results"][0]["symbol"] == sym
    first = conn.execute("SELECT id, mark, checks FROM evaluations ORDER BY id").fetchall()
    b = ev.run_pool(conn, "IN")
    rows = conn.execute("SELECT id, mark, checks FROM evaluations ORDER BY id").fetchall()
    assert b["ok"] and len(rows) == 2 and rows[0] == first[0]  # a re-run adds a row; the first is untouched
    latest = ev.latest(conn, "IN", [sym])[sym]
    assert latest["verdict"] in ("red", "amber", "green") and 0 <= latest["mark"] <= 100
    card = ev.card(conn, "IN", sym)
    assert card["checks"] and card["context"] == "pool" and len(card["history"]) == 2 and card["version"] == CFG["version"]
    assert ev.card(conn, "IN", "NOPE") is None


def test_evaluation_uses_only_data_up_to_the_day():
    # the check module never looks past as_of: prices are cut in the query, and results dates after as_of are 'next'
    c = mk(steady(), filings=[AS_OF + pd.Timedelta(days=3)])
    assert ev.reactions(c) == []  # a future filing has no reaction yet


def test_pool_empty_and_unknown_symbol(conn):
    from synthetic import populate

    populate(conn, n_in=10, n_us=5)
    r = ev.run_pool(conn, "IN")
    assert not r["ok"] and "pool is empty" in r["reason"]
    rows = ev.evaluate(conn, "IN", ["NOSUCH"])
    assert rows[0]["verdict"] is None and "No prices" in rows[0]["text"]


def test_api_evaluate_button_card_and_pool_marks(conn, monkeypatch):
    from fastapi.testclient import TestClient

    from jineeei.web import services
    from jineeei.web.server import create_app

    sym = _seed(conn)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    services.CACHE.clear()
    c = TestClient(create_app())
    h = {"X-Jineeei-Action": "1"}
    assert c.get(f"/api/evaluate/IN/{sym}").status_code == 404  # not evaluated yet
    assert c.post("/api/evaluate/IN").status_code == 403  # writes need the action header
    r = c.post("/api/evaluate/IN?hold=20", headers=h)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["stocks"] == 1 and set(d["verdicts"]) == {"red", "amber", "green"} and "rows" not in d
    pv = c.get("/api/pool/IN").json()
    row = next(x for x in pv["pool"] if x["symbol"] == sym)
    assert row["evaluation"]["verdict"] in ("red", "amber", "green") and pv["evaluated_at"]
    card = c.get(f"/api/evaluate/IN/{sym}").json()
    assert card["symbol"] == sym and card["checks"] and card["groups"]["A"] == "Event risk"
    other = conn.execute("SELECT symbol FROM instruments WHERE market = 'IN' AND symbol <> %s LIMIT 1", (sym,)).fetchone()[0]
    r = c.post(f"/api/evaluate/IN/{other}?hold=40", headers=h)  # any stock, not only the pool
    assert r.status_code == 200 and r.json()["hold"] == 40
    assert c.post("/api/evaluate/IN/NOSUCH", headers=h).status_code == 404
    assert c.post("/api/evaluate/IN?hold=1", headers=h).status_code == 422


# ----------------------------------------------------------------------------- earnings quality, bank metrics, cash burn

Q_COLS = ["symbol", "period_end", "consolidated", "net_profit", "other_income", "exceptional", "interest_earned",
          "interest_expended", "advances", "gnpa_pct"]  # fmt: skip


def with_quality(c, rows):
    c.quality = pd.DataFrame(rows, columns=Q_COLS)
    return c


def _kw(**k):
    return k


def qrow(end, **kw):
    base = _kw(symbol="X", period_end=pd.Timestamp(end), consolidated=True, net_profit=None, other_income=None,
                exceptional=None, interest_earned=None, interest_expended=None, advances=None, gnpa_pct=None)  # fmt: skip
    return base | kw


def test_profit_lifted_by_other_income_is_amber_and_clean_profit_is_green():
    p = steady()
    lifted = with_quality(mk(p), [qrow("2025-09-30", net_profit=100.0, other_income=10.0),
                                  qrow("2026-09-30", net_profit=160.0, other_income=70.0)])  # fmt: skip
    k = by_id(ev.evaluate_ctx(lifted))
    assert k["B5"]["status"] == "amber" and "other income" in k["B5"]["evidence"]
    clean = with_quality(mk(p), [qrow("2025-09-30", net_profit=100.0, other_income=10.0),
                                 qrow("2026-09-30", net_profit=140.0, other_income=12.0)])  # fmt: skip
    assert by_id(ev.evaluate_ctx(clean))["B5"]["status"] == "green"


def test_no_quality_rows_gives_no_quality_checks():
    k = by_id(ev.evaluate_ctx(mk(steady())))
    assert not {"B5", "B6", "B8"} & set(k)


def test_jk_bank_core_income_lags_loans_and_npas_rise():
    p = steady()
    c = with_quality(mk(p), [
        qrow("2025-09-30", net_profit=100.0, other_income=300.0, interest_earned=2000.0, interest_expended=1200.0,
             advances=100_000.0, gnpa_pct=3.0),
        qrow("2026-09-30", net_profit=110.0, other_income=900.0, interest_earned=2100.0, interest_expended=1250.0,
             advances=125_000.0, gnpa_pct=4.0)])  # fmt: skip
    k = by_id(ev.evaluate_ctx(c))
    assert k["B6"]["status"] == "amber"
    assert "under half" in k["B6"]["evidence"] and "gross NPAs rose" in k["B6"]["evidence"]
    assert "B5" not in k  # a bank's other income is judged by B6, not B5


def test_healthy_bank_is_green():
    c = with_quality(mk(steady()), [
        qrow("2025-09-30", other_income=200.0, interest_earned=2000.0, interest_expended=1000.0, advances=100_000.0, gnpa_pct=2.0),
        qrow("2026-09-30", other_income=220.0, interest_earned=2300.0, interest_expended=1150.0, advances=115_000.0, gnpa_pct=1.8)])  # fmt: skip
    assert by_id(ev.evaluate_ctx(c))["B6"]["status"] == "green"


def cash_rows(vals):
    ends = pd.date_range("2025-03-31", periods=len(vals), freq="QE")
    return pd.DataFrame([{"symbol": "X", "period_end": e, "ocf": o, "capex": cx, "fcf": o - cx}
                         for e, (o, cx) in zip(ends, vals, strict=True)])  # fmt: skip


def test_cash_burn_googl_like_capex_outrunning_cash_is_amber_and_lists_quarters():
    c = mk(steady(), market="US")
    # operating cash flat, capex doubling and more; free cash flow turns negative and keeps falling
    c.cash = cash_rows([(20e9, 12e9), (21e9, 13e9), (21e9, 15e9), (22e9, 18e9), (22e9, 25e9), (23e9, 30e9)])
    r = by_id(ev.evaluate_ctx(c))["B8"]
    assert r["status"] == "amber" and "negative and fell" in r["evidence"] and "capex" in r["evidence"]


def test_cash_burn_capex_growth_alone_and_improving_and_positive():
    c = mk(steady(), market="US")
    c.cash = cash_rows([(20e9, 5e9), (20e9, 5e9), (20e9, 5e9), (20e9, 5e9), (21e9, 12e9), (21e9, 13e9)])
    assert by_id(ev.evaluate_ctx(c))["B8"]["status"] == "amber"  # capex more than 2× as fast as operating cash
    c.cash = cash_rows([(10e9, 15e9), (10e9, 14e9)])
    assert by_id(ev.evaluate_ctx(c))["B8"]["status"] == "info"  # negative, but improving
    c.cash = cash_rows([(10e9, 4e9), (11e9, 4e9)])
    assert by_id(ev.evaluate_ctx(c))["B8"]["status"] == "green"
    c.cash = cash_rows([(10e9, 4e9)])
    assert "B8" not in by_id(ev.evaluate_ctx(c))  # one quarter says nothing


def test_info_check_does_not_move_the_mark():
    c = mk(steady(), market="US")
    base = ev.evaluate_ctx(c)["mark"]
    c.cash = cash_rows([(10e9, 15e9), (10e9, 14e9)])
    assert ev.evaluate_ctx(c)["mark"] == base


# ----------------------------------------------------------------------------- new listings: G4, A4, H7


def listing_ctx(n, listed=True, lockups=None, hit=False, kind="ipo"):
    c = mk(steady(n))
    if listed:
        c.listing = {"listed_on": c.px.index[0].date(), "kind": kind}
    if lockups is not None:
        c.lockups = pd.DataFrame(lockups, columns=["symbol", "unlock_date", "kind", "share_pct", "estimated"])
    c.listing_hit = hit
    return c


def test_g4_new_listing_is_info_and_amber_under_20_sessions():
    k = by_id(ev.evaluate_ctx(listing_ctx(78)))
    assert k["G4"]["status"] == "info" and "78 sessions ago" in k["G4"]["evidence"] and "12-1 momentum" in k["G4"]["evidence"]
    assert by_id(ev.evaluate_ctx(listing_ctx(12)))["G4"]["status"] == "amber"
    assert "G4" not in by_id(ev.evaluate_ctx(listing_ctx(300)))  # a year of history: no flag
    # no listing date stored: a stock whose whole life fits in the loaded window is still seen as young
    assert by_id(ev.evaluate_ctx(listing_ctx(60, listed=False)))["G4"]["value"] == 60


def test_a4_lockup_expiry_inside_the_hold_is_amber_with_the_date_and_estimate_flag():
    inside = [("X", (AS_OF + pd.Timedelta(days=12)).date(), "us_180", None, True)]
    k = by_id(ev.evaluate_ctx(listing_ctx(120, lockups=inside)))
    assert k["A4"]["status"] == "amber" and "estimate" in k["A4"]["evidence"] and "180 days" in k["A4"]["evidence"]
    far = [("X", (AS_OF + pd.Timedelta(days=200)).date(), "us_180", None, True)]
    assert "A4" not in by_id(ev.evaluate_ctx(listing_ctx(120, lockups=far)))
    actual = [("X", (AS_OF + pd.Timedelta(days=5)).date(), "in_anchor_90", 12.0, False)]
    ka = by_id(ev.evaluate_ctx(listing_ctx(120, lockups=actual)))
    assert ka["A4"]["status"] == "amber" and "estimate" not in ka["A4"]["evidence"] and "anchor" in ka["A4"]["evidence"]


def test_h7_ipo_base_breakout_is_a_support():
    assert by_id(ev.evaluate_ctx(listing_ctx(120, hit=True)))["H7"]["status"] == "support"
    assert "H7" not in by_id(ev.evaluate_ctx(listing_ctx(120)))
