"""Theme radar: signals point in time with their reasons, ranking of members, and the history test on planted sector booms (no database except adopt / radar run)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jineeei.research import mybook as M
from jineeei.research import mybook_radar as RD

D = dt.date
SECTORS = ["Defence", "Electronics", "Pharma", "Banks", "Autos", "Textiles"]
BOOM = {"Defence": 8, "Electronics": 12}  # sector -> index of the first quarter with accelerating growth
FIZZLE = {"Textiles": 10}  # accelerating fundamentals but prices never follow


def quarter_rows(k0: int | None, n=24, start=None, rng=None):
    start = start or D(2021, 3, 31)
    g = np.full(n, 0.08)
    if k0 is not None:
        for j in range(4):
            if k0 + j < n:
                g[k0 + j] = 0.08 + 0.12 * (j + 1)
        g[k0 + 4 :] = 0.56
    rng = rng or np.random.default_rng(0)
    g = g + rng.normal(0, 0.01, n)
    rev = np.zeros(n)
    rev[:4] = 1000
    for k in range(4, n):
        rev[k] = rev[k - 4] * (1 + g[k])
    rows = []
    for k in range(n):
        m = start.month - 1 + 3 * k
        e = (D(start.year + m // 12, m % 12 + 1, 1) + dt.timedelta(days=31)).replace(day=1) - dt.timedelta(days=1)
        rows.append((e, True, rev[k], rev[k] * 0.1, e + dt.timedelta(days=45)))
    return rows


def bundle(T=900, seed=2, per=8, with_news=True, cfg=None, extra_q=None):
    cfg = cfg or M.load_config()
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=T)
    mk = rng.normal(0.0002, 0.007, T)
    cols, sector, qrows = [], {}, {}
    for si, sec in enumerate(SECTORS):
        for i in range(per):
            c = f"{sec[:3].upper()}{i}"
            cols.append(c)
            sector[c] = sec
            qrows[c] = quarter_rows(BOOM.get(sec, FIZZLE.get(sec)), rng=rng)
    # prices: boom sectors rise for 130 sessions starting 80 sessions after the first accelerating quarter became public
    r = mk[:, None] + rng.normal(0, 0.012, (T, len(cols)))
    pub = lambda k: int(dates.searchsorted(pd.Timestamp(quarter_rows(0)[k][4])))
    for sec, k0 in BOOM.items():
        t0 = pub(k0) + 80
        for c in cols:
            if sector[c] == sec:
                r[t0 : t0 + 130, cols.index(c)] += 0.0045
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=dates, columns=cols)
    idx = pd.Series(1000 * np.exp(np.cumsum(mk)), index=dates)
    turn = pd.DataFrame(1e8, index=dates, columns=cols)
    # institutions: boom and fizzle sectors gain 1 point a quarter for four quarters from k0; the rest stand still
    hold = []
    for c in cols:
        k0 = BOOM.get(sector[c], FIZZLE.get(sector[c]))
        for k, row in enumerate(quarter_rows(None)):
            gain = min(max(k - (k0 if k0 is not None else 99) + 1, 0), 4) * 1.0
            hold.append((c, pd.Timestamp(row[0]), pd.Timestamp(row[0]) + pd.Timedelta(days=21), 10 + gain, 8.0, 3.0))
    hold = pd.DataFrame(hold, columns=["symbol", "period_end", "filed_on", "fii_pct", "dii_pct", "mf_pct"])
    # news: a steady trickle for everyone; the words "defence ... budget" and "electronics ... pli" climb in boom sectors from k0
    rows = []
    for c in cols:
        for d in pd.date_range("2022-01-10", dates[-1], freq="30D"):
            rows.append((c, d, "quarterly results announced"))
    for sec, k0 in {**BOOM, **FIZZLE}.items():
        start = pd.Timestamp(quarter_rows(0)[k0][4])
        for c in [x for x in cols if sector[x] == sec]:
            for d in pd.date_range(start, dates[-1], freq="9D"):
                rows.append((c, d, f"{sec.lower()} budget allocation and PLI scheme boost orders"))
    news = RD.news_frame(rows) if with_news else RD.news_frame([])
    listed = {c: D(2015, 1, 1) for c in cols}
    b = RD.make_bundle(close, turn, idx, sector, {}, qrows if extra_q is None else extra_q, hold, pd.DataFrame(columns=["symbol", "avail", "yoy"]), news, listed, pd.DataFrame(columns=["symbol", "date"]), cfg, "IN",
                       extra_keywords={}, owner_members={})  # fmt: skip
    b["keywords"] = {}
    b["_qrows"] = qrows
    b["units"] = {k: v for k, v in b["units"].items() if v["kind"] == "sector"}
    return b


def test_a_boom_sector_scores_high_with_a_reason_for_every_known_signal_and_quiet_ones_do_not():
    cfg = M.load_config()
    B = bundle()
    t = int(B["dates"].searchsorted(pd.Timestamp(quarter_rows(0)[BOOM["Defence"] + 2][4]))) + 3
    res = {u["name"]: u for u in RD.scan(B, cfg, t)}
    d = res["Defence"]
    assert d["status"] == "emerging" and d["score"] >= cfg["radar"]["emerging_score"]
    ids = {s["id"]: s for s in d["signals"]}
    assert ids["accel"]["known"] and "speeding up" in ids["accel"]["text"] and ids["accel"]["value"] >= 0.7
    assert ids["inst"]["known"] and "FII + DII" in ids["inst"]["text"]
    assert ids["policy"]["known"] and ids["mentions"]["known"] and not ids["orders"]["known"]
    assert all(s["text"] for s in d["signals"])
    assert any("Earnings acceleration" in r for r in d["reasons"])
    assert res["Pharma"]["status"] in ("quiet", "unknown") and res["Pharma"]["score"] < 0.3
    # the score is the weighted mean of the known signals only
    W = cfg["radar"]["weights"]
    kn = [s for s in d["signals"] if s["known"]]
    assert d["score"] == pytest.approx(sum(W[s["id"]] * s["score"] for s in kn) / sum(W[s["id"]] for s in kn))


def test_unknown_signals_do_not_count_and_a_theme_without_acceleration_data_is_never_emerging():
    cfg = M.load_config()
    B = bundle(with_news=False)
    t = int(B["dates"].searchsorted(pd.Timestamp(quarter_rows(0)[BOOM["Defence"] + 2][4]))) + 3
    d = {u["name"]: u for u in RD.scan(B, cfg, t)}["Defence"]
    assert {s["id"] for s in d["signals"] if not s["known"]} >= {"policy", "mentions", "orders"}
    # with no quarters at all, the acceleration is unknown and the status is unknown whatever the rest says
    B2 = bundle(extra_q={})
    d2 = {u["name"]: u for u in RD.scan(B2, cfg, t)}["Defence"]
    assert d2["status"] == "unknown"


def test_signals_use_only_what_was_public_on_the_day():
    cfg = M.load_config()
    B = bundle()
    k = BOOM["Defence"] + 3
    t = int(B["dates"].searchsorted(pd.Timestamp(quarter_rows(0)[k][4]))) - 5  # a few days before quarter k was public
    before = {u["name"]: u["score"] for u in RD.scan(B, cfg, t)}
    qrows = {}
    for s, rows in B["_qrows"].items():
        rows = list(rows)
        for j in (k, k + 1):
            rows[j] = (*rows[j][:2], rows[j][2] * 50, rows[j][3] * -50, rows[j][4])  # garbage in quarters not yet public
        qrows[s] = rows
    B2 = bundle(extra_q=qrows)
    after = {u["name"]: u["score"] for u in RD.scan(B2, cfg, t)}
    assert before == pytest.approx(after) and before["Defence"] is not None
    # keyword themes pick members from news public by the day, not later
    news = RD.news_frame([("AAA", "2024-06-01", "drone order"), ("AAA", "2024-06-03", "drone order again"), ("BBB", "2025-06-01", "drone order"), ("BBB", "2025-06-02", "drone contract")])
    ti = RD.TextIndex(news, ["drone"])
    assert ti.stocks(pd.Timestamp("2023-12-01"), pd.Timestamp("2024-06-10"), 2) == ["AAA"]


def test_history_on_planted_booms_flags_them_early_and_counts_false_alarms():
    cfg = M.load_config()
    cfg["radar"]["study"] = cfg["radar"]["study"] | {"random_draws": 50, "horizons": [126]}
    B = bundle()
    r = RD.study(B, cfg, min_events=2)
    assert r["events"] >= 3, r
    names = {c["name"] for c in r["cases"]}
    assert {"Defence", "Electronics"} <= names  # both booms were flagged
    ld = r["lead"]
    assert ld["moves"] >= 2 and ld["caught_before"] >= 2 and ld["median_lead_sessions"] > 40  # flagged well before price recognised them
    h = r["horizons"]["126"]
    assert h["hit_rate"] is not None and h["hit_rate"] > h["base_rate"]  # better than picking any theme at random
    assert h["flagged"]["all"]["avg"] > h["flagged"]["all"]["index_avg"]
    assert h["false_alarm_rate"] > 0  # the fizzle sector (fundamentals without prices) is a false alarm
    assert "Textiles" in names
    assert h["drawdown"]["basket_avg"] <= 0 and h["random_sector_avg"] is not None
    assert set(h["flagged"]) >= {"fit", "check", "all"}


def test_the_history_test_gives_no_verdict_with_too_few_flags_and_says_why():
    cfg = M.load_config()
    cfg["radar"]["study"] = cfg["radar"]["study"] | {"random_draws": 20, "horizons": [126]}
    r = RD.study(bundle(), cfg)  # min_events 30 from the config
    assert not r["ok"] and "needs 30+" in r["reason"]
    short = RD.study(bundle(T=300), cfg)
    assert not short["ok"] and "sessions of prices" in short["reason"]


def test_members_are_screened_for_quality_valuation_and_liquidity_then_ranked():
    cfg = M.load_config()
    B = bundle()
    t = len(B["dates"]) - 1
    mem = [c for c in B["close"].columns if c.startswith("DEF")][:5]
    for k, v in (("rev_last", 0.3), ("np_last", 0.3), ("np_prev", 0.1), ("ttm", 100.0)):
        B["q"][k].loc[:, mem] = v
    B["q"]["ttm"].loc[:, mem[0]] = -50.0  # a loss-maker
    B["q"]["np_prev"].loc[:, mem[0]] = 0.5
    B["q"]["np_last"].loc[:, mem[0]] = 0.5
    facts = {mem[1]: {"debt_equity": 3.0}}
    pes = {mem[2]: {"pe": 90.0, "sector_pe": 30.0, "own_percentile": 0.95}, mem[3]: {"pe": 20.0, "sector_pe": 30.0, "own_percentile": 0.3}}
    rows = RD.rank_members(B, cfg, mem, t, facts, pes)
    by = {r["symbol"]: r for r in rows}
    assert not by[mem[0]]["quality"] and "not profitable" in by[mem[0]]["why"][0]
    assert not by[mem[1]]["quality"] and any("debt" in f for f in by[mem[1]]["flags"])
    assert by[mem[2]]["expensive"] and by[mem[3]]["rank"] < by[mem[2]]["rank"]
    assert [r["rank"] for r in rows] == list(range(1, len(rows) + 1))
    assert all(r["screened_in"] for r in rows[:2]) and not rows[-1]["screened_in"]  # screened-in stocks come first
    B["liquid"].loc[:, mem[4]] = False
    thin = {r["symbol"]: r for r in RD.rank_members(B, cfg, mem, t)}
    assert not thin[mem[4]]["liquid"] and not thin[mem[4]]["screened_in"]


def test_scan_lists_status_basket_and_whether_the_theme_already_moved():
    cfg = M.load_config()
    B = bundle()
    t = int(B["dates"].searchsorted(pd.Timestamp(quarter_rows(0)[BOOM["Defence"] + 2][4]))) + 3
    t_late = t + 120  # price has run by then
    late = {u["name"]: u for u in RD.scan(B, cfg, t_late)}["Defence"]
    assert late["already_moved"] and late["basket"]["m6"] > late["basket"]["m6_idx"]
    early = {u["name"]: u for u in RD.scan(B, cfg, t)}["Defence"]
    assert not early["already_moved"]


def test_a_theme_already_running_when_the_test_starts_is_not_counted_as_a_missed_move():
    import pandas as pd

    df = pd.DataFrame({"unit": ["A"] * 3 + ["B"] * 3 + ["C"] * 3, "name": ["A"] * 3 + ["B"] * 3 + ["C"] * 3, "t": [252, 273, 294] * 3,
                       "trail": [0.5, 0.5, 0.5, 0.0, 0.1, 0.3, 0.0, 0.0, 0.0], "flag": [False, False, False, False, True, False, False, False, False]})
    B = {"dates": pd.bdate_range("2022-01-03", periods=400)}
    out = RD._lead(df, df[df["flag"]], {"recognise_excess": 0.25}, B)
    assert out["already_running"] == 1 and out["moves"] == 1 and out["caught_before"] == 1 and out["median_lead_sessions"] == 21


def test_the_sector_pe_is_the_peer_median_and_a_quote_figure_equal_to_the_stocks_own_pe_is_not_used(conn):
    """The radar showed "P/E 9.3 vs sector 9.3 (1.0x)" on every stock: the stored sector figure was the stock's own P/E."""
    day = D(2026, 11, 20)
    pes = {"AUTO1": 10.0, "AUTO2": 20.0, "AUTO3": 30.0, "AUTO4": 40.0, "AUTO5": 50.0, "AUTO6": 60.0, "LONE": 9.3}
    for s, pe in pes.items():
        ind = "Auto Components" if s.startswith("AUTO") else "Shipping"
        conn.execute("INSERT INTO fundamentals (market, symbol, as_of, pe, sector_pe, sector, industry, source) VALUES ('IN', %s, %s, %s, %s, 'Auto', %s, 't')",
                     (s, day, pe, pe, ind))  # sector_pe = the stock's own pe, as the bad data had it
    conn.commit()
    cfg = M.load_config()
    _facts, got = RD.member_inputs(conn, "IN", ["AUTO1", "AUTO3", "LONE"], day, cfg)
    assert got["AUTO1"]["sector_pe"] == pytest.approx(40.0) and got["AUTO1"]["sector_pe_source"] == "peer median" and got["AUTO1"]["peers"] == 5  # the others: 20..60
    assert got["AUTO3"]["sector_pe"] == pytest.approx(40.0)  # 10, 20, 40, 50, 60 without itself
    assert got["LONE"]["sector_pe"] is None  # no peers, and its stored sector figure is its own P/E: nothing to compare with


def test_a_quote_sector_pe_that_differs_from_the_stocks_own_is_kept_when_there_are_no_peers(conn):
    day = D(2026, 11, 20)
    conn.execute("INSERT INTO fundamentals (market, symbol, as_of, pe, sector_pe, sector, industry, source) VALUES ('IN', 'ONE', %s, 12.0, 25.0, 'X', 'Y', 't')", (day,))
    conn.commit()
    _f, got = RD.member_inputs(conn, "IN", ["ONE"], day, M.load_config())
    assert got["ONE"]["sector_pe"] == 25.0 and got["ONE"]["sector_pe_source"] == "quote page"


def test_the_live_radar_says_plainly_how_the_radar_did_on_history():
    from pathlib import Path

    js = (Path(__file__).parent.parent / "src" / "jineeei" / "web" / "static" / "app.js").read_text()
    body = js.split("function mbRadarRecord")[1].split("function mbRadar(")[0]
    assert "of ${ld.moves} themes before the price had recognised them" in body and "has not been tested on history" in body
    assert "random sector baskets" in body and "never as a signal to buy" in body
    assert "head2 + record" in js  # shown on the radar page, with and without a stored run
