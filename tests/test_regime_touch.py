"""P3: target-touch labels (buy next open, +5%/+10% before a -4% close stop) and market-regime rows."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jineeei.collectors import us_vix
from jineeei.db import connect
from jineeei.research import data, features, regime


# ------------------------------------------------------------------ touch labels (pure)
def _touch(entry, closes, known=None):
    closes = np.asarray(closes, dtype=float)
    if closes.ndim == 1:
        closes = closes[:, None]
    return features.touch(
        np.asarray(entry, dtype=float), closes, len(closes) if known is None else known
    )


def test_target_before_stop():
    # entry 100; +6% on day 3 (index 2), -5% later: +5% hit first; +10% never, stop later
    c = [101, 103, 106, 99, 95, 96, 97, 98, 99, 100, 100, 100, 100, 100, 100]
    o = _touch([100], c)
    assert (
        o["touch5_5"][0] == 1 and o["held5_5"][0] == 3 and o["trade5_5"][0] == pytest.approx(0.06)
    )
    assert (
        o["touch10_5"][0] == -1
        and o["held10_5"][0] == 5
        and o["trade10_5"][0] == pytest.approx(-0.05)
    )
    assert o["runup_5"][0] == pytest.approx(0.06) and o["drawdn_5"][0] == pytest.approx(-0.05)


def test_stop_first_and_neither():
    o = _touch([100], [99, 96, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120])
    assert (
        o["touch5_10"][0] == -1
        and o["trade5_10"][0] == pytest.approx(-0.04)
        and o["held5_10"][0] == 2
    )
    flat = _touch([100], [101, 102, 101, 100, 102, 101, 103, 102, 101, 100, 99, 98, 99, 100, 102])
    for h in features.TOUCH_H:
        assert flat[f"touch5_{h}"][0] == 0 and flat[f"held5_{h}"][0] == h
    assert flat["trade5_15"][0] == pytest.approx(0.02)


def test_window_waits_for_the_future_and_bad_entry():
    o = _touch([100], [101, 102, 103, 104, 104, 106, 107], known=7)
    assert o["touch5_5"][0] == 0 and np.isnan(o["touch5_10"][0]) and np.isnan(o["runup_15"][0])
    bad = _touch([np.nan], [101] * 15)
    assert all(np.isnan(v[0]) for v in bad.values())


def test_stopped_trading_leaves_label_empty_unless_decided():
    gone = [101, 102] + [np.nan] * 13
    o = _touch([100], gone)
    assert np.isnan(o["touch5_10"][0]) and np.isnan(o["runup_10"][0])
    hit = [107, np.nan] + [np.nan] * 13  # target reached before the stock stopped trading
    o = _touch([100], hit)
    assert o["touch5_15"][0] == 1 and np.isnan(o["runup_15"][0])


def test_short_gap_is_carried_forward():
    c = [101, np.nan, np.nan, 102, 103, 102, 101, 100, 101, 102, 101, 100, 101, 102, 103]
    o = _touch([100], c)
    assert o["touch5_15"][0] == 0 and o["trade5_15"][0] == pytest.approx(0.03)


# ------------------------------------------------------------------ regime (pure)
def test_regime_breadth_and_index_columns():
    idx = pd.bdate_range("2025-01-01", periods=300)
    up = pd.Series(np.linspace(100, 160, 300), index=idx)
    down = pd.Series(np.linspace(160, 100, 300), index=idx)
    close = pd.DataFrame({1: up, 2: up * 2, 3: down, 4: down / 2})
    member = pd.DataFrame(True, index=idx, columns=close.columns)
    member[4] = False  # not in the universe: ignored
    reg = regime.frame(close, member, up)
    last = reg.iloc[-1]
    assert last["breadth_up"] == pytest.approx(2 / 3)
    assert last["breadth_ma50"] == pytest.approx(2 / 3) and last["breadth_ma200"] == pytest.approx(
        2 / 3
    )
    assert last["hi_lo_52"] == pytest.approx(2 / 3 - 1 / 3)
    assert last["idx_ret20"] == pytest.approx(up.iloc[-1] / up.iloc[-21] - 1)
    assert last["idx_dd252"] == pytest.approx(0) and last["idx_ma200"] > 0
    assert np.isnan(last["vix"]) and np.isnan(last["fii_net5"])
    vix = pd.Series(np.r_[np.full(299, 15.0), 30.0], index=idx)
    flow = pd.DataFrame({"FII": 100.0, "DII": -50.0}, index=idx)
    reg = regime.frame(close, member, up, vix, flow)
    assert reg["vix"].iloc[-1] == 30 and reg["vix_chg5"].iloc[-1] == pytest.approx(1.0)
    assert reg["vix_pct252"].iloc[-1] == 1.0 and reg["vix_pct252"].iloc[-2] == 1.0  # ties count
    assert reg["fii_net5"].iloc[-1] == 500 and reg["dii_net20"].iloc[-1] == -1000


# ------------------------------------------------------------------ US VIX parser
def test_vix_parser_reads_cboe_and_fred():
    cboe = "DATE,OPEN,HIGH,LOW,CLOSE\n01/02/1990,17.24,17.24,17.24,17.24\n10/23/2026,16.1,17.0,15.9,16.5\n"
    rows = us_vix.parse(cboe)
    assert rows[-1] == {"trade_date": dt.date(2026, 10, 23), "close": 16.5, "open": 16.1,
                        "high": 17.0, "low": 15.9}  # fmt: skip
    fred = "observation_date,VIXCLS\n2026-10-22,17.3\n2026-10-23,.\n"
    rows = us_vix.parse(fred)
    assert len(rows) == 1 and rows[0]["close"] == 17.3 and rows[0]["open"] is None
    with pytest.raises(ValueError):
        us_vix.parse("a,b\n1,2\n")


def test_vix_store_then_regime_reads_it(conn):
    us_vix.store(conn, us_vix.parse("DATE,CLOSE\n10/22/2026,17\n10/23/2026,18\n"), "cboe")
    conn.commit()
    with data.research_connection(conn.test_url) as rc:
        s = regime.vix(rc, "US", dt.date(2026, 10, 1), dt.date(2026, 10, 31))
    assert list(s) == [17.0, 18.0]


# ------------------------------------------------------------------ the job, on the synthetic market
@pytest.fixture
def pdb(conn):
    from synthetic import populate

    populate(conn, n_in=40, n_us=8, start=dt.date(2024, 6, 3))
    sessions = [r[0] for r in conn.execute(
        "SELECT DISTINCT trade_date FROM index_daily WHERE market = 'IN' ORDER BY 1")]  # fmt: skip
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO index_daily (trade_date, market, index_name, close, source) "
                        "VALUES (%s, 'IN', 'INDIA VIX', %s, 'synthetic')",
                        [(d, 12 + (i % 30) / 3) for i, d in enumerate(sessions)])  # fmt: skip
    conn.commit()
    return conn


def _run(pdb, market="IN", **kw):
    with data.research_connection(pdb.test_url) as rc, connect(pdb.test_url) as wc:
        return features.run(rc, wc, market, with_marks=False, **kw)


def _table(pdb, name, market="IN"):
    return data.query(f"SELECT * FROM {name} WHERE market = %s", (market,), pdb).assign(
        as_of=lambda d: pd.to_datetime(d["as_of"])
    )


def test_job_stores_touch_labels_equal_to_the_prices_and_regime_rows(pdb):
    res = _run(pdb, start=dt.date(2026, 8, 3))
    assert res["ok"] and res["regime_rows"] == res["built"]
    lab = _table(pdb, "labels_daily")
    d = pd.Timestamp("2026-09-01")
    g = lab.loc[lab["as_of"] == d].set_index("symbol")
    with data.research_connection(pdb.test_url) as rc:
        px = data.prices(
            "IN", dt.date(2026, 8, 1), dt.date(2026, 10, 16), universe="IN_LIQ", conn=rc
        )
    px["aopen"] = px["open"] * px["adj_factor"]
    checked = 0
    for sym, row in g.iterrows():
        s = (
            px.loc[(px["symbol"] == sym) & (px["trade_date"] > d)]
            .sort_values("trade_date")
            .head(15)
        )
        if len(s) < 15:
            continue
        want = features.touch(s["aopen"].to_numpy()[:1], s["adj_close"].to_numpy()[:, None], 15)
        for c in ("touch5_10", "touch10_15", "trade5_15", "held10_15", "runup_15", "drawdn_5"):
            assert row[c] == pytest.approx(want[c][0], rel=1e-4, abs=1e-6), (sym, c)
        checked += 1
    assert checked >= 30
    assert g["touch5_15"].isin([-1, 0, 1]).all()
    last = lab.loc[lab["as_of"] == lab["as_of"].max()]
    assert last["touch5_5"].isna().all()  # no future yet

    reg = _table(pdb, "regime_daily").set_index("as_of").sort_index()
    f_days = set(_table(pdb, "features_daily")["as_of"])
    assert set(reg.index) == f_days
    for c in (
        "idx_ret20",
        "idx_ma200",
        "breadth_up",
        "breadth_ma50",
        "disp20",
        "vix",
        "vix_pct252",
    ):
        assert reg[c].notna().all(), c
    assert reg["breadth_up"].between(0, 1).all() and reg["fii_net5"].isna().all()


def test_old_rows_are_healed_once(pdb):
    _run(pdb, start=dt.date(2026, 5, 4), end=dt.date(2026, 8, 31))
    _run(pdb, end=dt.date(2026, 10, 16))
    # pretend the first months were built before this change: no touch labels, no regime rows
    pdb.execute(
        "UPDATE labels_daily SET runup_5 = NULL, touch5_5 = NULL WHERE as_of < '2026-06-15'"
    )
    pdb.execute("DELETE FROM regime_daily WHERE as_of < '2026-06-15'")
    pdb.commit()
    r = _run(pdb)
    assert r["built"] == 0 and r["regime_rows"] > 20
    lab = _table(pdb, "labels_daily")
    old = lab.loc[lab["as_of"] < pd.Timestamp("2026-06-15")]
    assert old["touch5_5"].notna().mean() > 0.9
    again = _run(pdb)
    assert again["regime_rows"] == 0 and again["labelled_days"] <= features.RELABEL_SESSIONS


def test_cli_registers_us_vix():
    from jineeei.cli import build_parser, cmd_us_vix

    assert build_parser().parse_args(["us-vix"]).fn is cmd_us_vix


def test_vix_reloads_whole_file_when_history_is_short(conn, monkeypatch):
    days = pd.bdate_range("2009-01-02", "2026-10-23")
    rows = [
        {"trade_date": d.date(), "open": None, "high": None, "low": None, "close": 20.0}
        for d in days
    ]
    monkeypatch.setattr(us_vix, "fetch", lambda: ("cboe", rows))
    us_vix.store(conn, rows[-23:], "cboe")  # a short partial history already stored
    conn.commit()
    r = us_vix.collect(conn)
    assert r["rows"] == len(rows) and r["first"] == dt.date(2009, 1, 2)
    again = us_vix.collect(conn)  # now complete: only the last month is rewritten
    assert again["rows"] < 40 and again["last"] == dt.date(2026, 10, 23)


def test_vix_fetch_prefers_a_source_with_full_history(monkeypatch):
    short = "DATE,CLOSE\n" + "".join(f"10/{d:02d}/2026,17\n" for d in range(1, 24))
    long_ = "observation_date,VIXCLS\n" + "".join(
        f"{d:%Y-%m-%d},18\n" for d in pd.bdate_range("2010-01-04", "2026-10-23"))  # fmt: skip

    class R:
        def __init__(self, t):
            self.text = t

        def raise_for_status(self):
            pass

    monkeypatch.setattr(
        us_vix.requests, "get", lambda url, **k: R(short if "cboe" in url else long_)
    )
    name, rows = us_vix.fetch()
    assert name == "fred" and len(rows) > 4000
