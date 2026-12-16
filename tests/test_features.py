"""Feature table: columns match the migration, every row uses only what was known that day, labels
are the real forward returns, and a later run fills in labels that were not yet known."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jineeei.db import connect
from jineeei.research import data, features, marks


@pytest.fixture
def pdb(conn):
    from synthetic import populate, populate_fundamentals

    populate(conn, n_in=45, n_us=8, start=dt.date(2021, 1, 4))
    populate_fundamentals(conn)
    return conn


def _run(pdb, market="IN", **kw):
    with data.research_connection(pdb.test_url) as rc, connect(pdb.test_url) as wc:
        return features.run(rc, wc, market, **kw)


def _table(pdb, name, market="IN") -> pd.DataFrame:
    return data.query(f"SELECT * FROM {name} WHERE market = %s", (market,), pdb).assign(
        as_of=lambda d: pd.to_datetime(d["as_of"])
    )


def test_columns_match_the_migration(pdb):
    for table, cols in (
        ("features_daily", features.FEATURE_COLS),
        ("labels_daily", features.ALL_LABEL_COLS),
    ):
        have = [
            r[0]
            for r in pdb.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_name = %s", (table,)
            )
        ]
        assert set(have) == {
            *features.KEY,
            "instrument_id",
            *cols,
            *(["close"] if table == "features_daily" else []),
        }
    assert len(set(features.FEATURE_COLS)) == len(features.FEATURE_COLS)


def test_build_stores_features_and_labels(pdb):
    res = _run(pdb, start=dt.date(2026, 8, 3))
    assert res["ok"] and res["built"] >= 40 and res["rows"] >= 40 * 30, res
    f, lab = _table(pdb, "features_daily"), _table(pdb, "labels_daily")
    per_day = f.groupby("as_of").size()
    assert per_day.min() >= 30 and len(per_day) == res["built"]
    full = f.loc[f["as_of"] == f["as_of"].max()]
    # every group of columns is filled where it can be
    for col in ("mk_momentum", "mk_results", "mk_valuation", "mk_fii", "mk_delivery", "marks_total",
                "mom12_1", "ret5", "vol_ratio", "volat", "ret1", "vol20", "beta60", "turn_rank",
                "mkt_ret5", "rule_momentum", "rule_momentum_rank", "close"):  # fmt: skip
        assert full[col].notna().mean() > 0.8, col
    assert full["marks_rank"].min() == 1 and full["marks_rank"].is_unique
    assert full["turn_rank"].between(0, 1).all()
    assert full["mkt_ret5"].nunique() == 1  # one value per day
    # the top-ranked stock for a rule is the one with the highest score
    top = full.loc[full["rule_momentum_rank"] == 1].iloc[0]
    assert top["rule_momentum"] == full["rule_momentum"].max()
    with connect(pdb.test_url) as wc:
        cov = features.coverage(wc, "IN")
    assert (
        cov["rows"] == len(f)
        and cov["mom12_1"] > 0.8
        and set(features.FEATURE_COLS) <= set(cov.index)
    )

    # labels are the real forward moves: close to close, adjusted prices
    with data.research_connection(pdb.test_url) as rc:
        px = data.prices(
            "IN", dt.date(2026, 7, 1), dt.date(2026, 10, 16), universe="IN_LIQ", conn=rc
        )
    wide = px.pivot_table(index="trade_date", columns="symbol", values="adj_close").sort_index()
    d = pd.Timestamp("2026-08-14")
    i = wide.index.get_loc(d)
    g = lab.loc[lab["as_of"] == d].set_index("symbol")
    for h in features.HORIZONS:
        want = (wide.iloc[i + h] / wide.iloc[i] - 1).reindex(g.index).clip(*features.CLIP)
        pd.testing.assert_series_equal(
            g[f"fwd_ret_{h}"].astype(float),
            want,
            check_names=False,
            check_exact=False,
            rtol=1e-4,
            atol=1e-6,
        )
        assert abs(np.nanmedian(g[f"ex_univ_{h}"])) < 1e-6  # relative to the day's median stock
        idx_ret = (g[f"fwd_ret_{h}"] - g[f"ex_idx_{h}"]).dropna()
        assert np.ptp(idx_ret) < 1e-5  # the same benchmark return for every stock (REAL precision)
    last = lab.loc[lab["as_of"] == lab["as_of"].max()]
    assert (
        last["fwd_ret_1"].isna().all() and last["fwd_ret_20"].isna().all()
    )  # the future isn't here yet


def test_us_has_no_india_only_parts(pdb):
    res = _run(pdb, "US", start=dt.date(2026, 9, 1))
    assert res["ok"] and res["built"] > 0
    f = _table(pdb, "features_daily", "US")
    assert f["mk_fii"].isna().all() and f["mk_dii"].isna().all() and f["mk_delivery"].isna().all()
    assert f["mk_momentum"].notna().any() and f["ret5"].notna().any()


def test_marks_columns_equal_the_marks_engine(pdb):
    _run(pdb, start=dt.date(2026, 9, 1))
    day = dt.date(2026, 10, 9)
    f = _table(pdb, "features_daily")
    f = f.loc[f["as_of"] == pd.Timestamp(day)].set_index("symbol")
    with data.research_connection(pdb.test_url) as rc:
        ref = marks.score(marks.load(rc, "IN", day), marks.weights("IN")).set_index("symbol")
    both = f.index.intersection(ref.index)
    assert len(both) >= 30
    pd.testing.assert_series_equal(
        f.loc[both, "marks_total"].astype(float),
        ref.loc[both, "total"],
        check_names=False,
        check_exact=False,
        atol=0.11,
    )
    for k in ("momentum", "results", "valuation"):
        a = f.loc[both, f"mk_{k}"].astype(float)
        b = pd.Series({s: ref.at[s, "scores"].get(k) for s in both}, dtype=float)
        pd.testing.assert_series_equal(a, b, check_names=False, check_exact=False, atol=0.11)


def test_a_day_does_not_depend_on_the_future(pdb):
    """Rewrite every price after day D, rebuild D: its features must not move (its labels must)."""
    day = pd.Timestamp("2026-09-15")
    _run(pdb, start=day.date(), end=day.date())
    before = _table(pdb, "features_daily").set_index("symbol").sort_index()
    before = before.loc[before["as_of"] == day]
    f = "(1 + 0.08 * sin(instrument_id + extract(doy FROM trade_date)))"
    pdb.execute(
        f"UPDATE ohlcv_daily SET open = open * {f}, high = high * {f}, low = low * {f}, "
        f"close = close * {f}, adj_close = adj_close * {f}, volume = volume * 2 "
        "WHERE trade_date > %s", (day.date(),))  # fmt: skip
    pdb.commit()
    labels_before = _table(pdb, "labels_daily").set_index("symbol").sort_index()
    labels_before = labels_before.loc[labels_before["as_of"] == day]
    _run(pdb, start=day.date(), end=dt.date(2026, 10, 16), rebuild=True)
    after = _table(pdb, "features_daily").set_index("symbol").sort_index()
    after = after.loc[after["as_of"] == day]
    cols = ["close", *features.FEATURE_COLS]  # all-NULL columns read back as None, not NaN
    pd.testing.assert_frame_equal(before[cols].astype(float), after[cols].astype(float))
    labels_after = _table(pdb, "labels_daily").set_index("symbol").sort_index()
    labels_after = labels_after.loc[labels_after["as_of"] == day]
    assert not np.allclose(
        labels_before["fwd_ret_5"].fillna(0), labels_after["fwd_ret_5"].fillna(0)
    )


def test_later_run_fills_labels_and_adds_only_new_days(pdb):
    end1, end2 = dt.date(2026, 10, 1), dt.date(2026, 10, 16)
    r1 = _run(pdb, start=dt.date(2026, 9, 1), end=end1)
    lab = _table(pdb, "labels_daily")
    tail = lab.loc[lab["as_of"] == pd.Timestamp(end1), "fwd_ret_5"]
    assert len(tail) >= 30 and tail.isna().all()  # the future isn't there yet
    r2 = _run(pdb, end=end2)  # default start: after the last stored session
    assert r2["built"] > 0 and r2["first_built"] > end1
    f = _table(pdb, "features_daily")
    assert f.groupby("as_of").size().min() >= 30
    assert f.drop_duplicates(["as_of", "symbol"]).shape[0] == len(f)
    lab = _table(pdb, "labels_daily")
    assert (
        lab.loc[lab["as_of"] == pd.Timestamp(end1), "fwd_ret_5"].notna().sum() >= 30
    )  # it arrived
    r3 = _run(pdb, end=end2)
    assert r3["built"] == 0 and r3["ok"] and r3["rows"] == 0
    assert r1["ok"]


def test_no_marks_leaves_marks_columns_empty(pdb):
    res = _run(pdb, start=dt.date(2026, 10, 12), with_marks=False)
    assert res["ok"] and res["built"] > 0
    f = _table(pdb, "features_daily")
    assert f["marks_total"].isna().all() and f["mk_momentum"].isna().all()
    assert f["mom12_1"].notna().any() and f["rule_momentum"].notna().any()


def test_cli_command_is_registered():
    from jineeei.cli import build_parser, cmd_features

    a = build_parser().parse_args(
        ["features", "--market", "IN", "--from", "2026-01-05", "--rebuild"]
    )
    assert a.fn is cmd_features and a.from_ == dt.date(2026, 1, 5) and a.rebuild and not a.no_marks
    assert build_parser().parse_args(["features"]).market == "all"


def test_prep_check_reports_what_is_stored_and_what_is_missing(pdb):
    from jineeei.research import prep

    _run(pdb, start=dt.date(2026, 10, 5))
    s, d = prep.system(), prep.database(pdb)
    text = prep.report(s, d, today=dt.date(2026, 10, 19))
    assert "== Server ==" in text and "== Checklist ==" in text and "Features (market" in text
    assert d["features"][0][0] == "IN" and d["features"][0][1] > 0
    todo = [m for ok, m in prep.checklist(s, d, today=dt.date(2026, 10, 19)) if not ok]
    assert any("VIX" in m for m in todo)  # the synthetic market has no VIX series
    assert any("news:" in m and "months covered" in m for m in todo)  # and no 24 months of news
