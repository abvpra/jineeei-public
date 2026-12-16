"""Entry variant "buy the half pullback after a strong results jump" (research/pullback.py): the limit and its fill rules, the story-failed
stop, the planted pullback-and-recover (found) and pullback-into-reversal (counted), the volume-peak date check, and the study's
fit / check / luck-band / comparison output. Synthetic data."""

import numpy as np
import pandas as pd
import pytest

from jineeei.research import pullback as pb
from jineeei.research import results_study as rs

DAYS = 330
DATES = pd.bdate_range("2023-01-02", periods=DAYS)


def market(n=70, events=(), seed=3, lows=None):
    """Quiet random walks. `events`: (stock number, t0 index, jump, fractions, spike_at) - close(T-1) is the base, close(T0) is base x (1 + jump),
    then the close of T0+k is close(T0) - fractions[k-1] x (close(T0) - base): 0.5 is the half pullback, 1.0 gives the whole jump back,
    -0.5 is half as much again above T0. The volume spike is at T0 (or `spike_at`). `lows` {(stock, index): low} overrides a session's low."""
    rng = np.random.default_rng(seed)
    closes = 100 * np.cumprod(1 + rng.normal(0.0002, 0.004, (n, DAYS)), axis=1)
    vols = rng.uniform(0.9, 1.1, (n, DAYS)) * 1e6
    opens = None
    spec = {}
    for k, t, jump, fr, spike in events:
        base = closes[k, t - 1]
        c0 = base * (1 + jump)
        closes[k, t] = c0
        last = c0
        for i in range(t + 1, DAYS):
            j = i - t - 1
            last = c0 - fr[j] * (c0 - base) if j < len(fr) else last * (1 + rng.normal(0.0008, 0.003))
            closes[k, i] = last
        vols[k, spike if spike is not None else t] *= 4
        spec[k] = t
    opens = np.concatenate([closes[:, :1], closes[:, :-1]], axis=1) * (1 + rng.normal(0, 0.0005, (n, DAYS)))
    rows = []
    for k in range(n):
        o, c = opens[k], closes[k]
        lo = np.minimum(o, c) * 0.997
        hi = np.maximum(o, c) * 1.003
        for (kk, i), v in (lows or {}).items():
            if kk == k:
                lo[i] = v
        for i in range(DAYS):
            rows.append((DATES[i], k, f"S{k:03d}", o[i], hi[i], lo[i], c[i], vols[k, i], True))
    px = pd.DataFrame(rows, columns=["trade_date", "instrument_id", "symbol", "open", "high", "low", "close", "volume", "in_universe"])
    px["adj_close"], px["adj_factor"] = px["close"], 1.0
    return px


def event_frame(panel, events):
    rows = []
    for k, t, *_ in events:
        col = panel.sym_cols[f"S{k:03d}"][0]
        rows.append({"symbol": f"S{k:03d}", "col": col, "pre": t - 1, "t0": t, "react_vol": 4.0, "member": True,
                     "react": panel.C[t, col] / panel.C[t - 1, col] - 1, "t0_date": panel.index[t]})
    return pd.DataFrame(rows)


def spread(n_events, first=40, last=215):
    return [int(x) for x in np.linspace(first, last, n_events)]


# a half pullback and then a recovery to just above T0, where it stays for 20 sessions: the limit at f = 0.5 fills, the price recovers
RECOVER = [0.15, 0.45, 0.6, 0.5, 0.3, 0.1, -0.05, -0.05, -0.05, -0.05, -0.05, -0.05, -0.05, -0.05, -0.05, -0.05, -0.05, -0.05, -0.05, -0.05]
# a half pullback that goes on to give back the whole jump and more
REVERSE = [0.2, 0.55, 0.8, 1.1, 1.5, 1.9, 2.3, 2.7, 3.0, 3.2, 3.4, 3.6]
# the jump holds: no pullback at all
RUNAWAY = [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8, -0.9, -1.0, -1.1, -1.2, -1.3, -1.4, -1.5]


@pytest.fixture(scope="module")
def sim_cache():
    return {}


def build(events, **kw):
    px = market(events=events, **kw)
    panel = rs.Panel(px)
    ev = event_frame(panel, events)
    return panel, ev, pb.Sim(px, "IN")


# ----------------------------------------------------------------------------- the limit and its fill


def test_limit_is_set_from_the_jump_and_filled_at_the_limit_by_the_intraday_low_only():
    t = 150
    # S000: close(T0) is 5% over the base; the low of T0+2 touches the limit while the close stays above it
    ev = [(0, t, 0.05, [0.1, 0.2, 0.2, 0.2, 0.2, 0.2], None)]
    px = market(n=40, events=ev)
    base = px.loc[(px.instrument_id == 0) & (px.trade_date == DATES[t - 1]), "close"].iat[0]
    c0 = base * 1.05
    lim = c0 - 0.5 * (c0 - base)
    panel_l = {(0, t + 2): lim * 0.999}
    px = market(n=40, events=ev, lows=panel_l)
    panel = rs.Panel(px)
    d = pb.prepare(panel, event_frame(panel, ev))
    assert len(d) == 1 and d["react"].iat[0] == pytest.approx(0.05, abs=1e-9)
    off, price, limit = pb.limit_fills(panel, d, 0.5)
    assert limit[0] == pytest.approx(lim)
    assert off[0] == 2 and price[0] == pytest.approx(lim)  # touched on T0+2 by the low; filled at the limit, not at a close
    assert panel.C[t + 2, d["k"].iat[0]] > lim  # the close never got there


def test_a_gap_below_the_limit_fills_at_the_open_and_the_window_decides():
    t = 150
    ev = [(0, t, 0.06, [0.1] * 12 + [0.9, 0.9, 0.9], None)]  # only the 13th session reaches the half level
    px = market(n=40, events=ev)
    k = 0
    base = px.loc[(px.instrument_id == k) & (px.trade_date == DATES[t - 1]), "close"].iat[0]
    lim = base * 1.06 - 0.5 * base * 0.06
    # session T0+13 opens well below the limit (a gap down)
    px.loc[(px.instrument_id == k) & (px.trade_date == DATES[t + 13]), "open"] = lim * 0.96
    panel = rs.Panel(px)
    d = pb.prepare(panel, event_frame(panel, ev))
    off, price, _ = pb.limit_fills(panel, d, 0.5)
    assert off[0] == 13 and price[0] == pytest.approx(lim * 0.96)  # the open, below the limit
    assert not ((off > 0) & (off <= 10)).any() and ((off > 0) & (off <= 15)).all()  # a 10-session window skips it, 15 fills it


def test_only_a_positive_reaction_counts_and_the_levels_are_the_owners():
    ev = [(0, 150, 0.05, RECOVER, None), (1, 160, -0.05, RECOVER, None)]
    px = market(n=40, events=ev)
    panel = rs.Panel(px)
    d = pb.prepare(panel, event_frame(panel, ev))
    assert list(d["symbol"]) == ["S000"]
    assert pb.LEVELS == (0.38, 0.5, 0.62) and pb.WINDOWS == (5, 10, 15) and pb.DEFAULT == (0.5, 10)


# ----------------------------------------------------------------------------- the story-failed stop


def test_story_failed_stop_sells_at_the_next_open_after_a_close_below_the_day_before_the_jump():
    t = 150
    ev = [(0, t, 0.06, REVERSE, None)]
    panel, evf, sim = build(ev, n=40)
    d = pb.prepare(panel, evf)
    off, price, _ = pb.limit_fills(panel, d, 0.5)
    assert off[0] > 0
    cp, k, iid = float(d["cp"].iat[0]), int(d["k"].iat[0]), int(d["iid"].iat[0])
    fi = t + int(off[0])
    for pol in pb.POLICIES:
        on = sim.trade(iid, panel.index[fi - 1], float(price[0]), pol, cp)
        assert on["state"] == "done" and on["rule"] == "story"
        # the first close under close(T-1) is the trigger; the sale is at the next session's open
        first = next(i for i in range(fi, DAYS) if panel.C[i, k] < cp)
        assert on["days"] == first + 1 - fi + 1
        off_story = sim.trade(iid, panel.index[fi - 1], float(price[0]), pol, None)
        assert off_story is None or off_story["rule"] != "story"


# ----------------------------------------------------------------------------- the study: planted pullbacks


@pytest.fixture(scope="module")
def recover_study():
    days = spread(60)
    ev = [(k, days[k], 0.06, RECOVER, None) for k in range(60)]
    panel, evf, sim = build(ev, n=70)
    return pb.study(panel, evf, "IN", sim, label="planted recover", seed=1), panel


def test_a_planted_pullback_and_recover_is_filled_and_beats_buying_the_next_open(recover_study):
    r, _ = recover_study
    assert r["ok"] and r["events"] == 60 and r["policies"] == ["v0", "p_hold"]
    cell = next(c for c in r["cells"] if (c["f"], c["window"]) == (0.5, 10))
    for pol in r["policies"]:
        a = cell[pol]["all"]
        assert a["fill_rate"] == pytest.approx(1.0) and a["filled"] == 60  # every one gives back half the jump within 10 sessions
        mine, nxt = a["trades"]["avg"], a["same_events"]["open_t1"]["avg"]
        assert mine > nxt, (pol, mine, nxt)  # buying the pullback beats buying the open after the jump, on the same events
        assert a["same_events"]["close_t0"]["n"] == 60 and a["same_events"]["delay3"]["n"] == 60
    assert r["chosen"]["v0"] is not None
    ch = r["after_fill"]["default"]["all"]
    assert ch["recovered"] == pytest.approx(1.0) and ch["reversal"] == 0.0 and ch["n"] == 60
    assert set(r["comparators"]) == {"close_t0", "open_t1", "confirm", "delay3", "e4"}


def test_fit_and_check_are_split_by_date_with_a_gap_and_the_cell_is_chosen_on_the_fit(recover_study):
    r, _ = recover_study
    assert r["split"]["fit"] > 0 and r["split"]["check"] > 0 and r["split"]["fit"] + r["split"]["check"] < 60  # a gap is dropped between
    cell = next(c for c in r["cells"] if (c["f"], c["window"]) == tuple(r["chosen"]["v0"]))
    chk = cell["v0"]["check"]
    assert chk["trades"]["n"] >= 1 and "band" in chk and chk["verdict"] in {"above", "inside", "below", "too_few"}
    assert cell["v0"]["fit"]["trades"]["n"] >= pb.MIN_TRADES


def test_the_luck_band_is_random_stocks_bought_the_same_way(recover_study):
    r, _ = recover_study
    cell = next(c for c in r["cells"] if (c["f"], c["window"]) == pb.DEFAULT)
    band = cell["v0"]["all"]["band"]
    assert len(band) == 3 and band[0] <= band[1] <= band[2]


def test_skipped_events_are_reported_with_what_they_would_have_made():
    days = spread(40)
    ev = [(k, days[k], 0.06, RUNAWAY, None) for k in range(40)]  # the jump holds: a half-pullback limit is never touched
    panel, evf, sim = build(ev, n=50)
    r = pb.study(panel, evf, "IN", sim, label="runaway", seed=2, with_luck=False, with_redate=False)
    cell = next(c for c in r["cells"] if (c["f"], c["window"]) == pb.DEFAULT)
    for pol in r["policies"]:
        a = cell[pol]["all"]
        assert a["filled"] == 0 and a["skipped"] == a["events"] == 40 and a["fill_rate"] == 0
        miss = a["missed"]
        assert miss["n"] > 0 and miss["avg"] > 0  # what waiting cost: the next-open buyers made money on a runaway


def test_a_pullback_into_a_reversal_is_counted_and_the_story_stop_ends_it():
    days = spread(60)
    ev = [(k, days[k], 0.06, REVERSE, None) for k in range(60)]
    panel, evf, sim = build(ev, n=70)
    r = pb.study(panel, evf, "IN", sim, label="reverse", seed=3, with_luck=False, with_redate=False)
    cell = next(c for c in r["cells"] if (c["f"], c["window"]) == pb.DEFAULT)
    a = cell["v0"]["all"]
    assert a["filled"] == 60 and a["trades"]["story_exit"] > 0.9  # sold on the failed story
    ad = r["after_fill"]["default"]["all"]
    assert ad["reversal"] == pytest.approx(1.0) and ad["recovered"] == 0.0
    assert a["trades"]["avg"] < 0 and a["trades"]["worst5"] < -0.02


def test_the_story_stop_is_a_sensitivity_the_study_reports_for_the_default_cell():
    days = spread(50)
    ev = [(k, days[k], 0.06, REVERSE, None) for k in range(50)]
    panel, evf, sim = build(ev, n=60)
    r = pb.study(panel, evf, "IN", sim, label="reverse", seed=3, with_redate=False)
    assert set(r["no_story"]) == {"v0", "p_hold"}
    assert r["no_story"]["v0"]["check"]["story_exit"] == 0.0


# ----------------------------------------------------------------------------- the date check


def test_the_date_check_flags_a_volume_peak_that_is_not_t0_and_can_redate_the_event():
    t = 150
    # DASH-like: the filing day (T0) is quiet; the volume (and the real reaction) is five sessions later
    ev = [(0, t, 0.02, [0.1, 0.3, 0.2, 0.1, -0.5], t + 5), (1, t, 0.05, RECOVER, None)]
    px = market(n=40, events=ev)
    panel = rs.Panel(px)
    evf = event_frame(panel, ev)
    d = pb.prepare(panel, evf.iloc[[0]])
    evf = evf.iloc[[0]]
    assert bool(d["flagged"].iat[0]) and int(d["peak_off"].iat[0]) == 5
    d2 = pb.prepare(panel, evf, redate=True)
    assert int(d2["t"].iat[0]) == t + 5 and d2["t0_date"].iat[0] == panel.index[t + 5]
    ok = pb.prepare(panel, event_frame(panel, ev).iloc[[1]])
    assert not bool(ok["flagged"].iat[0])


def test_the_study_reports_flagged_events_separately_and_lists_them():
    days = spread(60)
    ev = [(k, days[k], 0.05, RECOVER, days[k] + 4 if k % 2 else None) for k in range(60)]
    panel, evf, sim = build(ev, n=70)
    r = pb.study(panel, evf, "IN", sim, label="dates", seed=4, with_luck=False)
    dc = r["date_check"]
    assert dc["flagged"] == 30 and dc["events"] == 60 and dc["share"] == pytest.approx(0.5)
    assert set(dc["by_group"]) == {"date ok", "volume peak elsewhere"}
    assert dc["by_group"]["date ok"]["events"] == 30 and dc["by_group"]["volume peak elsewhere"]["events"] == 30
    assert dc["examples"] and dc["examples"][0]["offset"] == 4 and dc["examples"][0]["peak"] > dc["examples"][0]["t0"]
    assert "redated" in dc and dc["redated"]["events"] > 0


def test_too_few_events_gives_no_verdict_and_the_text_report_reads():
    ev = [(0, 150, 0.05, RECOVER, None), (1, 170, 0.05, RECOVER, None)]
    panel, evf, sim = build(ev, n=40)
    r = pb.study(panel, evf, "IN", sim, label="tiny")
    assert not r["ok"] and "needs" in r["reason"]
    assert "needs" in pb.text_report(r)


def test_text_report_names_the_cells_the_check_and_the_date_check(recover_study):
    r, _ = recover_study
    text = pb.text_report(r)
    assert "f=0.50 10 sessions" in text and "Date check" in text and "luck band" in text and "After the default fill" in text


def test_entry_timing_flags_a_strong_jump_on_t0_with_the_close_before_the_filing_day():
    from jineeei.research import entry_timing as et
    from jineeei.research import movers

    ev = [(0, 150, 0.06, RECOVER, None), (1, 160, 0.01, RECOVER, None)]  # S001 rose 1% on 4x volume: not a strong jump
    px = market(n=10, events=ev)
    w = movers.wide_frames(px)
    symbols = px.drop_duplicates("instrument_id", keep="last").set_index("instrument_id")["symbol"]
    # S000 files on session 149 (the filing day): T-1 is session 148, T0 is session 150
    events = pd.DataFrame({"symbol": ["S000", "S001"], "kind": "results", "source": "filing",
                           "event_date": [DATES[149], DATES[159]]})  # fmt: skip
    flags, prev = et.strong_jumps(w, symbols, events)
    k0 = list(w["close"].columns).index(0)
    assert flags[150, k0] and flags.sum() == 1  # S000 on T0 only
    assert prev[150, k0] == pytest.approx(w["close"].to_numpy()[148, k0])
    assert et.strong_jumps(w, symbols, None) is None


def test_a_stored_run_comes_back_from_the_api_view_and_a_missing_one_says_how_to_make_it(conn, recover_study):
    from jineeei.web import services

    r, _ = recover_study
    with pytest.raises(services.NoData) as e:
        services.pullback_view(conn, "IN", "strong")
    assert "jineeei pullback --market IN" in str(e.value.hint)
    rid = pb.save(conn, r | {"source": "strong"})
    got = services.pullback_view(conn, "IN", "strong")
    assert got["run_id"] == rid and got["stored_at"] and got["events"] == r["events"] and got["cells"]
    with pytest.raises(services.NoData):
        services.pullback_view(conn, "IN", "results")  # the other source is a separate run
    with pytest.raises(services.NoData):
        services.pullback_view(conn, "IN", "nonsense")
