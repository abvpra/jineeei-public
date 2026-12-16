"""Data-gaps build (6 Dec 2026): the shared network policy, catch-up retry of a network failure, token scrubbing, the Trades advice run marker,
point-in-time rebuilds (rally, pool, universe extend, lost days), the world-holiday rule, the news-extract time budget and the SEC company
facts (fiscal Q4 by dates, foreign filers)."""

import datetime as dt
import json
import logging

import numpy as np
import pandas as pd
import pytest
import requests
from test_mover_model import stored  # noqa: F401  (the planted mover_daily table)

from jineeei import catchup, completeness, netpolicy, rebuild, universes
from jineeei import schedule_health as sh
from jineeei.collectors import sec_fundamentals as sec
from jineeei.collectors import us_reference
from jineeei.research import mover_features as mf
from jineeei.research import mover_model as mm
from jineeei.research import news_extract as nx
from jineeei.research import pool_eval, trade_advice

D = dt.date.fromisoformat
DNS = requests.ConnectionError("HTTPSConnectionPool(host='data.sec.gov'): Max retries exceeded (Caused by NameResolutionError: "
                               "Failed to resolve 'data.sec.gov' ([Errno -3] Temporary failure in name resolution))")  # what the logs showed
TOKEN = "8535123456:AAH" + "x" * 32


# ====================================================================== 4. the shared network policy
@pytest.fixture(autouse=True)
def _fresh_netpolicy(monkeypatch):
    netpolicy.reset()
    monkeypatch.setattr(netpolicy, "RECORD", lambda *a, **k: None)
    yield
    netpolicy.reset()


class Flaky:
    """A request that fails `n` times with `exc`, then answers."""

    def __init__(self, n, exc=DNS):
        self.n, self.exc, self.calls = n, exc, 0

    def __call__(self):
        self.calls += 1
        if self.calls <= self.n:
            raise self.exc
        return "ok"


def test_dns_failures_back_off_and_then_succeed():
    waits, events = [], []
    netpolicy.RECORD = lambda *a: events.append(a[:2])
    f = Flaky(3)
    assert netpolicy.call(f, "https://data.sec.gov/x", sleep=waits.append) == "ok"
    assert f.calls == 4 and waits == [30.0, 75.0, 150.0]  # the policy's own backoff, not a fixed pause
    assert ("data.sec.gov", "recovered") in events  # the Data page can say it answered again


def test_five_tries_over_about_nine_minutes_then_a_clear_error():
    waits = []
    f = Flaky(99)
    with pytest.raises(netpolicy.NetworkDown) as e:
        netpolicy.call(f, "https://growwapi-assets.groww.in/instruments.csv", sleep=waits.append)
    assert f.calls == 5 and waits == [30.0, 75.0, 150.0, 300.0] and 9 * 60 <= sum(waits) <= 10 * 60
    msg = str(e.value)
    assert "growwapi-assets.groww.in" in msg and "DNS lookup failed" in msg and "5 tries" in msg and "dnsTunneling" not in msg
    assert "If DNS keeps failing" in msg  # points at the build note
    assert isinstance(e.value, requests.ConnectionError) and e.value.kind == "dns" and e.value.host == "growwapi-assets.groww.in"


def test_a_host_that_used_the_policy_up_fails_at_once_for_the_next_items():
    waits = []
    with pytest.raises(netpolicy.NetworkDown):
        netpolicy.call(Flaky(99), "https://data.sec.gov/a", sleep=waits.append)
    waits.clear()
    f = Flaky(0)
    with pytest.raises(netpolicy.NetworkDown):  # item after item must not wait nine minutes each
        netpolicy.call(f, "https://data.sec.gov/b", sleep=waits.append)
    assert f.calls == 0 and waits == []


def test_a_dns_outage_is_global_other_hosts_get_one_try_not_five():
    with pytest.raises(netpolicy.NetworkDown):
        netpolicy.call(Flaky(99), "https://data.sec.gov/a", sleep=lambda s: None)
    waits, f = [], Flaky(99)
    with pytest.raises(netpolicy.NetworkDown):
        netpolicy.call(f, "https://www.nseindia.com/x", sleep=waits.append)
    assert f.calls == 1 and waits == []


def test_a_slow_answer_or_an_http_error_is_not_retried_here():
    for exc in (requests.ReadTimeout("slow"), requests.ConnectionError("Connection aborted: RemoteDisconnected")):  # how NSE's bot protection stalls an IP
        f = Flaky(99, exc)
        with pytest.raises(type(exc)):
            netpolicy.call(f, "https://www.nseindia.com/y", sleep=lambda s: None)
        assert f.calls == 1


def test_a_telegram_token_never_reaches_a_message_or_a_log_line(caplog):
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    assert TOKEN not in netpolicy.scrub(f"HTTPSConnectionPool: Max retries exceeded with url: /bot{TOKEN}/sendMessage")
    assert "bot***/sendMessage" in netpolicy.scrub(url)
    assert "key=***" in netpolicy.scrub("https://x/y?apikey=SECRETVALUE&a=1") or "apikey=***" in netpolicy.scrub("https://x/y?apikey=SECRETVALUE&a=1")
    from jineeei import jobrun

    assert TOKEN not in jobrun.redact(f"failed: /bot{TOKEN}/sendMessage")
    lg = logging.getLogger("leak-test")
    h = logging.Handler()
    seen = []
    h.emit = lambda r: seen.append(h.format(r))
    h.addFilter(netpolicy.ScrubFilter())
    lg.addHandler(h)
    lg.warning("send failed: %s", f"/bot{TOKEN}/sendMessage")
    try:
        raise RuntimeError(f"boom /bot{TOKEN}/sendMessage")
    except RuntimeError:
        lg.exception("again")
    assert seen and all(TOKEN not in s for s in seen)


def test_the_network_line_says_when_and_which_host_last_failed(conn):
    now = dt.datetime(2026, 12, 6, 6, 0, tzinfo=dt.UTC)
    h = netpolicy.health(conn, now)
    assert h["ok"] and "No network failures" in h["text"] and h["hosts"] == []
    for host, at in (("growwapi-assets.groww.in", dt.datetime(2026, 12, 4, 2, 0, tzinfo=dt.UTC)), ("www.sec.gov", dt.datetime(2026, 12, 5, 1, 0, tzinfo=dt.UTC))):
        conn.execute("INSERT INTO network_events (at, host, kind, tries, message) VALUES (%s, %s, 'dns', 5, 'x')", (at, host))
    conn.commit()
    h = netpolicy.health(conn, now)
    assert not h["ok"] and "DNS failure" in h["text"] and "www.sec.gov" in h["text"] and "no answer since" in h["text"]
    assert {x["host"] for x in h["hosts"]} == {"growwapi-assets.groww.in", "www.sec.gov"}
    conn.execute("INSERT INTO network_events (at, host, kind) VALUES (%s, 'www.sec.gov', 'recovered')", (dt.datetime(2026, 12, 5, 2, 0, tzinfo=dt.UTC),))
    conn.commit()
    assert netpolicy.health(conn, now)["ok"]
    res = sh.evaluate(conn, now)
    assert res["network"]["hosts"]  # the Data page reads it from the schedule-health answer


def test_sec_client_retries_dns_under_the_policy_and_a_403_with_a_long_pause(monkeypatch):
    waits = []
    c = sec.SecClient("Jineeei test me@example.com", sleep=waits.append, policy=netpolicy.Policy(3, (1.0, 2.0), 60))
    calls = iter([DNS, DNS, type("R", (), {"status_code": 403, "json": lambda s: None})(), type("R", (), {"status_code": 200, "json": lambda s: {"a": 1}})()])

    def fake_get(url, **kw):
        r = next(calls)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(c.s, "get", fake_get)
    assert c.get("https://data.sec.gov/z") == {"a": 1}
    assert sec.SecClient.BLOCK_PAUSE in waits or any(w >= sec.SecClient.BLOCK_PAUSE for w in waits)  # the SEC's "slow down" is waited out
    with pytest.raises(RuntimeError):
        sec.SecClient("no contact", sleep=lambda s: None)  # the SEC requires a contact in the User-Agent


# ====================================================================== 4b. catch-up re-runs a network failure within the hour
def _res(at):
    return {"problems": [{"key": "in-collect|slot|failed", "job": "in-collect", "status": "failed", "at": at.isoformat(), "text": "collect failed (DNS)"}],
            "jobs": {"in-collect": {"runs": []}}}


def test_catchup_retries_a_network_failure_every_hour_but_other_failures_wait_six(conn):
    now = dt.datetime(2026, 12, 4, 12, 0, tzinfo=dt.UTC)
    at = now - dt.timedelta(hours=5)
    res = _res(at)
    # tried once an hour ago: a normal failure is not tried again (6 hours), a network failure is
    conn.execute("INSERT INTO catchup_runs (started_at, problems, jobs) VALUES (%s, %s::jsonb, '[]'::jsonb)", (now - dt.timedelta(hours=1), json.dumps(["in-collect|slot|failed"])))
    conn.commit()
    assert catchup.decide(conn, now, res=res)["action"] == "none"
    conn.execute("INSERT INTO network_events (at, host, kind, job) VALUES (%s, 'nse', 'dns', 'in-collect')", (at + dt.timedelta(minutes=5),))
    conn.commit()
    assert catchup.network_caused(conn, res["problems"][0])
    d = catchup.decide(conn, now, res=res)
    assert d["action"] == "queue" and d["jobs"]
    # ... but not twice in the same 45 minutes
    conn.execute("UPDATE catchup_runs SET started_at = %s", (now - dt.timedelta(minutes=20),))
    conn.commit()
    assert catchup.decide(conn, now, res=res)["action"] == "none"


# ====================================================================== 2. Trades advice marker
def test_a_quiet_evening_writes_a_run_marker_and_completeness_counts_the_run(conn, monkeypatch):
    conn.execute("INSERT INTO instruments (market, symbol, series, currency) VALUES ('IN', 'AAA', 'EQ', 'INR')")
    iid = conn.execute("SELECT id FROM instruments").fetchone()[0]
    for day in ("2026-11-17", "2026-11-18", "2026-11-19"):
        conn.execute("INSERT INTO ohlcv_daily (trade_date, instrument_id, open, high, low, close, source) VALUES (%s,%s,1,1,1,1,'t')", (day, iid))
    conn.commit()
    r = trade_advice.run_advice(conn, "IN")  # no trades, no holdings: a quiet evening, no advice row
    assert r["as_of"] == D("2026-11-19") and r["created"] == []
    assert conn.execute("SELECT count(*) FROM exit_advice").fetchone()[0] == 0
    assert conn.execute("SELECT as_of, created, source FROM advice_runs WHERE market = 'IN'").fetchall() == [(D("2026-11-19"), 0, "run")]
    trade_advice.mark_run(conn, "IN", D("2026-11-18"), 0)
    now = dt.datetime(2026, 11, 20, 9, 0, tzinfo=dt.UTC)
    t = next(i for i in completeness.evaluate(conn, now)["markets"]["IN"]["items"] if i["key"] == "trades")
    assert t["present"] == 2 and "missing" in t and "2026-11-18" not in t["missing"] and "2026-11-19" not in t["missing"]  # the run counts, not the advice rows


def test_a_marker_is_recovered_from_an_ok_trades_step_of_the_run_log(conn):
    conn.execute("INSERT INTO instruments (market, symbol, series, currency) VALUES ('IN', 'AAA', 'EQ', 'INR')")
    iid = conn.execute("SELECT id FROM instruments").fetchone()[0]
    for day in ("2026-11-18", "2026-11-19", "2026-11-20"):
        conn.execute("INSERT INTO ohlcv_daily (trade_date, instrument_id, open, high, low, close, source) VALUES (%s,%s,1,1,1,1,'t')", (day, iid))
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    pid = conn.execute("INSERT INTO job_runs (job, step, status, started_at) VALUES ('in-process', NULL, 'ok', %s) RETURNING id", (dt.datetime(2026, 11, 18, 19, 0, tzinfo=ist),)).fetchone()[0]
    conn.execute("INSERT INTO job_runs (job, step, parent_id, status, started_at) VALUES ('in-process', 'trades', %s, 'ok', %s)", (pid, dt.datetime(2026, 11, 18, 21, 0, tzinfo=ist)))
    conn.commit()
    got = trade_advice.backfill_runs(conn, "IN", [D("2026-11-18"), D("2026-11-19")])
    assert got["marked"] == [D("2026-11-18")] and got["unmatched"] == [D("2026-11-19")]  # no ok step that evening: not invented
    assert conn.execute("SELECT source FROM advice_runs WHERE as_of = '2026-11-18'").fetchone()[0] == "job_log"
    out = rebuild.rebuild_day(conn, "IN", D("2026-11-19"), ["trades"])
    assert out["trades"]["status"] == "lost"  # the advice of that evening cannot be recomputed and no run is on the log
    assert D("2026-11-19") in rebuild.lost_days(conn, "IN", "trades")


# ====================================================================== 1 / 6. point-in-time rebuilds
def test_mover_table_as_of_drops_later_sessions_and_purges_the_young_labels(stored, conn):  # noqa: F811
    t, _last = stored
    days = sorted(t["as_of"].unique())
    cut = pd.Timestamp(days[-30])
    full = mm.load_table(conn, "IN", 10, 5, step=1)
    pit = mm.load_table(conn, "IN", 10, 5, step=1, as_of=cut.date())
    assert pit["as_of"].max() == cut and full["as_of"].max() > cut  # nothing after the day being rebuilt
    young = sorted(pit["as_of"].unique())[-11:]  # horizon + 1 sessions: their labels were measured with prices after `cut`
    assert pit.loc[pit["as_of"].isin(young), "hit"].isna().all()
    older = pit[~pit["as_of"].isin(young)]
    assert older["hit"].notna().all() and len(older) > 0
    # the same old rows keep their labels in the full table: purging changed only what it had to
    both = older.merge(full[["as_of", "symbol", "hit"]], on=["as_of", "symbol"], suffixes=("", "_full"))
    assert (both["hit"] == both["hit_full"]).all()


def test_rally_rebuilt_for_a_past_session_uses_only_what_was_known_then(stored, conn):  # noqa: F811
    t, _last = stored
    days = sorted(t["as_of"].unique())
    past = pd.Timestamp(days[-40]).date()
    batches = conn.execute("SELECT count(*) FROM paper_batches").fetchone()[0]
    r = mm.run(conn, "IN", 10, as_of=past)
    assert r["ok"] and r["as_of"] == past, r
    row = conn.execute("SELECT as_of, note, params FROM mover_model_runs WHERE market = 'IN'").fetchone()
    assert row[0] == past and "Rebuilt point in time" in (row[1] or "") and row[2]["rebuilt_as_of"] == past.isoformat()
    assert conn.execute("SELECT count(*) FROM paper_batches").fetchone()[0] == batches  # a list written afterwards is not a forecast
    assert r["shadow"]["created"] is False
    again = mm.run(conn, "IN", 10, as_of=past)
    assert again.get("skipped") == "already scored" and conn.execute("SELECT count(*) FROM mover_model_runs WHERE market = 'IN'").fetchone()[0] == 1
    miss = mm.run(conn, "IN", 10, as_of=past + dt.timedelta(days=2))  # a day with no mover rows is refused, not scored as the nearest day
    assert not miss["ok"] and "no IN rows" in miss["reason"]


def test_pool_labels_are_purged_for_the_youngest_sessions():
    days = pd.date_range("2026-11-02", periods=20, freq="B")
    t = pd.DataFrame({"as_of": np.repeat(days, 2), "symbol": ["A", "B"] * 20, "hit": 1.0, "net": 0.1, "ret10": 0.05, "ret10_x": 0.01})
    p = pool_eval.purge_young_labels(t.copy(), 11)
    young = days[-11:]
    assert p.loc[p["as_of"].isin(young), ["hit", "net", "ret10", "ret10_x"]].isna().all().all()
    assert p.loc[~p["as_of"].isin(young), ["hit", "net", "ret10"]].notna().all().all()


def test_universe_extend_builds_the_snapshots_the_mover_table_was_waiting_for(conn):
    for i in range(3):
        conn.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type) VALUES ('IN', %s, 'EQ', 'INR', 'Stock')", (f"S{i}",))
    ids = [r[0] for r in conn.execute("SELECT id FROM instruments ORDER BY id").fetchall()]
    u = universes.get("IN", "IN_MOVER")
    days = [dt.date(2026, 9, 1) + dt.timedelta(days=k) for k in range(70) if (dt.date(2026, 9, 1) + dt.timedelta(days=k)).weekday() < 5]
    for day in days:
        for iid in ids:
            conn.execute("INSERT INTO ohlcv_daily (trade_date, instrument_id, open, high, low, close, volume, turnover, source) VALUES (%s,%s,50,50,50,50,1e7,%s,'t')",
                         (day, iid, 5e9))
    conn.commit()
    universes.build(conn, "IN", days[25], days[30], "IN_MOVER")  # snapshots stop at days[30]; prices go on to days[-1]
    assert max(r[0] for r in conn.execute("SELECT as_of FROM universe_snapshots WHERE universe = 'IN_MOVER'").fetchall()) == days[30]
    n = universes.extend(conn, "IN", "IN_MOVER")
    assert n > 0
    assert max(r[0] for r in conn.execute("SELECT as_of FROM universe_snapshots WHERE universe = 'IN_MOVER'").fetchall()) == days[-1]
    assert universes.extend(conn, "IN", "IN_MOVER") == 0  # up to date: nothing to do
    assert u.name == "IN_MOVER"


def test_mover_features_says_it_is_behind_when_prices_run_past_the_table(conn):
    conn.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type) VALUES ('IN', 'S0', 'EQ', 'INR', 'Stock')")
    iid = conn.execute("SELECT id FROM instruments").fetchone()[0]
    for day in ("2026-12-01", "2026-12-02", "2026-12-03"):
        conn.execute("INSERT INTO ohlcv_daily (trade_date, instrument_id, open, high, low, close, source) VALUES (%s,%s,1,1,1,1,'t')", (day, iid))
    conn.execute("INSERT INTO mover_daily (market, as_of, symbol, instrument_id) VALUES ('IN', '2026-12-01', 'S0', %s)", (iid,))
    conn.commit()
    assert mf.behind(conn, "IN") == (D("2026-12-01"), D("2026-12-03"))
    conn.execute("INSERT INTO mover_daily (market, as_of, symbol, instrument_id) VALUES ('IN', '2026-12-03', 'S0', %s)", (iid,))
    conn.commit()
    assert mf.behind(conn, "IN") is None


def test_a_day_that_cannot_be_rebuilt_is_lost_not_missing_and_a_rebuilt_day_is_present(conn):
    conn.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type) VALUES ('IN', 'S0', 'EQ', 'INR', 'Stock')")
    iid = conn.execute("SELECT id FROM instruments").fetchone()[0]
    conn.execute("INSERT INTO ohlcv_daily (trade_date, instrument_id, open, high, low, close, source) VALUES ('2026-11-19', %s, 1,1,1,1,'t')", (iid,))
    conn.commit()
    out = rebuild.rebuild_day(conn, "IN", D("2026-11-19"), ["pool", "observe"])
    assert out["pool"]["status"] == "lost" and out["observe"]["status"] == "lost"  # no features, no pool run to observe: nothing to rebuild from
    assert rebuild.lost_days(conn, "IN", "pool") == {D("2026-11-19")}
    nothing = rebuild.rebuild_day(conn, "IN", D("2026-11-16"), ["marks"])  # no prices at all: "fill the prices first", never marked lost
    assert nothing["marks"]["status"] == "failed" and "prices" in nothing["marks"]["detail"] and not rebuild.lost_days(conn, "IN", "marks")
    # the Data page: lost days count against the percentage but have no Fill button
    now = dt.datetime(2026, 11, 20, 9, 0, tzinfo=dt.UTC)
    cfg = sh.load_config()
    pool = next(i for i in completeness.evaluate(conn, now, cfg)["markets"]["IN"]["items"] if i["key"] == "pool")
    assert "2026-11-19" in pool["lost"] and "2026-11-19" not in pool["missing"] and pool["present"] == 0
    # once the day is there (rebuilt), it is present and no longer lost
    conn.execute("INSERT INTO pool_runs (market, as_of, params, models, picks, walk, top) VALUES ('IN', '2026-11-19', '{}', '{}', '[]', '{}', '[]')")
    conn.commit()
    pool = next(i for i in completeness.evaluate(conn, now, cfg)["markets"]["IN"]["items"] if i["key"] == "pool")
    assert "2026-11-19" not in pool["lost"] and pool["present"] == 1


def test_fill_kinds_for_the_rebuilds_are_whitelisted_and_build_the_rebuild_command():
    p = {"market": "IN", "dates": ["2026-11-20", "2026-11-19"]}
    assert completeness.fill_argv("marks", p) == ["rebuild", "--market", "IN", "--items", "marks", "--dates", "2026-11-19,2026-11-20"]
    assert completeness.fill_argv("pool", p)[4] == "pool,evaluator"
    assert completeness.fill_argv("mover-model", p)[4] == "rally" and completeness.fill_argv("observe", p)[4] == "observe"
    assert completeness.fill_argv("trades", p)[4] == "trades"
    with pytest.raises(KeyError):
        completeness.fill_argv("rebuild", p)  # only the whitelisted kinds


# ====================================================================== 7. world closes on a one-market holiday
def test_a_us_holiday_is_not_a_missing_world_close(conn):
    conn.execute("INSERT INTO world_series (series, name, region, kind, tz, close_time) VALUES "
                 "('SPX','S&P','US','price','America/New_York','16:00'), ('DJI','Dow','US','price','America/New_York','16:00'), "
                 "('NIFTY','Nifty','India','price','Asia/Kolkata','15:30'), ('N225','Nikkei','Asia','price','Asia/Tokyo','15:00'), ('UST10','10y','Rates','yield','America/New_York','17:00')")
    now = dt.datetime(2026, 11, 30, 9, 0, tzinfo=dt.UTC)
    cfg = sh.load_config()
    w = completeness.windows(conn, now, cfg)["IN"]
    thanks = D("2026-11-26")  # Thanksgiving: NSE is open, NYSE is shut
    assert thanks in w["sessions"]
    for day in w["sessions"]:
        for s in ("NIFTY", "N225") + (() if day == thanks else ("SPX", "DJI", "UST10")):
            conn.execute("INSERT INTO world_daily (series, trade_date, close, close_at, source) VALUES (%s,%s,1,%s,'t')", (s, day, dt.datetime.combine(day, dt.time(10), dt.UTC)))
    conn.commit()
    world = next(i for i in completeness.evaluate(conn, now, cfg)["markets"]["IN"]["items"] if i["key"] == "world")
    assert thanks.isoformat() not in world["missing"] and world["present"] == world["expected"]
    # the same day with the Asian close missing IS a gap: only the closed markets are excused
    conn.execute("DELETE FROM world_daily WHERE trade_date = %s AND series = 'N225'", (thanks,))
    conn.commit()
    world = next(i for i in completeness.evaluate(conn, now, cfg)["markets"]["IN"]["items"] if i["key"] == "world")
    assert thanks.isoformat() in world["missing"]


# ====================================================================== 3. news-extract: a budget, a breaker, a stop, progress, no wall-clock overrun
class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class SlowReader:
    """A reader whose items each take `secs` of (fake) time, or fail."""
    model = "fake"

    def __init__(self, clock, secs=60.0, fail=False):
        self.clock, self.secs, self.fail, self.n = clock, secs, fail, 0

    def available(self):
        return True, ""

    def extract(self, text):
        self.n += 1
        self.clock.t += self.secs
        if self.fail:
            raise nx.ReaderError("Ollama took longer than 90s for one item")
        return {"type": "other"}


def _planted_news(conn, n=30):
    conn.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type) VALUES ('IN', 'ORDERCO', 'EQ', 'INR', 'Stock')")
    iid = conn.execute("SELECT id FROM instruments").fetchone()[0]
    conn.execute("INSERT INTO universe_snapshots (universe, as_of, instrument_id, rank, avg_traded_value) VALUES ('IN_LIQ', %s, %s, 1, 1e9)", (dt.date.today(), iid))
    for k in range(n):
        conn.execute("INSERT INTO news_items (id, market, symbol, published_at, headline, source, kind) VALUES (%s,'IN','ORDERCO',now() - make_interval(mins => %s),%s,'nse','announcement')",
                     (f"n{k}", k, f"Receives order worth Rs {k + 1} crore"))
    conn.commit()


def test_the_time_budget_ends_the_run_cleanly_with_the_rest_left_for_next_time(conn, caplog):
    _planted_news(conn)
    clock = Clock()
    caplog.set_level(logging.INFO, logger="jineeei.research.news_extract")
    cfg = nx.load_config()
    cfg["extract"]["progress_every"] = 2
    r = nx.run_extraction(conn, "IN", SlowReader(clock, 60.0), None, limit=30, max_minutes=5, cfg=cfg, clock=clock, sleep=lambda s: None)
    assert r["read"] == 6 and "time budget of 5 minutes" in r["stopped"]  # 60 s an item: it stops after the budget, it is not killed in the middle
    assert r["pending_after"] and r["pending_after"] > 0
    assert any("2/30 read" in m for m in caplog.messages) and any("4/30 read" in m for m in caplog.messages)  # progress is logged
    seen = conn.execute("SELECT count(*) FROM news_catalyst_seen").fetchone()[0]
    assert seen == 6  # every item read is marked, so the next run starts where this one stopped
    r2 = nx.run_extraction(conn, "IN", SlowReader(Clock(), 1.0), None, limit=30, max_minutes=5, cfg=nx.load_config(), clock=Clock(), sleep=lambda s: None)
    assert r2["read"] == 24 and not r2["stopped"]


def test_a_reader_that_hangs_item_after_item_trips_the_breaker(conn):
    _planted_news(conn)
    clock = Clock()
    r = nx.run_extraction(conn, "IN", SlowReader(clock, 90.0, fail=True), None, limit=30, max_minutes=60, cfg=nx.load_config(), clock=clock, sleep=lambda s: None)
    assert r["read"] == 5 and r["failed"] == 5 and "failed 5 items in a row" in r["stopped"]  # 5 x 90 s, not 30 x 90 s


def test_a_stop_request_ends_the_run_after_the_item_in_hand(conn):
    _planted_news(conn)
    clock, flag = Clock(), {"stop": False}

    class Reader(SlowReader):
        def extract(self, text):
            if self.n == 2:
                flag["stop"] = True  # systemd sent SIGTERM during the third item
            return super().extract(text)

    r = nx.run_extraction(conn, "IN", Reader(clock, 1.0), None, limit=30, max_minutes=60, cfg=nx.load_config(), clock=clock, sleep=lambda s: None, stop=lambda: flag["stop"])
    assert r["read"] == 3 and "stopped on request" in r["stopped"]


def test_one_item_cannot_hold_the_run_longer_than_its_cap(monkeypatch):
    clock = {"t": 0.0}
    monkeypatch.setattr(nx.time, "monotonic", lambda: clock["t"])

    class Resp:
        def raise_for_status(self):
            pass

        def iter_content(self, n):
            for _ in range(5):  # a model that trickles one chunk every 30 s: each wait is short, the sum is not
                clock["t"] += 30.0
                yield b" "

        def close(self):
            pass

    monkeypatch.setattr(nx.requests, "post", lambda *a, **k: Resp())
    with pytest.raises(nx.ReaderError, match="longer than 90s"):
        nx.OllamaExtractor("m", timeout=90).extract("text")


def test_the_morning_budget_is_below_the_units_start_timeout():
    cfg = nx.load_config()["extract"]
    unit = next(p for p in (__import__("pathlib").Path(__file__).parent.parent / "deploy/systemd").glob("jineeei-news-extract-in.service")).read_text()
    start = int(next(ln for ln in unit.splitlines() if ln.startswith("TimeoutStartSec=")).split("=")[1].removesuffix("min"))
    assert cfg["morning_minutes"] < start  # the run must end by itself before systemd would kill it
    assert cfg["max_minutes"] + cfg["pass_minutes"] > start  # (the old setting: 60 + 25 minutes under a 25 minute timeout, killed every morning)


def test_a_partial_job_is_marked_partial_never_killed(conn, monkeypatch):
    from jineeei import jobrun

    monkeypatch.setattr(jobrun, "enabled", lambda: True)
    monkeypatch.setattr(jobrun, "_db", lambda: __import__("contextlib").nullcontext(conn))
    with jobrun.job("news-extract-in") as h:
        jobrun.partial("IN: time budget of 18 minutes used")
        h.rc = 0
    row = conn.execute("SELECT status, message FROM job_runs WHERE job = 'news-extract-in' AND step IS NULL").fetchone()
    assert row[0] == "partial" and "time budget" in row[1]


# ====================================================================== 5. SEC: fiscal Q4 by dates, foreign filers, ETNs
def _fact(start, end, val, form, filed, fp="Q1"):
    return {"start": start, "end": end, "val": val, "form": form, "filed": filed, "fp": fp, "fy": 2025}


def _facts(items_by_tag, taxonomy="us-gaap", unit="USD"):
    return {"facts": {taxonomy: {tag: {"units": {unit if "EarningsPerShare" not in tag else f"{unit}/shares": v}} for tag, v in items_by_tag.items()}}}


# a September fiscal year (Apple's shape): three 10-Q quarters, the 10-K's annual figure, and no fourth quarter anywhere
SEPT = _facts({
    "RevenueFromContractWithCustomerExcludingAssessedTax": [
        _fact("2024-09-29", "2024-12-28", 124.0, "10-Q", "2025-01-31"), _fact("2024-12-29", "2025-03-29", 95.0, "10-Q", "2025-05-02"),
        _fact("2025-03-30", "2025-06-28", 94.0, "10-Q", "2025-08-01"), _fact("2024-09-29", "2025-03-29", 219.0, "10-Q", "2025-05-02"),  # six months: skipped
        _fact("2024-09-29", "2025-09-27", 416.0, "10-K", "2025-10-31")],
    "NetIncomeLoss": [
        _fact("2024-09-29", "2024-12-28", 36.0, "10-Q", "2025-01-31"), _fact("2024-12-29", "2025-03-29", 24.0, "10-Q", "2025-05-02"),
        _fact("2025-03-30", "2025-06-28", 23.0, "10-Q", "2025-08-01"), _fact("2024-09-29", "2025-09-27", 112.0, "10-K", "2025-10-31")],
    "EarningsPerShareDiluted": [
        _fact("2024-09-29", "2024-12-28", 2.4, "10-Q", "2025-01-31"), _fact("2024-12-29", "2025-03-29", 1.6, "10-Q", "2025-05-02"),
        _fact("2025-03-30", "2025-06-28", 1.5, "10-Q", "2025-08-01"), _fact("2024-09-29", "2025-09-27", 7.5, "10-K", "2025-10-31")],
})


def test_a_september_fiscal_year_gets_its_fourth_quarter_from_the_annual_figure_by_dates():
    p = sec.parse_companyfacts(SEPT)
    assert sec.filer_kind(p["forms"]) == "domestic" and len(p["quarters"]) == 3 and len(p["annual"]) == 1  # the 6-month total is not a quarter
    q4 = sec.derive_q4(p["quarters"], p["annual"])
    assert list(q4) == ["2025-09-27"]
    r = q4["2025-09-27"]
    assert r["start"] == "2025-06-29" and r["revenue"]["val"] == pytest.approx(416 - 124 - 95 - 94) and r["net_profit"]["val"] == pytest.approx(112 - 36 - 24 - 23)
    assert r["eps"]["val"] == pytest.approx(7.5 - 2.4 - 1.6 - 1.5)
    qrows, arows = sec.fact_rows("AAPL", p, D("2025-12-06"))
    assert max(r[2] for r in qrows) == D("2025-09-27") and len(qrows) == 4 and arows[0][2] == D("2025-09-27")
    assert not sec.is_stale(qrows, D("2025-12-06")) and sec.is_stale([], D("2025-12-06"))  # it no longer counts as a quarter behind


def test_a_reported_fourth_quarter_is_not_derived_again():
    items = {"NetIncomeLoss": [_fact("2024-10-01", "2024-12-31", 1.0, "10-Q", "2025-02-01"), _fact("2025-01-01", "2025-03-31", 1.0, "10-Q", "2025-05-01"),
                               _fact("2025-04-01", "2025-06-30", 1.0, "10-Q", "2025-08-01"), _fact("2025-07-01", "2025-09-30", 1.0, "10-Q", "2025-11-01"),
                               _fact("2024-10-01", "2025-09-30", 4.0, "10-K", "2025-11-20")]}
    p = sec.parse_companyfacts(_facts(items))
    assert sec.derive_q4(p["quarters"], p["annual"]) == {}  # four quarters are already there: nothing to derive


def test_a_foreign_filer_is_read_for_its_annual_figures_and_marked_annual_only(conn):
    ifrs = _facts({"Revenue": [_fact("2024-01-01", "2024-12-31", 90.0e9, "20-F", "2025-04-10", "FY")],
                   "ProfitLossAttributableToOwnersOfParent": [_fact("2024-01-01", "2024-12-31", 36.0e9, "20-F", "2025-04-10", "FY")],
                   "DilutedEarningsLossPerShare": [_fact("2024-01-01", "2024-12-31", 8.3, "20-F", "2025-04-10", "FY")]}, taxonomy="ifrs-full", unit="TWD")
    p = sec.parse_companyfacts(ifrs)
    assert p["taxonomy"] == "ifrs-full" and sec.filer_kind(p["forms"]) == "foreign" and p["currency"] == "TWD"
    qrows, arows = sec.fact_rows("TSM", p, D("2026-12-06"))
    assert qrows == [] and arows[0][4] == 90.0e9 and arows[0][7] == "TWD" and arows[0][8] == "20-F"  # annual, in its own currency, from the 20-F

    class Client:
        def get(self, url):
            return ifrs

    res = sec.company_facts(conn, Client(), "TSM", 1046179, D("2026-12-06"))
    assert res["kind"] == "foreign" and res["annual"] == 1 and not res["interim"]
    assert conn.execute("SELECT kind, interim, note FROM sec_filers WHERE symbol = 'TSM'").fetchone() == ("foreign", False, "foreign filer: annual only")
    assert conn.execute("SELECT revenue FROM annual_results WHERE symbol = 'TSM'").fetchone()[0] == 90.0e9
    assert conn.execute("SELECT count(*) FROM quarterly_results WHERE symbol = 'TSM'").fetchone()[0] == 0


def test_a_foreign_filer_with_usd_interim_figures_keeps_its_quarters(conn):
    items = {"Revenues": [_fact("2025-07-01", "2025-09-30", 5.0e9, "6-K", "2025-11-10", "Q3"), _fact("2025-04-01", "2025-06-30", 4.0e9, "6-K", "2025-08-10", "Q2")]}

    class Client:
        def get(self, url):
            return _facts(items)

    res = sec.company_facts(conn, Client(), "BABA", 1577552, D("2026-12-06"))
    assert res["kind"] == "foreign" and res["interim"] and res["quarters"] == 2
    assert conn.execute("SELECT source FROM quarterly_results WHERE symbol = 'BABA' LIMIT 1").fetchone()[0] == "sec_facts"


def test_the_fallback_reads_every_short_company_and_one_failure_does_not_stop_the_rest(conn):
    class Client:
        def get(self, url):
            if "CIK0000000001" in url:
                raise RuntimeError("boom")
            return SEPT

    r = sec.fallback(conn, Client(), {"BAD": 1, "AAPL": 320193, "V": 1403161}, D("2026-12-06"))
    assert r["read"] == 2 and r["failed"] == ["BAD: RuntimeError"] and r["quarters"] >= 8
    assert conn.execute("SELECT count(*) FROM quarterly_results WHERE symbol IN ('AAPL', 'V')").fetchone()[0] == 8
    again = sec.fallback(conn, Client(), {"AAPL": 320193}, D("2026-12-06"))
    assert again["read"] == 0  # already read today


def test_an_etn_is_not_a_stock_and_is_left_out_of_the_coverage(conn):
    assert us_reference.classify({"symbol": "GDXU", "name": "MicroSectors Gold Miners ETNs due 2038", "assetType": "Stock"}) != "Stock"
    assert us_reference.classify({"symbol": "AAPL", "name": "Apple Inc. Common Stock", "assetType": "Stock"}) == "Stock"
    conn.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type, name) VALUES ('US', 'GDXU', '', 'USD', 'Stock', 'MicroSectors Gold Miners ETNs'), "
                 "('US', 'AAPL', '', 'USD', 'Stock', 'Apple Inc. Common Stock')")
    conn.commit()
    assert us_reference.reclassify_non_common(conn) == 1
    assert conn.execute("SELECT asset_type FROM instruments WHERE symbol = 'GDXU'").fetchone()[0] != "Stock"
    assert conn.execute("SELECT asset_type FROM instruments WHERE symbol = 'AAPL'").fetchone()[0] == "Stock"


def test_us_fundamentals_coverage_excludes_etns_and_annual_only_foreign_filers(conn):
    conn.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type) VALUES ('US', 'AAA', '', 'USD', 'Stock'), ('US', 'TSM', '', 'USD', 'Stock'), ('US', 'GDXU', '', 'USD', 'ETF')")
    ids = dict(conn.execute("SELECT symbol, id FROM instruments").fetchall())
    now = dt.datetime(2026, 12, 3, 22, 0, tzinfo=dt.UTC)
    cfg = sh.load_config()
    end = completeness.windows(conn, now, cfg)["US"]["end"]
    for s, rank in (("AAA", 1), ("TSM", 2), ("GDXU", 3)):
        conn.execute("INSERT INTO universe_snapshots (universe, as_of, instrument_id, rank, avg_traded_value) VALUES ('US_LIQ', %s, %s, %s, 1e9)", (end, ids[s], rank))
    conn.execute("INSERT INTO quarterly_results (market, symbol, period_end, consolidated, revenue, available_on, source) VALUES ('US', 'AAA', '2026-09-30', FALSE, 1, '2026-11-01', 't')")
    conn.execute("INSERT INTO sec_filers (symbol, kind, interim, checked_on, note) VALUES ('TSM', 'foreign', FALSE, '2026-12-01', 'foreign filer: annual only')")
    conn.commit()
    f = next(i for i in completeness.evaluate(conn, now, cfg)["markets"]["US"]["items"] if i["key"] == "fundamentals")
    assert f["expected"] == 1 and f["present"] == 1 and "annual figures only" in f["note"]  # AAA only: no ETN, no foreign filer without quarters


def test_the_evaluator_reads_the_pool_run_of_the_day_it_rebuilds_not_a_later_one(conn):
    from jineeei.research import evaluator

    for day, sym in (("2026-11-18", "OLD"), ("2026-11-20", "NEW")):
        conn.execute("INSERT INTO pool_runs (market, as_of, created_at, params, models, picks, walk, top) VALUES ('IN', %s, %s, '{}', '{}', %s::jsonb, '{}', '[]')",
                     (day, day, json.dumps([{"symbol": sym, "scored": True, "chosen": True}])))
    conn.commit()
    info, _run = evaluator.pool_targets(conn, "IN", D("2026-11-19"), point_in_time=True)
    assert set(info) == {"OLD"}  # the run of the 20th did not exist on the 19th
    info, _run = evaluator.pool_targets(conn, "IN", D("2026-11-20"))
    assert "NEW" in info


def test_the_rebuild_command_is_a_known_job_and_refuses_an_unknown_item(capsys):
    from jineeei import cli

    args = cli.build_parser().parse_args(["rebuild", "--market", "IN", "--items", "marks,nonsense", "--dates", "2026-11-19"])
    assert cli.cmd_rebuild(args) == 2 and "unknown item" in capsys.readouterr().out
    assert "rebuild" in cli._JOBS
