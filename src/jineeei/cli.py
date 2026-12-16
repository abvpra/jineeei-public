"""`jineeei` command line.

jineeei migrate                         apply DB migrations
jineeei reference                       Nifty 100, NSE holidays, US instrument master
jineeei universe [--market] [--from A]  point-in-time liquidity universes (IN_LIQ, US_LIQ)
jineeei nse-eod [--date D | --from A --to B] [--force]
jineeei nse-fiidii
jineeei us-eod [--from A --to B] [--include-delisted]
jineeei check-gaps [--market IN|US|all] [--days 30]
jineeei fundamentals [--market] [--symbols A,B] [--history N]   P/E, results, holdings (weekly)
jineeei news [--market] [--days 3]       store recent news / filings
jineeei us-events [--from A --to B] [--no-sec]   US results / dividend dates (day-before-event part)
jineeei marks [--market] [--no-backtest] score the liquid universes (Prediction page)
jineeei predict-eval [--market] [--months 12] [--horizons 1,5,20] [--model NAME] [--weights k=v,..]
                                         test marks against later price moves, day by day
jineeei verdicts [--market IN|US|all] [--study S]   the history studies in order, one stored verdict board (weekly/manual)
jineeei holdings [list|move|mode|incident|remove] --market IN --symbols A,B [--mode thesis] [--yes]
                                         Existing holdings: move open Trades positions in, exit mode, incident notes
jineeei features [--market] [--from A --to B] [--rebuild] [--no-marks]
                                         daily feature table + labels for the ML brain
jineeei us-vix                           US VIX daily closes (Cboe, FRED fallback) for the regime features
jineeei world                            world markets daily closes (19 series) into world_daily
jineeei world-study                      lead-lag study: does one market predict another?
jineeei news-extract / news-morning      news catalysts: read filings, 08:40 card; news-study, news-intraday-study, news-minute-study, movers-explained
jineeei catalyst-intraday-freeze / -score / -record
                                         catalyst-intraday paper test (owner's rule): 09:10 frozen list, after-close simulation, record + 30-trade review
jineeei signals [--market] [--rebuild]  copy Marks / Movers rules into the signals registry
jineeei baskets [--market] [--top 5] [--target 10] [--horizon 15] [--signals a,b] [--max-ret5 X]
                                         weekly top-N baskets of every signal vs base rate and luck
jineeei business-updates [--budget 40] [--nightly] [--since A] [--symbols A,B] [--status]
                                         read monthly sales / turnover and provisional business updates (PDFs, slowly)
jineeei nowcast [--growth 0.25] [--no-accel] [--no-margin] [--to-pool] [--save DIR]
                                         guess results from those updates: accuracy, history test, stocks now
jineeei news-backfill [--market] [--months 24] [--from A --to B]
                                         past news / filings as training examples (slow, resumable)
jineeei prep-check                       server + data readiness before installing the ML models
jineeei predictions-score                score the owner's open forecasts against the stored bars (nightly)
jineeei pool                             fill the Recommended pool and let the models rank it (nightly)
jineeei ml-challengers --market IN|US [--horizon 5|10]   report only: TabICL / TabPFN vs the mover model's walk-forward (by hand, no timer)
jineeei evaluate [--symbols A,B] [--hold 20] [--detail]   Evaluator: checklist + 0-100 mark for the pool and top list
jineeei lanes [--market] [--set LANE --status S --reason "why"] [--log]   lane registry: what is trusted (owner changes only)
jineeei trades [--market IN|US|both] [--notify|--no-notify]   Trades step now: sell advice, next buy day, Telegram messages
jineeei exit-study [--market] [--years 5] [--save DIR]   same entries, different exits; proposes exits.toml v1 (never applied)
jineeei manager-watch --market IN|US    every minute while open: the AI manager's paper fills on live data (timers)
jineeei trades-watch --market IN|US     every 15 min while the market is open: alert when a trade reaches a level (timers)
jineeei trades-morning --market IN|US   before the open: today's buy day and sell advice still waiting (timers)
jineeei fundamentals-trickle [--status|--resume]   India fundamentals slowly (background)
jineeei nse-probe SYMBOL                 show what NSE returns, to fix a parser
jineeei collect-in | collect-us         data gathering (prices, corporate actions, news, events, VIX, gap check)
jineeei process-in | process-us         data processing (Marks, paper, features, Recommended pool + models, signals)
jineeei daily-in | daily-us             both halves in a row, for a manual full refresh
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import logging
import os
import sys
from zoneinfo import ZoneInfo

from . import jobrun, notify, windows
from .calendars import expected_sessions
from .chains import (
    FORTNIGHTLY_JOBS,  # noqa: F401  (the study chains, see chains.py; the tests read them from here)
    WEEKLY_JOBS,
)
from .checks import gaps
from .config import get_settings
from .db import connect, migrate

log = logging.getLogger("jineeei")
CATCHUP_DAYS = 10


def _date(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


def _present_dates(conn, market: str, start: dt.date, end: dt.date) -> set[dt.date]:
    return {
        d
        for (d,) in conn.execute(
            "SELECT DISTINCT o.trade_date FROM ohlcv_daily o JOIN instruments i "
            "ON i.id = o.instrument_id WHERE i.market = %s AND o.trade_date BETWEEN %s AND %s",
            (market, start, end),
        )
    }


# ------------------------------------------------------------------ commands


def cmd_migrate(args) -> int:
    with connect() as conn:
        applied = migrate(conn)
    print("applied:", applied or "nothing (up to date)")
    return 0


def cmd_reference(args) -> int:
    """India: Nifty 100 + holidays. US: instrument master + pinned lists. Each part independent."""
    rc = _guarded("nifty100", cmd_reference_nifty, args)
    rc |= _guarded("nse-holidays", cmd_nse_holidays, args)
    rc |= _guarded("nse-equity-list", cmd_nse_equity_list, args)
    rc |= _guarded("us-reference", cmd_us_reference, args)
    return rc


def cmd_nse_holidays(args) -> int:
    from .collectors import nse_reference
    from .http import NseClient

    with connect() as conn:
        nse_reference.collect_holidays(conn, NseClient())
    return 0


def cmd_nse_corp_actions(args) -> int:
    from .collectors import nse_corp_actions
    from .http import NseClient

    today = dt.date.today()
    start = getattr(args, "from_", None) or today - dt.timedelta(days=30)
    end = getattr(args, "to", None) or today + dt.timedelta(days=60)  # announced ex-dates
    with connect() as conn:
        n = nse_corp_actions.collect(conn, NseClient(), start, end)
    log.info("corporate actions %s..%s: %d stored", start, end, n)
    return 0


def cmd_nse_equity_list(args) -> int:
    from .collectors import nse_reference
    from .http import NseClient

    with connect() as conn:
        nse_reference.collect_equity_list(conn, NseClient())
    return 0


def cmd_us_reference(args) -> int:
    from .collectors import us_eod, us_reference

    with connect() as conn:
        us_eod.sync_us_universe(conn)
        us_reference.collect(conn)
    return 0


def _us_listing_stale(conn, max_age_days: int = 7) -> bool:
    last = conn.execute(
        "SELECT max(finished_at) FROM ingest_runs WHERE collector = 'us_listing' AND status = 'ok'"
    ).fetchone()[0]
    return last is None or (dt.datetime.now(dt.UTC) - last).days >= max_age_days


def cmd_nse_eod(args) -> int:
    from .collectors import nse_eod
    from .http import NseClient

    client = NseClient()
    with connect() as conn:
        if args.date:
            plan = {args.date: nse_eod.PARTS}
        else:
            # NSE files only exist after the close, so always trying today is safe.
            end = args.to or dt.datetime.now(ZoneInfo("Asia/Kolkata")).date()
            start = args.from_ or end - dt.timedelta(days=CATCHUP_DAYS)
            days = expected_sessions(conn, "IN", start, end)
            if args.force:
                plan = {d: nse_eod.PARTS for d in days}
            else:
                # Each file is checked on its own, so a day with prices but no index closes
                # (or the reverse) is retried for the missing file only.
                have = {
                    "eod": _present_dates(conn, "IN", start, end),
                    "index": {
                        d
                        for (d,) in conn.execute(
                            "SELECT DISTINCT trade_date FROM index_daily "
                            "WHERE market = 'IN' AND trade_date BETWEEN %s AND %s",
                            (start, end),
                        )
                    },
                }
                plan = {d: tuple(p for p in nse_eod.PARTS if d not in have[p]) for d in days}
                plan = {d: parts for d, parts in plan.items() if parts}
        log.info("NSE EOD: %d day(s) to fetch", len(plan))
        not_published, failed = [], []
        for d, parts in plan.items():
            for part, (status, msg) in nse_eod.collect_day(conn, client, d, parts).items():
                if status == "not_published":
                    not_published.append(f"{d} {part}")
                elif status == "error":
                    failed.append(f"{d} {part}: {msg}")
        if not args.date:
            special = nse_eod.fetch_special_sessions(conn, client, start, end)
            if special:
                log.info("special sessions added: %s", ", ".join(map(str, special)))
        if not_published and not args.date:
            log.warning("not published: %s", ", ".join(not_published))
        if failed:
            log.error("NSE failed for %d file(s):\n  %s", len(failed), "\n  ".join(failed))
            if args.date:
                raise RuntimeError(failed[0])
            return 1
    return 0


def cmd_nse_fiidii(args) -> int:
    from .collectors import nse_fii_dii
    from .http import NseClient

    with connect() as conn:
        nse_fii_dii.collect(conn, NseClient())
    return 0


def cmd_us_eod(args) -> int:
    from .collectors import us_eod

    with connect() as conn:
        end = args.to or gaps.latest_published("US")
        start = args.from_ or end - dt.timedelta(days=CATCHUP_DAYS)
        if not args.from_ and not args.force:
            expected = expected_sessions(conn, "US", start, end)
            todo = sorted(set(expected) - us_eod.complete_dates(conn, start, end))
            if not todo:
                log.info("US EOD up to date through %s", end)
                return 0
            start = todo[0]
            log.info("US EOD: %d incomplete session(s) from %s", len(todo), start)
        # Chunk long backfills by year so each run is a manageable, resumable unit.
        cursor = start
        while cursor <= end:
            chunk_end = min(end, dt.date(cursor.year, 12, 31))
            us_eod.collect_range(
                conn, cursor, chunk_end, include_delisted=getattr(args, "include_delisted", False)
            )
            cursor = chunk_end + dt.timedelta(days=1)
    return 0


def cmd_universe(args) -> int:
    from . import universes

    name = getattr(args, "universe", None)
    markets = ["IN", "US"] if args.market == "all" else [args.market]
    if name:  # an optional universe belongs to one market
        markets = [universes.OPTIONAL[name].market]
    with connect() as conn:
        for m in markets:
            if getattr(args, "from_", None):
                end = args.to or dt.date.today()
                cursor = args.from_
                while cursor <= end:  # yearly chunks keep memory modest
                    chunk_end = min(end, dt.date(cursor.year, 12, 31))
                    n = universes.build(conn, m, cursor, chunk_end, name, getattr(args, "min_adv", None))
                    log.info("%s universe %s %s..%s: %d rows", m, name or "", cursor, chunk_end, n)
                    cursor = chunk_end + dt.timedelta(days=1)
                continue
            today = dt.date.today()
            todo = universes.missing_dates(conn, m, today - dt.timedelta(days=30), today, name)
            for d in todo:
                universes.build(conn, m, d, d, name, getattr(args, "min_adv", None))
            log.info("%s universe %s: %d new snapshot day(s)", m, name or "", len(todo))
    return 0


def cmd_check_gaps(args) -> int:
    markets = ["IN", "US"] if args.market == "all" else [args.market]
    all_ok = True
    with connect() as conn:
        for m in markets:
            rep = gaps.check(conn, m, days=args.days)
            gaps.save(conn, rep)
            print(rep.summary())
            if not rep.ok:
                # inside a collect job only incomplete prices count as a problem: bad prints, FII/DII gaps and exchange events are reported but never make
                # the job "partial" or hold back processing
                all_ok = all_ok and not (rep.blocking if getattr(args, "blocking_only", False) else True)
                notify.send(rep.summary())
            elif args.notify_ok:
                notify.send(rep.summary())
    return 0 if all_ok else 2


def cmd_collect_in(args) -> int:
    """India data gathering: prices, indices, FII/DII, corporate actions, universe, news, gap check."""
    with jobrun.job("in-collect") as h:
        h.rc = _collect_in(args)
        return h.rc


def _collect_in(args) -> int:
    rc = 0
    day = windows.window_key("IN")  # these steps run once per India calendar day when a timer or the catch-up starts the job (a button press runs them)
    rc |= _guarded_once("nifty100", cmd_reference_nifty, args, day)
    rc |= _guarded("nse-eod", cmd_nse_eod, argparse.Namespace(date=None, to=None, from_=None, force=False))  # one file per session, already skips days it has
    rc |= _guarded("nse-fiidii", cmd_nse_fiidii, args)
    rc |= _guarded_once("nse-corp-actions", cmd_nse_corp_actions, argparse.Namespace(from_=None, to=None), day)
    rc |= _guarded(
        "in-universe", cmd_universe, argparse.Namespace(market="IN", from_=None, to=None)
    )
    rc |= _once_step("news", cmd_news, argparse.Namespace(market="IN", days=3), windows.window_key("IN", half_day=True))
    # business-update PDFs per night (slow on purpose): the last 60 days first, then a capped slice of the
    # older backlog; low-confidence numbers are announced once. A failure here doesn't fail the job
    _guarded_once("business-updates", cmd_business_updates,
                  argparse.Namespace(budget=None, since=None, symbols=None, status=False, nightly=True), day)  # fmt: skip
    rc |= jobrun.run_step("check-gaps", cmd_check_gaps, argparse.Namespace(market="IN", days=30, notify_ok=args.notify_ok, blocking_only=True))
    notify.heartbeat("in", rc == 0)
    return rc


def cmd_process_in(args) -> int:
    """India data processing on what was collected: Marks, paper lists, prediction test, features,
    Recommended pool + models, signals and baskets, forecast scoring."""
    with jobrun.job("in-process") as h:
        h.rc = _process("IN", args)
        return h.rc


def _process(market: str, args) -> int:
    """The processing steps for one market, each logged as a step of the job."""
    m = market
    rc = 0
    rc |= jobrun.run_step("marks", cmd_marks, argparse.Namespace(market=m, no_backtest=False))
    rc |= _guarded(f"paper-{m.lower()}", cmd_paper, argparse.Namespace(market=m, create="auto"))
    rc |= jobrun.run_step("predict-eval", _predict_eval_nightly, m)
    rc |= _features_nightly(m)
    rc |= _pool_nightly(m)
    jobrun.run_step("mybook-screen", _mybook_screen_nightly, m)  # guarded: this market's My Book candidates, never part of the return code
    if m == "IN" and _radar_due():
        jobrun.run_step("mybook-radar", _mybook_radar_nightly, m)  # guarded; Mon / Wed / Fri only (both markets' theme radar)
    _movers_nightly(m)  # guarded: the daily "Before the rally" scoring and the Evaluator marks of its picks, never part of the return code
    jobrun.run_step("observe", _observe_nightly, m)  # guarded, and never part of the return code
    jobrun.run_step("stock-verdicts", _stock_verdicts_nightly, m)  # guarded: scores the Chat tab's stored verdicts, never part of the return code
    rc |= _signals_nightly(m)
    rc |= _guarded("predictions", cmd_predictions_score, args)
    jobrun.run_step("lockups", _lockups_nightly, m)
    if m == "IN":
        jobrun.run_step("groww", _groww_nightly, m)  # guarded; before the Trades step so tonight's advice sees today's broker fills
    jobrun.run_step("trades", _trades_nightly, m)  # guarded, and never part of the return code
    jobrun.run_step("swing", _swing_nightly, m)
    jobrun.run_step("catalyst", _catalyst_nightly, m)
    jobrun.run_step("news-catalysts", _news_nightly, m)  # guarded, and never part of the return code
    if m == "IN":
        jobrun.run_step("world-score", _world_score_nightly, m)  # guarded: tonight's world lead-lag scoring from the stored fitted models
    notify.heartbeat("in_process" if m == "IN" else "us_process", rc == 0)
    return rc


def cmd_daily_in(args) -> int:
    """Everything for India, collection then processing (the timers run the two halves separately)."""
    return cmd_collect_in(args) | cmd_process_in(args)


def cmd_collect_us(args) -> int:
    """US data gathering: listing, bars, universe, news, results/dividend dates, VIX, gap check."""
    with jobrun.job("us-collect") as h:
        h.rc = _collect_us(args)
        return h.rc


def _collect_us(args) -> int:
    rc = 0
    with connect() as conn:
        stale = _us_listing_stale(conn)
    if stale:
        rc |= _guarded("us-reference", cmd_us_reference, args)
    rc |= _guarded("us-eod", cmd_us_eod, argparse.Namespace(to=None, from_=None, force=False))
    rc |= _guarded("us-stitch", cmd_new_listings,
                   argparse.Namespace(market="US", lockups=False, stitch=True, set_kind=None, symbol=None))  # fmt: skip
    rc |= _guarded(
        "us-universe", cmd_universe, argparse.Namespace(market="US", from_=None, to=None)
    )
    rc |= _once_step("news", cmd_news, argparse.Namespace(market="US", days=3), windows.window_key("US", half_day=True))
    rc |= _guarded_once("us-events", cmd_us_events, argparse.Namespace(from_=None, to=None, no_sec=False), windows.window_key("US"))
    rc |= _guarded("us-vix", cmd_us_vix, args)
    rc |= jobrun.run_step("check-gaps", cmd_check_gaps, argparse.Namespace(market="US", days=30, notify_ok=args.notify_ok, blocking_only=True))
    notify.heartbeat("us", rc == 0)
    return rc


def cmd_process_us(args) -> int:
    """US data processing: same steps as process-in on the US data."""
    with jobrun.job("us-process") as h:
        h.rc = _process("US", args)
        return h.rc


def cmd_daily_us(args) -> int:
    """Everything for the US, collection then processing."""
    return cmd_collect_us(args) | cmd_process_us(args)


def cmd_reference_nifty(args) -> int:
    from .collectors import nse_reference
    from .http import NseClient

    with connect() as conn:
        nse_reference.collect_nifty100(conn, NseClient())
    return 0


def cmd_research_check(args) -> int:
    import datetime as dt
    import json
    from pathlib import Path

    from .research import check

    text, problems = check.run(years=args.years)
    print(text)
    if args.save:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        # Structured findings for the dashboard, next to the report.
        out.with_suffix(".json").write_text(json.dumps({
            "finished": dt.datetime.now().isoformat(timespec="minutes"),
            "years": args.years,
            "problems": [{"text": str(p), "fix": getattr(p, "fix", None)} for p in problems],
        }, indent=1))  # fmt: skip
    # 2 = finished, with findings to look at (1 is reserved for a crash)
    return 2 if problems else 0


def cmd_movers(args) -> int:
    import json
    from pathlib import Path

    from .research import data, movers

    p = movers.Params(target=args.target, stop=args.stop, top=args.top, horizon=args.horizon)
    conn = data.research_connection()
    try:
        for m in _markets(args):
            if args.horizons:  # the short-term reversal rules at several holding periods
                hs = tuple(int(x) for x in args.horizons.split(",") if x.strip())
                r = movers.horizon_scan(conn, m, hs, years=args.years, p=movers.Params(
                    target=args.target if args.target != 0.10 else 0.04, stop=args.stop if args.stop != 0.05 else 0.04,
                    top=args.top, step=3))  # fmt: skip
                print(movers.horizon_text(r))
                print()
                if args.save:
                    out = Path(args.save).expanduser() / f"movers-horizons-{m}.json"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(json.dumps(r, default=str))
                continue
            r = movers.run(conn, m, years=args.years, p=p)
            print(movers.text_report(r))
            print()
            if args.save and r.get("ok"):
                out = Path(args.save).expanduser() / f"movers-{m}.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(r, default=str))
    finally:
        conn.close()
    return 0


def cmd_entry_timing(args) -> int:
    """Phase B of the Recommended hub: do picks dip after we buy, and would another entry have done better?
    Prints the tables, writes entry-timing-{IN,US}.json and entry-proposed.toml (approved = false) to --save."""
    import json
    from pathlib import Path

    from .config import CONFIG_DIR
    from .research import data, entry_timing, movers

    p = movers.Params(target=args.target, stop=args.stop, top=args.top, horizon=args.horizon, step=args.step)
    conn = data.research_connection()
    results: dict[str, dict] = {}
    out = Path(args.save).expanduser()
    try:
        for m in _markets(args):
            r = entry_timing.run(conn, m, years=args.years, p=p, v0=args.v0_exit, sample=args.sample)
            print(entry_timing.text_report(r))
            print()
            if r.get("ok"):
                results[m] = r
                out.mkdir(parents=True, exist_ok=True)
                (out / f"entry-timing-{m}.json").write_text(json.dumps(r, default=str))
    finally:
        conn.close()
    if results:
        text = entry_timing.config_text(results)
        out.mkdir(parents=True, exist_ok=True)
        (out / "entry-proposed.toml").write_text(text)
        print(f"Proposal written to {out / 'entry-proposed.toml'} (approved = false). To apply it, copy it to config/entry.toml and set approved = true.")
        if args.write_config or args.approve:
            (CONFIG_DIR / "entry.toml").write_text(text.replace("approved = false", "approved = true", 1) if args.approve else text)
            print(f"Also written to {CONFIG_DIR / 'entry.toml'} - " + ("APPROVED: the Recommended stage chips and hints now use it." if args.approve
                  else "still approved = false until you run `jineeei entry-approve`."))
    return 0


def cmd_entry_approve(args) -> int:
    """Owner's switch for config/entry.toml (written by `entry-timing --write-config`): approved = true (or false with --off)."""
    from .config import CONFIG_DIR

    f = CONFIG_DIR / "entry.toml"
    if not f.exists():
        print(f"{f} does not exist yet: run `jineeei entry-timing --market all --save '~/reports' --write-config` first.")
        return 1
    want, was = ("false", "true") if args.off else ("true", "false")
    text = f.read_text()
    if f"approved = {want}" in text:
        print(f"{f} already says approved = {want}.")
        return 0
    f.write_text(text.replace(f"approved = {was}", f"approved = {want}", 1))
    print(f"{f}: approved = {want}." + ("" if args.off else " Restart the web service so the page picks it up (jineeei-web)."))
    return 0


def cmd_verdicts(args) -> int:
    """Focus plan section 7: runs the history studies in order, each in its own process, prints and stores one summary.
    Research > Verdicts shows the newest result per study and lane. Weekly or by hand; nothing is ever applied."""
    from .research import verdicts

    rc = 0
    for m in _markets(args):
        try:
            res = verdicts.run(m, [args.study] if args.study else None)
            print()
            print(res["summary"])
            print()
            if any(s["status"] != "ok" for s in res["steps"]):
                rc = 1
        except Exception as e:
            log.exception("verdicts %s failed", m)
            notify.send(f"❌ Jineeei verdicts {m} failed: {type(e).__name__}: {e}"[:1000])
            rc = 1
    return rc


def cmd_verdicts_step(args) -> int:
    """One study of the verdict board, run by `verdicts` as its own process. Stores its rows; a failure is stored as a row."""
    from .research import verdicts

    n = verdicts.run_and_store(args.market, args.study, args.run_id)
    print(f"verdicts-step {args.market} {args.study}: {n} rows")
    return 0


def cmd_holdings(args) -> int:
    """Focus plan section 6: move open Trades positions to Existing holdings (keeping the buy price and date), or change a
    holding's exit mode. `holdings move --symbols A,B` shows what it would do unless `--yes` is given."""
    from .research import thesis_exit, trade_advice, trades

    syms = [s for s in (args.symbols or "").split(",") if s.strip()]
    with connect() as conn:
        if args.action == "move":
            if not syms:
                print("Give --symbols A,B,C (open Trades positions to move).")
                return 2
            if not args.yes:
                acct = trades.need_account(conn, args.market)
                for t in trades.open_trades(conn, acct["id"]):
                    if t["symbol"] in {s.upper().strip() for s in syms}:
                        print(f"would move {t['symbol']}: {t['qty_open']:g} bought {t['opened_on']} at {t['entry_avg']:g} -> Existing holdings, {args.mode} mode")
                print("Nothing changed. Add --yes to do it.")
                return 0
            for r in trade_advice.move_trades(conn, args.market, syms, mode=args.mode, review_date=args.review_date):
                print(r["symbol"], r.get("error") or f"moved at {r['price']:g} on {r['on']} (holding {r['holding_id']})")
        elif args.action == "mode":
            for h in trade_advice.holdings(conn, args.market):
                if not syms or h["symbol"] in {s.upper().strip() for s in syms}:
                    trade_advice.update_holding(conn, args.market, h["id"], {"exit_mode": args.mode, **({"review_date": args.review_date} if args.review_date else {})})
                    print(f"{h['symbol']}: {args.mode} mode")
        elif args.action == "remove":
            ids = {int(x) for x in (args.ids or "").split(",") if x.strip()}
            if not syms and not ids:
                print("Give --ids 12,15 (see `holdings list`) or --symbols A,B (removes every holding of that symbol).")
                return 2
            want = {s.upper().strip() for s in syms}
            found = [h for h in trade_advice.holdings(conn, args.market) if h["id"] in ids or h["symbol"] in want]
            for h in found:
                if args.yes:
                    trade_advice.remove_holding(conn, args.market, h["id"], args.note or "removed by the owner (cli)")
                print(f"{'removed' if args.yes else 'would remove'} #{h['id']} {h['symbol']}: {float(h['qty']):g} @ {float(h['avg_price']):g} bought {h['buy_date'] or '-'}"
                      + (f" (moved from trade {h['from_trade_id']})" if h.get("from_trade_id") else " (added by hand)"))
            for sym in sorted(want - {h["symbol"] for h in found}):
                print(f"{sym}: not in Existing holdings")
            for i in sorted(ids - {h["id"] for h in found}):
                print(f"#{i}: not in Existing holdings")
            if not args.yes:
                print("Nothing changed. Add --yes to do it. A holding that came from a Trades position is not put back in Trades.")
        elif args.action == "incident":
            for h in trade_advice.holdings(conn, args.market):
                if h["symbol"] in {s.upper().strip() for s in syms}:
                    thesis_exit.add_incident(conn, args.market, h["id"], args.note or "")
                    print(f"{h['symbol']}: incident noted; advice comes with tonight's run")
        else:
            for h in trade_advice.holdings(conn, args.market):
                print(f"#{h['id']:<5}{h['symbol']:<14}{float(h['qty']):>8g} @ {float(h['avg_price']):<10g}{h['buy_date'] or '':<12} {h['exit_mode']:<7} review {h['review_date'] or '-':<12}"
                      + (f" moved from trade {h['from_trade_id']}" if h.get("from_trade_id") else " added by hand"))
    return 0


def cmd_exit_policy(args) -> int:
    """The exit policy of each market and the live comparison of v0 with the p_hold shadow (same picks, same entries): the policy the market
    runs, the time under water and money tied up, and the review (after every 30 closed p_hold shadow trades). `--review` runs the review
    now (a proposal only); `--approve ID` / `--dismiss ID --reason ...` is the owner's answer: approving records it and prints the edit to
    config/exits.toml, which is what switches the market."""
    from .research import exit_review, exits, trade_record, trades

    with connect() as conn:
        if args.approve or args.dismiss:
            rid = args.approve or args.dismiss
            try:
                r = exit_review.decide(conn, rid, bool(args.approve), args.by, args.reason or "")
            except trades.Invalid as e:
                print(e)
                return 1
            print(f"Review #{rid} {r['state']}: {r['market']} " + ("-> " + r["proposed_policy"] if args.approve else "stays on " + r["current_policy"]) + f" (logged: {args.by}).")
            if args.approve:
                print(r["edit"])
            return 0
        for m in _markets(args):
            x = exits.load_config(market=m)
            if args.review:
                out = exit_review.run_and_tell(conn, m, notify=False)
                print(f"{m}: {out['new']} new review(s), {out['proposals']} proposal(s){' (' + out['error'] + ')' if out.get('error') else ''}")
                continue
            print(f"{m}: runs {x['policy']} (version {x['version']}); p_hold shadow {'on' if trade_record.hold_shadow(m) else 'off'}")
            if trades.get_account(conn, m) is None:
                print("   no Trades account yet")
                continue
            c = trade_record.exit_compare(trade_record._runs(conn, m)["shadow"], m)
            if c is None:
                print("   no p_hold shadow yet (it is saved with the next buy day's list)")
            else:
                print(f"   {c['pairs']} picks, {c['closed_hold']} closed p_hold trades ({c['progress']} / {c['review_every']} to the next review)")
                for name, s in ((c["live_policy"], c["live"]), ("p_hold", c["hold"])):
                    if s.get("n"):
                        f = lambda v, d=2: "n/a" if v is None else f"{v * 100:+.{d}f}%"
                        print(f"   {name:7} avg {f(s['avg_all'])}  per month of money tied {f(s['monthly'])}  days {s['days']:.0f}  under water {s['under_avg']:.1f} sessions "
                              f"({s['under_share']:.0%} of the time)  open {s['open']} ({s['open_under_n']} under water now)")
            for r in exit_review.listing(conn, m, limit=5):
                print(f"   review #{r['id']} [{r['state']}] {r['summary']}")
    return 0


def cmd_lanes(args) -> int:
    """Focus plan section 1: the lane registry. No option: every lane's status, evidence and live record. `--set LANE --status S
    --reason "why"` is the owner's decision (logged with who and when); studies and reviews only propose, never set."""
    from .research import lane_review, lanes

    with connect() as conn:
        if args.review:  # run the live review now: proposals only, nothing changes
            for m in _markets(args):
                out = lane_review.run_and_tell(conn, m, notify=False)
                print(f"{m}: {out['new']} new review(s), {out['proposals']} proposal(s){' (' + out['error'] + ')' if out.get('error') else ''}")
            return 0
        if args.approve or args.dismiss:
            rid = args.approve or args.dismiss
            try:
                r = lane_review.decide(conn, rid, bool(args.approve), args.by, args.reason or "", via="cli")
            except lanes.Invalid as e:
                print(e)
                return 1
            print(f"Review #{rid} {r['state']}: {r['lane']} " + (f"is now {r['proposed_status']}" if args.approve else "stays as it was") + f" (logged: {args.by}).")
            return 0
        if args.set:
            lid = args.set
            if lid.split(":", 1)[0] not in ("IN", "US"):
                if args.market == "all":
                    print("Give the lane with its market (IN:rule:momentum) or add --market IN|US.")
                    return 1
                lid = f"{args.market}:{lid}"
            if not args.status:
                print("--set needs --status trusted|lead|experimental|failed.")
                return 1
            try:
                ln = lanes.set_status(conn, lid, args.status, args.reason or "", actor=args.by, via="cli")
            except lanes.Invalid as e:
                print(e)
                return 1
            print(f"{ln['id']}: now {ln['status']} (logged: {args.by}, {args.reason})")
            return 0
        if args.log:
            rows = lanes.log_rows(conn, args.lane, limit=args.limit)
            for r in rows:
                print(f"{r['at']:%Y-%m-%d %H:%M}  {r['lane']:<30} {r['old_status']:>12} -> {r['new_status']:<12} {r['actor']}: {r['reason']}")
            if not rows:
                print("No status changes logged yet: every lane still has its starting status from config/lanes.toml.")
            return 0
        for m in _markets(args):
            print(lanes.text_report(lanes.view(conn, m)))
            print()
    return 0


def cmd_mover_features(args) -> int:
    """Steps 2a-2/2a-3: the mover model's feature and label table (mover_daily) for IN_MOVER / US_MOVER."""
    from .research import data, mover_features

    rc = 0
    for m in _markets(args):
        try:
            with data.research_connection(get_settings().database_url) as rconn, connect() as wconn:
                res = mover_features.run(rconn, wconn, m, start=args.from_, end=args.to, rebuild=args.rebuild)
                behind = mover_features.behind(wconn, m) if res.get("ok") and args.to is None else None
            print(mover_features.report(res))
            if not res.get("ok"):
                rc = 1
            elif behind:  # still short of the newest price day: say so, so the step is not "ok" and the Data page keeps the gap
                print(f"mover-features {m}: still behind, newest session {behind[0]} but prices reach {behind[1]}")
                rc = 1
        except Exception as e:
            log.exception("mover-features %s failed", m)
            notify.send(f"❌ Jineeei mover-features {m} failed: {type(e).__name__}: {e}"[:1000])
            rc = 1
    return rc


def cmd_mover_model(args) -> int:
    """Phase C of the Recommended hub: train and judge the mover model ("Before the rally"), store the run, write signals
    and the paper shadow. Weekly judging is reused for 7 days unless --force."""
    from .research import mover_model

    rc = 0
    cfg = mover_model.load_config()
    for m in _markets(args):
        for h in [int(x) for x in args.horizon.split(",") if x.strip()]:
            try:
                with connect() as wconn:
                    res = mover_model.run(wconn, m, h, force_walk=args.force, as_of=getattr(args, "as_of", None))
                    if not res.get("ok"):
                        print(f"mover-model {m} {h}: {res.get('reason')}")
                        rc = 1
                        continue
                    if getattr(args, "as_of", None):
                        print(f"mover-model {m} {h} as of {args.as_of}: " + (res.get("skipped") or "rebuilt point in time"))
                        continue
                    print(mover_model.text_report(mover_model.latest_run(wconn, m, res["recipe"]), cfg))
                    print(f"Paper shadow: {res['shadow']}")
                    print()
            except Exception as e:
                log.exception("mover-model %s %s failed", m, h)
                notify.send(f"❌ Jineeei mover-model {m} {h} failed: {type(e).__name__}: {e}"[:1000])
                rc = 1
    return rc


def _ml_challengers_one(args) -> int:
    """One market and horizon, in this process: judge the report-only challengers and print the report. A failure is one line to Telegram."""
    from .research import challengers

    m, h = args.market, int(args.horizon)
    try:
        with connect() as wconn:
            res = challengers.run(wconn, m, h, progress=lambda text: print(f"{dt.datetime.now():%H:%M:%S}  {text}", flush=True))
        print(challengers.text_report(res if res.get("ok") else {"record": res}))
        return 0 if res.get("ok") else 1
    except Exception as e:
        log.exception("ml-challengers %s %s failed", m, h)
        notify.send(f"❌ Jineeei ml-challengers {m} {h} failed: {type(e).__name__}: {challengers._scrub(str(e))}"[:300])
        return 1


def cmd_ml_challengers(args) -> int:
    """ML step 5, part C1: TabICL and TabPFN against the mover model's walk-forward. REPORT ONLY: nothing it finds changes a pick. No timer."""
    argv = ["ml-challengers", "--market", args.market, "--horizon", str(args.horizon), "--inner"]  # --inner: the child does the work, it must not spawn again
    if getattr(args, "inner", False):
        return _ml_challengers_one(args)
    return _own_process(f"ml-challengers {args.market} {args.horizon}", _ml_challengers_one,
                        argparse.Namespace(market=args.market, horizon=args.horizon), argv)  # fmt: skip


def cmd_rebuild(args) -> int:
    """Rebuild past sessions point in time (the Data page's dated fills for marks, pool, Evaluator, Before-the-rally, observation)."""
    from . import rebuild
    from .research import data

    items = tuple(x.strip() for x in args.items.split(",") if x.strip())
    bad = [i for i in items if i not in rebuild.ITEMS]
    if bad:
        print(f"rebuild: unknown item(s) {bad}; choose from {', '.join(rebuild.ITEMS)}")
        return 2
    if not args.dates and not args.from_:
        print("rebuild: give --dates or --from")
        return 2
    rc = 0
    for m in _markets(args):
        try:
            if args.dates:
                days = sorted({dt.date.fromisoformat(x) for x in args.dates.split(",") if x.strip()})
            else:
                days = calendars_days(m, args.from_, args.to or dt.date.today())
            with data.research_connection(get_settings().database_url) as rconn, connect() as wconn:
                res = rebuild.rebuild(wconn, m, days, items, rconn=rconn)
            print(rebuild.report(m, res))
            if res["failed"]:
                rc = 1
        except Exception as e:
            log.exception("rebuild %s failed", m)
            notify.send(f"❌ Jineeei rebuild {m} failed: {type(e).__name__}: {e}"[:1000])
            rc = 1
    return rc


def calendars_days(market: str, start: dt.date, end: dt.date) -> list[dt.date]:
    from . import calendars

    with connect() as conn:
        return calendars.expected_sessions(conn, market, start, end)


def cmd_catalyst(args) -> int:
    """Phase D of the Recommended hub: "Results in 10 sessions". Lists today's momentum leaders with a confirmed results date
    8-12 sessions ahead and saves them as paper lists (with a random control)."""
    from .research import catalyst

    rc = 0
    for m in _markets(args):
        try:
            with connect() as wconn:
                r = catalyst.run(wconn, m)
                print(catalyst.text_report(m, r))
                if r["shadow"]:
                    print(f"Paper shadow: {r['shadow']}")
        except Exception as e:
            log.exception("catalyst %s failed", m)
            notify.send(f"❌ Jineeei catalyst {m} failed: {type(e).__name__}: {e}"[:1000])
            rc = 1
    return rc


def _catalyst_nightly(market: str) -> int:
    """Saves the day's catalyst paper lists. Cheap (queries only); guarded like the Trades step, never changes the job's result."""
    try:
        from .research import catalyst

        with connect() as conn:
            r = catalyst.run(conn, market)
        print(f"catalyst {market}: {len(r['picks'])} picks ({r['skipped']})", flush=True)
    except Exception as e:
        log.exception("catalyst %s failed", market)
        jobrun.failed(f"{type(e).__name__}: {e}")
        print(f"catalyst {market} FAILED: {type(e).__name__}: {e}", flush=True)
    return 0


# ------------------------------------------------------------------ news catalysts (advice / research only)
def _news_extract_run(market: str, limit: int | None, minutes: float | None, since: dt.date | None = None, deadline: float | None = None,
                      stop=None) -> dict:  # fmt: skip
    """Reads pending news / filings with the local model (newest first), then reads the attachment PDF of India items that carry no amount, sizes
    everything (the ones still unsized are tried again, their bases may have been stored since) and stores the backfill's progress for the tab. A
    reader that is off ends cleanly."""
    from .research import news_extract as nx
    from .research import news_materiality as nmat

    cfg = nx.load_config()
    client = None
    if market == "IN":
        from .http import NseClient

        client = NseClient(delay=float(cfg["extract"]["pdf_pause"]), jitter=0.4)
    import time as _time

    def left() -> float | None:  # minutes until the whole run's deadline (None: no deadline)
        return None if deadline is None else max(0.0, (deadline - _time.monotonic()) / 60)

    with connect() as conn:
        reader = nx.make_reader(cfg)
        budget = minutes if left() is None else min(minutes or left(), left())
        r = nx.run_extraction(conn, market, reader, client, limit=limit, max_minutes=budget, since=since, cfg=cfg, stop=stop)
        if market == "IN" and not r.get("stopped"):
            pass_min = float(cfg["extract"]["pass_minutes"]) if left() is None else min(float(cfg["extract"]["pass_minutes"]), left())
            if pass_min > 0.5:
                r["pdf_pass"] = nx.pdf_pass(conn, market, reader, client, max_minutes=pass_min, cfg=cfg, stop=stop)
                r["stopped"] = r["pdf_pass"].get("stopped")
            else:
                r["stopped"] = "total time budget used before the attachment pass: it runs next time"
        size = nmat.fill_detail(conn, market, cfg)
        r["materiality"] = size["updated"]
        r["sized"], r["unsized"] = size["sized"], size["unsized"]
        r["progress"] = nx.store_progress(conn, market, {"unsized_why": size["why"], "last_run": {k: v for k, v in r.items() if k != "progress"}}, cfg)
    return r


def _news_minute_nightly(max_age_days: int = 6) -> str:
    """IN, with groww.live: fetch the minute bars of the new catalyst days (and their control), capped per night, then re-run the minute-bar
    study when bars arrived or the stored one is older than `max_age_days`."""
    from .groww import client as gclient
    from .research import news_minute

    cfg = gclient.load_config()
    if not gclient.live_enabled(cfg):
        return "minute bars skipped (groww.live off)"
    with connect() as conn:
        r = news_minute.sync_day1_bars(conn, cfg=cfg, max_requests=int(cfg["backfill"].get("nightly_max_requests", 300)))
        age = conn.execute("SELECT now() - max(created_at) FROM news_catalyst_runs WHERE kind = 'minute' AND market = 'IN'").fetchone()[0]
        out = f"minute bars {r.get('days_ok', 0)} day(s) in {r.get('requests', 0)} request(s), {r.get('left', 0)} left" + (f", {len(r['errors'])} error(s)" if r.get("errors") else "")
        if r.get("days_ok") or age is None or age >= dt.timedelta(days=max_age_days):
            s = news_minute.run(conn, "IN")
            if s.get("ok"):
                news_minute.save(conn, s)
            out += ", minute study " + ("stored" if s.get("ok") else "no result: " + str(s.get("reason"))[:60])
    return out


def _news_studies_refresh(market: str, max_age_days: int = 6) -> str:
    """The gap study and the day-1 daily-bar study are re-run when the stored one is older than `max_age_days` (or missing) and there are items
    to study, so the Research tab always has both."""
    from .research import data, news_intraday, news_study

    out = []
    with connect() as conn:
        n = conn.execute("SELECT count(*) FROM news_catalyst_items WHERE market = %s AND first_session IS NOT NULL", (market,)).fetchone()[0]
        if not n:
            return "studies skipped (no items yet)"
        for kind, mod in (("study", news_study), ("intraday", news_intraday)):
            age = conn.execute("SELECT now() - max(created_at) FROM news_catalyst_runs WHERE kind = %s AND market = %s", (kind, market)).fetchone()[0]
            if age is not None and age < dt.timedelta(days=max_age_days):
                out.append(f"{kind} fresh")
                continue
            with data.research_connection(get_settings().database_url) as rconn:
                r = mod.run(rconn, market, years=None)
            if r.get("ok"):
                mod.save(conn, r)
            out.append(f"{kind} {'stored' if r.get('ok') else 'no result: ' + str(r.get('reason'))[:60]}")
    return ", ".join(out)


def cmd_news_extract(args) -> int:
    """News catalysts, step 1-2: pre-filter, read with the local model, validate against the PDF text, store, size (materiality)."""
    import signal
    import threading
    import time as _time

    from .research import news_extract as nx

    cfg = nx.load_config()["extract"]
    rc = 0
    # ONE deadline for the whole run (collect + reading + attachment pass + sizing): the 08:30 unit is killed by systemd at TimeoutStartSec, and
    # a run that is killed leaves "never finished" in the run log. Ending before that, cleanly, leaves "partial" and the rest for the next run.
    total = float(args.total_minutes or (cfg["morning_minutes"] if args.morning else float(cfg["max_minutes"]) + float(cfg["pass_minutes"])))
    deadline = _time.monotonic() + total * 60
    stop_ev = threading.Event()
    old = None
    try:
        if threading.current_thread() is threading.main_thread():
            old = signal.signal(signal.SIGTERM, lambda *_a: stop_ev.set())  # systemd's stop: finish the item in hand, then end cleanly
    except ValueError:
        old = None
    try:
        for m in _markets(args):
            try:
                if args.collect and m == "IN":
                    cmd_news(argparse.Namespace(market="IN", days=args.days))
                limit = args.limit or int(cfg["morning_batch"] if args.morning else cfg["nightly_batch"])
                r = _news_extract_run(m, limit, min(args.minutes or float(cfg["max_minutes"]), total), deadline=deadline, stop=stop_ev.is_set)
                print(f"news-extract {m}: {r}")
                if r.get("stopped"):
                    jobrun.partial(f"{m}: {r['stopped']}")
            except Exception as e:
                log.exception("news-extract %s failed", m)
                print(f"news-extract {m} failed: {type(e).__name__}: {e}")
                rc = 1
    finally:
        if old is not None:
            signal.signal(signal.SIGTERM, old)
    return rc


def cmd_news_morning(args) -> int:
    """08:40 IST: the Tomorrow's-catalysts card (stored for the Markets page), the day's watchlist and paper list, one Telegram message."""
    from .research import news_catalyst

    rc = 0
    with connect() as conn:
        for m in _markets(args):
            try:
                r = news_catalyst.run_morning(conn, m, send=notify.send if not args.no_notify else (lambda _t: False))
                print(f"news-morning {m}: {r}")
            except Exception as e:
                log.exception("news-morning %s failed", m)
                print(f"news-morning {m} failed: {type(e).__name__}: {e}")
                rc = 1
    return rc


def cmd_news_size_check(args) -> int:
    """Why a catalyst is unsized: both bases for the stock on the day, what is missing, and the stock's stored items."""
    from .research import news_materiality as nmat

    day = args.day or dt.date.today()
    sym = args.symbol.upper()
    with connect() as conn:
        c = nmat.sizing_context(conn, args.market, sym, day)
        print(f"{args.market}:{sym} on {day}: revenue (last 4 quarters) {c['rev_ttm']}, market cap {c['mcap']} (INR crore / USD million)")
        for n in c["notes"]:
            print(f"  note: {n}")
        for w in c["why"]:
            print(f"  missing: {w}")
        for r in conn.execute(
            """SELECT published_at::date, type, amount, bucket, size_note, pdf_status, pdf_attempts, headline FROM news_catalyst_items
               WHERE market = %s AND symbol = %s ORDER BY published_at DESC LIMIT 12""", (args.market, sym)):
            print("  item:", *r)
    return 0


def cmd_news_progress(args) -> int:
    """The backfill's position, computed now (the tab shows the one stored by the nightly run)."""
    from .research import news_extract as nx

    with connect() as conn:
        p = nx.progress(conn, args.market)
    print(f"news {args.market}: read {p['read']} of {p['total']} ({p['to_read']} to read, about {p['nights_left']} nights), since {p['since']}, {p['stocks']} stocks; "
          f"news stored {p['news_from']} to {p['news_to']}; items {p['items']}, with amount {p['with_amount']}, sized {p['sized']}, unsized {p['unsized']}, "
          f"amount unreachable {p['amount_unreachable']}")
    return 0


def _news_study_cmd(args, name: str, module: str) -> int:
    import json
    from importlib import import_module
    from pathlib import Path

    from .research import data

    mod = import_module(f"jineeei.research.{module}")
    rc = 0
    for m in _markets(args):
        try:
            with data.research_connection(get_settings().database_url) as rconn, connect() as wconn:
                r = mod.run(rconn, m, years=args.years) if module != "news_minute" else mod.run(wconn, m)
                print(mod.text_report(r))
                print()
                if r.get("ok") and not args.no_store:
                    print(f"Stored as run {mod.save(wconn, r)}: Research shows it.")
                if r.get("ok") and args.save:
                    out = Path(args.save).expanduser()
                    out.mkdir(parents=True, exist_ok=True)
                    (out / f"{name}-{m}.json").write_text(json.dumps(r, default=str))
        except Exception as e:
            log.exception("%s %s failed", name, m)
            print(f"{name} {m} failed: {type(e).__name__}: {e}")
            rc = 1
    return rc


def cmd_news_study(args) -> int:
    return _news_study_cmd(args, "news-study", "news_study")


def cmd_news_intraday_study(args) -> int:
    return _news_study_cmd(args, "news-intraday-study", "news_intraday")


def cmd_intraday_study(args) -> int:
    """Intraday history test on Tomorrow's catalysts: ORB, volume-filtered ORB and VWAP variants on stored minute bars (research only)."""
    args.years = None
    return _news_study_cmd(args, "intraday-study", "intraday_study")


def cmd_news_minute_study(args) -> int:
    args.years = None
    return _news_study_cmd(args, "news-minute-study", "news_minute")


def cmd_news_minute_sync(args) -> int:
    """Minute bars of every catalyst stock's day 1 and a random liquid control, over the history Groww allows (from 2020; needs groww.live).
    Only what is missing is fetched, so it can be stopped and run again. --study runs news-minute-study after it."""
    from .research import news_minute

    with connect() as conn:
        r = news_minute.sync_day1_bars(conn, max_requests=args.max_requests)
        stored = news_minute.latest(conn, "IN")
    print(f"news-minute-sync: {r}", flush=True)
    if args.study and not r.get("skipped") and (r.get("days_ok") or stored is None):  # only when new bars arrived (or no study stored yet)
        ns = argparse.Namespace(market="IN", no_store=False, save=None)
        return cmd_news_minute_study(ns)
    return 0


def cmd_news_intraday_record(args) -> int:
    """The live paper record of the lane IN:news:intraday (like the Paper test)."""
    from .research import news_watch

    with connect() as conn:
        if args.score:
            print(news_watch.score_day(conn, args.score))
        print(news_watch.record_text(news_watch.record(conn, args.days)))
    return 0


def cmd_movers_explained(args) -> int:
    """After the close: the top gainers and losers vs the index, each with the news in the prior 24 hours (or results / sector move / no news)."""
    from .research import movers_explained as me

    rc = 0
    with connect() as conn:
        for m in _markets(args):
            try:
                r = me.explain(conn, m, args.date, reader=None if args.no_llm else me.make_reader())
                print(f"movers-explained {m}: {r.get('as_of')} {r.get('counts') or r.get('reason')}")
                line = me.weekly_line(conn, m)
                if line:
                    print(line)
            except Exception as e:
                log.exception("movers-explained %s failed", m)
                print(f"movers-explained {m} failed: {type(e).__name__}: {e}")
                rc = 1
    return rc


def _news_nightly(market: str) -> int:
    """Nightly news-catalyst steps: read the backlog (newest first), size it, explain the day's movers, build tomorrow's card and watchlist, score
    the intraday paper entries. Guarded like the Trades step: a failure is reported but never changes the job's result."""
    from .research import movers_explained as me
    from .research import news_catalyst
    from .research import news_extract as nx

    steps = []
    try:
        cfg = nx.load_config()["extract"]
        r = _news_extract_run(market, int(cfg["nightly_batch"]), float(cfg["max_minutes"]))
        pp = r.get("pdf_pass") or {}
        steps.append(f"read {r['read']}, extracted {r['extracted']}, sized {r['sized']} / unsized {r['unsized']}, PDF amounts {pp.get('filled', 0)} of {pp.get('tried', 0)}, "
                     f"to read {r['progress']['to_read']}" + (f" (stopped: {r['stopped']})" if r["stopped"] else ""))
    except Exception as e:
        log.exception("news extract %s failed", market)
        jobrun.failed(f"{type(e).__name__}: {e}")
        steps.append(f"extract FAILED {type(e).__name__}")
    if market == "IN":
        try:
            steps.append(_news_minute_nightly())
        except Exception as e:
            log.exception("news minute sync failed")
            jobrun.failed(f"{type(e).__name__}: {e}")
            steps.append(f"minute bars FAILED {type(e).__name__}")
    try:
        steps.append(_news_studies_refresh(market))
    except Exception as e:
        log.exception("news studies %s failed", market)
        jobrun.failed(f"{type(e).__name__}: {e}")
        steps.append(f"studies FAILED {type(e).__name__}")
    try:
        with connect() as conn:
            r = me.explain(conn, market, None, reader=me.make_reader())
            steps.append(f"movers {r.get('as_of')}: {r.get('counts') or r.get('reason')}")
            if dt.datetime.now(ZoneInfo("Asia/Kolkata" if market == "IN" else "America/New_York")).weekday() == 4:
                line = me.weekly_line(conn, market)
                if line:
                    notify.send(line)
    except Exception as e:
        log.exception("movers explained %s failed", market)
        jobrun.failed(f"{type(e).__name__}: {e}")
        steps.append(f"movers FAILED {type(e).__name__}")
    try:
        with connect() as conn:
            if market == "US":  # no pre-open timer for the US (the DST switch): tonight's card feeds the watchlist and paper list, without a message
                steps.append(f"card {news_catalyst.run_morning(conn, market, send=lambda _t: False)}")
            else:
                from .research import news_watch

                steps.append(f"intraday scored {news_watch.score_day(conn, dt.datetime.now(ZoneInfo('Asia/Kolkata')).date())}")
                from .research import catalyst_intraday

                again = catalyst_intraday.score_recent(conn, 3, send=lambda _t: False)  # late minute bars and daily opens improve the approx days
                steps.append(f"catalyst-intraday rescored {len(again)} day(s)")
    except Exception as e:
        log.exception("news card/score %s failed", market)
        jobrun.failed(f"{type(e).__name__}: {e}")
        steps.append(f"card FAILED {type(e).__name__}")
    print(f"news {market}: " + "; ".join(steps), flush=True)
    return 0


def cmd_news_classify(args) -> int:
    """Step 3: label news with the local reader. --sample N measures speed; --bakeoff N compares the candidate models."""
    from .research import news_reader as nr

    cfg = nr.load_config()
    try:
        with connect() as conn:
            if args.bakeoff:
                models = [m for m in (args.models.split(",") if args.models else cfg["models"]) if m.strip()]
                if not args.models:
                    models = [m for m in models if not m.startswith("claude")]
                since = args.since or dt.date.today() - dt.timedelta(days=730)
                print(nr.text_bakeoff(nr.bakeoff(conn, models, args.bakeoff, market=args.market_one, since=since,
                                                 seed=args.seed, cfg=cfg)))
                return 0
            reader = nr.make_reader(args.model, cfg)
            ok, why = reader.available()
            if not ok:
                print(f"news-classify skipped: {why}")
                return 0
            if args.sample:
                items = nr.sample_items(conn, reader.model, args.sample, market=args.market_one, since=args.since,
                                        seed=args.seed)
            else:
                # nightly default: liquid-universe stocks, no routine filings, last 30 days, newest first; --backfill takes everything else
                items = nr.pending(conn, reader.model, market=args.market_one, since=args.since, limit=args.limit, priority=not args.backfill)
            if not items:
                print("nothing left to label")
                return 0
            res = nr.classify(conn, reader, items, version=cfg["version"], sample=bool(args.sample), batch=cfg["batch"],
                              max_chars=cfg["max_chars"],
                              progress=lambda d, n: print(f"  {d}/{n}", flush=True))
            print(f"{res['model']}: {res['labelled']} labelled, {res['failed']} failed of {res['asked']}; "
                  f"{res['seconds_per_item']} s/item (median {res['median_seconds']})")
            if args.sample and res["seconds_per_item"]:
                print(f"  at that speed 100,000 items take about {100000 * res['seconds_per_item'] / 3600:.1f} hours")
            return 1 if res["stopped_early"] else 0
    except Exception as e:
        log.exception("news-classify failed")
        print(f"news-classify failed: {type(e).__name__}: {e}")
        return 1


def cmd_news_features(args) -> int:
    """Step 3: news_features_daily from the labels (last 1-5 sessions per stock-day)."""
    from .research import data
    from .research import news_reader as nr

    cfg = nr.load_config()
    model = args.model or cfg["model"]
    rc = 0
    for m in _markets(args):
        try:
            with data.research_connection(get_settings().database_url) as rconn, connect() as wconn:
                res = nr.build_features(rconn, wconn, m, model, start=args.from_, end=args.to, cfg=cfg)
            print(f"news-features {m} ({model}): {res.get('labels', 0)} labels -> {res.get('rows', 0)} stock-days"
                  + (f" — {res['error']}" if res.get("error") else ""))
            rc |= 0 if res.get("ok") else 1
        except Exception as e:
            log.exception("news-features %s failed", m)
            print(f"news-features {m} failed: {type(e).__name__}: {e}")
            rc = 1
    return rc


def cmd_news_decay(args) -> int:
    """Step 3: the news effect by age, only on news after the model's knowledge cutoff."""
    from .research import data
    from .research import news_reader as nr

    cfg = nr.load_config()
    model = args.model or cfg["model"]
    rc = 0
    for m in _markets(args):
        try:
            with data.research_connection(get_settings().database_url) as rconn:
                res = nr.run_decay(rconn, m, model, after=args.after, end=args.to, cfg=cfg)
            print(nr.text_decay(res))
            print()
            rc |= 0 if res.get("ok") else 1
        except Exception as e:
            log.exception("news-decay %s failed", m)
            print(f"news-decay {m} failed: {type(e).__name__}: {e}")
            rc = 1
    return rc


def cmd_market_direction(args) -> int:
    """Step 4: can the market's direction over 1 / 5 / 20 sessions be forecast from the regime features? Stores the result."""
    import json
    from pathlib import Path

    from .research import data
    from .research import market_direction as md
    from .web.jobs import REPORT_DIR

    rc = 0
    for m in _markets(args):
        try:
            with data.research_connection(get_settings().database_url) as rconn:
                r = md.run(rconn, m, end=args.to, min_train=args.min_train)
            print(md.text_report(r))
            print()
            if r.get("ok"):
                with connect() as wconn:
                    md.store(wconn, r)
                out = Path(args.save).expanduser() if args.save else REPORT_DIR
                out.mkdir(parents=True, exist_ok=True)
                (out / f"market-direction-{m}.json").write_text(json.dumps(r, indent=1, default=float))
            else:
                rc = 1
        except Exception as e:
            log.exception("market-direction %s failed", m)
            print(f"market-direction {m} failed: {type(e).__name__}: {e}")
            rc = 1
    return rc


def cmd_big_movers(args) -> int:
    """Step 2a-1: how much of the "10%+ in a few sessions" problem is catchable. Prints tables, writes big-movers-{IN,US}.json."""
    import json
    from pathlib import Path

    from .research import big_movers, data
    from .web.jobs import REPORT_DIR

    rc = 0
    for m in _markets(args):
        try:
            with data.research_connection(get_settings().database_url) as rconn:
                r = big_movers.run(rconn, m, args.from_, args.to, big_movers.Params(window=args.window))
        except Exception as e:
            log.exception("big-movers %s failed", m)
            print(f"big-movers {m} failed: {type(e).__name__}: {e}")
            rc = 1
            continue
        print(big_movers.text_report(r))
        print()
        out = Path(args.save).expanduser() if args.save else REPORT_DIR
        out.mkdir(parents=True, exist_ok=True)
        (out / f"big-movers-{m}.json").write_text(json.dumps(r, default=str))
    return rc


def cmd_exit_study(args) -> int:
    """Exit study: same entries, different exits. Prints the report, stores the run (Research > Exits), proposes exits.toml v1."""
    from pathlib import Path

    from .research import data, exit_study, paper

    rc = 0
    for m in _markets(args):
        try:
            with data.research_connection(get_settings().database_url) as rconn, connect() as wconn:
                r = exit_study.run(rconn, m, years=args.years)
                print(exit_study.text_report(r))
                print()
                if r.get("ok") and not args.no_store:
                    paper.float_numeric(wconn)
                    print(f"Stored as run {exit_study.save(wconn, r)}: Research > Exits shows it.")
                toml = (r.get("proposal") or {}).get("toml")
                if args.save and r.get("ok"):
                    out = Path(args.save).expanduser()
                    out.mkdir(parents=True, exist_ok=True)
                    (out / f"exit-study-{m}.txt").write_text(exit_study.text_report(r))
                    if toml:
                        (out / f"exits.proposed-{m}.toml").write_text(toml)
                        print(f"Proposed file written to {out / f'exits.proposed-{m}.toml'} (not active).")
        except Exception as e:
            log.exception("exit-study %s failed", m)
            print(f"exit-study {m} failed: {type(e).__name__}: {e}")
            rc = 1
    return rc


def cmd_results_study(args) -> int:
    """Results event study (run-up, reaction, drift) as text; optional JSON."""
    import json
    from pathlib import Path

    from .research import data, results_study

    conn = data.research_connection()
    try:
        for m in _markets(args):
            r = results_study.run(conn, m, years=args.years)
            print(results_study.text_report(r))
            print()
            if args.save and r.get("ok"):
                out = Path(args.save).expanduser() / f"results-study-{m}.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(r, default=str))
    finally:
        conn.close()
    return 0


def cmd_pullback(args) -> int:
    """"Buy the half pullback after a strong results jump" on history (limit at close(T0) - f x the jump, exits v0 / p_hold):
    prints the report, stores the run (the Research pages show it), writes JSON with --save."""
    import json
    from pathlib import Path

    from .research import data, pullback

    rc = 0
    for m in _markets(args):
        for source in (["strong", "results"] if args.source == "both" else [args.source]):
            try:
                with data.research_connection(get_settings().database_url) as rconn, connect() as wconn:
                    r = pullback.run(rconn, m, source, years=args.years)
                    print(pullback.text_report(r))
                    print()
                    if r.get("ok") and not args.no_store:
                        print(f"Stored as run {pullback.save(wconn, r)}: the Research pages show it.")
                    if args.save and r.get("ok"):
                        out = Path(args.save).expanduser()
                        out.mkdir(parents=True, exist_ok=True)
                        (out / f"pullback-{source}-{m}.json").write_text(json.dumps(r, default=str))
            except Exception as e:
                log.exception("pullback %s %s failed", m, source)
                print(f"pullback {m} {source} failed: {type(e).__name__}: {e}")
                rc = 1
    return rc


def cmd_buy_day(args) -> int:
    """`buy-day --check`: audits the stored Trades buy days (lane / stage missing, lock time) and rebuilds the lists not yet locked."""
    from .research import paper, trades

    if not args.check:
        print("Nothing to do: use --check (audit the stored buy days; lists not yet locked are rebuilt, locked ones stay frozen).")
        return 2
    rc = 0
    with connect() as conn:
        for m in _markets(args):
            r = trades.check_buy_days(conn, m)
            if not r["account"]:
                print(f"{m}: no Trades account.")
                continue
            bad = 0
            print(f"{m}: {len(r['days'])} stored buy days")
            for d in r["days"]:
                b = d.get("after") or d["before"]
                problems = []
                if d["before"]["exposed"]:
                    problems.append(f"built by older code: lane/stage filters not applied to {', '.join(d['before']['exposed'])}")
                if d["before"]["missing_lanes"] or d["before"]["missing_stage"]:
                    problems.append(f"no lane: {', '.join(d['before']['missing_lanes']) or '-'}; no stage: {', '.join(d['before']['missing_stage']) or '-'}")
                if not d["before"]["lock_ok"]:
                    tz = paper.OPENS[m][0]
                    from zoneinfo import ZoneInfo

                    problems.append(f"locked_at {d['before']['lock_stored'].astimezone(ZoneInfo(tz)):%d %b %H:%M} {tz}, the open is {d['before']['lock_expected'].astimezone(ZoneInfo(tz)):%H:%M}")
                if d["action"] == "rebuild failed":
                    problems.append(f"rebuild failed: {d['error']}")
                if problems:
                    bad += 1
                    rc = 1
                    state = {"frozen": "locked, stays frozen", "rebuilt": "not locked: rebuilt", "none": "not locked", "rebuild failed": "not locked"}[d["action"]]
                    fixed = "" if d["action"] != "rebuilt" else (" -> now clean" if not (b["exposed"] or b["missing_stage"] or not b["lock_ok"]) else " -> still has gaps")
                    print(f"  {d['buy_session']} (#{d['id']}, {d['candidates']} candidates, {state}{fixed}):")
                    for p in problems:
                        print(f"     {p}")
            print(f"  {bad} of {len(r['days'])} need attention." if bad else "  all clean.")
    return rc


def cmd_advice_scorecard(args) -> int:
    """Exit-advice scorecard: prints it per market; --send also sends the weekly Telegram summary (jineeei-advice-scorecard.timer)."""
    import json

    from .research import advice_scorecard

    markets = ["IN", "US"] if args.market == "all" else [args.market]
    cfg = advice_scorecard.load_config()
    with connect() as conn:
        if args.send:
            r = advice_scorecard.send_weekly(conn, markets, cfg=cfg)
            print(r.get("text") or f"nothing sent: {r['reason']}")
            print("sent to Telegram" if r["sent"] else "not sent (no advice yet, or Telegram is not configured)")
            return 0
        if getattr(args, "store", False):
            for m in markets:
                print(f"{m}: stored the scorecard of {advice_scorecard.store(conn, m, cfg=cfg)['advice']} advice")
            return 0
        for m in markets:
            c = advice_scorecard.scorecard(conn, m, cfg=cfg)
            if args.json:
                print(json.dumps(c, default=str))
            else:
                print(advice_scorecard.weekly_text({m: c}, cfg) or f"{m}: no advice yet")
    return 0


def cmd_mybook(args) -> int:
    """My Book (the owner's own method, advice only): screens, history tests, theme radar, outcomes, and typing in the data the system cannot collect."""
    import datetime as dt
    import json

    from .research import mybook, mybook_radar, mybook_reconcile, mybook_study

    sub = args.what
    rc = 0
    with connect() as conn:
        if sub in ("screen", "study", "radar", "radar-study", "outcomes", "reconcile"):
            for m in _markets(args):
                try:
                    if sub == "reconcile":
                        if args.accept:
                            print(f"{m}: {mybook_reconcile.accept(conn, m, args.symbol)} assumed change(s) confirmed")
                            continue
                        mybook.ensure_open_events(conn, m)  # also reconciles
                        r = mybook_reconcile.reconcile(conn, m)
                        for c in r["changed"]:
                            print(f"{m} {c['symbol']}: {len(c['broker_events'])} trade(s) from the broker history"
                                  + (f", opening balance {c['opening']['qty']:+,.0f} on {c['opening']['date']} (assumed)" if c["opening"] else ""))  # fmt: skip
                        print(f"{m}: " + (mybook_reconcile.summary(r["status"]) or "the log agrees with the broker; nothing assumed"))
                    elif sub == "screen":
                        r = mybook.screen_and_alert(conn, m, notify.send)  # also tells Telegram when a panic leader's bounce signal turned on
                        print(f"{m}: " + ", ".join(f"{k} {len(v)}" for k, v in r["candidates"].items()) + " candidates. " + " ".join(r.get("notes") or []))
                    elif sub == "study":
                        print(mybook_study.text_report(mybook_study.run(conn, m)))
                    elif sub == "radar":
                        r = mybook_radar.radar(conn, m)
                        print(f"{m} theme radar {r.get('as_of')}: " + (", ".join(f"{u['name']} {u['score']:.0%}" for u in r["units"] if u["status"] == "emerging") or "no emerging theme"))
                    elif sub == "radar-study":
                        print(mybook_radar.text_report(mybook_radar.run_study(conn, m)))
                    else:
                        print(f"{m}: {mybook.update_outcomes(conn, m)} outcome(s) filled")
                except Exception as e:
                    conn.rollback()
                    log.exception("mybook %s %s failed", sub, m)
                    print(f"mybook {sub} {m} failed: {type(e).__name__}: {e}")
                    rc = 1
            return rc
        m = args.market if args.market != "all" else "IN"
        try:
            if sub == "assign":
                print(json.dumps(mybook.assign(conn, m, args.holding_id, None if args.bucket == "none" else args.bucket, theme_id=args.theme_id), default=str))
            elif sub == "check":
                print(json.dumps(mybook.check_stock(conn, m, args.symbol.upper()), default=str, indent=1))
            elif sub == "fact":
                val = None if args.text else float(args.value)
                print(json.dumps(mybook.set_fact(conn, m, args.symbol, args.key, val, text=args.text, as_of=dt.date.fromisoformat(args.as_of) if args.as_of else None), default=str))
            elif sub == "log":
                print(json.dumps(mybook.log_event(conn, m, args.holding_id, args.kind, args.qty, args.price, reason=args.reason, preview=args.preview), default=str, indent=1))
            elif sub == "adopt":
                print(json.dumps(mybook_radar.adopt(conn, m, args.key, symbols=args.symbols.split(",") if args.symbols else None), default=str, indent=1))
        except (mybook.Invalid, mybook.NotFound) as e:
            print(f"Not done: {e}")
            rc = 1
    return rc


def cmd_low_break(args) -> int:
    """52-week-low break study: prints the report, stores the run (Research > Results), writes JSON with --save and the Holding-plan
    proposal (config/low_break_plan.toml, approved = false) with --write-config."""
    import json
    import tomllib
    from pathlib import Path

    from .research import data, low_break

    rc, results = 0, {}
    for m in _markets(args):
        try:
            with data.research_connection(get_settings().database_url) as rconn, connect() as wconn:
                r = low_break.run(rconn, m, years=args.years)
                print(low_break.text_report(r))
                print()
                if r.get("ok"):
                    results[m] = r
                    if not args.no_store:
                        print(f"Stored as run {low_break.save(wconn, r)}: Research > Results shows it.")
                    if args.save:
                        out = Path(args.save).expanduser()
                        out.mkdir(parents=True, exist_ok=True)
                        (out / f"low-break-{m}.json").write_text(json.dumps(r, default=str))
        except Exception as e:
            log.exception("low-break %s failed", m)
            print(f"low-break {m} failed: {type(e).__name__}: {e}")
            rc = 1
    if args.write_config and results:
        f = low_break.plan_path()
        old = tomllib.loads(f.read_text()) if f.exists() else {}
        f.write_text(low_break.plan_text(results, old))
        print(f"Plan proposal written to {f} (approved = false). The Holding plan ignores it until you run `jineeei low-break-approve`.")
    return rc


def cmd_low_break_approve(args) -> int:
    """Owner's switch for config/low_break_plan.toml: approved = true (or false with --off)."""
    from .research import low_break

    msg = low_break.set_approved(not args.off)
    print(msg)
    return 1 if "does not exist" in msg else 0


def cmd_eve_rally(args) -> int:
    """Rally the day before results: prints the report, stores the run (Research > Results), writes JSON with --save."""
    import json
    from pathlib import Path

    from .research import data, eve_rally

    rc = 0
    for m in _markets(args):
        try:
            with data.research_connection(get_settings().database_url) as rconn, connect() as wconn:
                r = eve_rally.run(rconn, m, years=args.years)
                print(eve_rally.text_report(r))
                print()
                if r.get("ok") and not args.no_store:
                    print(f"Stored as run {eve_rally.save(wconn, r)}: Research > Results shows it, and `jineeei verdicts` uses it.")
                if args.save and r.get("ok"):
                    out = Path(args.save).expanduser()
                    out.mkdir(parents=True, exist_ok=True)
                    (out / f"eve-rally-{m}.json").write_text(json.dumps(r, default=str))
        except Exception as e:
            log.exception("eve-rally %s failed", m)
            print(f"eve-rally {m} failed: {type(e).__name__}: {e}")
            rc = 1
    return rc


def cmd_strong_results(args) -> int:
    """The Strong-results rule on history; --to-pool puts today's qualifying stocks in the pool."""
    import json
    from pathlib import Path

    from .research import data, paper, pool, strong_results

    p = strong_results.SParams(growth_qoq=args.growth, growth_yoy=args.growth, drop=args.drop,
                               target=args.target, stop=args.stop, hold=args.hold, entry=args.entry)  # fmt: skip
    conn = data.research_connection()
    try:
        for m in _markets(args):
            r = strong_results.run(conn, m, years=args.years, p=p)
            print(strong_results.text_report(r))
            print()
            if args.save and r.get("ok"):
                out = Path(args.save).expanduser() / f"strong-results-{m}.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(r, default=str))
    finally:
        conn.close()
    if args.to_pool:
        for m in _markets(args):
            with paper.float_numeric(connect()) as wconn:
                got = pool.add_strong_results(wconn, m)
            print(f"pool {m}: {got.get('found', 0)} qualifying, {got.get('added', 0)} added "
                  f"{', '.join(got.get('symbols') or [])}".rstrip())  # fmt: skip
    return 0


def cmd_business_updates(args) -> int:
    """Reads announcement PDFs (monthly sales / turnover, provisional updates) a few at a time."""
    from .collectors import business_updates as bu
    from .http import NseClient

    syms = [x.strip().upper() for x in args.symbols.split(",")] if args.symbols else None
    with connect() as conn:
        if args.status:
            st = bu.status(conn, "IN")
            print(f"files read: {st['files']}; numbers stored: {st['rows']} from {st['companies']} companies "
                  f"({st['earliest']} to {st['latest']}); waiting to be read: {st['waiting_to_read']}; "
                  f"review queue: {st['review_queue']}")  # fmt: skip
            for r in bu.review_queue(conn, "IN", 20):
                print(f"  review {r['symbol']:12} {r['kind']:9} {r['period_end']} {r['metric']}/{r['segment']} "
                      f"value {r['value']} yoy {r['yoy_pct']} conf {r['confidence']:.2f}  {r['source_url']}")  # fmt: skip
            return 0
        if getattr(args, "nightly", False):
            r = bu.collect_nightly(conn, NseClient(delay=6.0, jitter=0.4))
            for name in ("recent", "backlog"):
                st = r[name]
                if st:
                    print(f"business updates ({name}): {st['candidates']} announcements due, {st['read']} read, "
                          f"{st['rows']} numbers stored, {st['no_numbers']} without numbers, {st['failed']} failed")  # fmt: skip
            left = len(bu.candidates(conn, "IN", limit=100000))
            print(f"business updates: {left} still waiting; review queue {r['review_total']} ({r['review_new']} new)"
                  + (" (stopped: NSE not answering)" if r["stopped"] else ""))  # fmt: skip
            if r["review_new"]:
                msg = bu.review_digest(conn, r["review_new"])
                if msg:
                    notify.send(msg)
            return 1 if r["stopped"] else 0
        st = bu.collect(conn, NseClient(delay=6.0, jitter=0.4), args.budget or bu.BUDGET, args.since, syms)
    print(f"business updates: {st['candidates']} announcements due, {st['read']} read, {st['rows']} numbers stored, "
          f"{st['no_numbers']} without numbers, {st['failed']} failed" + (" (stopped: NSE not answering)" if st["stopped"] else ""))  # fmt: skip
    return 1 if st["stopped"] else 0


def cmd_nowcast(args) -> int:
    """The results nowcast on history; --to-pool puts the stocks that pass it now into the pool."""
    import json
    from pathlib import Path

    from .research import data, nowcast, paper, pool

    p = nowcast.NParams(growth=args.growth, need_accel=not args.no_accel, need_margin=not args.no_margin)
    conn = data.research_connection()
    try:
        r = nowcast.run(conn, "IN", years=args.years, p=p)
        print(nowcast.text_report(r))
        if args.save:
            out = Path(args.save).expanduser() / "nowcast-IN.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(r, default=str))
    finally:
        conn.close()
    if args.to_pool:
        with paper.float_numeric(connect()) as wconn:
            got = pool.add_nowcast(wconn, "IN")
        print(f"pool IN: {got.get('found', 0)} qualifying, {got.get('added', 0)} added {', '.join(got.get('symbols') or [])}".rstrip())
    return 0


def cmd_paper(args) -> int:
    """Saves this week's next-buy list (on the week's last session) and updates outcomes."""
    from .db import connect
    from .research import paper

    for m in _markets(args):
        with paper.float_numeric(connect()) as conn:
            last = paper.last_session(conn, m)
            if last and (
                args.create == "now" or (args.create == "auto" and paper.week_end(conn, m, last))
            ):
                r = paper.create_batch(conn, m)
                print(f"{m}: list for {last}: {r.get('reason') or 'saved'}"
                      + (f" ({r['algo']} algo picks, {r['control']} random control)" if r.get("created") else ""))  # fmt: skip
            t = paper.track(conn, m)
            print(f"{m}: outcomes updated for {t['updated']} picks in {t['batches']} open lists; "
                  f"{t['baselines']} universe baselines")  # fmt: skip
    return 0


def _markets(args) -> list[str]:
    return ["IN", "US"] if getattr(args, "market", "all") == "all" else [args.market]


def cmd_fundamentals(args) -> int:
    rc = 0
    for m in _markets(args):
        rc |= _guarded(
            f"fundamentals-{m}", _fundamentals_one, argparse.Namespace(**vars(args), m=m)
        )
    return rc


def _fundamentals_one(args) -> int:
    syms = [s.strip().upper() for s in args.symbols.split(",")] if args.symbols else None
    with connect() as conn:
        if args.m == "IN":
            from .collectors import nse_fundamentals
            from .http import NseClient

            # slower and less regular than other NSE jobs: hundreds of requests in a row
            client = NseClient(delay=max(get_settings().nse_request_delay, 2.0), jitter=0.3)
            st = nse_fundamentals.collect(conn, client, syms, history=args.history,
                                          force=getattr(args, "force", False))  # fmt: skip
        else:
            import os

            from .collectors import sec_fundamentals

            client = sec_fundamentals.SecClient(os.environ.get("SEC_USER_AGENT", ""))
            st = sec_fundamentals.collect(conn, client, n_quarters=max(sec_fundamentals.DEFAULT_QUARTERS, args.history))
            from .collectors import sec_cashflow

            try:  # cash flow is its own step: a failure here must not fail the fundamentals run
                st["cashflow"] = sec_cashflow.collect(conn, client, force=getattr(args, "force", False))
            except Exception as e:  # noqa: BLE001
                log.warning("US cash flow failed: %s", e)
                st["cashflow"] = {"error": str(e)}
    log.info("fundamentals %s: %s", args.m, st)
    return 0


def cmd_news(args) -> int:
    from .collectors import news

    rc = 0
    with connect() as conn:
        for m in _markets(args):
            if m == "IN":
                from .http import NseClient

                rc |= _guarded(
                    "news-in", lambda a: news.collect_in(conn, NseClient(), a.days) and 0, args
                )
            else:
                rc |= _guarded("news-us", lambda a: news.collect_us(conn, a.days) and 0, args)
    return rc


def cmd_news_backfill(args) -> int:
    """Years of past news / filings as training examples for the news reader (slow, resumable)."""
    from .collectors import news

    end = args.to or dt.date.today()
    start = args.from_ or (end - dt.timedelta(days=int(args.months * 30.4)))
    rc = 0
    with connect() as conn:
        for m in _markets(args):
            try:
                if m == "IN":
                    from .http import NseClient

                    client = NseClient(delay=max(get_settings().nse_request_delay, 1.0))
                    out = news.backfill_in(conn, client, start, end)
                else:
                    out = news.backfill_us(conn, start, end)
                print(f"news backfill {m} {start}..{end}: {out}")
                if out.get("stopped"):
                    rc = 1
            except Exception as e:
                log.exception("news-backfill %s failed", m)
                notify.send(f"❌ Jineeei news-backfill {m} failed: {type(e).__name__}: {e}"[:1000])
                rc = 1
    return rc


def cmd_us_events(args) -> int:
    from .collectors import us_events

    with connect() as conn:
        out = us_events.collect(conn, getattr(args, "from_", None), getattr(args, "to", None),
                                sec=not getattr(args, "no_sec", False))  # fmt: skip
    log.info("us events: %s", out)
    return 0


def cmd_marks(args) -> int:
    import json

    from .research import data, marks
    from .web.jobs import REPORT_DIR

    rc = 0
    for m in _markets(args):
        try:
            with data.research_connection(get_settings().database_url) as rconn:
                inp = marks.load(rconn, m)
                ranked = marks.score(inp)
                bt = None
                if not args.no_backtest:
                    end = inp["as_of"]
                    px = data.prices(m, end - dt.timedelta(days=365 * 5), end, universe=f"{m}_LIQ",
                                     history_days=400, conn=rconn)  # fmt: skip
                    bt = marks.backtest(px, marks.weights(m))
            if ranked.empty:
                log.warning("marks %s: nothing to score (no liquid universe yet?)", m)
                continue
            with connect() as conn:
                n = marks_store(conn, m, inp["as_of"], ranked)
            log.info("marks %s %s: %d stocks scored; top: %s", m, inp["as_of"], n,
                     ", ".join(ranked["symbol"].head(10)))  # fmt: skip
            if bt is not None:
                REPORT_DIR.mkdir(parents=True, exist_ok=True)
                bt["computed"] = dt.datetime.now().isoformat(timespec="minutes")
                (REPORT_DIR / f"marks-backtest-{m}.json").write_text(json.dumps(bt, default=str))
                if bt.get("ok"):
                    print(f"{m} price-based marks, top {bt['top']} monthly: {bt['top_excess']:+.2%} vs "
                          f"universe, luck band {bt['band'][0]:+.2%}..{bt['band'][1]:+.2%} "
                          f"({bt['verdict']}), {bt['months']} months")  # fmt: skip
        except Exception as e:
            log.exception("marks %s failed", m)
            notify.send(f"❌ Jineeei marks {m} failed: {type(e).__name__}: {e}"[:1000])
            rc = 1
    return rc


def cmd_predict_eval(args) -> int:
    from .research import data, predict_eval

    overrides = {}
    for part in filter(None, (args.weights or "").split(",")):
        k, _, v = part.partition("=")
        overrides[k.strip()] = float(v)
    horizons = [int(h) for h in str(args.horizons).split(",") if h.strip()]
    rc = 0
    for m in _markets(args):
        try:
            with data.research_connection(get_settings().database_url) as rconn, connect() as wconn:
                res = predict_eval.run(rconn, wconn, m, months=args.months, horizons=horizons,
                                       model=args.model, weight_overrides=overrides,
                                       rescore=args.rescore, reps=args.reps)  # fmt: skip
            print(predict_eval.report(res))
        except Exception as e:
            log.exception("predict-eval %s failed", m)
            notify.send(f"❌ Jineeei predict-eval {m} failed: {type(e).__name__}: {e}"[:1000])
            rc = 1
    return rc


def cmd_predictions_score(args) -> int:
    from .research import paper, predictions

    with paper.float_numeric(connect()) as conn:
        r = predictions.score_all(conn)
    print(
        f"predictions: {r['legs_scored']} leg(s) scored, {r['legs_waiting'] - r['legs_scored']} still waiting"
    )
    return 0


def cmd_pool(args) -> int:
    """Refresh the Recommended pool, then (unless --no-eval) test the models and rank it."""
    from .research import paper, pool, pool_eval

    rc = 0
    for m in _markets(args):
        try:
            with paper.float_numeric(connect()) as conn:
                if args.no_eval:
                    r = pool.refresh(conn, m)
                    print(
                        f"pool {m}: added {r['added']}"
                        if r.get("as_of")
                        else f"pool {m}: {r.get('reason')}"
                    )
                    continue
                r = pool_eval.run(conn, m, force_walk=args.force_walk)
            if not r["ok"]:
                print(f"pool {m}: {r['reason']}")
                rc = 1
                continue
            print(f"pool {m}: {r['pool']} stocks, {r['chosen']} chosen, {r['seconds']}s"
                  + (f" ({r['note']})" if r["note"] else ""))  # fmt: skip
            _evaluate_after_pool(m)
            if not args.no_paper and r["chosen"]:
                # saved before the next open, so every night's picks are on the record, not only the ones I send
                try:
                    with paper.float_numeric(connect()) as conn:
                        pr = paper.from_pool(conn, m)
                    print(f"pool {m}: Paper test list {pr['list_key']} ({pr['algo']} stocks, "
                          f"{pr['control']} random control)")  # fmt: skip
                except (ValueError, paper.Locked) as e:
                    print(f"pool {m}: not saved to Paper test: {e}")
        except Exception as e:
            log.exception("pool %s failed", m)
            print(f"pool {m} FAILED: {type(e).__name__}: {e}")
            notify.send(f"❌ Jineeei pool {m} failed: {type(e).__name__}: {e}"[:1000])
            rc = 1
    return rc


def _evaluate_after_pool(m: str) -> None:
    """The Evaluator checklist for the pool and the models' top list (cheap: stored data only)."""
    from .research import evaluator, paper

    try:
        with paper.float_numeric(connect()) as conn:
            r = evaluator.run_pool(conn, m)
        print(f"evaluator {m}: " + (f"{r['stocks']} stocks, {r['verdicts']}" if r["ok"] else r["reason"]))
    except Exception as e:  # never lose the ranking over the checklist
        log.exception("evaluator %s failed", m)
        print(f"evaluator {m} FAILED: {type(e).__name__}: {e}")


def cmd_evaluate(args) -> int:
    """The Evaluator on the pool + top list (default) or on given symbols; prints marks, stores them."""
    from .research import evaluator, paper

    rc = 0
    for m in _markets(args):
        with paper.float_numeric(connect()) as conn:
            if args.symbols:
                syms = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
                rows = evaluator.evaluate(conn, m, syms, hold=args.hold)
                cfg = evaluator.load_config()
                evaluator.store(conn, m, rows, {s: {"context": "manual"} for s in syms}, cfg["version"])
                res = {"market": m, "as_of": rows[0]["as_of"] if rows else "-", "stocks": len(rows),
                       "verdicts": {k: sum(r["verdict"] == k for r in rows) for k in ("red", "amber", "green")}}  # fmt: skip
            else:
                res = evaluator.run_pool(conn, m, args.hold)
                if not res["ok"]:
                    print(f"evaluator {m}: {res['reason']}")
                    rc = 1
                    continue
                rows = res["rows"]
            print(evaluator.text_report(res, rows))
            if args.detail:
                for r in rows:
                    print(f"\n{r['symbol']}  {r['mark']}  {r['text']}")
                    for c in r["checks"]:
                        if c["status"] not in ("green",):
                            print(f"   {c['status']:<8}{c['id']:<4}{c['name']}: {c['evidence']}")
    return rc


def cmd_features(args) -> int:
    from .research import data, features

    rc = 0
    for m in _markets(args):
        try:
            with data.research_connection(get_settings().database_url) as rconn, connect() as wconn:
                res = features.run(rconn, wconn, m, start=args.from_, end=args.to,
                                   rebuild=args.rebuild, with_marks=not args.no_marks)  # fmt: skip
            print(features.report(res))
            if not res.get("ok"):
                rc = 1
        except Exception as e:
            log.exception("features %s failed", m)
            notify.send(f"❌ Jineeei features {m} failed: {type(e).__name__}: {e}"[:1000])
            rc = 1
    return rc


def cmd_us_vix(args) -> int:
    from .collectors import us_vix

    with connect() as conn:
        r = us_vix.collect(conn)
    print(f"us-vix: {r['rows']} rows from {r['source']} ({r['first']}..{r['last']})")
    return 0


def cmd_world(args) -> int:
    """World markets: daily closes of 19 indices / rates / commodities into world_daily (twice a day, see jineeei-world.timer)."""
    from .collectors import world

    with connect() as conn:
        r = world.collect(conn, keys=args.series or None)
    for k, v in r["series"].items():
        src = "+".join(v["sources"]) or "none"
        print(
            f"world {k:<10} {v['rows']:>5} rows  {src:<14} {v['first'] or '-'}..{v['last'] or '-'}"
            + (f"   ({'; '.join(v['errors'])[:160]})" if v["errors"] else "")
        )
    print(
        f"world: {r['rows']} rows"
        + (f"; no data for {', '.join(r['failed'])}" if r["failed"] else "")
    )
    return 0


def cmd_catchup(args) -> int:
    """Boot and hourly (jineeei-catchup.timer): if a collect or process run is still owed, queue the fix-everything chain once for the job runner."""
    import time

    from . import catchup

    conn = None
    for attempt in range(int(args.wait_tries)):  # at boot Postgres (docker) may still be starting
        try:
            conn = connect()
            break
        except Exception as e:  # noqa: BLE001
            log.warning("catchup: database not reachable yet (%s)", e)
            if attempt + 1 < int(args.wait_tries):
                time.sleep(float(args.wait_seconds))
    if conn is None:
        print("catchup: database not reachable; the next run tries again")
        return 1
    with conn:
        d = catchup.run(conn, None if args.dry_run else notify.send) if not args.dry_run else catchup.decide(conn)
    print(f"catchup: {d['action']}: {d['reason']}" + (f"; chain {' > '.join(d['jobs'])}" if d["jobs"] else ""))
    return 0




def _open_chain(conn, trigger: str) -> str | None:
    """The queue id of a chain of this kind (trigger 'weekly' / 'fortnightly') that still has queued or running jobs, or None."""
    row = conn.execute("SELECT queue_id FROM job_queue WHERE trigger = %s AND status IN ('queued', 'running') AND queue_id IS NOT NULL ORDER BY id DESC LIMIT 1", (trigger,)).fetchone()
    conn.commit()
    return row[0] if row else None


def _wait_for_chain(conn, qid: str, poll: float, deadline: float) -> bool:
    """Wait until every job of a chain is done; False when the deadline passes first."""
    import time

    while time.monotonic() < deadline:
        left = conn.execute("SELECT count(*) FROM job_queue WHERE queue_id = %s AND status IN ('queued', 'running')", (qid,)).fetchone()[0]
        conn.commit()
        if not left:
            return True
        time.sleep(poll)
    return False


def cmd_weekly(args) -> int:
    """The study chains (jineeei-weekly.timer Sundays; jineeei-fortnightly.timer Saturdays, `--set fortnightly`): queued for the job runner and run one at a
    time. This waits for them, so the run log shows the chain as one job with a step per study; a study that fails does not stop the ones after it.
    The fortnightly chain only queues the studies that are due (chains.due) and is recorded ok with "nothing due" when none is. A chain never starts while
    a chain of the other kind is still open: it waits for that one first."""
    import time

    from . import chains, jobqueue

    kind = getattr(args, "set", None) or "weekly"
    other = "fortnightly" if kind == "weekly" else "weekly"
    poll, deadline = float(args.poll), time.monotonic() + float(args.max_hours) * 3600
    with jobrun.job(kind) as h, connect() as conn:
        theirs = _open_chain(conn, other)
        if theirs:
            print(f"{kind}: the {other} chain is still running; waiting for it", flush=True)
            if not _wait_for_chain(conn, theirs, poll, deadline):
                h.rc = 1
                print(f"{kind}: gave up waiting for the {other} chain", flush=True)
                return 1
        qid = _open_chain(conn, kind)  # a chain of this kind is already queued or running (the timer fired twice, or a restart): wait for that one
        if qid is None:
            names = list(WEEKLY_JOBS)
            if kind == "fortnightly":
                todo = chains.due(conn)
                names = [d["job"] for d in todo]
                if not names:
                    h.message = "nothing due"
                    print("fortnightly: nothing due", flush=True)
                    return 0
                print("fortnightly: due: " + ", ".join(f"{d['job']} ({'never run' if d['last'] is None else str(round(d['age_days'])) + ' days'})" for d in todo), flush=True)
            qid = jobqueue.enqueue_chain(conn, names, trigger=kind)["id"]
        _wait_for_chain(conn, qid, poll, deadline)
        rows = conn.execute("SELECT name, status, started_at, exit_code, log_tail FROM job_queue WHERE queue_id = %s ORDER BY seq, id", (qid,)).fetchall()
        conn.commit()
        bad = 0
        for name, status, started, code, tail in rows:
            step = {"ok": "ok", "problems": "ok", "failed": "failed", "cancelled": "skipped"}.get(status, "failed")
            msg = None if step == "ok" else (jobqueue._summary(status, tail, code) or status)
            jobrun.record_step(name, step, code, msg, started, market_in_name=True)
            bad += step == "failed" or status in ("queued", "running")
        h.rc = 1 if bad else 0
        print(f"{kind}: {len(rows) - bad} of {len(rows)} studies ok")
        return h.rc


def cmd_job_runner(args) -> int:
    """The job runner: takes the jobs the dashboard queued (table job_queue) and runs them one at a time (jineeei-jobrunner.service)."""
    from . import jobqueue

    return jobqueue.serve(connect, once=bool(args.once), poll=float(args.poll))


def cmd_jobs_running(args) -> int:
    """One line per job the job runner is running now ("process-in (running 12 min)"), nothing when it is idle. scripts/update.sh waits on this
    before restarting the runner. Always exits 0: a database that cannot be read prints nothing here and the script says so."""
    with connect() as conn:
        from . import jobqueue

        for r in jobqueue.running(conn):
            print(f"{r['label']} (running {r['minutes']} min)")
    return 0


def cmd_study_run(args) -> int:
    """Compute one Research study and store the result (table study_runs); the dashboard only reads it. Queued by the Run button."""
    import json

    from .research import data, paper
    from .web import studies

    rconn = data.research_connection()
    try:
        with paper.float_numeric(connect()) as wconn:
            out = studies.run_and_store(rconn, wconn, args.kind, args.market.upper(), json.loads(args.params or "{}"))
    finally:
        rconn.close()
    print(f"study {args.kind} {args.market}: {'stored' if out['ok'] else 'nothing to study: ' + str(out['error'])} ({out['seconds']:.0f} s)")
    return 0


def cmd_world_study(args) -> int:
    """Lead-lag study: does one market predict another? Prints the report, stores the run (the Markets page shows it)."""
    import json
    from pathlib import Path

    from .research import data, world_leadlag

    rconn = data.research_connection()
    fitted: dict = {}
    try:
        r = world_leadlag.run(rconn, only=args.target or None, fitted_out=fitted)
    finally:
        rconn.close()
    print(world_leadlag.text_report(r))
    if r.get("ok") and not args.no_store:
        with connect() as wconn:
            rid = world_leadlag.save(wconn, r)
            print(f"Stored as run {rid}: the Markets page shows it.")
            if not args.target:  # a one-target run must not replace the models of the full study
                n = world_leadlag.save_models(wconn, rid, r, fitted)
                print(f"Kept the fitted passing models of {n} targets for the nightly scoring.")
    if args.save and r.get("ok"):
        out = Path(args.save).expanduser() / "world-study.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(r, default=str))
    return 0 if r.get("ok") else 1


def cmd_signals(args) -> int:
    from .research import signals

    with connect() as conn:
        for m in _markets(args):
            done = signals.sync(conn, m, rebuild=args.rebuild)
            print(f"signals {m}: " + ", ".join(f"{k} {v}" for k, v in done.items()))
    return 0


def cmd_baskets(args) -> int:
    import json
    from pathlib import Path

    from .research import baskets, data
    from .web.jobs import REPORT_DIR

    names = [x.strip() for x in args.signals.split(",") if x.strip()] if args.signals else None
    for m in _markets(args):
        with data.research_connection(get_settings().database_url) as rconn, connect() as wconn:
            r = baskets.run(rconn, wconn, m, names, top=args.top, target=args.target, h=args.horizon,
                            start=args.from_, end=args.to, max_ret5=args.max_ret5)  # fmt: skip
        print(baskets.text_report(r))
        print()
        out = Path(args.save).expanduser() if args.save else REPORT_DIR
        out.mkdir(parents=True, exist_ok=True)
        (out / f"baskets-{m}.json").write_text(json.dumps(r, default=str))
    return 0


def _signals_nightly(market: str) -> int:
    rc = _guarded(
        f"signals-{market}", cmd_signals, argparse.Namespace(market=market, rebuild=False)
    )
    return rc | _guarded(f"baskets-{market}", cmd_baskets, argparse.Namespace(
        market=market, signals="", top=5, target=10, horizon=15, from_=None, to=None,
        max_ret5=None, save=None))  # fmt: skip


def _trades_nightly(market: str) -> int:
    """The Trades step at the end of processing: sell advice, the next buy day's frozen list, shadows, Telegram. It
    sits on top of the data jobs: a failure here is logged and reported, but never changes their result."""
    try:
        from .research import trade_run

        with connect() as conn:
            r = trade_run.run(conn, market, notify=True)
        print(f"trades {market}: " + (r.get("skipped") or ("errors: " + str(r["errors"]) if r.get("errors") else "ok")), flush=True)
    except Exception as e:
        log.exception("trades %s failed", market)
        jobrun.failed(f"{type(e).__name__}: {e}")
        print(f"trades {market} FAILED: {type(e).__name__}: {e}", flush=True)
        notify.send(f"⚠ Jineeei trades step {market} failed: {type(e).__name__}: {e}"[:600])
    return 0


def _groww_nightly(market: str = "IN") -> int:
    """Groww holdings and trades into Jineeei (read-only). Guarded: a Groww problem is reported, never fails the job."""
    try:
        from .groww import sync as groww_sync

        with connect() as conn:
            r = groww_sync.run(conn, trigger="nightly")
        print(groww_sync.summary_line(r), flush=True)
    except Exception as e:  # noqa: BLE001 - never part of the nightly result
        from .groww.client import redact

        log.error("groww sync failed: %s", redact(f"{type(e).__name__}: {e}"))
        jobrun.failed(f"groww sync: {type(e).__name__}: {e}")
        print(redact(f"groww sync FAILED: {type(e).__name__}: {e}"), flush=True)
    return 0


def cmd_groww_sync(args) -> int:
    from .groww import client as gclient
    from .groww import sync as groww_sync

    if w := gclient.check_env_file():
        print(f"WARNING: {w}")
    with connect() as conn:
        r = groww_sync.run(conn, trigger="cli", what=args.what)
    print(groww_sync.summary_line(r))
    for k in ("holdings", "trades"):
        d = r.get(k) or {}
        for key, label in (("added", "holding added"), ("updated", "holding updated"), ("conflict", "several holdings rows, left alone"),
                           ("unknown", "not a known NSE stock"), ("gone", "no longer at Groww"), ("matched", "matched a fill"),
                           ("imported", "imported as a fill"), ("outside", "outside the Trades test"), ("failed", "failed")):  # fmt: skip
            for x in d.get(key) or []:
                print(f"  {label}: {x if isinstance(x, str) else x.get('symbol')}" + (f" ({x['error']})" if isinstance(x, dict) and x.get("error") else ""))
    for n in r.get("notes") or []:
        print("  note:", n)
    return 0 if r.get("status") in ("ok", "skipped") else 1


def cmd_groww_check(args) -> int:
    from .groww import check

    return check.run()


def cmd_groww_feed(args) -> int:
    from .groww import live as glive

    r = glive.run_feed(connect)
    print(f"groww-feed: {r}")
    return 0


def cmd_groww_snapshot(args) -> int:
    from .groww import live as glive

    with connect() as conn:
        r = glive.take_snapshot(conn, force=args.force)
    print(f"groww-snapshot: {r}")
    return 0


def cmd_groww_bars(args) -> int:
    from .groww import live as glive

    with connect() as conn:
        r = glive.sync_bars(conn, backfill_days=args.backfill)
    print(f"groww-bars: {r}")
    return 0


_OBSERVE_WHAT = {
    "returns": "the 2-week return model may take over the Recommended order (only after the weekly gate: 3 consecutive weekly verdicts that beat random stocks and the most volatile stocks on the basket mean and median)",
    "meta": "the meta model may take over the Recommended order (only after the weekly gate: 3 consecutive passing weekly verdicts)",
    "calibration": "the Recommended table shows the recalibrated chance of +10% (display only; the order is untouched)",
    "calibration_order": "the pool candidates are ordered by the recalibrated chance (needs `calibration` too; never while the meta model is in charge)",
}


def _observe_status(conn, markets, cfg) -> list[str]:
    """The lines `jineeei observe --status` prints (also shown before an approval): switches, gate, last weekly verdicts, head-to-head."""
    from .research import observe
    from .research import observe_champion as champ

    ap = observe.approvals(conn)
    lines = []
    for k, what in _OBSERVE_WHAT.items():
        row = ap.get(k)
        eff = bool((cfg.get("returns") or {}).get("approved") if k == "returns" else cfg["meta"]["approved"] if k == "meta" else cfg["calibration"].get("approved" if k == "calibration" else "order_approved"))
        src = f"console, {row['set_at']:%Y-%m-%d %H:%M} by {row['actor'] or '?'}" if row else "config/observe.toml"
        lines.append(f"  {k}: {'APPROVED' if eff else 'off'} ({src}) - {what}")
    for k in ("returns", "meta"):
        c = champ.kind_cfg(cfg, k)
        if c["approved"]:
            lines.append(f"  {k} approved_on (live head-to-head counts from here): {c['approved_on'] or 'not set'}")
    for m in markets:
        r = champ.report(conn, m, cfg)
        kind = champ.active_kind(conn, m, cfg)
        lines.append(f"{m}: {(kind or 'old').upper() + ' ORDER IN FORCE' if kind else 'old ranking in force'}")
        for k in champ.KINDS:
            g, h = r["gates"][k], r["head2head_by_kind"][k]
            lines.append(f"   {k}: {g['why']}")
            lines.append("      weekly verdicts (newest first): " + (", ".join(f"{w['week']} {champ.STATUS_LABEL.get(w['status'], w['status'])}" for w in g["weeks"]) or "none yet"))
            lines.append(f"      head-to-head ({h.get('metric', '?')}): {h.get('status', '?')}" + (f" - {h['why']}" if h.get("why") else ""))
        lines.append(f"   nights stored {r['nights']['stored']}, live {r['nights']['live']}")
    return lines


def _observe_approval(args) -> int:
    """`jineeei observe --status | --approve KEY | --revoke KEY [--yes]`: the owner's switches without editing config/observe.toml. Records a row in
    observe_approvals (the newest per key wins over the file); changes no order, trade or file by itself."""
    from .research import observe, paper

    markets = _markets(args)
    with paper.float_numeric(connect()) as conn:
        cfg = observe.effective_config(conn)
        key = args.approve or args.revoke
        if not key:
            print("Observation switches:")
            print("\n".join(_observe_status(conn, markets, cfg)))
            return 0
        on = bool(args.approve)
        print(f"{'APPROVE' if on else 'REVOKE'} '{key}': {_OBSERVE_WHAT[key]}.")
        print("\n".join(_observe_status(conn, markets, cfg)))
        if on and key == "calibration_order" and not cfg["calibration"].get("approved"):
            print("Note: calibration_order does nothing until `--approve calibration` is also set.")
        if not getattr(args, "yes", False):
            if not sys.stdin.isatty():
                print("Not changed: no terminal to confirm on (use --yes to confirm).")
                return 1
            if input(f"Type {'APPROVE' if on else 'REVOKE'} to confirm: ").strip() != ("APPROVE" if on else "REVOKE"):
                print("Not changed.")
                return 1
        row = observe.set_approval(conn, key, on, actor=os.environ.get("USER") or "console", note=(args.note or None))
        cfg = observe.effective_config(conn)
        print(f"{'Approved' if on else 'Revoked'} '{key}'" + (f" on {row['approved_on']}" if on else "") + ". Takes effect at once (the pages read it live); no restart needed.")
        if key in ("meta", "returns"):
            print("\n".join(_observe_status(conn, markets, cfg)))
        return 0


def cmd_observe(args) -> int:
    """Observation tracker: today's entries, the baseline, every open 10-session path, then the analysis (calibration, meta model, proposals).
    With --status / --approve / --revoke it only shows or sets the owner's switches."""
    from .research import observe, paper

    if getattr(args, "approve", None) or getattr(args, "revoke", None) or getattr(args, "status", False):
        return _observe_approval(args)
    rc = 0
    if getattr(args, "audit", False) or getattr(args, "relabel", False):
        from .research import observe_audit

        for m in _markets(args):
            with paper.float_numeric(connect()) as conn:
                if getattr(args, "relabel", False):
                    cfg_ = observe.effective_config(conn)
                    print(f"observe {m} relabel: {observe.relabel(conn, m, cfg_, force=bool(getattr(args, 'force', False)))}", flush=True)
                    # the page reads the stored analysis: without a new one the labels just written never reach it (the "Market, same windows" column stayed empty)
                    from .research import observe_stats

                    print(f"observe {m} analysis: {observe_stats.run(conn, m, cfg_)}", flush=True)
                if getattr(args, "audit", False):
                    print(observe_audit.render(observe_audit.audit(conn, m, n=int(getattr(args, "n", 5) or 5))), flush=True)
        return 0
    for m in _markets(args):
        try:
            with paper.float_numeric(connect()) as conn:
                r = observe.run(conn, m, do_backfill=bool(getattr(args, "backfill", False)))
            p = r["paths"]
            print(
                f"observe {m}: entered {r['entered']}, baseline {r['baseline']}, fresh {r['fresh']}; paths: {p['updated']} updated, "
                f"{p['complete']} complete, {p['no_data']} no data, {p['open']} were open"
                + (f"; backfill {r['backfill']}" if "backfill" in r else "")
                + (f"; champion {r['champion']}" if r.get("champion") else "")
                + (f"; analysis {r['analysis']}" if "analysis" in r else ""),
                flush=True,
            )
        except Exception as e:
            log.exception("observe %s failed", m)
            print(f"observe {m} FAILED: {type(e).__name__}: {e}", flush=True)
            rc = 1
    return rc


def _observe_nightly(market: str) -> int:
    """Guarded: the tracker never fails the nightly job (jobrun.failed marks the step in the log)."""
    try:
        if cmd_observe(argparse.Namespace(market=market, backfill=False)):
            jobrun.failed("observe failed; see the log")
    except Exception as e:
        log.exception("observe %s failed", market)
        jobrun.failed(f"{type(e).__name__}: {e}")
    return 0


def cmd_stock_verdicts(args) -> int:
    """Stock > Chat: scores the verdicts the tab stored (10 / 20 / 60 sessions against the index) and prints the hit rate. Reads and fills `stock_verdicts` only."""
    from .research import paper, stock_verdict

    for m in _markets(args):
        with paper.float_numeric(connect()) as conn:
            r = stock_verdict.nightly(conn, m)
            s = stock_verdict.summary(conn, m)
        print(f"stock-verdicts {m}: {r['scored']} outcomes scored, {r['pending']} verdicts still waiting for sessions", flush=True)
        for h, x in s["horizons"].items():
            rate = f"{x['hit_rate'] * 100:.0f}% right" if x["hit_rate"] is not None else f"too few ({x['n']} of {s['min_n']})"
            print(f"  after {h} sessions: {x['n']} scored, {rate}", flush=True)
    return 0


def _stock_verdicts_nightly(market: str) -> int:
    """Guarded: scoring never fails the nightly job."""
    try:
        cmd_stock_verdicts(argparse.Namespace(market=market))
    except Exception as e:
        log.exception("stock-verdicts %s failed", market)
        jobrun.failed(f"{type(e).__name__}: {e}")
    return 0


def _lockups_nightly(market: str) -> int:
    """Keeps the estimated lock-up dates of recent listings current for the evaluator's A4 flag. Guarded; never fails the job."""
    try:
        from .research import new_listings

        with connect() as conn:
            r = new_listings.refresh_lockups(conn, market)[market]
        print(f"lockups {market}: {r['dates']} dates for {r['stocks']} recent listings", flush=True)
    except Exception as e:
        log.exception("lockups %s failed", market)
        jobrun.failed(f"{type(e).__name__}: {e}")
        print(f"lockups {market} FAILED: {type(e).__name__}: {e}", flush=True)
    return 0


def _swing_nightly(market: str) -> int:
    """Swing desk zones for the watchlist after processing: saved, and sent to Telegram when one is in a sell/buy zone.
    Guarded like the Trades step: a failure is reported but never changes the data jobs' result."""
    try:
        from .research import swing

        with connect() as conn:
            r = swing.run_signals(conn, market, notify_fn=notify.send)
        print(f"swing {market}: {r['watching']} watched, {r['actions']} in a zone", flush=True)
    except Exception as e:
        log.exception("swing %s failed", market)
        jobrun.failed(f"{type(e).__name__}: {e}")
        print(f"swing {market} FAILED: {type(e).__name__}: {e}", flush=True)
        notify.send(f"⚠ Jineeei swing desk {market} failed: {type(e).__name__}: {e}"[:600])
    try:  # the Range finder's list for the Swing tab and the near-floor message; the watchlist's own break alerts are above
        from .research import range_finder

        with connect() as conn:
            r = range_finder.nightly(conn, market, notify_fn=notify.send)
        print(f"range-finder {market}: {r.get('listed', 0)} listed, {r.get('near_floor', 0)} near the floor" + ("" if r.get("ok") else f" ({r.get('reason')})"), flush=True)
    except Exception as e:
        log.exception("range finder %s failed", market)
        jobrun.failed(f"range finder: {type(e).__name__}: {e}")
        print(f"range-finder {market} FAILED: {type(e).__name__}: {e}", flush=True)
        notify.send(f"⚠ Jineeei range finder {market} failed: {type(e).__name__}: {e}"[:600])
    return 0


def cmd_range_finder(args) -> int:
    """Range finder: today's list (stored for the Swing tab; --notify sends the near-floor stocks), --study on history, or --why SYMBOL."""
    from .research import data, range_finder

    rc = 0
    if args.accept:
        with data.research_connection(get_settings().database_url) as rconn:
            r = range_finder.acceptance(rconn)
        print(range_finder.text_acceptance(r))
        return 0 if r["ok"] else 1
    if args.why:
        found = False
        for m in _markets(args):
            try:
                with data.research_connection(get_settings().database_url) as rconn:
                    r = range_finder.why(rconn, m, args.why)
            except Exception as e:
                log.exception("range-finder --why %s failed", m)
                print(f"range-finder --why {m} failed: {type(e).__name__}: {e}")
                rc = 1
                continue
            if r.get("ok") or args.market != "all":
                found = True
                print(range_finder.text_why(r))
                print()
        if not found and rc == 0:
            print(f"range-finder --why: {args.why.upper()} is not a stock we have prices for")
            rc = 1
        return rc
    for m in _markets(args):
        try:
            with data.research_connection(get_settings().database_url) as rconn, connect() as wconn:
                if args.study:
                    r = range_finder.run_study(rconn, m, years=args.years, variants=not args.no_variants)
                    print(range_finder.text_report(r, "study"))
                    kind = "study"
                else:
                    r = range_finder.live(rconn, m)
                    print(range_finder.text_report(r, "live"))
                    kind = "live"
                print()
                if r.get("ok") and not args.no_store:
                    print(f"Stored as run {range_finder.save(wconn, kind, r)}: Research > Swing desk shows it.")
                if r.get("ok") and kind == "live" and args.notify:
                    msg = range_finder.near_floor_message(m, r)
                    if msg:
                        notify.send(msg)
                        print("Sent the near-floor list to Telegram.")
        except Exception as e:
            log.exception("range-finder %s failed", m)
            print(f"range-finder {m} failed: {type(e).__name__}: {e}")
            rc = 1
    return rc


def cmd_swing_run(args) -> int:
    """Swing desk: compute and save today's zones for the watchlist (and send them with --notify)."""
    from .research import swing

    rc = 0
    for m in _markets(args):
        with connect() as conn:
            r = swing.run_signals(conn, m, notify_fn=notify.send if args.notify else None)
        print(f"swing {m}: {r['watching']} watched, {r['saved']} saved, {r['actions']} in a zone")
        for z in r["signals"]:
            w = f"  ⚠ {'; '.join(z['warnings'])}" if z["warnings"] else ""
            print(f"  {z['symbol']:<12}{z['signal']:<6}{z['price']:>12,.2f}  {z['reason']}{w}")
    return rc


def cmd_new_listings(args) -> int:
    """New listings: refresh estimated lock-up dates, tag a stock's listing kind, or run the study of the two listing rules."""
    from .research import data
    from .research import new_listings as nl

    if args.set_kind:
        if not args.symbol or not args.market or args.market == "all":
            print("new-listings: --set-kind needs --market IN|US and --symbol")
            return 1
        with connect() as conn:
            try:
                nl.set_kind(conn, args.market, args.symbol, args.set_kind)
            except (LookupError, ValueError) as e:
                print(f"new-listings: {e}")
                return 1
        print(f"{args.market}:{args.symbol.upper()} is now tagged {args.set_kind}")
        return 0
    if getattr(args, "stitch", False):
        with connect() as conn:
            done = nl.stitch_when_issued(conn)
        for d in done:
            print(f"{d['from']} -> {d['to']}: {d['bars_moved']} bars moved (first day {d['first_day']})")
        print(f"{len(done)} when-issued tickers stitched" if done else "no when-issued tickers to stitch")
        return 0
    if args.lockups:
        with connect() as conn:
            for m, v in nl.refresh_lockups(conn, None if args.market == "all" else args.market).items():
                print(f"{m}: {v['dates']} estimated lock-up dates for {v['stocks']} recent listings")
        return 0
    rc = 0
    for m in _markets(args):
        try:
            with data.research_connection(get_settings().database_url) as rconn:
                print(nl.text_report(nl.study(rconn, m)))
                print()
        except Exception as e:
            log.exception("new-listings %s failed", m)
            print(f"new-listings {m} failed: {type(e).__name__}: {e}")
            rc = 1
    return rc


def cmd_swing_add(args) -> int:
    """Swing desk: add or update a watchlist stock."""
    from .research import swing

    kw = {k: v for k, v in (("sell_up", args.sell_up), ("rebuy_down", args.rebuy_down), ("mode", args.mode), ("max_hold", args.max_hold),
                            ("stop", args.stop), ("state", args.state), ("ref_price", args.ref_price)) if v is not None}  # fmt: skip
    with connect() as conn:
        try:
            w = swing.add_watch(conn, args.market, args.symbol, **kw)
        except (LookupError, ValueError) as e:
            print(f"swing-add: {e}")
            return 1
    print(f"watching {w['market']}:{w['symbol']} — {w['state']} from {w['ref_price']:g}; sell {w['mode']} +{w['sell_up']:.0%}, "
          f"re-buy -{w['rebuy_down']:.0%}")
    return 0


def _trade_markets(m: str | None) -> list[str]:
    return ["IN", "US"] if m in (None, "both", "all") else [m]


def cmd_trades(args) -> int:
    """Run the Trades step now (advice, buy day, shadows, messages), for one market or both."""
    from .research import trade_run

    for m in _trade_markets(args.market):
        with connect() as conn:
            r = trade_run.run(conn, m, notify=args.notify)
        adv = (r.get("advice") or {}).get("created") or []
        bd = r.get("buy_day")
        print(f"trades {m}: " + (r.get("skipped") or f"{len(adv)} new advice"
              + (f", buy day {bd['buy_session']}" if isinstance(bd, dict) and bd.get("buy_session") else "")
              + (f", problems {r['errors']}" if r.get("errors") else "")))  # fmt: skip
    return 0


def cmd_trades_watch(args) -> int:
    from .research import trade_messages

    with connect() as conn:
        r = trade_messages.watch(conn, args.market)
        if args.market == "IN":  # the news-catalyst intraday paper watch rides the same 15-minute timer; guarded, advice only
            try:
                from .research import news_watch

                n = news_watch.watch(conn)
                if n.get("entries") or n.get("closed") or n.get("fading") or n.get("error"):
                    print(f"news-intraday-watch: {n}")
            except Exception as e:
                log.exception("news intraday watch failed")
                print(f"news-intraday-watch failed: {type(e).__name__}: {e}")
            try:  # the catalyst-intraday paper test: one price per frozen stock per run (the fallback when minute bars are missing)
                from .research import catalyst_intraday

                c = catalyst_intraday.snapshot(conn)
                if c.get("error"):
                    print(f"catalyst-intraday snapshot: {c}")
            except Exception as e:
                log.exception("catalyst-intraday snapshot failed")
                print(f"catalyst-intraday snapshot failed: {type(e).__name__}: {e}")
        try:  # the AI manager's paper account: a resting limit or a plan level reached on a live print fills now (only while the live feed is on)
            from .manager import engine as manager_engine

            mw = manager_engine.watch(conn, args.market)
            if mw.get("fills") or mw.get("error"):
                print(f"manager-watch {args.market}: {mw}")
        except Exception as e:
            log.exception("manager watch failed")
            print(f"manager-watch failed: {type(e).__name__}: {e}")
    print(f"trades-watch {args.market}: {r}")
    return 0  # a flaky feed must not mark the unit failed every 15 minutes


def cmd_manager_watch(args) -> int:
    """Every minute while the market is open: the AI manager's paper account fills open orders at today's real open, resting limits and plan levels on
    live prints. Exits at once when nothing is waiting or open. Paper only."""
    from .manager import engine as manager_engine

    with connect() as conn:
        r = manager_engine.watch(conn, args.market)
        try:  # live Telegram alerts on holdings and catalysts; guarded (run never raises) so they can never break the fills
            from .research import live_alerts

            la = live_alerts.run(conn, args.market)
            if la.get("error"):
                print(f"live-alerts {args.market}: {la['error']}")
        except Exception as e:  # noqa: BLE001
            print(f"live-alerts {args.market} failed: {type(e).__name__}")
    if r.get("fills") or r.get("error"):
        print(f"manager-watch {args.market}: {r}")
    return 0  # a flaky feed must not mark the unit failed every minute


def cmd_catalyst_intraday_freeze(args) -> int:
    """09:10 IST: freezes the day's catalyst-intraday paper list from the 08:40 card and sends it. Paper only."""
    from .research import catalyst_intraday as ci

    day = args.day or dt.datetime.now(ZoneInfo("Asia/Kolkata")).date()
    with connect() as conn:
        r = ci.freeze(conn, day, send=notify.send if not args.no_notify else (lambda _t: False))
    print(f"catalyst-intraday-freeze {day}: {r}")
    return 0


def cmd_catalyst_intraday_score(args) -> int:
    """After the close: simulates the day's frozen list (A, B, C, baseline) from the minute bars or the watch snapshots; one Telegram line."""
    from .research import catalyst_intraday as ci

    send = notify.send if not args.no_notify else (lambda _t: False)
    with connect() as conn:
        day = args.day or dt.datetime.now(ZoneInfo("Asia/Kolkata")).date()
        g = ci.fetch_bars(conn, day)  # with groww.live: the frozen stocks' 1-minute candles, so the day is scored from bars, not snapshots
        if g.get("fetched") or g.get("errors"):
            print(f"catalyst-intraday bars {day}: {g}")
        if args.day:
            print(f"catalyst-intraday-score {args.day}: {ci.score_day(conn, args.day, send=send)}")
        else:
            today = dt.datetime.now(ZoneInfo("Asia/Kolkata")).date()
            r = ci.score_day(conn, today, send=send)
            print(f"catalyst-intraday-score {today}: {r}")
            if args.days > 1:
                print(f"earlier days: {ci.score_recent(conn, args.days, send=send)}")
    return 0


def cmd_catalyst_intraday_record(args) -> int:
    from .research import catalyst_intraday as ci

    with connect() as conn:
        r = ci.record(conn, args.days)
        print(ci.record_text(r))
        for v, i in r["review"]["variants"].items():
            print(f"  review {v} ({i['label']}): {i['text']}")
    return 0


def cmd_trades_morning(args) -> int:
    from . import schedule_health
    from .research import trade_messages

    with connect() as conn:
        r = trade_messages.morning(conn, args.market)
        if not r.get("closed"):  # the schedule line: always in the India morning message, in the US one only when something is wrong
            line = schedule_health.morning_line(conn)
            if line and (args.market == "IN" or "all OK" not in line):
                notify.send(f"🗓 {line}")
    print(f"trades-morning {args.market}: {r}")
    return 0


def cmd_heartbeat(args) -> int:
    """Every 15 minutes (jineeei-heartbeat.timer): proves the machine is on, then tells about new schedule problems once."""
    from . import schedule_health

    jobrun.heartbeat()
    try:
        with connect() as conn:
            n = schedule_health.send_alerts(conn, notify.send)
        if n:
            print(f"heartbeat: {n} schedule alert(s) sent", flush=True)
    except Exception as e:  # noqa: BLE001 - the heartbeat itself must stay quiet and cheap
        log.warning("schedule check failed: %s", e)
    return 0


def cmd_schedule_health(args) -> int:
    import json

    from . import schedule_health

    cfg = schedule_health.load_config()
    if args.days:
        cfg["general"]["days"] = args.days
    with connect() as conn:
        res = schedule_health.evaluate(conn, cfg=cfg)
        if args.alert:
            print(f"{schedule_health.send_alerts(conn, notify.send, cfg=cfg, res=res)} alert(s) sent")
    print(json.dumps(res, default=str, indent=1) if args.json else schedule_health.text_report(res))
    return 0 if not res["problems"] else 2


def cmd_run_logged(args) -> int:
    """Run a command (a shell script such as the backup) as a logged job: `jineeei run-logged backup -- /opt/jineeei/scripts/backup.sh`."""
    import subprocess

    cmd = [c for c in args.command if c != "--"]
    if not cmd:
        print("nothing to run")
        return 2
    with jobrun.job(args.job) as h:
        r = subprocess.run(cmd, capture_output=True, text=True, check=False)
        for line in (r.stdout + r.stderr).splitlines():
            print(line)
        h.rc = r.returncode
        return h.rc


def cmd_prep_check(args) -> int:
    from .research import prep

    with connect() as conn:
        print(prep.report(prep.system(), prep.database(conn)))
    return 0


def _features_nightly(market: str) -> int:
    return _own_process(
        "features " + market, cmd_features,
        argparse.Namespace(market=market, from_=None, to=None, rebuild=False, no_marks=False),
        ["features", "--market", market],
    )  # fmt: skip


def _pool_nightly(market: str) -> int:
    return _own_process(
        "pool " + market, cmd_pool,
        argparse.Namespace(market=market, force_walk=False, no_eval=False, no_paper=False),
        ["pool", "--market", market],
    )  # fmt: skip


def _movers_nightly(market: str) -> int:
    """The daily "Before the rally" step: extends the mover table by the new session, then scores the latest session with the stored model
    (the walk-forward judging is reused for 7 days, so this is only the scoring) and stores the Evaluator marks of its picks. Each part runs as
    its own process; whatever happens, it never changes the result of the job (the page then shows an older as-of date, which says so)."""
    _own_process("mover-features " + market, cmd_mover_features,
                 argparse.Namespace(market=market, from_=None, to=None, rebuild=False), ["mover-features", "--market", market])  # fmt: skip
    _own_process("mover-model " + market, cmd_mover_model,
                 argparse.Namespace(market=market, horizon="10,5", force=False), ["mover-model", "--market", market, "--horizon", "10,5"])  # fmt: skip
    return 0


def _own_process(name: str, fn, args, argv: list[str]) -> int:
    """Run a heavy nightly step as its own process. If the system kills it for lack of memory,
    only that step is lost: the steps after it still run, and the log says what happened and how
    much memory the biggest step used. JINEEEI_STEP_PROCESSES=0 runs it in this process (tests)."""
    import os
    import resource
    import subprocess
    import time

    if os.environ.get("JINEEEI_STEP_PROCESSES", "1") == "0":
        return jobrun.run_step(name, fn, args)
    t0 = time.time()
    started = dt.datetime.now(dt.UTC)
    code = subprocess.run([sys.executable, "-m", "jineeei.cli", *argv], check=False).returncode
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6  # KB -> GB (largest step so far)
    secs = int(time.time() - t0)
    if code in (-9, 137):
        msg = (f"{name}: killed by the system, almost certainly out of memory after {secs}s "
               f"(largest step this run used {peak:.1f} GB). The steps after it still run.")  # fmt: skip
        print(msg, flush=True)
        log.error(msg)
        notify.send(f"❌ Jineeei {msg}"[:1000])
        jobrun.record_step(name, "killed", code, msg, started)
        return 1
    print(f"{name}: finished in {secs}s (largest step so far {peak:.1f} GB)", flush=True)
    if code:
        jobrun.record_step(name, "failed", code, f"exited with code {code} after {secs}s", started)
    else:
        jobrun.record_step(name, "ok", 0, None, started)
    return 1 if code else 0


def _mybook_screen_nightly(market: str) -> int:
    """Guarded: this market's My Book screens (buckets 1-3), stored for the page; a panic leader whose bounce signal turned on is sent to Telegram."""
    try:
        from .research import mybook

        with connect() as conn:
            r = mybook.screen_and_alert(conn, market, notify.send)
        print(f"mybook-screen {market}: " + ", ".join(f"{k} {len(v)}" for k, v in r["candidates"].items()) + f" candidates; {len(r['bounce_alerts'])} new bounce signal(s)", flush=True)
    except Exception as e:
        log.exception("mybook screen %s failed", market)
        jobrun.failed(f"{type(e).__name__}: {e}")
    return 0


RADAR_WEEKDAYS = (0, 2, 4)  # Mon / Wed / Fri: the theme radar every second day
RADAR_MAX_AGE_DAYS = 3  # ... and when the last scan is older than this (a holiday on a radar day, a missed night), the next night scans


def _radar_due(now: dt.datetime | None = None) -> bool:
    """True on the night of an India session that falls on Monday, Wednesday or Friday, or when the last stored radar is older than RADAR_MAX_AGE_DAYS;
    never a second time for a session that has been scanned already (a re-run of the night, a catch-up the next morning)."""
    from .research import paper

    now = now or dt.datetime.now(dt.UTC)
    try:
        with connect() as conn:
            session = paper.last_session(conn, "IN")
            last_asof, last_at = conn.execute("SELECT max(as_of), max(created_at) FROM mybook_runs WHERE market = 'IN' AND kind = 'radar'").fetchone()
    except Exception:
        log.exception("radar due check failed")
        return False
    if session is None or (last_asof is not None and last_asof >= session):
        return False
    return session.weekday() in RADAR_WEEKDAYS or last_at is None or (now - last_at).days >= RADAR_MAX_AGE_DAYS


def _mybook_radar_nightly(market: str) -> int:
    """Guarded: the theme radar scan for both markets (as the weekly job did), stored for the page."""
    try:
        cmd_mybook(argparse.Namespace(what="radar", market="all"))
    except Exception as e:
        log.exception("mybook radar failed")
        jobrun.failed(f"{type(e).__name__}: {e}")
    return 0


def _world_score_nightly(market: str) -> int:
    """Guarded: the world lead-lag models fitted by the weekly study score 'Tomorrow / next week' with the closes known tonight."""
    try:
        from .research import data, world_leadlag

        with data.research_connection(get_settings().database_url) as rconn, connect() as wconn:
            r = world_leadlag.score_nightly(rconn, wconn)
        print("world-score: " + r["message"], flush=True)
        if r.get("failed"):
            jobrun.failed(r["message"])
    except Exception as e:
        log.exception("world lead-lag scoring failed")
        jobrun.failed(f"{type(e).__name__}: {e}")
    return 0


def _predict_eval_nightly(market: str) -> int:
    return cmd_predict_eval(argparse.Namespace(market=market, months=12, horizons="1,5,20",
                                               model="marks", weights="", rescore=False, reps=200))  # fmt: skip


def marks_store(conn, market: str, as_of, ranked) -> int:
    import json

    from .db import upsert
    from .web.services import _jsonify

    rows = []
    for r in ranked.itertuples():
        detail = dict(r.detail)
        detail["episodes"] = detail.get("episodes", [])[-6:]
        rows.append((market, as_of, r.symbol, None if r.instrument_id != r.instrument_id else int(r.instrument_id),
                     None if r.total != r.total else float(r.total), int(r.rank), float(r.coverage),
                     json.dumps({"scores": r.scores, "detail": _jsonify(detail), "name": r.name,
                                 "eligible": bool(r.eligible)})))  # fmt: skip
    conn.execute("DELETE FROM marks_daily WHERE market = %s AND as_of = %s", (market, as_of))
    n = upsert(conn, "marks_daily",
               ["market", "as_of", "symbol", "instrument_id", "total", "rank", "coverage", "components"],
               ["market", "as_of", "symbol"], rows)  # fmt: skip
    conn.commit()
    return n


def cmd_fundamentals_trickle(args) -> int:
    """One slow slice of India fundamentals (the background timer runs this every 15 min)."""
    import json

    from .collectors import nse_trickle

    with connect() as conn:
        if args.resume:
            nse_trickle.resume(conn)
            print("India fundamentals resumed.")
        if args.status or args.resume:
            print(nse_trickle.status_text(nse_trickle.status(conn)))
            return 0
        out = nse_trickle.run_slice(conn, budget=args.budget)
    print(json.dumps(out, default=str, indent=1))
    return 0 if out["status"] in ("ok", "idle", "skipped", "paused") else 2


def cmd_nse_probe(args) -> int:
    from .collectors import nse_fundamentals
    from .http import NseClient

    client = NseClient()
    print(nse_fundamentals.probe(client, args.symbol.upper()))
    if args.discover:
        print("\n\n######## addresses NSE's pages use")
        print(nse_fundamentals.discover(client, args.symbol.upper()))
    return 0


def cmd_manager_run(args) -> int:
    """"Jineeei trades" AI manager (TASK 2). No phase: prepare, run Claude Code as the current user, finish (a manual run). --phase prepare / finish are
    the root-side steps of the systemd units (deploy/systemd/jineeei-manager-*.service); the sandboxed Claude Code run in between is exec_claude.py."""
    import json
    from pathlib import Path

    from .manager import config as mcfg
    from .manager import runner

    run_dir = args.run_dir or str(Path(mcfg.load()["paths"]["run_dir"]) / args.market)
    if args.phase == "prepare":
        with connect() as conn:
            out = runner.prepare(conn, args.market, run_dir, trigger=args.trigger, home=args.home, exec_dir=args.exec_dir, mode=args.mode)
        print(json.dumps(out))
        return 0
    if args.phase == "finish":
        with connect() as conn:
            out = runner.finish(conn, run_dir)
        print(json.dumps(out, default=str))
        return 0
    out = runner.run_all(args.market, args.run_dir, trigger=args.trigger, mode=args.mode)
    print(json.dumps(out, default=str))
    return 0 if out.get("status") in ("done", "blocked", "skipped", "usage_limit") else 1


def cmd_manager_doctor(args) -> int:
    from .manager import doctor

    return doctor.run_all()


def cmd_manager_size_check(args) -> int:
    """Before a scheduled run: builds every part of the brief and a get_stocks of the Recommended top 8 and alerts (never muted) when any reply is over
    [brief] reply_max_chars, so the problem is known before the model meets it. Exit 1 on a problem."""
    from .manager import alerts, doctor

    bad = 0
    with connect() as conn:
        for m in ([args.market] if args.market else ["IN", "US"]):
            problems, summary = doctor.size_problems(conn, m)
            print(f"{m}: {'PROBLEM: ' + '; '.join(problems) if problems else 'ok'} ({summary})")
            if problems:
                bad += 1
                alerts.brief_size_check(m, problems)
    return 1 if bad else 0


def cmd_manager_requests(args) -> int:
    """Prints the markets that have a "Run now" request waiting (one per line, `IN` or `US`), for the root-side timer that starts the sandboxed manual run."""
    from .manager import accounts

    with connect() as conn:
        for m in sorted({r["market"] for r in accounts.pending_requests(conn)}):
            print(m)
    return 0


def cmd_manager_repair(args) -> int:
    """Re-labels runs the old limit check marked "usage_limit" wrongly and stores the review notes that are missing (from the stored transcripts)."""
    from .manager import repair

    with connect() as conn:
        r = repair.run(conn, only=args.run or None)
    for x in r["relabelled"]:
        print(f"run {x['run_id']} ({x['market']} {x['trigger']}): usage_limit -> {x['now']}")
    for x in r["notes"]:
        print(f"run {x['run_id']} ({x['market']}): review note stored ({x['chars']} chars)")
    print(f"manager-repair: {len(r['relabelled'])} run(s) re-labelled, {len(r['notes'])} note(s) stored")
    return 0


def cmd_manager_settle(args) -> int:
    """The manager's money, nightly (paper only): settles every stored session since the last one for the manager and its baselines (fills, plan exits,
    dividends, splits), writes the lots and the daily NAV rows, and sends the day's fills and one NAV line. Safe to run again."""
    from .manager import engine

    with connect() as conn:
        r = engine.settle(conn, args.market, notify=not args.no_notify)
    print(f"manager-settle {args.market}: {r}")
    return 0


def cmd_manager_switch(args) -> int:
    """The manager's kill switch: --stop / --start (also the dashboard's Stop button); no flag shows the state."""
    from .manager import alerts, state
    from .manager import config as mcfg

    with connect() as conn:
        if args.stop or args.start:
            changed = state.set_stopped(conn, bool(args.stop), args.by, args.note or "")
            if changed:
                alerts.kill_switch(bool(args.stop), args.by, args.note or "")
        why = state.killed(conn, mcfg.load())
    print(f"manager: {'STOPPED - ' + why if why else 'running (enabled)'}")
    return 0


def cmd_web(args) -> int:
    from .groww.client import warn_env_once
    from .web.server import serve

    warn_env_once()  # startup check: the .env with the broker secrets must not be readable by other users
    serve(args.host, args.port)
    return 0


def _once_step(name: str, fn, args, key: str) -> int:
    """A collect step that runs once per window (windows.py): a repeat by a timer or the automatic catch-up is recorded as skipped. A button press runs it."""
    started = jobrun._now()
    try:
        ran, rc = windows.run_once(connect, name, key, lambda: fn(args))
    except Exception as e:
        jobrun.record_step(name, "failed", 1, f"{type(e).__name__}: {e}", started)
        raise
    if not ran:
        _, why = _window_note(name, key)
        jobrun.record_step(name, "skipped", 0, why, started)
        log.info("%s skipped: %s", name, why)
        return 0
    if rc:
        jobrun.record_step(name, "failed", rc, f"returned {rc}", started)
    else:
        jobrun.record_step(name, "ok", 0, None, started)
    return rc


def _window_note(name: str, key: str) -> tuple[bool, str]:
    r = None
    with contextlib.suppress(Exception), connect() as c:
        r = c.execute("SELECT status, finished_at FROM collector_windows WHERE step = %s AND window_key = %s", (name, key)).fetchone()
    if r and r[0] == "ok" and r[1]:
        return True, f"already done for {key} (finished {r[1].astimezone(dt.UTC):%H:%M} UTC); a button press runs it again"
    if r and r[0] == "running":
        return True, f"already running for {key}"
    return False, f"already done for {key}"


def _guarded_once(name: str, fn, args, key: str) -> int:
    try:
        return _once_step(name, fn, args, key)
    except Exception as e:
        log.exception("%s failed", name)
        notify.send(f"❌ Jineeei {name} failed: {type(e).__name__}: {e}"[:1000])
        return 1


def _guarded(name: str, fn, args) -> int:
    try:
        return jobrun.run_step(name, fn, args)
    except Exception as e:
        log.exception("%s failed", name)
        notify.send(f"❌ Jineeei {name} failed: {type(e).__name__}: {e}"[:1000])
        return 1


# ------------------------------------------------------------------ parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="jineeei")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("migrate").set_defaults(fn=cmd_migrate)
    sub.add_parser("reference").set_defaults(fn=cmd_reference)

    s = sub.add_parser("nse-eod")
    s.add_argument("--date", type=_date)
    s.add_argument("--from", dest="from_", type=_date)
    s.add_argument("--to", type=_date)
    s.add_argument("--force", action="store_true", help="re-fetch days already present")
    s.set_defaults(fn=cmd_nse_eod)

    sub.add_parser("nse-fiidii").set_defaults(fn=cmd_nse_fiidii)

    s = sub.add_parser("us-eod")
    s.add_argument("--from", dest="from_", type=_date)
    s.add_argument("--to", type=_date)
    s.add_argument("--force", action="store_true")
    s.add_argument(
        "--include-delisted",
        action="store_true",
        help="also fetch stocks delisted since --from (backfills; reduces survivorship bias)",
    )
    s.set_defaults(fn=cmd_us_eod)

    s = sub.add_parser("universe", help="build point-in-time liquidity universes")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--from", dest="from_", type=_date, help="rebuild every day from this date")
    s.add_argument("--to", type=_date)
    s.add_argument("--universe", choices=["IN_MOVER", "US_MOVER"], help="an optional wider universe (default: IN_LIQ / US_LIQ)")
    s.add_argument("--min-adv", type=float, help="IN_MOVER / US_MOVER: 20-day average traded value floor in local currency (default 2e7: ₹2 cr / $20M)")
    s.set_defaults(fn=cmd_universe)

    sub.add_parser("us-reference").set_defaults(fn=cmd_us_reference)
    sub.add_parser("nse-equity-list", help="classify NSE stocks vs ETFs").set_defaults(
        fn=cmd_nse_equity_list
    )

    s = sub.add_parser("nse-corp-actions", help="NSE splits/bonuses for price adjustment")
    s.add_argument("--from", dest="from_", type=_date)
    s.add_argument("--to", type=_date)
    s.set_defaults(fn=cmd_nse_corp_actions)

    s = sub.add_parser("check-gaps")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--days", type=int, default=30)
    s.add_argument("--notify-ok", action="store_true")
    s.set_defaults(fn=cmd_check_gaps)

    s = sub.add_parser("research-check", help="prove the data can be analysed, end to end")
    s.add_argument("--years", type=int, default=3, help="history to analyse per market")
    s.add_argument("--save", metavar="FILE", help="also write the report to this file")
    s.set_defaults(fn=cmd_research_check)

    s = sub.add_parser("movers", help="can a rule pick the stocks that rise 10%+ in a month?")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--years", type=int, default=5)
    s.add_argument("--target", type=float, default=0.10, help="take profit, e.g. 0.10")
    s.add_argument("--stop", type=float, default=0.05, help="stop loss, e.g. 0.05 (0 = none)")
    s.add_argument("--top", type=int, default=5, help="stocks bought per start day")
    s.add_argument("--horizon", type=int, default=20, help="sessions held at most")
    s.add_argument("--horizons", metavar="3,5,10", help="judge the short-term reversal rules at these holding periods "
                   "(sessions); the target and stop default to 4%% when left at 10%%/5%%")  # fmt: skip
    s.add_argument("--save", metavar="DIR", help="also write movers-<market>.json here")
    s.set_defaults(fn=cmd_movers)

    s = sub.add_parser("entry-timing", help="do picks dip right after we buy? seven entry variants vs next open; proposes entry.toml (never applied by itself)")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--years", type=int, default=5)
    s.add_argument("--target", type=float, default=0.10, help="take profit")
    s.add_argument("--stop", type=float, default=0.05, help="stop loss")
    s.add_argument("--top", type=int, default=5, help="stocks per rule per start day")
    s.add_argument("--horizon", type=int, default=20, help="sessions held at most")
    s.add_argument("--step", type=int, default=3, help="sessions between start days")
    s.add_argument("--v0-exit", action="store_true", help="also run E0 / E1 / E3 through the v0 exit engine (sampled, slower)")
    s.add_argument("--sample", type=int, default=300, help="trades per cell in the v0 exit run")
    s.add_argument("--save", metavar="DIR", default="~/reports", help="where entry-timing-<market>.json and entry-proposed.toml go (quote ~)")
    s.add_argument("--write-config", action="store_true", help="also write the proposal to config/entry.toml (approved = false)")
    s.add_argument("--approve", action="store_true", help="write it to config/entry.toml with approved = true (the owner's approval)")
    s.set_defaults(fn=cmd_entry_timing)
    s = sub.add_parser("entry-approve", help="switch config/entry.toml (the entry-timing proposal) on, or off with --off")
    s.add_argument("--off", action="store_true")
    s.set_defaults(fn=cmd_entry_approve)

    s = sub.add_parser("exit-study", help="same entries, different exits: P0 vs the v0 engine vs variants; proposes exits.toml v1")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--years", type=int, default=None, help="price history (default: config/exit_study.toml)")
    s.add_argument("--no-store", action="store_true", help="print only; do not store the run for the Research tab")
    s.add_argument("--save", metavar="DIR", help="also write the report and the proposed exits.toml here")
    s.set_defaults(fn=cmd_exit_study)

    s = sub.add_parser("results-study", help="prices around results: run-up, reaction, drift")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--years", type=int, default=5)
    s.add_argument("--save", metavar="DIR", help="also write results-study-<market>.json here")
    s.set_defaults(fn=cmd_results_study)

    s = sub.add_parser("pullback", help="entry variant: buy the half pullback after a strong results jump (limit below the T0 close; v0 / p_hold exits)")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--source", choices=["strong", "results", "both"], default="both",
                   help="strong = the Strong-results rule's quarters; results = any filing that jumped +5%% on 2x volume")
    s.add_argument("--years", type=int, default=5)
    s.add_argument("--no-store", action="store_true", help="print only; do not store the run for the Research pages")
    s.add_argument("--save", metavar="DIR", help="also write pullback-<source>-<market>.json here")
    s.set_defaults(fn=cmd_pullback)

    s = sub.add_parser("buy-day", help="Trades buy days: --check audits the stored lists (lane/stage on record, lock = the open) and rebuilds the unlocked ones")
    s.add_argument("--check", action="store_true", help="audit the stored buy days; rebuild those not yet locked, report the locked ones")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.set_defaults(fn=cmd_buy_day)

    s = sub.add_parser("advice-scorecard", help="what the price did after every exit advice, per rule: following it vs not (--send: weekly Telegram summary)")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--send", action="store_true", help="send the weekly summary to Telegram (what the weekly timer runs)")
    s.add_argument("--json", action="store_true", help="print the full scorecard as JSON")
    s.add_argument("--store", action="store_true", help="compute it and keep it as the stored result the page reads (the nightly run does this too)")
    s.set_defaults(fn=cmd_advice_scorecard)
    s = sub.add_parser("mybook", help="My Book (advice only): screens, history tests, theme radar, outcomes; assign / log / fact / adopt / check")
    s.add_argument("what", choices=["screen", "study", "radar", "radar-study", "outcomes", "reconcile", "assign", "log", "fact", "adopt", "check"])
    s.add_argument("--accept", action="store_true", help="reconcile: confirm the assumed opening balances (all, or --symbol)")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all", help="screen / study / radar / outcomes run both by default; the others use IN unless given")
    s.add_argument("--holding-id", type=int, help="assign / log: the Existing holding")
    s.add_argument("--bucket", help="assign: quality_sale, panic_leader, compounder, luck, theme or none")
    s.add_argument("--theme-id", type=int)
    s.add_argument("--symbol", help="check / fact")
    s.add_argument("--key", help="fact: debt_equity, roe, pledged_pct, surveillance, gross_margin, order_inflow, export_orders ... / adopt: the radar key, e.g. 'sector:Banks' or 'keyword:Defence'")
    s.add_argument("--value", help="fact: a number")
    s.add_argument("--text", help="fact: a text value (surveillance list)")
    s.add_argument("--as-of", help="fact: date (default today)")
    s.add_argument("--kind", choices=["buy", "add", "sell"], help="log")
    s.add_argument("--qty", type=float)
    s.add_argument("--price", type=float)
    s.add_argument("--reason", help="log: needed when the trade is beyond the bucket's plan")
    s.add_argument("--preview", action="store_true", help="log: show the plan warnings only")
    s.add_argument("--symbols", help="adopt: comma-separated stocks (default: the radar's top screened)")
    s.set_defaults(fn=cmd_mybook)
    s = sub.add_parser("news-extract", help="News catalysts: read new filings / news with the local model, validate numbers against the text, size them (nightly and 08:30)")
    s.add_argument("--market", choices=["IN", "US", "all"], default="IN")
    s.add_argument("--limit", type=int, default=None, help="items to read (default: config nightly_batch / morning_batch)")
    s.add_argument("--minutes", type=float, default=None, help="time budget (default: config max_minutes)")
    s.add_argument("--morning", action="store_true", help="the small pre-open batch")
    s.add_argument("--collect", action="store_true", help="India: collect the latest announcements first")
    s.add_argument("--days", type=int, default=1, help="days of announcements to collect with --collect")
    s.add_argument("--total-minutes", dest="total_minutes", type=float, default=None,
                   help="ONE budget for the whole run: collect, reading, attachment pass, sizing (default: config morning_minutes with --morning)")
    s.set_defaults(fn=cmd_news_extract)
    s = sub.add_parser("news-size-check", help="News catalysts: why is a stock's catalyst unsized? Prints each base (revenue, market cap) for the stock and its stored items")
    s.add_argument("symbol")
    s.add_argument("--market", choices=["IN", "US"], default="IN")
    s.add_argument("--day", type=dt.date.fromisoformat, default=None, help="the news day (default: today)")
    s.set_defaults(fn=cmd_news_size_check)
    s = sub.add_parser("news-progress", help="News catalysts: how far the backfill has read (read / to read) and what is still unsized")
    s.add_argument("--market", choices=["IN", "US"], default="IN")
    s.set_defaults(fn=cmd_news_progress)
    s = sub.add_parser("catalyst-intraday-freeze", help="09:10: freeze the catalyst-intraday paper list (top 5 meaningful+ catalysts and a random control) from the 08:40 card; Telegram")
    s.add_argument("--market", choices=["IN"], default="IN")
    s.add_argument("--day", type=_date, default=None, help="the session (default: today, IST)")
    s.add_argument("--no-notify", action="store_true")
    s.set_defaults(fn=cmd_catalyst_intraday_freeze)
    s = sub.add_parser("catalyst-intraday-score", help="after the close: simulate variants A, B, C and the buy-the-open baseline on the frozen list; one Telegram line")
    s.add_argument("--market", choices=["IN"], default="IN")
    s.add_argument("--day", type=_date, default=None, help="score this session only (default: today, plus --days)")
    s.add_argument("--days", type=int, default=1, help="also score again the last N listed sessions (late bars improve approx days)")
    s.add_argument("--no-notify", action="store_true")
    s.set_defaults(fn=cmd_catalyst_intraday_score)
    s = sub.add_parser("catalyst-intraday-record", help="the catalyst-intraday paper record per variant, the control and the baseline, and the 30-trade review")
    s.add_argument("--market", choices=["IN"], default="IN")
    s.add_argument("--days", type=int, default=None)
    s.set_defaults(fn=cmd_catalyst_intraday_record)
    s = sub.add_parser("news-morning", help="08:40: Tomorrow's catalysts card, the day's watchlist and paper list, Telegram message")
    s.add_argument("--market", choices=["IN", "US", "all"], default="IN")
    s.add_argument("--no-notify", action="store_true")
    s.set_defaults(fn=cmd_news_morning)
    s = sub.add_parser("intraday-study", help="Tomorrow's catalysts on stored minute bars: buy the open, opening-range breakouts (with a volume filter), VWAP; picks vs control vs luck, fit vs judged months")
    s.add_argument("--market", choices=["IN", "US", "all"], default="IN")
    s.add_argument("--no-store", action="store_true")
    s.add_argument("--save", metavar="DIR", help="also write intraday-study-<market>.json here")
    s.set_defaults(fn=cmd_intraday_study)
    for name, fn, hlp in (("news-study", cmd_news_study, "News catalysts: the gap (not tradable) and the tradable variants after it, with luck band, fit / check"),
                          ("news-intraday-study", cmd_news_intraday_study, "News catalysts: day-1 open -> high / low / close on daily bars, small-gap vs large-gap, after intraday costs"),
                          ("news-minute-study", cmd_news_minute_study, "News catalysts: opening-range breakout and VWAP rules on stored 1-minute bars of the catalyst day")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("--market", choices=["IN", "US", "all"], default="IN" if name == "news-minute-study" else "all")
        s.add_argument("--years", type=int, default=None, help="price history (default: config/news_catalysts.toml)")
        s.add_argument("--no-store", action="store_true")
        s.add_argument("--save", metavar="DIR", help=f"also write {name}-<market>.json here")
        s.set_defaults(fn=fn)
    s = sub.add_parser("news-minute-sync", help="minute bars of every catalyst stock's day 1 (and a random liquid control) over Groww's history; only what is missing (needs groww.live)")
    s.add_argument("--max-requests", type=int, default=None, help="stop after this many Groww requests (default: all; it resumes where it stopped)")
    s.add_argument("--study", action="store_true", help="then run news-minute-study and store it")
    s.set_defaults(fn=cmd_news_minute_sync)
    s = sub.add_parser("news-intraday-record", help="the paper record of the lane IN:news:intraday; --score DATE ends that day's open entries")
    s.add_argument("--days", type=int, default=60)
    s.add_argument("--score", type=_date, default=None)
    s.set_defaults(fn=cmd_news_intraday_record)
    s = sub.add_parser("movers-explained", help="after the close: top 30 gainers and losers vs the index, each with its linked news (or results / sector / none)")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--date", type=_date, default=None)
    s.add_argument("--no-llm", action="store_true", help="rule-written lines only")
    s.set_defaults(fn=cmd_movers_explained)
    s = sub.add_parser("low-break", help="52-week-low break: what follows a close below the yearly low (reclaim odds, sell / hold / buy back / add)")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--years", type=int, default=None, help="price history (default: config/low_break.toml)")
    s.add_argument("--no-store", action="store_true", help="print only; do not store the run for the Results tab")
    s.add_argument("--save", metavar="DIR", help="also write low-break-<market>.json here")
    s.add_argument("--write-config", action="store_true", help="write the Holding-plan proposal to config/low_break_plan.toml (approved = false)")
    s.set_defaults(fn=cmd_low_break)
    s = sub.add_parser("low-break-approve", help="switch config/low_break_plan.toml (proof-line depth, buy-back window) on, or off with --off")
    s.add_argument("--off", action="store_true")
    s.set_defaults(fn=cmd_low_break_approve)
    s = sub.add_parser("eve-rally", help="rally the day before results: T-1 excess return on volume vs the T0 reaction and drift")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--years", type=int, default=None, help="price history (default: config/eve_rally.toml)")
    s.add_argument("--no-store", action="store_true", help="print only; do not store the run for the Results tab")
    s.add_argument("--save", metavar="DIR", help="also write eve-rally-<market>.json here")
    s.set_defaults(fn=cmd_eve_rally)

    s = sub.add_parser("strong-results",
                       help="good quarterly results (profit +30%% q/q and y/y) -> +15%% in a month?")  # fmt: skip
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--years", type=int, default=5)
    s.add_argument(
        "--growth", type=float, default=0.30, help="profit growth q/q and y/y, e.g. 0.30"
    )
    s.add_argument(
        "--drop", type=float, default=0.20, help="largest q/q fall allowed in the last 4 quarters"
    )
    s.add_argument("--target", type=float, default=0.15)
    s.add_argument("--stop", type=float, default=0.08, help="0 = none")
    s.add_argument("--hold", type=int, default=20, help="sessions held at most")
    s.add_argument("--entry", choices=["close_t0", "open_t1", "confirm"], default="close_t0")
    s.add_argument(
        "--to-pool",
        action="store_true",
        help="put today's qualifying stocks in the Recommended pool",
    )
    s.add_argument("--save", metavar="DIR", help="also write strong-results-<market>.json here")
    s.set_defaults(fn=cmd_strong_results)

    s = sub.add_parser("business-updates",
                       help="read monthly sales / turnover and provisional business updates (announcement PDFs)")  # fmt: skip
    s.add_argument("--budget", type=int, default=40, help="max PDFs this run (one every ~6 s)")
    s.add_argument("--nightly", action="store_true",
                   help="the nightly read: last 60 days first, then a capped slice of the older backlog")
    s.add_argument("--since", type=_date, help="only announcements from this date (default: all stored)")
    s.add_argument("--symbols", help="comma-separated; default = every company")
    s.add_argument("--status", action="store_true", help="what is stored and waiting; no downloads")
    s.set_defaults(fn=cmd_business_updates)

    s = sub.add_parser("nowcast",
                       help="guess quarterly results from business updates filed before them (India)")  # fmt: skip
    s.add_argument("--years", type=int, default=5)
    s.add_argument("--growth", type=float, default=0.25, help="nowcast growth y/y needed, e.g. 0.25")
    s.add_argument("--no-accel", action="store_true", help="don't require growth >= last reported quarter's")
    s.add_argument("--no-margin", action="store_true", help="don't require a not-falling net margin")
    s.add_argument("--to-pool", action="store_true", help="put the stocks passing now in the Recommended pool")
    s.add_argument("--save", metavar="DIR", help="also write nowcast-IN.json here")
    s.set_defaults(fn=cmd_nowcast)

    s = sub.add_parser("paper", help="next-buy list (weekly) and paper-trade outcomes")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument(
        "--create",
        choices=["auto", "now", "no"],
        default="auto",
        help="auto: save a list on the week's last session; now: for the last session",
    )
    s.set_defaults(fn=cmd_paper)

    s = sub.add_parser("fundamentals", help="P/E, quarterly results, shareholding (weekly)")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--symbols", help="comma-separated; default = the liquid universe")
    s.add_argument(
        "--history",
        type=int,
        default=2,
        help="India: shareholding quarters to make sure are stored (8 = 2-year backfill); "
        "US: quarters of results to fetch (at least 13: the 8 shown, 4 for the oldest one's y/y, 1 for its q/q)",
    )
    s.add_argument("--force", action="store_true", help="India: redo symbols already fetched today")
    s.set_defaults(fn=cmd_fundamentals)

    s = sub.add_parser(
        "fundamentals-trickle", help="India fundamentals a little at a time (background timer)"
    )
    s.add_argument("--budget", type=int, default=45, help="max requests this slice")
    s.add_argument("--status", action="store_true", help="what is stored and due; no requests")
    s.add_argument("--resume", action="store_true", help="un-pause after NSE blocked two runs")
    s.set_defaults(fn=cmd_fundamentals_trickle)

    s = sub.add_parser("news", help="store recent news and company filings")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--days", type=int, default=3)
    s.set_defaults(fn=cmd_news)

    s = sub.add_parser(
        "us-events", help="store US results and dividend dates (day-before-event part)"
    )
    s.add_argument(
        "--from",
        dest="from_",
        type=dt.date.fromisoformat,
        help="dividends from this date (backfill)",
    )
    s.add_argument("--to", type=dt.date.fromisoformat)
    s.add_argument("--no-sec", action="store_true", help="skip the slow SEC filing-date pass")
    s.set_defaults(fn=cmd_us_events)

    s = sub.add_parser("marks", help="score the liquid universes for the Prediction page")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--no-backtest", action="store_true")
    s.set_defaults(fn=cmd_marks)

    s = sub.add_parser("predict-eval", help="test marks against later price moves, day by day")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--months", type=int, default=12, help="test window (calendar months)")
    s.add_argument("--horizons", default="1,5,20", help="sessions ahead, comma-separated")
    s.add_argument("--model", default="marks", help="name for this variant (its own rows)")
    s.add_argument("--weights", default="", help="weight overrides, e.g. momentum=30,fii=0")
    s.add_argument("--rescore", action="store_true", help="recompute stored daily marks")
    s.add_argument("--reps", type=int, default=200, help="random swaps for the luck band")
    s.set_defaults(fn=cmd_predict_eval)

    s = sub.add_parser(
        "predictions-score", help="score the owner's open forecasts against the stored bars"
    )
    s.set_defaults(fn=cmd_predictions_score)

    s = sub.add_parser(
        "pool", help="Recommended pool: collect from every source, test models, rank"
    )
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument(
        "--force-walk",
        action="store_true",
        help="redo the history test even if one is under a week old",
    )
    s.add_argument("--no-eval", action="store_true", help="only refresh the pool, no models")
    s.add_argument("--no-paper", action="store_true", help="don't save the chosen stocks to Paper test")
    s.set_defaults(fn=cmd_pool)

    s = sub.add_parser("stock-verdicts", help="Stock > Chat: score the stored verdicts after 10 / 20 / 60 sessions against the index (never tunes a rule)")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.set_defaults(fn=cmd_stock_verdicts)
    s = sub.add_parser("observe", help="Observation tracker: watch every pool / top-10 entry for 10 sessions with no trade rules; calibration and proposals")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--backfill", action="store_true", help="first rebuild past cohorts from stored pool entries, pool runs and the models' weekly ranks (marked history)")
    s.add_argument("--status", action="store_true", help="show the approval switches, the gate, the weekly verdicts and the head-to-head; run nothing")
    s.add_argument("--relabel", action="store_true", help="recompute ret10 / bench10 / ret10_x of completed rows labelled by an older recipe (the benchmark over the stock's own dates, NIFTY 500 / SPY); run nothing else (the nightly run also does this)")
    s.add_argument("--force", action="store_true", help="with --relabel: recompute every completed row, not only older label versions")
    s.add_argument("--audit", action="store_true", help="print the rows by origin / fresh / status, the meta model's folds (old plan vs plan in force) and N sample rows of stock path vs benchmark path; changes nothing")
    s.add_argument("--n", type=int, default=5, help="with --audit: how many sample rows (default 5)")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--approve", choices=["returns", "meta", "calibration", "calibration_order"], help="approve a switch from the console (no config edit): returns = the 2-week return model may reorder Recommended after the weekly gate; meta = the meta model may reorder Recommended after the weekly gate; calibration = show the recalibrated chance; calibration_order = also order by it")
    g.add_argument("--revoke", choices=["returns", "meta", "calibration", "calibration_order"], help="switch an approval off again from the console")
    s.add_argument("--yes", action="store_true", help="do not ask for the typed confirmation")
    s.add_argument("--note", default="", help="a note stored with the approval")
    s.set_defaults(fn=cmd_observe)

    s = sub.add_parser("job-runner", help="Run the jobs the dashboard queued, one at a time (a service: jineeei-jobrunner)")
    s.add_argument("--once", action="store_true", help="run what is queued now, then exit")
    s.add_argument("--poll", type=float, default=5.0, help="seconds between looks at the queue")
    s.set_defaults(fn=cmd_job_runner)

    sub.add_parser("jobs-running", help="List the jobs the job runner is running now (what scripts/update.sh waits for before restarting it)").set_defaults(fn=cmd_jobs_running)

    s = sub.add_parser("study-run", help="Compute one Research study and store it for the dashboard (queued by its Run button)")
    s.add_argument("--kind", required=True)
    s.add_argument("--market", required=True, choices=["IN", "US"])
    s.add_argument("--params", default="{}", help="JSON parameters; defaults fill the rest")
    s.set_defaults(fn=cmd_study_run)

    s = sub.add_parser("evaluate", help="Evaluator: checklist + 0-100 mark for the pool, the models' top list or given stocks")
    s.add_argument("--market", choices=["IN", "US", "all"], default="IN")
    s.add_argument("--symbols", default="", help="comma-separated symbols instead of the pool")
    s.add_argument("--hold", type=int, default=None, help="holding period in sessions (default 20)")
    s.add_argument("--detail", action="store_true", help="print every warning with its evidence")
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("trades", help="Trades step now: sell advice, next buy day, Telegram messages")
    s.add_argument("--market", choices=["IN", "US", "both"], default="both")
    s.add_argument("--notify", action=argparse.BooleanOptionalAction, default=True, help="send the Telegram messages (default yes)")
    s.set_defaults(fn=cmd_trades)
    for name, fn, hlp in (("trades-watch", cmd_trades_watch, "alert when a trade reaches a level (every 15 min while open)"),
                          ("manager-watch", cmd_manager_watch, "the AI manager's paper fills on live data: open orders at the real open, limits, plan levels (every minute while open)"),
                          ("trades-morning", cmd_trades_morning, "before the open: buy day today and sell advice waiting")):  # fmt: skip
        s = sub.add_parser(name, help=hlp)
        s.add_argument("--market", choices=["IN", "US"], required=True)
        s.set_defaults(fn=fn)

    s = sub.add_parser("groww-sync", help="Groww (read-only): holdings -> Existing holdings, executed trades -> Trades fills")
    s.add_argument("--what", choices=["both", "holdings", "trades"], default="both")
    s.set_defaults(fn=cmd_groww_sync)
    s = sub.add_parser("groww-check", help="Groww setup check: login, profile, holdings, trades, live quote, no order endpoints")
    s.set_defaults(fn=cmd_groww_check)
    s = sub.add_parser("groww-feed", help="Groww WebSocket during market hours (needs groww.live = true)")
    s.set_defaults(fn=cmd_groww_feed)
    s = sub.add_parser("groww-snapshot", help="15:20 IST near-close snapshot (needs groww.live = true)")
    s.add_argument("--force", action="store_true", help="take it outside 15:20-15:29 (not point in time; for testing)")
    s.set_defaults(fn=cmd_groww_snapshot)
    s = sub.add_parser("groww-bars", help="1-minute bars for the watchlist from Groww, then the retention prune (needs groww.live = true)")
    s.add_argument("--backfill", type=int, default=0, metavar="DAYS", help="also fetch this many past days (7 per request)")
    s.set_defaults(fn=cmd_groww_bars)

    s = sub.add_parser("features", help="daily feature table + labels for the ML brain")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--from", dest="from_", type=_date,
                   help="build missing sessions from this date (default: after the last stored one; "
                        "first run: 12 months back)")  # fmt: skip
    s.add_argument("--to", type=_date, help="last session (default: the latest stored)")
    s.add_argument(
        "--rebuild", action="store_true", help="recompute sessions that are already stored"
    )
    s.add_argument("--no-marks", action="store_true", help="skip the (slow) Marks columns")
    s.set_defaults(fn=cmd_features)

    sub.add_parser("us-vix", help="US VIX daily closes for the regime features").set_defaults(
        fn=cmd_us_vix
    )

    s = sub.add_parser(
        "world",
        help="world markets: daily closes of 19 indices / rates / commodities (Yahoo / Stooq / FRED, NSE from our own files)",
    )
    s.add_argument("--series", nargs="*", metavar="KEY", help="only these series (default: all)")
    s.set_defaults(fn=cmd_world)

    s = sub.add_parser(
        "world-study",
        help="lead-lag study: does one market predict another? (walk-forward, luck band, ~5 minutes)",
    )
    s.add_argument(
        "--target",
        nargs="*",
        choices=["gap", "open_close", "next_day", "next5", "next21", "us_next"],
        help="only these targets",
    )
    s.add_argument("--no-store", action="store_true", help="print only")
    s.add_argument("--save", metavar="DIR", help="also write world-study.json here")
    s.set_defaults(fn=cmd_world_study)

    s = sub.add_parser("signals", help="copy Marks / Movers rules into the signals registry")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--rebuild", action="store_true", help="recopy every stored day")
    s.set_defaults(fn=cmd_signals)

    s = sub.add_parser("baskets", help="weekly top-N baskets of every signal vs base rate and luck")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--signals", default="", help="comma-separated names (default: all stored)")
    s.add_argument("--top", type=int, default=5, help="stocks per weekly basket")
    s.add_argument("--target", type=int, default=10, choices=[5, 10], help="target, percent")
    s.add_argument("--horizon", type=int, default=15, choices=[5, 10, 15], help="sessions held")
    s.add_argument("--max-ret5", type=float, default=None,
                   help="skip stocks already up more than this last week (0.08 = 8%%)")  # fmt: skip
    s.add_argument("--from", dest="from_", type=_date, help="first week")
    s.add_argument("--to", type=_date, help="last week")
    s.add_argument("--save", help="directory for baskets-{IN,US}.json (default ~/reports)")
    s.set_defaults(fn=cmd_baskets)

    s = sub.add_parser("mover-model", help="the mover model (\"Before the rally\"): train, judge on history with baselines, score today, save the paper shadow")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--horizon", default="10", help="sessions, comma separated (10 first, then 5)")
    s.add_argument("--force", action="store_true", help="redo the walk-forward judging even if it is under a week old")
    s.add_argument("--as-of", dest="as_of", type=dt.date.fromisoformat, default=None,
                   help="rebuild a past session point in time (only what was known at that close; no paper list)")
    s.set_defaults(fn=cmd_mover_model)

    s = sub.add_parser("ml-challengers", help="report only: TabICL and TabPFN on the mover model's walk-forward, beside logistic and LightGBM (never changes a pick; needs pip install -e .[challengers])")
    s.add_argument("--market", choices=["IN", "US"], required=True)
    s.add_argument("--horizon", type=int, choices=[5, 10], default=10, help="sessions")
    s.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    s.set_defaults(fn=cmd_ml_challengers)

    s = sub.add_parser("rebuild", help="rebuild past sessions point in time: marks, features, pool, Evaluator, Before-the-rally, observation (only what was known at each close; days that cannot be rebuilt are marked lost)")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--items", default="marks,features,pool,evaluator,rally,observe,trades", help="comma separated")
    s.add_argument("--dates", default=None, help="comma separated YYYY-MM-DD")
    s.add_argument("--from", dest="from_", type=dt.date.fromisoformat, default=None)
    s.add_argument("--to", type=dt.date.fromisoformat, default=None)
    s.set_defaults(fn=cmd_rebuild)

    s = sub.add_parser("verdicts", help="run the history studies in order (entry timing, Exit study with P_hold, mover model, results study, new listings, integrated gate) and store one verdict board; weekly or by hand")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    from .research import verdicts as _verdicts

    s.add_argument("--study", choices=list(_verdicts.STUDIES), help="only this study (the list is verdicts.STUDIES)")
    s.set_defaults(fn=cmd_verdicts)
    s = sub.add_parser("verdicts-step", help=argparse.SUPPRESS)
    s.add_argument("--market", choices=["IN", "US"], required=True)
    s.add_argument("--study", required=True)
    s.add_argument("--run-id", type=int, default=None)
    s.set_defaults(fn=cmd_verdicts_step)

    s = sub.add_parser("holdings", help="Existing holdings: list, move open Trades positions in (keeps price and date), set the exit mode (v0 | thesis), note an incident")
    s.add_argument("action", choices=["list", "move", "mode", "incident", "remove"], nargs="?", default="list")
    s.add_argument("--market", choices=["IN", "US"], required=True)
    s.add_argument("--symbols", help="A,B,C")
    s.add_argument("--mode", choices=["v0", "thesis"], default="thesis")
    s.add_argument("--review-date", type=_date, help="next review (default six months after the buy)")
    s.add_argument("--note", help="what happened (incident) / why (remove)")
    s.add_argument("--ids", help="12,15: holding ids (see `holdings list`), for remove")
    s.add_argument("--yes", action="store_true", help="do it (move shows a preview without this)")
    s.set_defaults(fn=cmd_holdings)

    s = sub.add_parser("exit-policy", help="the exit policy per market, the live v0 vs p_hold shadow comparison and its 30-trade review (you approve)")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--review", action="store_true", help="run the review now (a proposal only)")
    s.add_argument("--approve", type=int, metavar="ID", help="approve a proposal (recorded; prints the edit to config/exits.toml)")
    s.add_argument("--dismiss", type=int, metavar="ID", help="dismiss a proposal (needs --reason)")
    s.add_argument("--reason")
    s.add_argument("--by", default="owner", help="who is deciding (logged)")
    s.set_defaults(fn=cmd_exit_policy)

    s = sub.add_parser("manager-run", help="the AI manager's run (paper only): kill switch and data checks, run token, Claude Code, transcript; --phase prepare|finish are the sandbox's root-side steps")
    s.add_argument("--market", choices=["IN", "US"], required=True)
    s.add_argument("--phase", choices=["prepare", "finish"], help="one phase only (the systemd units); default: all three in this process")
    s.add_argument("--run-dir", help="where the run's files go (default: [paths] run_dir in config/manager.toml + /IN or /US)")
    s.add_argument("--exec-dir", help="where Claude Code will read the prepared files (the sandbox's run directory); default: --run-dir")
    s.add_argument("--trigger", default="cli", choices=["cli", "timer", "manual", "review", "retry"])
    s.add_argument("--home", help="HOME of the Claude Code process (the jmanager home, for the sandboxed run)")
    s.add_argument("--mode", choices=["normal", "replay"], help="replay = the simulated test (fills at the last stored close in a throwaway account); default: normal, or the mode of the claimed Run now request for --trigger manual")
    s.set_defaults(fn=cmd_manager_run)

    p_sz = sub.add_parser("manager-size-check", help="before a manager run: every brief part and the top-8 get_stocks reply must fit the reply limit (alerts when not)")
    p_sz.add_argument("--market", choices=["IN", "US"], default=None)
    p_sz.set_defaults(fn=cmd_manager_size_check)
    sub.add_parser("manager-requests", help="the markets with a Run now request waiting (for the root-side timer that starts the sandboxed manual run)").set_defaults(fn=cmd_manager_requests)

    s = sub.add_parser("manager-settle", help="the AI manager's nightly money step (paper only): fills, plan exits, dividends, splits, lots, daily NAV, Telegram fills and NAV line")
    s.add_argument("--market", required=True, choices=["IN", "US"])
    s.add_argument("--no-notify", action="store_true", help="no Telegram")
    s.set_defaults(fn=cmd_manager_settle)

    s = sub.add_parser("manager-repair", help="re-label runs wrongly marked usage_limit and store the missing review notes (from the stored transcripts)")
    s.add_argument("--run", type=int, action="append", help="only this run id (repeatable)")
    s.set_defaults(fn=cmd_manager_repair)

    sub.add_parser("manager-doctor", help="the manager sandbox: user, permissions, proxy, firewall, Claude Code version and login, MCP tools").set_defaults(fn=cmd_manager_doctor)

    s = sub.add_parser("manager-stop", help="the AI manager's kill switch: --stop / --start (no flag: show the state)")
    s.add_argument("--stop", action="store_true")
    s.add_argument("--start", action="store_true")
    s.add_argument("--by", default="owner")
    s.add_argument("--note")
    s.set_defaults(fn=cmd_manager_switch)

    s = sub.add_parser("lanes", help="lane registry: what is trusted (status, evidence, live record); --set changes a status (owner only, logged)")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--set", metavar="LANE", help="lane id, e.g. IN:rule:momentum (or rule:momentum with --market)")
    s.add_argument("--status", choices=["trusted", "lead", "experimental", "failed"])
    s.add_argument("--reason", help="why (required with --set; logged)")
    s.add_argument("--by", default="owner", help="who is deciding (logged)")
    s.add_argument("--review", action="store_true", help="run the live review now (after every 30 closed trades per lane): proposals only")
    s.add_argument("--approve", type=int, metavar="ID", help="approve a review proposal (sets the status, logged)")
    s.add_argument("--dismiss", type=int, metavar="ID", help="dismiss a review proposal (needs --reason)")
    s.add_argument("--log", action="store_true", help="show the change log")
    s.add_argument("--lane", help="with --log: only this lane")
    s.add_argument("--limit", type=int, default=50)
    s.set_defaults(fn=cmd_lanes)

    s = sub.add_parser("catalyst", help="\"Results in 10 sessions\": momentum leaders with a confirmed results date 8-12 sessions ahead; saves the paper lists")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.set_defaults(fn=cmd_catalyst)

    s = sub.add_parser("mover-features", help="mover model table: features and labels for IN_MOVER / US_MOVER (ML plan 2a-2, 2a-3; hub plan phase C)")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--from", dest="from_", type=_date, help="first session (default: after the last stored, or 12 months back)")
    s.add_argument("--to", type=_date)
    s.add_argument("--rebuild", action="store_true", help="recompute sessions already stored")
    s.set_defaults(fn=cmd_mover_features)

    s = sub.add_parser("news-classify", help="label news with the local reader (Ollama): type and sentiment (ML plan Step 3)")
    s.add_argument("--market", dest="market_one", choices=["IN", "US"], help="only this market (default both)")
    s.add_argument("--model", help="reader model (default config/news_reader.toml)")
    s.add_argument("--limit", type=int, default=500, help="items to label this run, newest first")
    s.add_argument("--since", type=_date, help="only news published on or after this date")
    s.add_argument("--sample", type=int, metavar="N", help="label a random sample of N items and print the speed")
    s.add_argument("--bakeoff", type=int, metavar="N", help="label the same N-item sample with each candidate model")
    s.add_argument("--models", help="comma-separated models for --bakeoff (default: the config's list)")
    s.add_argument("--seed", type=int, default=0, help="sample seed (same seed, same items)")
    s.add_argument("--backfill", action="store_true", help="also label older news, routine filings and stocks outside the liquid universe (default: only the last 30 days of liquid stocks)")
    s.set_defaults(fn=cmd_news_classify)

    s = sub.add_parser("news-features", help="news_features_daily from the labels (ML plan Step 3)")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--model", help="label set to use (default config model)")
    s.add_argument("--from", dest="from_", type=_date)
    s.add_argument("--to", type=_date)
    s.set_defaults(fn=cmd_news_features)

    s = sub.add_parser("news-decay", help="news effect by age, on news after the model's knowledge cutoff")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--model")
    s.add_argument("--after", type=_date, help="use only news after this date (default: the model's cutoff in config)")
    s.add_argument("--to", type=_date)
    s.set_defaults(fn=cmd_news_decay)

    s = sub.add_parser("market-direction", help="market direction over 1/5/20 sessions from the regime features, and the drift it adds to stock ranges (ML plan Step 4)")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--to", type=_date, help="last session to use (default: latest stored)")
    s.add_argument("--min-train", type=int, default=400, help="sessions before the first out-of-sample day")
    s.add_argument("--save", help="directory for market-direction-{IN,US}.json (default ~/reports)")
    s.set_defaults(fn=cmd_market_direction)

    s = sub.add_parser("new-listings", help="New listings: study of the IPO-base rules; --lockups refreshes lock-up dates; --set-kind tags a stock")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--lockups", action="store_true", help="rewrite the estimated lock-up dates for recent listings")
    s.add_argument("--stitch", action="store_true", help="US: move a when-issued ticker's bars (SKHYV) to the real instrument (SKHY)")
    s.add_argument("--set-kind", choices=["ipo", "adr_listing", "direct", "unknown"], help="tag the listing kind of --symbol")
    s.add_argument("--symbol")
    s.set_defaults(fn=cmd_new_listings)

    s = sub.add_parser("swing-run", help="Swing desk: save today's sell / buy zones for the watchlist")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--notify", action="store_true", help="send zones to Telegram")
    s.set_defaults(fn=cmd_swing_run)

    s = sub.add_parser("range-finder", help="Range finder: stocks that swing between a floor and a ceiling (today's list, or --study on history)")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--study", action="store_true", help="does a high range score predict range behaviour? (slow: replays 5 years)")
    s.add_argument("--years", type=int, help="history for --study (default: config years)")
    s.add_argument("--no-store", action="store_true", help="print only; don't store the run")
    s.add_argument("--notify", action="store_true", help="send the near-floor list to Telegram")
    s.add_argument(
        "--no-variants",
        action="store_true",
        help="--study: skip the comparison of variants (faster)",
    )
    s.add_argument(
        "--why",
        metavar="SYMBOL",
        help="why is this stock (not) on the list: every gate's value against its threshold, per window",
    )
    s.add_argument(
        "--accept",
        action="store_true",
        help="check the hand-checked cases of config/range_finder.toml [trips.acceptance] (listed / below the trip gate)",
    )
    s.set_defaults(fn=cmd_range_finder)

    s = sub.add_parser("swing-add", help="Swing desk: add or update a watchlist stock (sell after a rise, re-buy after a dip)")
    s.add_argument("symbol")
    s.add_argument("--market", choices=["IN", "US"], required=True)
    s.add_argument("--sell-up", type=float, help="sell after a rise of this fraction, e.g. 0.07")
    s.add_argument("--rebuy-down", type=float, help="re-buy this fraction below the sell, e.g. 0.05")
    s.add_argument("--mode", choices=["day", "run"], help="day: a one-day gain; run: above the last buy (range stocks are added from the Range finder list)")
    s.add_argument("--max-hold", type=int)
    s.add_argument("--stop", type=float)
    s.add_argument("--state", choices=["holding", "out"])
    s.add_argument("--ref-price", type=float, help="the last buy (holding) or sell (out) price")
    s.set_defaults(fn=cmd_swing_add)

    s = sub.add_parser("big-movers", help="study of the stocks that gain 10%%+ in a few sessions: kinds, coverage, what preceded")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--from", dest="from_", type=_date, help="first signal day (default: first stored touch label)")
    s.add_argument("--to", type=_date, help="last signal day (default: latest stored)")
    s.add_argument("--window", type=int, default=3, choices=[2, 3, 5], help="sessions to gain 10%%")
    s.add_argument("--save", help="directory for big-movers-{IN,US}.json (default ~/reports)")
    s.set_defaults(fn=cmd_big_movers)

    s = sub.add_parser("news-backfill", help="past news / filings as training examples (slow)")
    s.add_argument("--market", choices=["IN", "US", "all"], default="all")
    s.add_argument("--months", type=int, default=24)
    s.add_argument("--from", dest="from_", type=_date, help="start date (default: --months back)")
    s.add_argument("--to", type=_date, help="end date (default: today)")
    s.set_defaults(fn=cmd_news_backfill)

    s = sub.add_parser("prep-check", help="readiness report before installing LightGBM / Ollama")
    s.set_defaults(fn=cmd_prep_check)

    s = sub.add_parser("nse-probe", help="print what NSE returns for one stock")
    s.add_argument("symbol")
    s.add_argument(
        "--discover", action="store_true", help="also list the data addresses NSE's own pages call"
    )
    s.set_defaults(fn=cmd_nse_probe)

    s = sub.add_parser("web", help="dashboard on http://localhost:8080")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    s.set_defaults(fn=cmd_web)

    s = sub.add_parser("heartbeat", help="write the 15-minute heartbeat and tell about new schedule problems (timer)")
    s.set_defaults(fn=cmd_heartbeat)
    s = sub.add_parser("catchup", help="queue the fix-everything chain when a collect/process run is still owed (boot and hourly)")
    s.add_argument("--dry-run", action="store_true", help="only say what it would do")
    s.add_argument("--wait-tries", default=10, type=int, help="tries to reach the database (30 s apart) before giving up")
    s.add_argument("--wait-seconds", default=30, type=float)
    s.set_defaults(fn=cmd_catchup)

    s = sub.add_parser("weekly", help="the weekly studies, one at a time through the job runner (Sundays); --set fortnightly: the fortnightly studies that are due (Saturdays)")
    s.add_argument("--set", choices=["weekly", "fortnightly"], default="weekly", help="which chain")
    s.add_argument("--poll", default=30, type=float)
    s.add_argument("--max-hours", default=10, type=float)
    s.set_defaults(fn=cmd_weekly)

    s = sub.add_parser("schedule-health", help="what should have run, what did, and what to run now")
    s.add_argument("--days", type=int, default=0, help="days to look back (default: config)")
    s.add_argument("--alert", action="store_true", help="also send the new problems to Telegram")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_schedule_health)
    s = sub.add_parser("run-logged", help="run a command as a logged job (the backup script)")
    s.add_argument("job")
    s.add_argument("command", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_run_logged)

    s = sub.add_parser("notify", help="send a Telegram message")
    s.add_argument("message")
    s.set_defaults(fn=lambda a: 0 if notify.send(a.message) else 1)

    for name, fn in (("daily-in", cmd_daily_in), ("daily-us", cmd_daily_us),
                     ("collect-in", cmd_collect_in), ("process-in", cmd_process_in),
                     ("collect-us", cmd_collect_us), ("process-us", cmd_process_us)):  # fmt: skip
        s = sub.add_parser(name)
        s.add_argument("--notify-ok", action="store_true", help="also alert when all is well")
        s.set_defaults(fn=fn)
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=get_settings().log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    from . import netpolicy
    from .groww.client import RedactFilter

    logging.getLogger("pypdf").setLevel(logging.ERROR)  # its font-encoding warnings (one 2 KB line per PDF font) buried the job logs; real errors still show
    for h in logging.getLogger().handlers:  # broker secrets never reach a log line, whichever module logs it
        h.addFilter(RedactFilter())
        h.addFilter(netpolicy.ScrubFilter())  # ... nor does a Telegram bot token or an API key that a network error text carries
    args = build_parser().parse_args(argv)
    jobrun.capture()
    try:
        name = _job_name(args)
        if name:
            with jobrun.job(name) as h:
                h.rc = args.fn(args)
                return h.rc
        return args.fn(args)
    except PermissionError as e:
        # `~` in --save is expanded by the calling shell (root under sudo), not by the jineeei user
        print(f"cannot write {e.filename}: no permission. Quote the path ('~/reports') so it expands for this user, or leave --save out.")
        return 1


# commands that write their own job row (the four nightly jobs)
_SELF_LOGGED = {"collect-in", "process-in", "collect-us", "process-us", "weekly"}  # `weekly --set fortnightly` logs itself as the job "fortnightly"
# commands that are jobs when a person or a timer runs them (the "Run a job now" buttons log every command, see _job_name)
_JOBS = {"rebuild", "reference", "groww-snapshot", "groww-feed", "groww-bars", "verdicts", "mover-model", "entry-timing", "exit-study", "eve-rally", "low-break", "results-study", "fundamentals-trickle", "advice-scorecard", "world", "world-study", "market-direction", "news-minute-sync", "intraday-study"}


def _job_name(args) -> str | None:
    """The job a command is logged as in job_runs, or None. Timer jobs keep the timer's name (in-collect, trades-watch-in, ...);
    every command started from the dashboard button is logged under its own name."""
    c = getattr(args, "cmd", None)
    market = getattr(args, "market", None)
    if not c or c in _SELF_LOGGED or c in ("heartbeat", "schedule-health", "run-logged", "web", "migrate", "notify", "job-runner", "study-run", "catchup", "jobs-running", "manager-run", "manager-doctor", "manager-size-check", "manager-stop", "manager-repair", "manager-requests", "manager-watch"):
        return None  # the manager has its own record (manager_runs)
    if c in ("trades-watch", "trades-morning", "news-extract", "news-morning", "catalyst-intraday-freeze", "catalyst-intraday-score", "manager-settle") and market in ("IN", "US"):
        return f"{c}-{market.lower()}"
    if c == "fundamentals-trickle":
        return None if getattr(args, "status", False) or getattr(args, "resume", False) else "trickle"
    if c == "fundamentals":
        return "fundamentals" if market in (None, "US") else f"fundamentals-{market.lower()}"
    if c == "range-finder":
        return "range-finder-study" if getattr(args, "study", False) else None
    if c in _JOBS:
        return c
    if jobrun.trigger() == "manual":
        return f"{c}-{market.lower()}" if market in ("IN", "US") else c
    return None


if __name__ == "__main__":
    sys.exit(main())
