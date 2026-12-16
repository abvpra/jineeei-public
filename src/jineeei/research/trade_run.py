"""The Trades step at the end of process-in / process-us: advice for open trades and holdings, the next buy day's
frozen list, shadows, and the Telegram messages. Every part is guarded: a failure is logged and reported, never
raised, so it can't fail the processing run it rides on."""

from __future__ import annotations

import logging

from . import paper, trade_advice, trades

log = logging.getLogger(__name__)


def run(conn, market: str, *, notify: bool = True, now=None) -> dict:
    paper.float_numeric(conn)
    out: dict = {"market": market}
    # the live lane review needs only the paper lists, so it runs whether or not there is a Trades account (proposals only)
    from . import lane_review

    acct = trades.get_account(conn, market)
    quiet = acct is not None and bool(acct["settings"].get("mute"))  # a muted account is silent for the lane review too
    out["lane_review"] = lane_review.run_and_tell(conn, market, notify=notify and not quiet)
    try:  # My Book: fill the 20 / 60-session outcomes of the owner's logged decisions (advice only, nothing trades)
        from . import mybook, mybook_reconcile

        mybook.ensure_open_events(conn, market)  # brings the log in line with the broker each night (Groww history first, then assumed opening balances)
        rec = mybook_reconcile.status(conn, market)
        out["mybook_reconciled"] = bool(rec["reconciled"])
        filled = mybook.update_outcomes(conn, market)
        if filled:
            out["mybook_outcomes"] = filled
    except Exception:
        log.exception("my book outcomes failed")
        conn.rollback()
    if trades.get_account(conn, market) is None:
        return out | {"skipped": "no Trades account yet"}

    def safe(key, fn):
        try:
            out[key] = fn()
        except Exception as e:
            log.exception("trades step %s failed", key)
            conn.rollback()
            out.setdefault("errors", {})[key] = f"{type(e).__name__}: {e}"[:300]
        return out.get(key)

    safe("advice", lambda: trade_advice.run_advice(conn, market, now=now))
    safe("buy_day", lambda: trades.plan_next_buy_day(conn, market, now=now))
    try:
        from . import trade_record

        safe("shadows", lambda: trade_record.update(conn, market, now=now))
    except ImportError:
        pass
    try:  # the advice scorecard is stored every night; the page reads that result and never computes it
        from . import advice_scorecard

        safe("advice_scorecard", lambda: {"advice": advice_scorecard.store(conn, market)["advice"]})
    except ImportError:
        pass
    try:
        from . import exit_review

        safe("exit_review", lambda: exit_review.run_and_tell(conn, market, notify=notify))
    except ImportError:
        pass
    if notify:
        try:
            from . import trade_messages

            safe("messages", lambda: trade_messages.nightly(conn, market, out, now=now))
        except ImportError:
            pass
    return out
