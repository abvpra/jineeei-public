"""The owner's controls for the "Jineeei trades" account (My Book > Jineeei trades > Account). PAPER ONLY, fake money, always.

One account per market (several later). What the owner can do: create it (name, start money, model, schedule, guardrails), edit it, add or withdraw
fake money (ledger rows `deposit` / `withdrawal`; a withdrawal only from free cash; the baselines get the same movement on the same day, and performance is
time-weighted, so a deposit is never profit), pause / resume / archive (read-only after), ask for a run now (normal, or the simulated Replay test) and clear
the simulated test. Every action is written to manager_audit.

`mode` is always 'paper': 'real' is shown locked and nothing here (or anywhere in the package) can talk to a broker (tests/test_manager_no_broker.py)."""

from __future__ import annotations

import datetime as dt
import json
import math

from . import accounting as A
from . import config as mcfg

REAL_LOCKED = "needs broker API, static IP, loss limits, kill switch and per-order approval: not built"
SCHEDULES = ("daily", "manual")
GUARD_KEYS = ("max_position_pct", "max_open", "min_cash_pct", "max_switches_per_week", "max_orders_per_run", "max_hold_days_cap", "max_target_pct", "max_stop_pct")
INT_KEYS = ("max_open", "max_switches_per_week", "max_orders_per_run", "max_hold_days_cap")


class AccountError(Exception):
    """A refusal with a stable `code` (the API answers 400/404/409 with it) and a sentence the owner can read."""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def _j(x) -> str:
    return json.dumps(x, default=str, allow_nan=False)


def audit(conn, market: str, account_id: int | None, action: str, by: str = "owner", **detail) -> None:
    conn.execute("INSERT INTO manager_audit (market, account_id, action, by, detail) VALUES (%s, %s, %s, %s, %s::jsonb)", (market, account_id, action, by, _j(detail)))


def modes() -> dict:
    """The mode field: paper is the only option that can be chosen."""
    return {"value": "paper", "options": [{"value": "paper", "enabled": True, "label": "Paper (fake money)"},
                                          {"value": "real", "enabled": False, "label": "Real money", "locked_reason": REAL_LOCKED}]}


def check_guardrails(values: dict | None, cfg: dict) -> dict:
    """The owner's guardrail overrides, checked against [account_caps]: a limit may be made stricter than the default freely and looser only up to the cap.
    `no_average_down` and `block_evaluator_red` can be switched on but not off. Returns the cleaned overrides; raises AccountError otherwise."""
    caps = cfg["account_caps"]
    out: dict = {}
    for k, v in (values or {}).items():
        if v is None or v == "":
            continue
        if k in ("no_average_down", "block_evaluator_red"):
            if v is not True and v != "true":
                raise AccountError("guardrail_locked", f"{k} cannot be switched off.")
            continue
        if k not in GUARD_KEYS:
            raise AccountError("guardrail_unknown", f"{k} is not an editable guardrail.")
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise AccountError("guardrail_value", f"{k} must be a number.") from None
        if not math.isfinite(x):
            raise AccountError("guardrail_value", f"{k} must be a number.")
        cap = float(caps[k])
        if k == "min_cash_pct":
            if x < cap or x >= 100:
                raise AccountError("guardrail_cap", f"min_cash_pct must be between {cap:g} and 100 (a lower cash floor is not allowed).")
        elif x <= 0 or x > cap:
            raise AccountError("guardrail_cap", f"{k} must be above 0 and at most {cap:g}.")
        if k in INT_KEYS:
            if x != int(x):
                raise AccountError("guardrail_value", f"{k} must be a whole number.")
            x = int(x)
        out[k] = x
    return out


def _check_money(market: str, amount, cfg: dict, what: str = "amount") -> float:
    try:
        x = float(amount)
    except (TypeError, ValueError):
        raise AccountError("amount", f"The {what} must be a number.") from None
    if not math.isfinite(x) or x <= 0:
        raise AccountError("amount", f"The {what} must be more than zero.")
    top = float(cfg["account_caps"]["start_money_max"][market])
    if x > top:
        raise AccountError("amount", f"The {what} is above the sanity limit of {top:,.0f} {A.CUR[market]}.")
    return round(x, 2)


def _row(conn, market: str) -> dict:
    row = A.account_row(conn, market, "manager")
    if row is None:
        raise AccountError("no_account", "There is no account for this market yet: create it first.", 404)
    return row


def _live(conn, market: str, why: str) -> dict:
    row = _row(conn, market)
    if row["status"] == "archived":
        raise AccountError("archived", f"The account is archived (read-only): {why} is not possible.", 409)
    return row


# ----------------------------------------------------------------------------- create / edit
def create(conn, market: str, *, name: str, start_money, model: str = "opus", schedule: str = "daily", guardrails: dict | None = None, mode: str = "paper",
           cfg: dict | None = None, by: str = "owner", today: dt.date | None = None) -> dict:
    cfg = cfg or mcfg.load()
    market = mcfg.market_param(market)
    if mode != "paper":
        raise AccountError("mode_locked", f"Real money is locked: {REAL_LOCKED}.", 403)
    if A.account_row(conn, market, "manager"):
        raise AccountError("exists", "This market already has its account (one account per market).", 409)
    name = (name or "").strip()
    if not 1 <= len(name) <= 60:
        raise AccountError("name", "Give the account a name of 1 to 60 characters.")
    if model not in cfg["account_caps"]["models"]:
        raise AccountError("model", f"The model must be one of {', '.join(cfg['account_caps']['models'])}.")
    if schedule not in SCHEDULES:
        raise AccountError("schedule", "The schedule is daily (automatic) or manual only.")
    cap = _check_money(market, start_money, cfg, "start money")
    g = check_guardrails(guardrails, cfg)
    row = A.ensure_account(conn, market, "manager", cfg, today=today, start_money=cap, name=name, model=model, schedule=schedule, guardrails=g)
    audit(conn, market, row["id"], "create", by, name=name, start_money=cap, model=model, schedule=schedule, guardrails=g, mode="paper")
    conn.commit()
    return A.account_row(conn, market, "manager")


def update(conn, market: str, *, name: str | None = None, model: str | None = None, schedule: str | None = None, guardrails: dict | None = None,
           cfg: dict | None = None, by: str = "owner") -> dict:
    cfg = cfg or mcfg.load()
    row = _live(conn, market, "editing")
    sets: dict = {}
    if name is not None:
        if not 1 <= len(name.strip()) <= 60:
            raise AccountError("name", "Give the account a name of 1 to 60 characters.")
        sets["name"] = name.strip()
    if model is not None:
        if model not in cfg["account_caps"]["models"]:
            raise AccountError("model", f"The model must be one of {', '.join(cfg['account_caps']['models'])}.")
        sets["model"] = model
    if schedule is not None:
        if schedule not in SCHEDULES:
            raise AccountError("schedule", "The schedule is daily (automatic) or manual only.")
        sets["schedule"] = schedule
    if guardrails is not None:
        sets["guardrails"] = _j(check_guardrails(guardrails, cfg))
    if not sets:
        return row
    conn.execute("UPDATE manager_accounts SET " + ", ".join(f"{k} = %s" + ("::jsonb" if k == "guardrails" else "") for k in sets) + " WHERE id = %s", (*sets.values(), row["id"]))
    audit(conn, market, row["id"], "update", by, **{k: (json.loads(v) if k == "guardrails" else v) for k, v in sets.items()})
    conn.commit()
    return A.account_row(conn, market, "manager")


# ----------------------------------------------------------------------------- money in and out
def _mirror(conn, market: str, kind_row: dict, day: dt.date, amount: float, signed: float, note: str) -> dict:
    """The same movement on the same day in the baselines' accounts (a withdrawal is capped at the free cash they have; the shortfall is noted)."""
    done = {}
    for k in ("shadow", "control"):
        row = A.account_row(conn, market, k)
        if row is None:
            continue
        amt = signed
        if signed < 0:
            free = A.account(conn, market, None, k).available
            amt = -min(-signed, max(free, 0.0))
        if abs(amt) > 1e-9:
            A.post(conn, row["id"], day, "deposit" if amt > 0 else "withdrawal", amt, note=note)
        done[k] = amt
    return done


def deposit(conn, market: str, amount, cfg: dict | None = None, by: str = "owner", day: dt.date | None = None, note: str | None = None) -> dict:
    cfg = cfg or mcfg.load()
    row = _live(conn, market, "adding money")
    amt = _check_money(market, amount, cfg)
    day = day or A.local_today(market)
    A.post(conn, row["id"], day, "deposit", amt, note=note or "money added (fake money)")
    mirrored = _mirror(conn, market, row, day, amt, amt, "same deposit as the manager's account")
    audit(conn, market, row["id"], "deposit", by, amount=amt, day=day, baselines=mirrored)
    conn.commit()
    return {"deposited": amt, "account": A.account(conn, market, None, "manager", cfg).summary()}


def withdraw(conn, market: str, amount, cfg: dict | None = None, by: str = "owner", day: dt.date | None = None, note: str | None = None) -> dict:
    cfg = cfg or mcfg.load()
    row = _live(conn, market, "withdrawing money")
    amt = _check_money(market, amount, cfg)
    a = A.account(conn, market, None, "manager", cfg)
    if amt > a.available + 1e-9:
        raise AccountError("not_free", f"Only free cash can be withdrawn: {a.available:,.2f} {a.currency} is free ({a.cash:,.2f} cash less {a.reserved:,.2f} held for buys that have not filled).", 409)
    day = day or A.local_today(market)
    A.post(conn, row["id"], day, "withdrawal", -amt, note=note or "money withdrawn (fake money)")
    mirrored = _mirror(conn, market, row, day, amt, -amt, "same withdrawal as the manager's account")
    audit(conn, market, row["id"], "withdraw", by, amount=amt, day=day, baselines=mirrored)
    conn.commit()
    return {"withdrawn": amt, "account": A.account(conn, market, None, "manager", cfg).summary()}


# ----------------------------------------------------------------------------- pause / resume / archive
def set_status(conn, market: str, action: str, cfg: dict | None = None, by: str = "owner") -> dict:
    cfg = cfg or mcfg.load()
    row = _row(conn, market)
    cur = row["status"]
    if action == "pause":
        if cur != "active":
            raise AccountError("state", f"The account is {cur}; only an active account can be paused.", 409)
        new = "paused"
    elif action == "resume":
        if cur != "paused":
            raise AccountError("state", "Only a paused account can be resumed (an archived one is read-only for good).", 409)
        new = "active"
    elif action == "archive":
        if cur == "archived":
            raise AccountError("state", "The account is already archived.", 409)
        a = A.account(conn, market, None, "manager", cfg)
        if a.holdings or a.pending:
            raise AccountError("not_flat", "Close every position and settle every order first: an archived account is read-only and could not sell what it holds.", 409)
        new = "archived"
    else:
        raise AccountError("action", "The action is pause, resume or archive.")
    conn.execute("UPDATE manager_accounts SET status = %s WHERE id = %s", (new, row["id"]))
    audit(conn, market, row["id"], action, by, was=cur, now=new)
    conn.commit()
    return A.account_row(conn, market, "manager")


def runnable(conn, market: str, trigger: str) -> str | None:
    """Why a run must not start for this account ("no trades: ..." or a quiet "skip: ..."), or None. The runner's gate calls it first."""
    row = A.account_row(conn, market, "manager")
    if row is None:
        return None  # no account yet: the first run opens it with the default start money (the owner can create it first to choose)
    if row["status"] == "archived":
        return "no trades: the account is archived"
    if row["status"] == "paused":
        return "no trades: the account is paused"
    if trigger in ("timer", "retry") and row["schedule"] == "manual":
        return "skip: the account's schedule is manual only"
    return None


# ----------------------------------------------------------------------------- run now
def request_run(conn, market: str, mode: str = "normal", cfg: dict | None = None, by: str = "owner") -> dict:
    """Queues a manual run. The web server never starts Claude Code: a root-side timer starts the sandboxed run for the oldest pending request."""
    cfg = cfg or mcfg.load()
    if mode not in ("normal", "replay"):
        raise AccountError("mode", "The run mode is normal or replay.")
    row = A.account_row(conn, market, "manager")
    if mode == "normal":
        if row is None:
            raise AccountError("no_account", "Create the account first.", 404)
        if row["status"] != "active":
            raise AccountError("state", f"The account is {row['status']}: resume it to run.", 409)
    elif row is not None and row["status"] == "archived":
        raise AccountError("archived", "The account is archived (read-only).", 409)
    from . import state

    if why := state.killed(conn, cfg):
        raise AccountError("stopped", f"The manager is stopped: {why}.", 423)
    busy = conn.execute("SELECT (SELECT count(*) FROM manager_run_requests WHERE market = %s AND status IN ('pending', 'claimed')) + "
                        "(SELECT count(*) FROM manager_runs WHERE market = %s AND status IN ('issued', 'running') AND started_at > now() - interval '2 hours')", (market, market)).fetchone()[0]
    if busy:
        raise AccountError("busy", "A run for this market is already queued or running.", 409)
    rid = conn.execute("INSERT INTO manager_run_requests (market, mode) VALUES (%s, %s) RETURNING id", (market, mode)).fetchone()[0]
    audit(conn, market, row["id"] if row else None, "run_now", by, mode=mode, request=rid)
    conn.commit()
    return {"request_id": rid, "mode": mode, "note": "Queued: the run starts within a minute and shows in the run log." + (" Simulated test: fills at the last stored close, in a throwaway account." if mode == "replay" else " Orders wait for the next session's open.")}


def claim_request(conn, market: str) -> dict | None:
    """The runner's side: takes the oldest pending request for the market (None when there is none)."""
    r = conn.execute("UPDATE manager_run_requests SET status = 'claimed', claimed_at = now() WHERE id = (SELECT id FROM manager_run_requests WHERE market = %s AND status = 'pending' "
                     "ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED) RETURNING id, mode, extract(epoch FROM now() - requested_at)", (market,)).fetchone()
    conn.commit()
    return {"id": r[0], "mode": r[1], "age_s": float(r[2])} if r else None


def finish_request(conn, request_id: int | None, run_id: int | None) -> None:
    if request_id:
        conn.execute("UPDATE manager_run_requests SET status = 'done', run_id = %s WHERE id = %s", (run_id, request_id))
        conn.commit()


def pending_requests(conn, market: str | None = None) -> list[dict]:
    return [{"id": r[0], "market": r[1], "mode": r[2]} for r in conn.execute(
        "SELECT id, market, mode FROM manager_run_requests WHERE status = 'pending' AND (%s::text IS NULL OR market = %s) ORDER BY id", (market, market))]


# ----------------------------------------------------------------------------- the simulated test
def clear_simulated(conn, market: str, by: str = "owner") -> dict:
    """Deletes ONLY simulated rows: the test account (and with it its orders, fills, ledger, plans and equity), the simulated runs and the decisions of
    those runs. Real rows are untouched. The counts are written to the audit log."""
    if conn.execute("SELECT 1 FROM manager_runs WHERE market = %s AND simulated AND status IN ('issued', 'running') AND started_at > now() - interval '2 hours'", (market,)).fetchone():
        raise AccountError("busy", "A simulated run is still running: wait for it to finish.", 409)
    test = A.account_row(conn, market, A.TEST)
    counts = {}
    if test:
        for t in ("manager_ledger", "manager_fills", "manager_exec_orders", "manager_plans", "manager_equity_daily"):
            counts[t] = conn.execute(f"SELECT count(*) FROM {t} WHERE account_id = %s AND simulated", (test["id"],)).fetchone()[0]
    counts["manager_orders"] = conn.execute("SELECT count(*) FROM manager_orders WHERE market = %s AND simulated", (market,)).fetchone()[0]
    counts["manager_runs"] = conn.execute("SELECT count(*) FROM manager_runs WHERE market = %s AND simulated", (market,)).fetchone()[0]
    if test:
        conn.execute("DELETE FROM manager_accounts WHERE id = %s AND simulated AND kind = 'test'", (test["id"],))
    conn.execute("DELETE FROM manager_runs WHERE market = %s AND simulated", (market,))  # their manager_orders and served briefs go with them (ON DELETE CASCADE)
    audit(conn, market, test["id"] if test else None, "clear_simulated", by, deleted=counts)
    conn.commit()
    return {"cleared": counts}


def set_mute(conn, market: str, mute: bool, by: str = "owner") -> dict:
    """Mutes (or unmutes) the account's order / fill / exit / NAV messages. The security alerts are never muted."""
    row = _row(conn, market)
    conn.execute("UPDATE manager_accounts SET mute = %s WHERE id = %s", (bool(mute), row["id"]))
    audit(conn, market, row["id"], "mute" if mute else "unmute", by)
    conn.commit()
    return {"muted": bool(mute)}


def stop_run(conn, market: str, run_id: int, reason) -> dict:
    """Stops ONE open run: the reason is required (one line) and audited; the run's events and orders calls then answer 423 and the runner stops Claude Code.
    The global kill switch is not touched, so the next run is not affected."""
    from . import overrides

    why = overrides._reason(reason)
    r = conn.execute("UPDATE manager_runs SET stop_requested_at = now(), stop_reason = %s WHERE id = %s AND market = %s AND status IN ('issued', 'running') "
                     "AND stop_requested_at IS NULL RETURNING id", (why, run_id, market)).fetchone()
    if r is None:
        got = conn.execute("SELECT status, stop_requested_at FROM manager_runs WHERE id = %s AND market = %s", (run_id, market)).fetchone()
        conn.rollback()
        if got is None:
            raise AccountError("not_found", "No such run.", 404)
        if got[1] is not None:
            raise AccountError("already_stopping", "That run is already being stopped.", 409)
        raise AccountError("run_closed", "That run is not running any more.", 409)
    row = A.account_row(conn, market, "manager")
    audit(conn, market, row["id"] if row else None, "run_stop", "owner", run=run_id, reason=why)
    conn.commit()
    return {"run": run_id, "stopping": True, "note": "Stopping: the run ends within seconds. The manager itself is not stopped."}
