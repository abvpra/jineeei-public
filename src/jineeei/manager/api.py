"""The manager's routes on the local web server (registered by web/server.py):

  GET  /api/manager/{m}/brief?part=N            the brief, one page per call (each under [brief] reply_max_chars; part 1 lists them all)
  GET  /api/manager/{m}/stock/{symbol}          one stock's fact pack
  GET  /api/manager/{m}/stocks?symbols=A,B      the same fact pack for up to 8 stocks in one call (get_stocks)
  POST /api/manager/{m}/orders                  run token only, redeemed once (409 on a second use); 423 when the manager is stopped
  POST /api/manager/{m}/runs/{id}/events        run token (not redeemed): the runner uploads the transcript as it reads it
  GET  /api/manager/status                      kill switch, last runs
  GET  /api/manager-book/{m}                    the My Book "Jineeei trades" panel (read-only), and /run/{id}/transcript
  POST /api/manager/stop | /start               the owner's kill switch (never with a run token)

The web server binds 127.0.0.1 and has no CORS; the write routes also refuse any request that carries an Origin header (a browser) or comes from
another address, and a request that carries a run token may only reach /api/manager/* (web/server.py). Every check is server-side."""

from __future__ import annotations

import logging
import threading
import time

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from . import accounting as A
from . import accounts, alerts, brief, engine, state, tokens
from . import config as mcfg
from . import manager_guard as G
from . import progress as P

log = logging.getLogger(__name__)
MAX_BATCH = 8  # get_stocks: symbols per call (the same number the MCP server allows)
SYMBOL_RE = G.SYMBOL
LOCAL_CLIENTS = {"127.0.0.1", "::1", "localhost", "testclient"}
HEADER = "x-manager-token"
PARTS_TTL = 180.0  # seconds a run's built brief pages are kept, so each get_brief(part) call does not rebuild the whole brief
_parts_cache: dict[tuple, tuple[float, list[dict]]] = {}
_parts_lock = threading.Lock()


def brief_parts(conn, market: str, cfg: dict, run_id: int | None, nonce: str | None = None) -> list[dict]:
    """The brief's pages for this run (built once, kept for PARTS_TTL seconds so that part 2..n are the same brief as part 1)."""
    key = (market, run_id, nonce)
    now = time.monotonic()
    with _parts_lock:
        for k in [k for k, (t, _) in _parts_cache.items() if now - t > PARTS_TTL]:
            _parts_cache.pop(k, None)
        hit = _parts_cache.get(key) if run_id is not None else None
    if hit:
        return hit[1]
    parts = brief.build_parts(conn, market, cfg)
    if run_id is not None:
        with _parts_lock:
            _parts_cache[key] = (now, parts)
    return parts


class OrdersBody(BaseModel):
    orders: list = Field(max_length=50)


class EventsBody(BaseModel):
    lines: list[str] = Field(max_length=2000)


class AccountBody(BaseModel):
    name: str = Field("", max_length=80)
    start_money: float | None = None
    model: str = Field("opus", max_length=20)
    schedule: str = Field("daily", max_length=20)
    mode: str = Field("paper", max_length=20)
    guardrails: dict = Field(default_factory=dict)


class AccountEditBody(BaseModel):
    name: str | None = Field(None, max_length=80)
    model: str | None = Field(None, max_length=20)
    schedule: str | None = Field(None, max_length=20)
    guardrails: dict | None = None


class MoneyBody(BaseModel):
    amount: float


class RunNowBody(BaseModel):
    mode: str = Field("normal", max_length=20)


class CancelBody(BaseModel):
    order_id: int
    reason: str = Field(default="", max_length=400)


class ForceSellBody(BaseModel):
    symbol: str = Field(min_length=1, max_length=20)
    reason: str = Field(default="", max_length=400)


class MuteBody(BaseModel):
    mute: bool


class StopRunBody(BaseModel):
    reason: str = Field(default="", max_length=400)


class StopBody(BaseModel):
    note: str = Field("", max_length=300)
    by: str = Field("owner", max_length=40)


def _write():
    from ..db import connect
    from ..research import paper

    return paper.float_numeric(connect())


def _read():
    from ..research import data

    return data.research_connection()


def register(app: FastAPI, err) -> None:
    """`err(status, message, hint, code)` is the server's JSON error shape."""

    def market_of(m: str):
        try:
            return mcfg.market_param(m), None
        except ValueError:
            return None, err(404, "market must be IN or US", None, "not_found")

    def authorize(request: Request, market: str, required: bool, run_id: int | None = None):
        """(token, run, None) when fine; (None, None, error response) otherwise. `required`: a missing token is an error."""
        raw = request.headers.get(HEADER)
        if not raw:
            return (None, None, err(401, "A run token is required.", "The runner issues one per run (X-Manager-Token).", "token_required")) if required else (None, None, None)
        key = mcfg.token_key()
        if key is None:
            return None, None, err(503, "The manager is not configured on this server.", "Set MANAGER_TOKEN_KEY in /opt/jineeei/.env and restart jineeei-web.", "manager_not_configured")
        try:
            tok = tokens.verify(key, raw, market)
        except tokens.TokenError as e:
            return None, None, err(403 if e.code == "market" else 401, e.message, None, f"token_{e.code}")
        if run_id is not None and tok.run_id != run_id:
            return None, None, err(403, "This run token is for another run.", None, "token_run")
        return tok, None, None

    def local_only(request: Request, browser_ok: bool = False):
        if request.headers.get("origin") is not None and not browser_ok:
            return err(403, "Browser requests are not accepted here.", "The manager API is for the MCP server only.", "browser_refused")
        if (request.client.host if request.client else "") not in LOCAL_CLIENTS:
            return err(403, "Local requests only.", None, "not_local")
        return None

    def run_cfg(cfg: dict, market: str, tok) -> dict:
        """The config this request runs under: the account's own limits and model; a Replay run belongs to the simulated test account."""
        with _write() as w:
            run = state.get_run(w, tok.run_id) if tok else None
            kind = "test" if run and run["simulated"] else "manager"
            row = A.account_row(w, market, kind) or (A.account_row(w, market, "manager") if kind == "test" else None)
            return mcfg.for_account(cfg, row, kind)

    def stopped(cfg: dict):
        w = _write()
        try:
            return state.killed(w, cfg)
        finally:
            w.close()

    # ------------------------------------------------------------------ reads
    @app.get("/api/manager/status")
    def manager_status():
        cfg = mcfg.load()
        with _write() as w:
            return {"enabled": bool(cfg.get("enabled", True)), "stopped": state.killed(w, cfg), "token_key_set": mcfg.token_key() is not None,
                    "runs": {m: [r | {"started_at": r["started_at"].isoformat(timespec="seconds"), "finished_at": r["finished_at"].isoformat(timespec="seconds") if r["finished_at"] else None,
                                      "cost_usd": float(r["cost_usd"]) if r["cost_usd"] is not None else None, "duration_s": float(r["duration_s"]) if r["duration_s"] is not None else None}
                                 for r in state.recent_runs(w, m, 5)] for m in mcfg.MARKETS}}  # fmt: skip

    @app.get("/api/manager/{m}/brief")
    def manager_brief(m: str, request: Request, part: int = 1):
        """The brief, one page per call (`part` 1..`parts`, each at most [brief] reply_max_chars). Part 1 says how many there are and what each holds."""
        market, bad = market_of(m)
        if bad:
            return bad
        tok, _, bad = authorize(request, market, required=False)
        if bad:
            return bad
        cfg = mcfg.load()
        with _write() as w:
            if tok and (why := state.killed(w, cfg)):
                return err(423, f"The manager is stopped: {why}.", None, "manager_stopped")
            if tok and (why := state.run_stop(w, tok.run_id)):
                return err(423, f"This run was stopped: {why}.", None, "run_stopped")
        cfg = run_cfg(cfg, market, tok)
        with _read() as rc:
            parts = brief_parts(rc, market, cfg, tok.run_id if tok else None, getattr(tok, "nonce", None))
        if not 1 <= part <= len(parts):
            return err(400, f"part must be 1 to {len(parts)}.", "Call get_brief(market) for part 1; it lists every part.", "bad_part")
        body = parts[part - 1]
        if tok:
            with _write() as w:
                state.record_served(w, tok.run_id, "brief", f"{market}#{part}", body)
        return body

    @app.get("/api/manager/{m}/stock/{symbol}")
    def manager_stock(m: str, symbol: str, request: Request):
        from ..research import stock_brief

        market, bad = market_of(m)
        if bad:
            return bad
        tok, _, bad = authorize(request, market, required=False)
        if bad:
            return bad
        cfg = mcfg.load()
        with _write() as w:
            if tok and (why := state.killed(w, cfg)):
                return err(423, f"The manager is stopped: {why}.", None, "manager_stopped")
            if tok and (why := state.run_stop(w, tok.run_id)):
                return err(423, f"This run was stopped: {why}.", None, "run_stopped")
        cfg = run_cfg(cfg, market, tok)
        try:
            with _read() as rc:
                body = brief.stock_view(rc, market, symbol, cfg)
        except stock_brief.NotFound as e:
            return err(404, str(e), "Check the symbol in the brief's Recommended list.", "not_found")
        if tok:
            with _write() as w:
                state.record_served(w, tok.run_id, "stock", symbol.upper(), body)
        return body

    @app.get("/api/manager/{m}/stocks")
    def manager_stocks(m: str, request: Request, symbols: str = ""):
        """get_stocks: the same fact pack as /stock/{symbol} for up to MAX_BATCH symbols in one call. Each stock is served (and recorded as served) on its own,
        so the guard's "was this stock looked at" check treats one call as a get_stock for every symbol it returns."""
        market, bad = market_of(m)
        if bad:
            return bad
        tok, _, bad = authorize(request, market, required=False)
        if bad:
            return bad
        syms: list[str] = []
        for x in (symbols or "").split(","):
            x = x.strip().upper()
            if x and x not in syms:
                syms.append(x)
        if not syms or len(syms) > MAX_BATCH or not all(SYMBOL_RE.match(x) for x in syms):
            return err(400, f"symbols must be 1 to {MAX_BATCH} stock symbols, separated by commas.", None, "bad_symbols")
        cfg = mcfg.load()
        with _write() as w:
            if tok and (why := state.killed(w, cfg)):
                return err(423, f"The manager is stopped: {why}.", None, "manager_stopped")
            if tok and (why := state.run_stop(w, tok.run_id)):
                return err(423, f"This run was stopped: {why}.", None, "run_stopped")
        cfg = run_cfg(cfg, market, tok)
        with _read() as rc:
            out, stocks = brief.stocks_reply(rc, market, syms, cfg)
        if tok:
            with _write() as w:
                for body in stocks:
                    state.record_served(w, tok.run_id, "stock", body["symbol"], body)
        return out

    # ------------------------------------------------------------------ the transcript, uploaded as it is read
    @app.post("/api/manager/{m}/runs/{run_id}/events")
    def manager_events(m: str, run_id: int, body: EventsBody, request: Request):
        market, bad = market_of(m)
        if bad:
            return bad
        if bad := local_only(request):
            return bad
        _tok, _, bad = authorize(request, market, required=True, run_id=run_id)
        if bad:
            return bad
        cfg = mcfg.load()
        with _write() as w:
            if why := state.killed(w, cfg):
                return err(423, f"The manager is stopped: {why}.", "The runner should stop.", "manager_stopped")
            if why := state.run_stop(w, run_id):  # "Stop this run": this run only, the global switch is untouched
                return err(423, f"This run was stopped: {why}.", "The runner should stop.", "run_stopped")
            run = state.get_run(w, run_id)
            if run is None or run["market"] != market or run["status"] not in ("issued", "running"):
                return err(409, "This run is closed.", None, "run_closed")
            before = run["state"] or {}
            after = state.append_events(w, run_id, body.lines)
            new_denied = [d for d in after.get("denied", []) if d.get("key") not in {x.get("key") for x in before.get("denied", [])}]
            new_q = after.get("queries", [])[len(before.get("queries", [])):]
            if new_denied:
                alerts.denied_tool(market, run_id, new_denied)
            if new_q:
                bk, detail = state.book(w, market, cfg)
                figures = [bk.cash, bk.equity, float(cfg["account"]["start_capital"][market]), *[x for d in detail for x in (d["cost"], d["value"])],
                           *[o["money"] for o in state.recent_orders(w, market, 30) if o["money"]]]
                leaks = G.query_leaks(new_q, figures, float(cfg["numbers"]["tolerance"]))
                if leaks:
                    alerts.query_leak(market, run_id, [x["query"] for x in leaks])
                    w.execute("UPDATE manager_runs SET summary = coalesce(summary, '{}'::jsonb) || jsonb_build_object('query_leaks', coalesce(summary->'query_leaks', '[]'::jsonb) || %s::jsonb) WHERE id = %s",
                              (state._j(leaks), run_id))
                    w.commit()
        return {"ok": True, "lines": after["lines"], "searches": len(after["queries"]), "urls": len(after["urls"])}

    # ------------------------------------------------------------------ the one write
    @app.post("/api/manager/{m}/orders")
    def manager_orders(m: str, body: OrdersBody, request: Request):
        market, bad = market_of(m)
        if bad:
            return bad
        if bad := local_only(request):
            return bad
        tok, _, bad = authorize(request, market, required=True)
        if bad:
            return bad
        cfg = mcfg.load()
        with _write() as w:
            if why := state.killed(w, cfg):
                return err(423, f"The manager is stopped: {why}.", "Nothing was accepted.", "manager_stopped")
            if why := state.run_stop(w, tok.run_id):
                return err(423, f"This run was stopped: {why}.", "Nothing was accepted.", "run_stopped")
            run = state.get_run(w, tok.run_id)
            if run is None or run["market"] != market or run["nonce"] != tok.nonce:
                return err(403, "This run token does not match a run.", None, "token_run")
            if run["status"] not in ("issued", "running"):
                return err(409, "This run is closed.", None, "run_closed")
            if run["trigger"] == "review":
                return err(403, "The weekly review cannot submit orders.", "The market is closed; orders are only taken in a trading run.", "review_run")
            open_fix = state.fixup_open(w, tok.run_id)
            if open_fix is not None:  # the one fix-up call: only the symbols that were rejected for format, nothing else
                sent = [o.get("symbol") if isinstance(o, dict) else None for o in body.orders]
                if not sent or any(s not in open_fix for s in sent) or len(set(sent)) != len(sent):
                    return err(409, "The fix-up submission may contain only the orders rejected for format: " + ", ".join(open_fix) + ".", "Nothing was accepted.", "fixup_symbols")
            redeemed = state.redeem_orders(w, tok.run_id, tok.nonce)  # one-time: the first call wins
            if not redeemed:
                return err(409, "This run token has already been used to submit orders.", "One submission per run.", "token_used")
            is_fixup = redeemed == "fixup"
            simulated = bool(run["simulated"])
            cfg = mcfg.for_account(cfg, A.account_row(w, market, "test" if simulated else "manager") or A.account_row(w, market, "manager"), "test" if simulated else "manager")
            if simulated:  # a Replay run trades in the throwaway test account
                A.ensure_test_account(w, market, cfg)
            symbols = [o["symbol"] for o in body.orders if isinstance(o, dict) and isinstance(o.get("symbol"), str)]
            ctx = state.build_context(w, market, tok.run_id, symbols, cfg)
            decisions = state.wait_for_citations(w, tok.run_id, ctx, body.orders, float(cfg["citations"]["wait_seconds"]))
            for d in decisions:  # the server's last close is the reference for a limit order; the model's numbers are never prices
                if d.status == "accepted" and d.symbol and d.order.get("side") != "revise":
                    d.order["ref_px"] = state.last_close(w, market, d.symbol)
            fix_syms: list[str] = []
            n_fix = 0
            if is_fixup:
                accounts.audit(w, market, (A.account_row(w, market, "test" if simulated else "manager") or {}).get("id"), "fixup_submission", "manager",
                        run=tok.run_id, symbols=symbols)
                w.commit()
            else:  # every rejection is format only (code "schema" alone, with a symbol to resubmit): one fix-up call is allowed
                bad = [d for d in decisions if d.status == "rejected"]
                if bad and all(d.symbol and list(d.codes) == ["schema"] for d in bad):
                    fix_syms = sorted({d.symbol for d in bad})
                    n_fix = len(bad)
                    state.set_fixup_symbols(w, tok.run_id, fix_syms)
            ids = state.store_orders(w, tok.run_id, market, decisions)
            queued = engine.accept_orders(w, market, tok.run_id, decisions, ids, cfg)
            try:  # the card's sub-rows: from the guard's decisions, never from the model's raw input
                P.order_rows(w, tok.run_id, decisions, A.CUR[market])
            except Exception:  # noqa: BLE001
                w.rollback()
            filled_now = engine.replay_fill(w, market, "test", cfg) if simulated else []
            if simulated:  # the simulated chart's first point: the test account on the replay's close date
                try:
                    from ..research import paper

                    day = paper.last_session(w, market)
                    if day:
                        A.sync(w, market, A.TEST, [day], cfg)
                except Exception:
                    w.rollback()
                    logging.getLogger(__name__).warning("simulated sync failed", exc_info=True)
            if not simulated:
                mrow = A.account_row(w, market, "manager")
                for d in decisions:
                    if d.status == "accepted" and d.symbol:
                        alerts.order_placed(market, d.order, bool(mrow and mrow.get("mute")))
            for d in decisions:
                if "citation" in d.codes:
                    alerts.rejected_citation(market, tok.run_id, d.symbol, "; ".join(r for c, r in zip(d.codes, d.reasons, strict=False) if c == "citation") or d.why)
        acc = [d.as_dict() for d in decisions if d.status == "accepted"]
        rej = [d.as_dict() for d in decisions if d.status == "rejected"]
        for a in acc:
            q = next((x for x in queued if x["seq"] == a["seq"]), None)
            if q and q.get("revised") is not None:
                a["revised"] = True
            elif q and q.get("exec_id"):
                a["queued"] = True
                if simulated:
                    f = next((e["fill"] for e in filled_now if e["order"]["id"] == q["exec_id"]), None)
                    a["simulated_fill"] = {"price": f["price"], "units": f["units"]} if f else {"rejected_at_fill": True}
        extra = f" {n_fix} orders were rejected for format only; you may resubmit just those, once, fixed." if fix_syms else ""
        if is_fixup:
            extra = " This was your fix-up submission; do not submit again."
        if simulated:
            return {"run": tok.run_id, "accepted": acc, "rejected": rej, "simulated": True,
                    "note": "SIMULATED TEST: paper orders filled at once at the last stored close in a throwaway account; nothing here counts. This was your one submission for this run." + extra}
        return {"run": tok.run_id, "accepted": acc, "rejected": rej,
                "note": "Paper orders only. They fill at the next session from stored prices (an open order at the open, a limit order when the limit is reached), and your plans' "
                        "targets, stops and max holds exit by themselves. " + ("This was your one submission for this run; do not submit again." if not fix_syms else "") + extra}

    # ------------------------------------------------------------------ the My Book tab (read-only; the prefix is not /api/manager/, so a run token never reaches it)
    @app.get("/api/manager-book/{m}")
    def manager_book(m: str, request: Request):
        from . import panel

        market, bad = market_of(m)
        if bad:
            return bad
        if request.headers.get(HEADER):
            return err(403, "A run token cannot read the panel.", None, "token_refused")
        with _read() as rc:
            return panel.build(rc, market, mcfg.load())

    @app.get("/api/manager-book/{m}/run/{run_id}/transcript")
    def manager_book_transcript(m: str, run_id: int, request: Request):
        from . import panel

        market, bad = market_of(m)
        if bad:
            return bad
        if request.headers.get(HEADER):
            return err(403, "A run token cannot read a transcript.", None, "token_refused")
        with _read() as rc:
            r = rc.execute("SELECT transcript, status, note FROM manager_runs WHERE id = %s AND market = %s", (run_id, market)).fetchone()
        if r is None:
            return err(404, "No such run.", None, "not_found")
        return {"run_id": run_id, "status": r[1], "note": r[2], "lines": panel.transcript_lines(r[0])}

    @app.get("/api/manager-book/{m}/run/{run_id}/progress")
    def manager_book_progress(m: str, run_id: int, request: Request):
        """The run card's steps. Cheap: the steps table and five light columns of the run row (never the transcript or the parsed state). Local only; a run token never reaches it."""
        market, bad = market_of(m)
        if bad:
            return bad
        if request.headers.get(HEADER):
            return err(403, "A run token cannot read the panel.", None, "token_refused")
        if bad := local_only(request, browser_ok=True):
            return bad
        with _read() as rc:
            c = P.card(rc, run_id, market)
        return c if c else err(404, "No such run.", None, "not_found")

    @app.get("/api/manager-book/{m}/progress")
    def manager_book_progress_latest(m: str, request: Request):
        """The card for a waiting request, else the newest run (so the page can follow a run it has no id for yet)."""
        market, bad = market_of(m)
        if bad:
            return bad
        if request.headers.get(HEADER):
            return err(403, "A run token cannot read the panel.", None, "token_refused")
        if bad := local_only(request, browser_ok=True):
            return bad
        with _read() as rc:
            return {"card": P.latest(rc, market, mcfg.load())}

    @app.post("/api/manager-book/{m}/run/{run_id}/stop")
    def manager_book_stop_run(m: str, run_id: int, body: StopRunBody, request: Request):
        """"Stop this run": a reason is required and audited; that run's next events or orders call answers 423 and the runner stops Claude Code. The global kill switch is not set."""
        from . import accounts

        market, bad = market_of(m)
        if bad:
            return bad
        return owner_call(request, lambda w, cfg: accounts.stop_run(w, market, run_id, body.reason))

    # ------------------------------------------------------------------ the owner's account controls (paper money only; never with a run token)
    def owner_call(request: Request, fn):
        """Runs `fn(conn, cfg)` for the owner: local only, no run token, the account module's refusals as JSON errors."""
        from . import accounts

        if request.headers.get(HEADER):
            return err(403, "A run token cannot change the account.", None, "token_refused")
        if bad := local_only(request, browser_ok=True):
            return bad
        try:
            with _write() as w:
                return fn(w, mcfg.load())
        except accounts.AccountError as e:
            return err(e.status, e.message, None, e.code)

    @app.post("/api/manager-book/{m}/account")
    def account_create(m: str, body: AccountBody, request: Request):
        from . import accounts

        market, bad = market_of(m)
        if bad:
            return bad
        return owner_call(request, lambda w, cfg: {"account": accounts.create(w, market, name=body.name, start_money=body.start_money, model=body.model, schedule=body.schedule,
                                                                              guardrails=body.guardrails, mode=body.mode, cfg=cfg)})

    @app.post("/api/manager-book/{m}/account/edit")
    def account_edit(m: str, body: AccountEditBody, request: Request):
        from . import accounts

        market, bad = market_of(m)
        if bad:
            return bad
        return owner_call(request, lambda w, cfg: {"account": accounts.update(w, market, name=body.name, model=body.model, schedule=body.schedule, guardrails=body.guardrails, cfg=cfg)})

    @app.post("/api/manager-book/{m}/account/deposit")
    def account_deposit(m: str, body: MoneyBody, request: Request):
        from . import accounts

        market, bad = market_of(m)
        if bad:
            return bad
        return owner_call(request, lambda w, cfg: accounts.deposit(w, market, body.amount, cfg))

    @app.post("/api/manager-book/{m}/account/withdraw")
    def account_withdraw(m: str, body: MoneyBody, request: Request):
        from . import accounts

        market, bad = market_of(m)
        if bad:
            return bad
        return owner_call(request, lambda w, cfg: accounts.withdraw(w, market, body.amount, cfg))

    @app.post("/api/manager-book/{m}/account/{action}")
    def account_status(m: str, action: str, request: Request):
        from . import accounts

        market, bad = market_of(m)
        if bad:
            return bad
        if action == "run":
            return err(404, "Use the run route with a mode.", None, "not_found")
        if action == "clear-simulated":
            return owner_call(request, lambda w, cfg: accounts.clear_simulated(w, market))
        return owner_call(request, lambda w, cfg: {"account": accounts.set_status(w, market, action, cfg)})

    @app.post("/api/manager-book/{m}/run")
    def account_run(m: str, body: RunNowBody, request: Request):
        from . import accounts

        market, bad = market_of(m)
        if bad:
            return bad
        return owner_call(request, lambda w, cfg: accounts.request_run(w, market, body.mode, cfg))

    @app.post("/api/manager-book/{m}/override/cancel")
    def override_cancel(m: str, body: CancelBody, request: Request):
        from . import overrides

        market, bad = market_of(m)
        if bad:
            return bad
        return owner_call(request, lambda w, cfg: overrides.cancel_waiting(w, market, body.order_id, body.reason, cfg))

    @app.post("/api/manager-book/{m}/override/sell")
    def override_sell(m: str, body: ForceSellBody, request: Request):
        from . import overrides

        market, bad = market_of(m)
        if bad:
            return bad
        return owner_call(request, lambda w, cfg: overrides.force_sell(w, market, body.symbol, body.reason, cfg))

    @app.post("/api/manager-book/{m}/mute")
    def account_mute(m: str, body: MuteBody, request: Request):
        from . import accounts

        market, bad = market_of(m)
        if bad:
            return bad
        return owner_call(request, lambda w, cfg: accounts.set_mute(w, market, body.mute))

    @app.get("/api/manager-book/{m}/prices")
    def manager_book_prices(m: str, request: Request):
        """Live prices (Groww for India, Alpaca IEX for the US, during market hours; else the last close) for what the account holds and what waits to fill:
        prices only, the page does not re-render."""
        from ..web import trades_service

        market, bad = market_of(m)
        if bad:
            return bad
        if request.headers.get(HEADER):
            return err(403, "A run token cannot read the panel.", None, "token_refused")
        from . import panel

        with _read() as rc:
            row = A.account_row(rc, market, "manager")
            syms = panel.live_symbols(rc, market, row["id"] if row else None)
            return trades_service.prices(rc, market, syms) if syms else {"market": market, "hours": trades_service.market_hours(rc, market), "prices": {}}

    @app.get("/api/manager-book/{m}/export")
    def manager_book_export(m: str, request: Request, what: str = "orders"):
        from fastapi.responses import PlainTextResponse

        from . import export

        market, bad = market_of(m)
        if bad:
            return bad
        if request.headers.get(HEADER):
            return err(403, "A run token cannot read the panel.", None, "token_refused")
        if what not in export.WHAT:
            return err(400, f"Export one of: {', '.join(export.WHAT)}.", None, "bad_export")
        with _read() as rc:
            text = export.csv_text(export.rows(rc, market, what, mcfg.load()), what)
        return PlainTextResponse(text, media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="jineeei-{market}-{what}.csv"'})

    # ------------------------------------------------------------------ the owner's kill switch
    @app.post("/api/manager/stop")
    def manager_stop(body: StopBody, request: Request):
        return _flip(request, True, body)

    @app.post("/api/manager/start")
    def manager_start(body: StopBody, request: Request):
        return _flip(request, False, body)

    def _flip(request: Request, stop: bool, body: StopBody):
        if request.headers.get(HEADER):
            return err(403, "A run token cannot change the kill switch.", None, "token_refused")
        if bad := local_only(request, browser_ok=True):  # the dashboard's Stop button is a browser request (the server's own Origin check applies)
            return bad
        with _write() as w:
            changed = state.set_stopped(w, stop, body.by, body.note)
        if changed:
            alerts.kill_switch(stop, body.by, body.note)
        return {"stopped": stop, "changed": changed}
