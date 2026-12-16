"""The runner: `jineeei manager-run --market IN|US`.

Three phases, so the sandbox can put them in different security contexts (deploy/systemd/jineeei-manager-*.service):
  prepare  (as the jineeei user, via the root-side wrapper)  kill switch and data completeness first ("no trades: ..." and stop), then a run row, the
           one-time run token, the prompt, the MCP config and run.json with the exact command line, in the run directory;
  execute  (as jmanager)  exec_claude.py runs Claude Code and uploads the transcript as it is read;
  finish   (as the jineeei user)  reads summary.json and the transcript, fills the run row (hash, turns, tokens, cost, duration, queries, denials), records
           "no trades: usage limit" (never retried), and sends the Telegram summary and alerts.
`run_all` does the three in one process for a manual run (Claude Code then runs as the current user: use the systemd units for the sandbox)."""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
from pathlib import Path

from . import accounting as A
from . import alerts, brief, exec_claude, progress, state, tokens
from . import config as mcfg
from . import transcript as T

log = logging.getLogger(__name__)

ALLOWED = ["mcp__jineeei__get_brief", "mcp__jineeei__get_stock", "mcp__jineeei__get_stocks", "mcp__jineeei__submit_paper_orders", "WebSearch", "ToolSearch"]
# ToolSearch is allowed: Claude Code 2.1 loads the MCP tools' schemas through it, and it can only load tools that are allowed. Everything else that can read, write, run, fetch,
# schedule, message, spawn or leave the sandbox is denied by name (the allow list is the real limit; this is the second lock).
DENIED = ["Bash", "Read", "Write", "Edit", "MultiEdit", "NotebookEdit", "WebFetch", "Glob", "Grep", "Task", "CronCreate", "CronDelete", "CronList", "RemoteTrigger", "ScheduleWakeup",
          "SendMessage", "Skill", "EnterWorktree", "ExitWorktree", "ListAgents", "TaskStop", "ReportFindings"]


def build_argv(cfg: dict, prompt: str, mcp_config: str | Path) -> list[str]:
    """The exact command line. The prompt text follows -p (Claude Code takes the prompt as text; the file config/manager_prompt.md is read and the
    market filled in); only the four jineeei tools and WebSearch are allowed and every tool that reads, writes, runs or fetches is denied. `--strict-mcp-config`
    makes the MCP config the only one: no other server, user or project config is read."""
    r = cfg["run"]
    return [cfg["paths"]["claude_bin"], "-p", prompt, "--model", r["model"], "--output-format", "stream-json", "--verbose", "--max-turns", str(int(r["max_turns"])),
            "--strict-mcp-config", "--mcp-config", str(mcp_config), "--allowedTools", *ALLOWED, "--disallowedTools", *DENIED]  # fmt: skip


def build_env(cfg: dict, home: str | None = None) -> dict:
    """The only environment Claude Code gets (nothing is inherited, so no key or .env value can leak into it)."""
    proxy = cfg["run"]["proxy"]
    env = {"DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_AUTOUPDATER": "1", "HTTPS_PROXY": proxy, "https_proxy": proxy,
           "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost", "PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}  # fmt: skip
    if home:
        env["HOME"] = home
    think = thinking_tokens(cfg)
    if think:
        env["MAX_THINKING_TOKENS"] = str(think)  # Claude Code's extended-thinking budget; the thinking text itself is never stored or shown
    return env


def thinking_tokens(cfg: dict) -> int:
    """The extended-thinking budget for a manager run ([run] thinking_tokens in config/manager.toml; 0 = off)."""
    try:
        return max(0, int((cfg.get("run") or {}).get("thinking_tokens") or 0))
    except (TypeError, ValueError):
        return 0


def mcp_config(cfg: dict, token: str) -> dict:
    p = cfg["paths"]
    return {"mcpServers": {"jineeei": {"command": p["mcp_python"], "args": [p["mcp_script"]], "env": {"JINEEEI_API": cfg["run"]["api_base"], "JINEEEI_RUN_TOKEN": token}}}}


REVIEW_TEXT = """

## This run is the WEEKLY REVIEW
The market is closed. You may NOT submit orders (the server refuses them). Read the brief, check each open position against its thesis, stop and
target, and the week's paper record, and search only if something about a position needs checking. End with a short plain review of at most
1,500 characters: what worked, what did not, what you would do first on the next market day, and any rule or data problem you noticed. That text
is stored as notes, shown on the owner's panel and given back to you in next week's briefs. Do not call submit_paper_orders."""


REPLAY_TEXT = """

## This run is a SIMULATED TEST (replay)
The account you see is a throwaway test account. Orders you submit are filled at once at the last stored session's close, in that test account only; nothing
here is real and none of it counts as performance. Work exactly as in a normal run: read the brief, search only if needed, and submit your one batch."""


def prompt_text(market: str, review: bool = False, replay: bool = False) -> str:
    text = mcfg.PROMPT_PATH.read_text().replace("{market}", market)
    return text + REVIEW_TEXT if review else (text + REPLAY_TEXT if replay else text)


# ----------------------------------------------------------------------------- gate
def _trading_day(conn, market: str) -> bool:
    from zoneinfo import ZoneInfo

    from ..calendars import expected_sessions

    today = dt.datetime.now(ZoneInfo(state.TZ[market])).date()
    return today in expected_sessions(conn, market, today, today)


def gate(conn, market: str, cfg: dict, trigger: str = "cli", mode: str = "normal", report: dict | None = None) -> str | None:
    """Why the manager must not run now ("no trades: ..."), or None. Checked before a run row or a token exists, so a blocked run costs no token.
    A reason starting "skip:" is a quiet one (a market holiday): no run row, no alert. The weekly review runs on a closed day by design."""
    rep = report if report is not None else {}  # what the run card shows: the stage that refused, and the data section's per-area figures
    rep["stage"] = "safety"
    if why := state.killed(conn, cfg):
        return f"no trades: manager stopped ({why})"
    if mcfg.token_key() is None:
        return "no trades: MANAGER_TOKEN_KEY is not set"
    if trigger != "review" and mode != "replay":  # a simulated test does not touch the account, so a paused one can still be tested
        from . import accounts

        if why := accounts.runnable(conn, market, trigger):
            return why
    if trigger not in ("review", "manual") and not _trading_day(conn, market):
        rep["stage"] = "day"
        return "skip: not a trading day"  # a manual run is allowed on any day: its orders wait for the next open, and a Replay fills at the last stored close
    rep["stage"] = "data"
    try:
        d = brief.data_section(conn, market, cfg)
    except Exception as e:  # noqa: BLE001 - if the data cannot even be measured, it is not complete
        conn.rollback()
        return f"no trades: data incomplete (completeness check failed: {type(e).__name__})"
    rep["data"] = d
    if d["blocked"]:
        return f"no trades: data incomplete ({d['blocked']})"
    return None


# ----------------------------------------------------------------------------- retry and catch-up
DAILY_IST = {"IN": (8, 35), "US": (18, 35)}  # when the daily timer fires (IST); a catch-up never runs before it (+ CATCHUP_AFTER_MIN, so it cannot race the daily run)
CATCHUP_AFTER_MIN = 25
RETRY_TRIGGERS = ("timer", "retry")


def _now_ist() -> dt.datetime:
    from zoneinfo import ZoneInfo

    return dt.datetime.now(ZoneInfo("Asia/Kolkata"))


def _today_rows(conn, market: str) -> list[tuple]:
    """(id, trigger, status, note) of today's timer and retry runs for the market (today in the market's own time zone), oldest first."""
    tz = state.TZ[market]
    return conn.execute("SELECT id, trigger, status, note FROM manager_runs WHERE market = %s AND trigger IN ('timer', 'retry') AND run_mode = 'normal' "
                        "AND (started_at AT TIME ZONE %s)::date = (now() AT TIME ZONE %s)::date ORDER BY id", (market, tz, tz)).fetchall()


def retry_plan(conn, market: str) -> str | None:
    """For a "retry" run: None when it should go on to the gate, else the quiet skip reason. It goes on only when today has no run that got past the gate
    and the latest one is blocked for data, or there is no run today (the machine was asleep: a catch-up, but never before the daily run's own time)."""
    rows = _today_rows(conn, market)
    if any(r[2] != "blocked" for r in rows):
        return "skip: today's run already ran"
    if not rows:
        h, m = DAILY_IST[market]
        now = _now_ist()
        if now.hour * 60 + now.minute < h * 60 + m + CATCHUP_AFTER_MIN:
            return "skip: the daily run is not due yet"
        return None
    if not str(rows[-1][3] or "").startswith("no trades: data incomplete"):
        return "skip: today's run was blocked for a reason more data will not fix"
    return None


# ----------------------------------------------------------------------------- prepare
def _progress_prepare(conn, rid: int, market: str, trigger: str, mode: str, req: dict | None, report: dict, why: str | None, cfg: dict) -> None:
    """The run card's first steps. Never raises: a card problem must not stop a run."""
    try:
        last = None
        if mode == "replay":
            from ..web import services

            d = services.last_session(conn, market)
            last = d.isoformat() if d else None
            state.set_fill_date(conn, rid, trigger, last)
        progress.prepare_steps(conn, rid, market, trigger, mode, req, report, why, cfg, last)
    except Exception:
        conn.rollback()
        log.warning("run %s: progress steps failed", rid, exc_info=True)


def _write(path: Path, text: str, mode: int = 0o644) -> None:
    path.write_text(text)
    os.chmod(path, mode)


def prepare(conn, market: str, run_dir: str | Path, cfg: dict | None = None, trigger: str = "cli", home: str | None = None, exec_dir: str | Path | None = None,
            mode: str | None = None) -> dict:
    """{"run_id", "blocked": None | "no trades: ..."}; when not blocked, run_dir holds run.json (and the prompt and MCP config). `exec_dir`: where the
    files will be when Claude Code reads them (the sandbox wrapper copies them from run_dir to the jmanager run directory); default run_dir."""
    cfg = cfg or mcfg.load()
    market = mcfg.market_param(market)
    d = Path(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    for name in ("run.json", "summary.json", "transcript.jsonl", "stderr.txt", "mcp.json", "prompt.md"):
        (d / name).unlink(missing_ok=True)  # nothing of an earlier run is left behind
    from . import accounts as _acc

    req = None
    if trigger == "manual" and mode is None:  # the root-side timer queued a request: its mode says normal or replay
        req = _acc.claim_request(conn, market)
        if req is None:
            return {"run_id": None, "blocked": "skip: no run request is waiting", "quiet": True}
        mode = req["mode"]
    mode = mode or "normal"
    report: dict = {}
    if trigger == "retry" and (skip := retry_plan(conn, market)):
        return {"run_id": None, "blocked": skip, "quiet": True}
    catch_up = trigger == "retry" and not _today_rows(conn, market)
    why = gate(conn, market, cfg, trigger, mode, report)
    if why and why.startswith("skip:"):
        if req:
            _acc.finish_request(conn, req["id"], None)
        return {"run_id": None, "blocked": why, "quiet": True}
    first_retry_block = False
    if why and trigger == "retry":
        rows = _today_rows(conn, market)
        if rows and rows[-1][2] == "blocked" and rows[-1][3] == why:
            return {"run_id": None, "blocked": "skip: still blocked for the same reason", "quiet": True}  # no row, no alert
        first_retry_block = not any(r[1] == "retry" and r[2] == "blocked" for r in rows)  # one "still blocked" alert per market per day
    if why:
        rid = state.create_run(conn, market, trigger, cfg["run"]["model"], status="blocked", note=why, mode=mode)
        _progress_prepare(conn, rid, market, trigger, mode, req, report, why, cfg)
        if req:
            _acc.finish_request(conn, req["id"], rid)
        if trigger != "retry" or first_retry_block:
            alerts.run_summary(market, rid, "blocked", f"[simulated test] {why}" if mode == "replay" else why, 0, 0, None, None, None)
        return {"run_id": rid, "blocked": why}

    row = A.account_row(conn, market, "test" if mode == "replay" else "manager") or A.account_row(conn, market, "manager")
    cfg = mcfg.for_account(cfg, row, "test" if mode == "replay" else "manager")
    rid = state.create_run(conn, market, trigger, cfg["run"]["model"], mode=mode)
    if req and req.get("id"):
        _acc.finish_request(conn, req["id"], rid)
    _progress_prepare(conn, rid, market, trigger, mode, req, report, None, cfg)
    if trigger == "retry":
        alerts.send(f"{market} run {rid}: the data is complete now, the {'catch-up' if catch_up else 'retry'} run has started")
    tok, t = tokens.issue(mcfg.token_key(), rid, market, int(cfg["run"]["token_ttl_minutes"]) * 60)
    state.set_token(conn, rid, t.nonce, t.expires)
    conn.execute("UPDATE manager_runs SET thinking_budget = %s WHERE id = %s", (thinking_tokens(cfg) or None, rid))
    conn.commit()
    prompt = prompt_text(market, review=trigger == "review", replay=mode == "replay")
    _write(d / "prompt.md", prompt)
    _write(d / "mcp.json", json.dumps(mcp_config(cfg, tok)), 0o640)  # holds the token
    spec = {"run_id": rid, "market": market, "api": cfg["run"]["api_base"], "token": tok, "argv": build_argv(cfg, prompt, Path(exec_dir or d) / "mcp.json"),
            "env": build_env(cfg, home), "timeout_s": int(cfg["run"]["runtime_max_seconds"]) - 100}  # fmt: skip
    _write(d / "run.json", json.dumps(spec), 0o640)
    return {"run_id": rid, "blocked": None}


# ----------------------------------------------------------------------------- finish
def review_text(conn, run: dict, st: dict, summary: dict, lines=None) -> str:
    """The review's final text: the transcript's result event (or last assistant text), else what the state or the summary kept."""
    if not lines:
        r = conn.execute("SELECT transcript FROM manager_runs WHERE id = %s", (run["id"],)).fetchone()
        lines = (r[0] or "").splitlines() if r else []
    text = T.final_text(lines)
    return (text or (st.get("result") or {}).get("full_text") or summary.get("result_text") or "").strip()


def store_note(conn, run: dict, text: str, cfg: dict) -> bool:
    """One review note per run (a second call for the same run adds nothing)."""
    if not text or conn.execute("SELECT 1 FROM manager_notes WHERE run_id = %s AND kind = 'review'", (run["id"],)).fetchone():
        return False
    conn.execute("INSERT INTO manager_notes (market, run_id, kind, text) VALUES (%s, %s, 'review', %s)", (run["market"], run["id"], text[: int(cfg["book"]["notes_max_chars"])]))
    conn.commit()
    return True


def _after_run(conn, run: dict, status: str, st: dict, summary: dict, cfg: dict, lines=None) -> dict:
    """What a closed run leaves behind besides its record: a weekly review's final text becomes the notes (labelled model-written; never orders);
    a trading run gives the baselines their day (the rules-only shadow buys, the random control copies the manager's buys). Never raises."""
    out: dict = {}
    try:
        if run["trigger"] == "review":
            text = review_text(conn, run, st, summary, lines)
            if status == "done":
                out["note_stored"] = store_note(conn, run, text, cfg)
                if not out["note_stored"] and not text:
                    log.error("review run %s finished with no final text to store", run["id"])
                    alerts.send(f"{run['market']} review run {run['id']} finished but its text could not be read: no note stored")
        else:
            from . import baselines

            out["baselines"] = baselines.on_run_finished(conn, run["id"], cfg)
    except Exception:
        conn.rollback()
        log.warning("manager after-run steps failed", exc_info=True)
    return out


def _orders_of(conn, run_id: int) -> tuple[int, int]:
    r = conn.execute("SELECT count(*) FILTER (WHERE status = 'accepted'), count(*) FILTER (WHERE status = 'rejected') FROM manager_orders WHERE run_id = %s", (run_id,)).fetchone()
    return int(r[0]), int(r[1])


def finish(conn, run_dir: str | Path, run_id: int | None = None, cfg: dict | None = None) -> dict:
    """Closes the run from what the execute phase left in run_dir, and sends the alerts. Safe to call when nothing ran (a blocked run has no run.json):
    it then returns {"skipped": True}."""
    cfg = cfg or mcfg.load()
    d = Path(run_dir)
    try:
        spec = json.loads((d / "run.json").read_text())
    except (OSError, ValueError):
        return {"skipped": True}
    rid = run_id or spec["run_id"]
    market = spec["market"]
    run = state.get_run(conn, rid)
    if run is None or run["status"] not in ("issued", "running"):
        return {"skipped": True, "run_id": rid}
    try:
        summary = json.loads((d / "summary.json").read_text())
    except (OSError, ValueError):
        summary = {"exit_code": None, "note": "no summary: the run was cut off before it finished (timeout, kill or crash)"}
    # the upload may have failed or been cut off: the file is the complete record; add what the database lacks
    try:
        lines = (d / "transcript.jsonl").read_text().splitlines()
    except OSError:
        lines = []
    have = int((run["state"] or {}).get("lines") or 0)
    if len(lines) > have:
        state.append_events(conn, rid, lines[have:])
    run = state.get_run(conn, rid)
    st = run["state"] or {}
    stopped = state.killed(conn, cfg)
    run_stopped = state.run_stop(conn, rid)  # "Stop this run": this run only
    if summary.get("usage_limit") or st.get("limit_hit"):
        status, note = "usage_limit", "no trades: usage limit"
    elif summary.get("killed") and stopped:
        status, note = "killed", f"stopped mid-run: {stopped}"
    elif summary.get("killed") and run_stopped:
        status, note = "killed", f"stopped by you: {run_stopped}"
    elif summary.get("timeout"):
        status, note = "failed", "timed out"
    elif summary.get("exit_code") not in (0, None):
        status, note = "failed", f"Claude Code exited with {summary['exit_code']}" + (f": {summary.get('stderr_tail', '').strip()[-200:]}" if summary.get("stderr_tail") else "")
    elif summary.get("exit_code") is None:
        status, note = "failed", summary.get("note", "no summary")
    else:
        status, note = "done", None
    big = T.oversized_results(lines) + [{"tool": "a tool", "chars": int(x["chars"])} for x in (st.get("progress") or {}).get("too_large") or [] if not lines]
    if big and status not in ("usage_limit", "killed"):  # run #12: the model never saw the brief, yet the run looked fine
        w = max(big, key=lambda x: x["chars"])
        status, note = "failed", f"tool reply too large for the model ({w['tool']}, {w['chars']:,} chars)"
        alerts.reply_too_large(market, rid, w["tool"], w["chars"])
    elif status == "done":
        need, read = state.brief_progress(state.served(conn, rid))
        if not read:
            status, note = "failed", "the model read no part of the brief"
        elif need and len(read) < need:
            status, note = "failed", f"the model read {len(read)} of {need} parts of the brief"
    state.finish_run(conn, rid, status, note, summary=summary | {"phase": "finish"}, duration_s=summary.get("duration_s"))
    run = state.get_run(conn, rid)
    after = _after_run(conn, run, status, st, summary, cfg, lines)
    try:
        progress.close_run(conn, rid, status, note, after.get("note_stored"), review=run["trigger"] == "review")
    except Exception:
        conn.rollback()
        log.warning("run %s: closing the progress card failed", rid, exc_info=True)
    acc, rej = _orders_of(conn, rid)
    tokens_n = T.tokens_total(run["tokens_in"], run["tokens_out"], run["tokens_cache"])  # in + out + cache: the same total as the Done row and the run diary
    split = T.tokens_split(run["tokens_in"], run["tokens_out"], run["tokens_cache"])
    if run["simulated"]:
        note = f"[simulated test] {note or ''}".strip()
    alerts.run_summary(market, rid, status, note, acc, rej, run["turns"], tokens_n or None, float(run["duration_s"]) if run["duration_s"] is not None else None,
                       float(run["cost_usd"]) if run["cost_usd"] is not None else None, tokens_split=split)  # fmt: skip
    heavy = []
    if run["turns"] and run["turns"] > int(cfg["run"]["max_turns"]):
        heavy.append(f"{run['turns']} turns (limit {cfg['run']['max_turns']})")
    med = state.median_tokens(conn, market, int(cfg["run"]["median_runs"]), before_id=rid)
    if med and tokens_n > float(cfg["run"]["token_alert_x"]) * med:
        heavy.append(f"{tokens_n:,} tokens (incl. cache), {tokens_n / med:.1f}x the median {med:,.0f}")
    if heavy:
        alerts.heavy_run(market, rid, "; ".join(heavy))
    return {"run_id": rid, "status": status, "note": note, "accepted": acc, "rejected": rej, "heavy": heavy, **after}


# ----------------------------------------------------------------------------- all in one process
def run_all(market: str, run_dir: str | Path | None = None, trigger: str = "cli", cfg: dict | None = None, executor=None, mode: str | None = None) -> dict:
    """Prepare, run Claude Code (as the current user) and finish. For the sandboxed, scheduled run use the systemd units instead."""
    import tempfile

    from ..db import connect

    cfg = cfg or mcfg.load()
    market = mcfg.market_param(market)
    d = Path(run_dir) if run_dir else Path(tempfile.mkdtemp(prefix=f"jineeei-manager-{market}-"))
    with connect() as conn:
        prep = prepare(conn, market, d, cfg, trigger, mode=mode)
        if prep["blocked"]:
            return {"run_id": prep["run_id"], "status": "skipped" if prep.get("quiet") else "blocked", "note": prep["blocked"]}
        try:
            (executor or (lambda p: exec_claude.run(p, trust_uid=None)))(d)
        except Exception as e:
            log.exception("manager run failed to execute")
            (d / "summary.json").write_text(json.dumps({"exit_code": None, "note": f"executor failed: {type(e).__name__}: {e}"}))
        out = finish(conn, d, prep["run_id"], cfg)
    for name in ("run.json", "mcp.json"):  # the token files do not outlive the run
        (d / name).unlink(missing_ok=True)
    return out

