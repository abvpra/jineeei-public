"""`jineeei manager-repair`: fixes runs recorded wrongly by the old limit check, from their stored transcripts (never from the model's words).

  * a run marked "usage_limit" whose transcript has no real Claude Code limit message is re-labelled: "done" when Claude Code exited cleanly, else "failed";
  * every finished weekly review that has no stored note gets its note from the transcript's final text.
Idempotent; prints what it changed. Paper only: it touches run labels and notes, never orders, fills or the ledger."""

from __future__ import annotations

import json

from . import config as mcfg
from . import runner
from . import transcript as T


def relabel_limit_runs(conn, only: list[int] | None = None) -> list[dict]:
    out = []
    rows = conn.execute("SELECT id, market, trigger, transcript, summary FROM manager_runs WHERE status = 'usage_limit' ORDER BY id").fetchall()
    for rid, market, trigger, transcript, summary in rows:
        if only and rid not in only:
            continue
        st = T.ingest(T.new_state(), (transcript or "").splitlines())
        tail = ((summary or {}).get("stderr_tail") or "").strip().splitlines()
        last_err = next((x for x in reversed(tail) if x.strip()), "")
        if st["limit_hit"] or ((summary or {}).get("exit_code") not in (0, None) and not st.get("result") and T.is_limit(last_err)):
            continue  # a real limit: leave it
        res = st.get("result") or {}
        ok = (summary or {}).get("exit_code") in (0, None) and not res.get("is_error")
        status, note = ("done", None) if ok else ("failed", f"Claude Code did not finish ({res.get('subtype') or 'no result'}); it was not a usage limit")
        conn.execute("UPDATE manager_runs SET status = %s, note = %s WHERE id = %s", (status, note, rid))
        out.append({"run_id": rid, "market": market, "trigger": trigger, "was": "usage_limit", "now": status})
    conn.commit()
    return out


def backfill_notes(conn, cfg: dict | None = None) -> list[dict]:
    cfg = cfg or mcfg.load()
    out = []
    rows = conn.execute("SELECT r.id, r.market FROM manager_runs r WHERE r.trigger = 'review' AND r.status = 'done' "
                        "AND NOT EXISTS (SELECT 1 FROM manager_notes n WHERE n.run_id = r.id AND n.kind = 'review') ORDER BY r.id").fetchall()
    for rid, market in rows:
        run = {"id": rid, "market": market}
        text = runner.review_text(conn, run, {}, {})
        if runner.store_note(conn, run, text, cfg):
            out.append({"run_id": rid, "market": market, "chars": min(len(text), int(cfg["book"]["notes_max_chars"]))})
    return out


def run(conn, cfg: dict | None = None, only: list[int] | None = None) -> dict:
    cfg = cfg or mcfg.load()
    relabelled = relabel_limit_runs(conn, only)
    return {"relabelled": relabelled, "notes": backfill_notes(conn, cfg)}


if __name__ == "__main__":
    from ..db import connect

    with connect() as c:
        print(json.dumps(run(c), indent=1, default=str))
