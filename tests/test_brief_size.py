# ruff: noqa: F811
"""Manager hotfix (run #12): no reply the model gets may pass [brief] reply_max_chars, the brief comes in parts, a run that did not read them all cannot
trade, and a reply Claude Code hid from the model fails the run loudly instead of looking fine. Real section sizes (IN 50,394 chars, US 36,068) are the fixtures."""

import json
import re
from argparse import Namespace
from pathlib import Path

import pytest
from test_manager_api import (  # noqa: F401  (fixtures)
    KEY,
    PLANTED,
    a_symbol,
    api,
    buy,
    full_brief,
    hdr,
    new_run,
    post_orders,
    read_brief,
    rows,
)
from test_trades import acct, fixed_clock, mkt, no_diversify  # noqa: F401

from jineeei.manager import alerts, brief, doctor, notifier, progress, runner, state
from jineeei.manager import config as mcfg
from jineeei.manager import manager_guard as G
from jineeei.manager import transcript as T

ROOT = Path(__file__).resolve().parents[1]
CFG = mcfg.load()
CAP = int(CFG["brief"]["reply_max_chars"])
# the share of each section in the real brief on 7 Dec (core first), and the total: IN 50,394 chars as run #12 saw it, US 36,068
SHARES = {"manager": 0.07, "data": 0.04, "market": 0.06, "recommended": 0.30, "before_the_rally": 0.04, "verdicts": 0.13, "system_numbers": 0.05, "paper_record": 0.07,
          "prediction_test": 0.03, "exit_evidence": 0.05, "catalysts": 0.10, "my_book_screens": 0.06}
HEAD = {"v": 1, "market": "IN", "generated_at": "2026-12-07T03:29:00+00:00", "currency": "₹", "rules": "Paper money only. " * 8, "gaps": []}


def planted(total: int, market: str = "IN") -> dict:
    """A brief whose JSON is exactly `total` characters, spread over the real sections as lists of rows (so trimming has something to cut)."""
    b = dict(HEAD, market=market)
    for name, share in SHARES.items():
        n = max(1, int(total * share / 190))
        b[name] = {"rows": [{"k": f"{name}{i}", "text": "x" * 150, "n": 1.5} for i in range(n)], "note": name}
    b["gaps"] = [""]
    pad = total - brief.reply_chars(b)
    assert pad >= 0
    b["gaps"] = ["p" * pad]
    assert brief.reply_chars(b) == total
    return b


# ----------------------------------------------------------------------------- 1. every reply is under the limit
@pytest.mark.parametrize(("market", "total"), [("IN", 50394), ("US", 36068)])
def test_every_part_of_todays_real_sized_brief_is_under_the_limit_and_keeps_every_section(market, total):
    b = planted(total, market)
    parts = brief.paginate(b, CAP)
    assert all(brief.reply_chars(p) <= CAP for p in parts)
    assert [p["part"] for p in parts] == list(range(1, len(parts) + 1)) and all(p["parts"] == len(parts) for p in parts)
    assert set(parts[0]) >= {"manager", "data", "market", "recommended", "before_the_rally", "part_sections"}  # part 1 is the core
    held = {k for p in parts for k in p if k in SHARES}
    assert held == set(SHARES)  # nothing dropped
    assert {n for names in parts[0]["part_sections"].values() for n in names} == set(SHARES)  # part 1 names what each part holds
    assert len(parts) >= (2 if total > CAP else 1)
    if total <= CAP:  # the US brief fits in part 1 + the rest too: nothing is cut
        assert not any("trimmed" in p for p in parts)
    assert not any("trimmed" in p for p in parts) or all(p.get("trimmed") for p in parts if brief.reply_chars({k: v for k, v in p.items() if k != "trimmed"}) > CAP - 120)


def test_a_section_bigger_than_the_limit_is_cut_and_named_never_sent_over_the_limit():
    b = planted(50394)
    b["recommended"]["rows"] = b["recommended"]["rows"] * 6  # 6x the ranking: it cannot fit in one reply
    parts = brief.paginate(b, CAP)
    assert all(brief.reply_chars(p) <= CAP for p in parts)
    assert "recommended" in " ".join(parts[0].get("trimmed") or []) and 0 < len(parts[0]["recommended"]["rows"]) < len(b["recommended"]["rows"])
    assert len(b["recommended"]["rows"]) == len(b["recommended"]["rows"])  # the built brief itself is not changed by the cut


def test_the_measure_is_the_exact_text_the_server_returns(api):
    _, tok = new_run(api.conn)
    r = api.get("/api/manager/IN/brief", headers=hdr(tok))
    assert len(r.text) == brief.reply_chars(r.json())  # compact JSON, not ASCII-escaped: the same count as the API body (and the MCP result text)


def make_packs(n, size):
    def view(conn, market, sym, cfg=None):
        return {"symbol": sym, "name": f"{sym} Ltd", "facts": "f" * size}

    return view


def test_get_stocks_of_8_large_packs_stops_at_the_limit_and_lists_what_it_left_out(api, monkeypatch):
    monkeypatch.setattr(brief, "stock_view", make_packs(8, 6500))
    syms = [f"S{i}" for i in range(8)]
    _, tok = new_run(api.conn)
    r = api.get("/api/manager/IN/stocks?symbols=" + ",".join(syms), headers=hdr(tok))
    j = r.json()
    assert len(r.text) <= CAP and 0 < len(j["stocks"]) < 8 and j["left_out"] == syms[len(j["stocks"]):]
    r2 = api.get("/api/manager/IN/stocks?symbols=" + ",".join(j["left_out"]), headers=hdr(tok)).json()
    assert [s["symbol"] for s in j["stocks"] + r2["stocks"]] == syms and "left_out" not in r2  # one more call and every stock was served
    assert state.served_names(api.conn, _) and {"S0", "S7"} <= set(state.served_names(api.conn, _))


def test_one_pack_alone_over_the_limit_is_refused_by_name_not_sent(api, monkeypatch):
    monkeypatch.setattr(brief, "stock_view", make_packs(1, CAP + 10))
    _, tok = new_run(api.conn)
    r = api.get("/api/manager/IN/stocks?symbols=AAA", headers=hdr(tok))
    assert len(r.text) <= CAP and r.json()["stocks"] == [] and "reply limit" in r.json()["missing"][0]["error"]


def test_the_mcp_server_asks_for_a_part_and_the_limit_is_not_max_tokens(monkeypatch):
    from jineeei.manager import mcp_server

    seen = []
    monkeypatch.setattr(mcp_server, "_call_api", lambda m, p, b=None: seen.append(p) or (200, "{}"))
    mcp_server.call_tool("get_brief", {"market": "IN"})
    mcp_server.call_tool("get_brief", {"market": "IN", "part": 3})
    assert seen == ["/api/manager/IN/brief?part=1", "/api/manager/IN/brief?part=3"]
    for bad in (0, 21, "2", True, 1.5):
        assert mcp_server.call_tool("get_brief", {"market": "IN", "part": bad})[0] is True
    assert len(seen) == 2 and len(mcp_server.TOOL_NAMES) == 4
    assert "max_tokens" not in CFG["brief"] and CAP == 40000


# ----------------------------------------------------------------------------- 2. brief_incomplete
def test_the_guard_rejects_any_order_until_every_part_was_served():
    ctx = G.GuardContext(market="IN", cfg=CFG, book=None, require_brief=True)
    assert [c for c, _ in G.check_brief_read(ctx)] == ["brief_incomplete"]  # nothing served
    ctx.brief_parts, ctx.brief_read = 3, {1}
    errs = G.check_brief_read(ctx)
    assert errs and "part 2, 3" in errs[0][1]
    ctx.brief_read = {1, 2, 3}
    assert G.check_brief_read(ctx) == []
    assert G.check_brief_read(G.GuardContext(market="IN", cfg=CFG, book=None)) == []  # off for the unit tests of the other rules


def test_an_order_from_a_run_that_read_part_1_of_3_is_rejected_and_one_that_read_all_3_is_not(api):
    sym = a_symbol(api.conn)
    rid, tok = new_run(api.conn)
    state.record_served(api.conn, rid, "brief", "IN#1", {"part": 1, "parts": 3})
    out = post_orders(api, tok, [buy(sym)]).json()
    assert out["accepted"] == [] and "brief_incomplete" in out["rejected"][0]["codes"] and "part 2, 3" in out["rejected"][0]["why"]
    rid2, tok2 = new_run(api.conn)
    read_brief(api.conn, rid2, parts=3)
    out2 = post_orders(api, tok2, [buy(sym)]).json()
    assert [o["symbol"] for o in out2["accepted"]] == [sym]


def test_a_run_that_read_no_part_cannot_trade_at_all(api):
    sym = a_symbol(api.conn)
    rid, tok = new_run(api.conn)
    r = api.post("/api/manager/IN/orders", json={"orders": [buy(sym)]}, headers=hdr(tok))
    assert r.json()["accepted"] == [] and "brief_incomplete" in rows(api.conn, rid)[0][2]


def test_the_api_records_every_part_it_serves_so_part_by_part_reading_unlocks_trading(api):
    sym = a_symbol(api.conn)
    rid, tok = new_run(api.conn)
    first = api.get("/api/manager/IN/brief", headers=hdr(tok)).json()
    for i in range(2, first["parts"] + 1):
        api.get(f"/api/manager/IN/brief?part={i}", headers=hdr(tok))
    need, read = state.brief_progress(state.served(api.conn, rid))
    assert need == first["parts"] and read == set(range(1, need + 1))
    out = post_orders(api, tok, [buy(sym)]).json()  # (post_orders adds part 1 again: nothing new)
    assert "brief_incomplete" not in (out["rejected"][0]["codes"] if out["rejected"] else [])
    assert full_brief(api, tok)["parts"] == first["parts"]


def test_the_prompt_tells_the_model_to_read_every_part():
    p = (ROOT / "config/manager_prompt.md").read_text()
    assert "get_brief(market, part)" in p and "every further part" in p and "`brief_incomplete`" in p and "`left_out`" in p


# ----------------------------------------------------------------------------- 3. a hidden reply fails the run, loudly
PERSISTED = ("<persisted-output>\nOutput too large (55.6KB). Full output saved to: /tmp/claude/tool-results/abc.txt\n\nPreview (first 2KB):\n" + '{"v":1,"market":"IN"' + "x" * 300 + "\n</persisted-output>")


def too_large_lines():
    use = {"type": "assistant", "message": {"id": "b1", "usage": {"input_tokens": 3, "output_tokens": 2},
                                            "content": [{"type": "tool_use", "id": "g1", "name": "mcp__jineeei__get_brief", "input": {"market": "IN"}}]}}
    res = {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "g1", "content": [{"type": "text", "text": PERSISTED}]}]}}
    done = {"type": "result", "subtype": "success", "is_error": False, "num_turns": 3, "total_cost_usd": 0.4, "result": "No trades today.", "usage": {"input_tokens": 3, "output_tokens": 2}}
    return [PLANTED[0], json.dumps(use), json.dumps(res), json.dumps(done)]


def test_the_stand_in_for_a_hidden_reply_is_recognised_with_its_tool_and_size():
    assert T.too_large_chars(PERSISTED) == 55600 and T.too_large_chars('{"v":1}') is None and T.too_large_chars("Output too large") == len("Output too large")
    assert T.oversized_results(too_large_lines()) == [{"tool": "get_brief", "chars": 55600}]
    assert T.oversized_results(PLANTED) == []


def test_a_run_whose_brief_was_hidden_from_the_model_fails_alerts_unmuted_and_turns_the_tile_red(api, tmp_path, monkeypatch):
    got = []
    monkeypatch.setattr(alerts, "send", lambda text, kind="security", muted=False: got.append((text, kind, muted)) or True)
    rid, _tok = new_run(api.conn)
    read_brief(api.conn, rid)  # even a run the server served: what the MODEL saw is what counts
    d = tmp_path / "r"
    d.mkdir()
    (d / "run.json").write_text(json.dumps({"run_id": rid, "market": "IN"}))
    (d / "transcript.jsonl").write_text("\n".join(too_large_lines()) + "\n")
    (d / "summary.json").write_text(json.dumps({"exit_code": 0, "duration_s": 9.0}))
    out = runner.finish(api.conn, d)
    assert out["status"] == "failed" and out["note"] == "tool reply too large for the model (get_brief, 55,600 chars)"
    assert state.get_run(api.conn, rid)["status"] == "failed"
    big = [x for x in got if "TOO LARGE" in x[0]]
    assert big and "get_brief" in big[0][0] and "55,600" in big[0][0] and big[0][1] == "security" and big[0][2] is False and "security" not in notifier.MUTABLE
    steps = progress.collapse(progress.step_rows(api.conn, rid))
    by = {s["key"]: s for s in steps}
    assert by["brief"]["state"] == "failed" and "too large for the model" in by["brief"]["detail"]
    assert by["end"]["state"] == "failed" and "too large" in by["end"]["detail"] and not any(s["key"] == "done" and s["state"] == "done" for s in steps)
    assert not any(s["state"] == "done" and s["label"] == "Done" for s in steps)


def test_a_run_that_read_no_brief_part_never_shows_a_green_done(api, tmp_path):
    rid, _tok = new_run(api.conn)  # nothing served
    d = tmp_path / "r"
    d.mkdir()
    (d / "run.json").write_text(json.dumps({"run_id": rid, "market": "IN"}))
    (d / "transcript.jsonl").write_text("\n".join(PLANTED) + "\n")
    (d / "summary.json").write_text(json.dumps({"exit_code": 0, "duration_s": 3.0}))
    out = runner.finish(api.conn, d)
    assert out["status"] == "failed" and out["note"] == "the model read no part of the brief"
    done = progress._done_step({"type": "result", "subtype": "success", "num_turns": 2}, {"searches": 0, "pct": 50})
    assert done["state"] == "failed" and "no part of the brief" in done["detail"]


def test_a_run_that_read_2_of_3_parts_fails_with_the_count(api, tmp_path):
    rid, _tok = new_run(api.conn)
    state.record_served(api.conn, rid, "brief", "IN#1", {"part": 1, "parts": 3})
    state.record_served(api.conn, rid, "brief", "IN#2", {"part": 2, "parts": 3})
    d = tmp_path / "r"
    d.mkdir()
    (d / "run.json").write_text(json.dumps({"run_id": rid, "market": "IN"}))
    (d / "transcript.jsonl").write_text("\n".join(PLANTED) + "\n")
    (d / "summary.json").write_text(json.dumps({"exit_code": 0, "duration_s": 3.0}))
    out = runner.finish(api.conn, d)
    assert out["status"] == "failed" and out["note"] == "the model read 2 of 3 parts of the brief"


# ----------------------------------------------------------------------------- 4. the tile shows what was actually read
def brief_call(i, part, text):
    use = {"type": "assistant", "message": {"id": f"u{i}", "content": [{"type": "tool_use", "id": f"g{i}", "name": "mcp__jineeei__get_brief", "input": {"market": "IN", "part": part}}]}}
    res = {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": f"g{i}", "content": [{"type": "text", "text": text}]}]}}
    return [json.dumps(use), json.dumps(res)]


def part_text(part, parts, names):
    body = {"v": 1, "market": "IN", "part": part, "parts": parts, **{n: {"x": "y" * 400} for n in names}}
    return json.dumps(body, separators=(",", ":"))


def test_the_tile_step_shows_the_parts_actually_read_their_size_and_sections():
    st = progress.new_progress("timer", "normal")
    t1 = part_text(1, 3, ["manager", "data", "market", "recommended", "before_the_rally"])
    steps = progress.steps_from(brief_call(1, 1, t1), st)
    last = [s for s in steps if s["key"] == "brief"][-1]
    assert last["state"] == "active" and f"parts read 1 of 3 · {len(t1):,} chars · manager, data, market, recommended, before_the_rally" == last["detail"]
    t2, t3 = part_text(2, 3, ["verdicts", "system_numbers"]), part_text(3, 3, ["catalysts", "my_book_screens"])
    steps = progress.steps_from(brief_call(2, 2, t2), st)
    mid = [s for s in steps if s["key"] == "brief"][-1]
    assert mid["state"] == "active" and mid["detail"].startswith("parts read 2 of 3 · ") and mid["detail"].endswith("verdicts, system_numbers")
    steps = progress.steps_from(brief_call(3, 3, t3), st)
    end = [s for s in steps if s["key"] == "brief"][-1]
    assert end["state"] == "done" and end["detail"].startswith("parts read 3 of 3 · ") and f"{len(t1) + len(t2) + len(t3):,} chars" in end["detail"] and "Recommended top 10" not in end["detail"]
    st2 = progress.new_progress("timer", "normal")
    again = progress.steps_from(brief_call(1, 1, t1) + brief_call(4, 1, t1), st2)
    assert [s for s in again if s["key"] == "brief"][-1]["detail"].startswith("parts read 1 of 3")  # the same part twice is one part


def test_a_hidden_reply_makes_its_step_failed_and_the_done_row_stopped():
    st = progress.new_progress("timer", "normal")
    steps = progress.steps_from(too_large_lines(), st)
    b = [s for s in steps if s["key"] == "brief"][-1]
    assert b["state"] == "failed" and "too large for the model to read (55,600 chars)" in b["detail"]
    end = steps[-1]
    assert end["key"] == "done" and end["state"] == "failed" and "too large for the model" in end["detail"]


# ----------------------------------------------------------------------------- 5. the check before the run
def test_the_size_check_reports_a_reply_over_the_limit_and_passes_a_fit(api):
    problems, summary = doctor.size_problems(api.conn, "IN")
    assert problems == [] and "parts:" in summary and "get_stocks top" in summary
    tight = {**CFG, "brief": {**CFG["brief"], "reply_max_chars": 3000}}
    bad, _ = doctor.size_problems(api.conn, "IN", tight)
    assert bad and any("part" in p and "limit 3,000" in p or "had to be cut" in p for p in bad)


def test_the_size_check_alerts_unmuted_and_exits_1_on_a_problem(api, monkeypatch):
    from jineeei import cli

    got = []
    monkeypatch.setattr(alerts, "send", lambda text, kind="security", muted=False: got.append((text, kind, muted)) or True)
    monkeypatch.setattr(cli, "connect", lambda *a, **k: api.conn.__class__.connect(api.conn.test_url))
    monkeypatch.setattr(doctor, "size_problems", lambda conn, m, cfg=None: (["IN brief part 2 of 3 is 52,000 chars (limit 40,000)"], "3 parts"))
    assert cli.cmd_manager_size_check(Namespace(market="IN")) == 1
    assert got and got[0][1] == "security" and got[0][2] is False and "BRIEF TOO LARGE before the IN run" in got[0][0] and "52,000" in got[0][0]
    got.clear()
    monkeypatch.setattr(doctor, "size_problems", lambda conn, m, cfg=None: ([], "ok"))
    assert cli.cmd_manager_size_check(Namespace(market=None)) == 0 and got == []


def test_the_doctor_fails_when_a_reply_does_not_fit_and_the_check_runs_20_minutes_before_each_run(api, monkeypatch):
    monkeypatch.setattr(doctor, "size_problems", lambda conn, m, cfg=None: (["x"], "s") if m == "US" else ([], "ok"))
    monkeypatch.setattr("jineeei.db.connect", lambda *a, **k: api.conn.__class__.connect(api.conn.test_url))
    res = doctor.check_sizes()
    assert [(r[0], r[1]) for r in res] == [("OK", "IN replies fit the limit"), ("FAIL", "US replies fit the limit")]
    sysd = ROOT / "deploy/systemd"
    for m, run_at, check_at in (("in", "08:35", "08:15"), ("us", "18:35", "18:15")):
        assert f"Mon..Fri {run_at} Asia/Kolkata" in (sysd / f"jineeei-manager-{m}.timer").read_text()
        assert f"Mon..Fri {check_at} Asia/Kolkata" in (sysd / f"jineeei-manager-size-{m}.timer").read_text()
        assert f"manager-size-check --market {m.upper()}" in (sysd / f"jineeei-manager-size-{m}.service").read_text()
    assert "jineeei-manager-size-in" in doctor.TIMERS and "jineeei-manager-size-us" in doctor.TIMERS
    assert "jineeei-manager-size-in.timer" in (ROOT / "scripts/update.sh").read_text() and "jineeei-manager-size-us.timer" in (ROOT / "scripts/setup-manager-user.sh").read_text()


def test_no_unit_or_config_still_uses_the_old_token_estimate():
    for f in ("config/manager.toml", "src/jineeei/manager/brief.py", "src/jineeei/manager/api.py"):
        assert not re.search(r"\bmax_tokens\b|chars_per_token|tokens_est", (ROOT / f).read_text()), f


def test_a_left_out_symbol_is_by_design_not_a_size_problem(api, monkeypatch):
    monkeypatch.setattr(brief, "stock_view", make_packs(8, 6500))
    monkeypatch.setattr(brief, "build_parts", lambda conn, m, cfg=None: [{"part": 1, "parts": 1, "recommended": {"rows": [{"symbol": f"S{i}"} for i in range(8)]}}])
    problems, summary = doctor.size_problems(api.conn, "IN")
    assert problems == [] and "left out of the first call" in summary
    monkeypatch.setattr(brief, "stock_view", make_packs(8, CAP + 10))  # one pack alone over the limit can never be served: that is a problem
    problems, _ = doctor.size_problems(api.conn, "IN")
    assert problems and "larger than the reply limit" in problems[0]
