# ruff: noqa: F811
"""Round 3, part C: the manager must understand the system. The prompt explains every brief field (and only real ones), the research facts are present or
say "not run", get_stock carries the results-inside-the-hold flag and the buy zone, the brief fits its budget and says what was cut, the guard's
`not_checked` / `not_searched`, get_stocks, thinking never stored or shown, the tool list. Claude Code never runs here."""

import datetime as dt
import json
import re
from pathlib import Path

import pandas as pd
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
    researched,
    rows,
    upload,
)
from test_trades import acct, fixed_clock, loose_sizing, mkt, no_diversify  # noqa: F401

from jineeei.manager import brief, brief_fields, doctor, mcp_server, progress, runner, state
from jineeei.manager import config as mcfg
from jineeei.manager import transcript as T
from jineeei.research import catalyst, events

ROOT = Path(__file__).resolve().parents[1]
PROMPT = (ROOT / "config/manager_prompt.md").read_text()
CFG = mcfg.load()


def how_section() -> str:
    m = re.search(r"## How this system works\n(.*?)(?=\n## )", PROMPT, re.DOTALL)
    assert m, "config/manager_prompt.md has no '## How this system works' section"
    return m.group(1)


def explained() -> set[str]:
    return set(re.findall(r"`([^`\s]+)`", how_section()))


# ----------------------------------------------------------------------------- the prompt and the brief agree
def test_the_prompt_explains_every_field_the_brief_can_carry():
    missing = sorted(brief_fields.all_names() - explained())
    assert not missing, f"fields the brief uses that 'How this system works' does not explain: {missing}"


def test_every_name_the_prompt_explains_is_a_real_field():
    extra = {"get_stock", "get_stocks", "get_brief", "thesis", "max_hold_days"}  # tools and plan fields named on the way
    unknown = sorted(explained() - brief_fields.all_names() - extra)
    assert not unknown, f"explained in the prompt but not in the brief: {unknown}"


def test_every_registered_field_is_written_by_a_builder_in_the_code():
    src = "\n".join((ROOT / "src/jineeei" / p).read_text() for p in ("manager/brief.py", "manager/research_facts.py", "manager/evidence.py", "manager/state.py", "manager/api.py",
                                                                         "research/pool_eval.py", "research/observe_champion.py", "research/stock_brief.py", "research/range_finder.py"))
    missing = sorted(n for n in brief_fields.all_names() if not re.search(rf"""["']{re.escape(n)}["']|\b{re.escape(n)}\s*=|["']{re.escape(n)}\b""", src))
    assert not missing, f"registered in brief_fields but no builder writes it: {missing}"


def test_the_live_brief_and_stock_pack_carry_no_unregistered_field(api):
    _, tok = new_run(api.conn)
    b = full_brief(api, tok)
    names = brief_fields.all_names()
    bad = []
    for k, v in b.items():
        if k not in names:
            bad.append(k)
        if isinstance(v, dict) and k not in ("my_book_screens", "part_sections"):
            bad += [f"{k}.{x}" for x in v if x not in names]
    s = api.get(f"/api/manager/IN/stock/{a_symbol(api.conn)}", headers=hdr(tok)).json()
    bad += [f"stock.{x}" for x in s if x not in names]
    assert not bad, bad


def test_the_prompt_work_rules_match_the_config():
    assert "3 to 6 searches" not in PROMPT
    n = int(CFG["run"]["max_searches"])
    assert n == 15 and f"At most {n} searches" in PROMPT
    assert CFG["run"]["max_turns"] == 50
    for needle in ("not_checked", "not_searched", "get_stocks", "trading sessions", "at least 8", "comparison", "inside_hold", "exp.mean", "in_buy_zone", "No trades"):
        assert needle in PROMPT, needle
    assert PROMPT.count("## How this system works") == 1 and PROMPT.index("## How this system works") < PROMPT.index("## How to decide")
    assert "{" not in how_section().replace("{market}", "")  # static text: nothing is filled in per run, so it stays the same cached prefix


def test_the_prompt_text_is_identical_between_runs(api, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_trading_day", lambda *a: True)
    monkeypatch.setattr(brief, "data_section", lambda *a, **k: {"blocked": None})
    a = runner.prepare(api.conn, "IN", tmp_path / "a", CFG, trigger="timer")
    b = runner.prepare(api.conn, "IN", tmp_path / "b", CFG, trigger="timer")
    pa, pb = (tmp_path / "a" / "prompt.md").read_text(), (tmp_path / "b" / "prompt.md").read_text()
    assert a["run_id"] != b["run_id"] and pa == pb and "## How this system works" in pa


# ----------------------------------------------------------------------------- the research facts: present or "not run"
def test_research_sections_are_present_or_say_not_run(api):
    _, tok = new_run(api.conn)
    b = full_brief(api, tok)
    for k in ("before_the_rally", "prediction_test"):
        assert b[k].get("status") == "not run" and b[k].get("why"), k
    assert b["paper_record"]["detail"]["status"] == "not run"
    assert {s["study"] for s in b["verdicts"]["other_studies"]} == {"range_finder", "half_pullback", "low_break"}
    assert all(s["status"] == "not run" for s in b["verdicts"]["other_studies"])
    assert "system_numbers" in b and "ranking_track_record" in b["system_numbers"]
    assert not b["gaps"]


def test_the_prediction_test_and_the_rally_picks_are_carried_when_stored(api, monkeypatch):
    from jineeei.research import mover_model
    from jineeei.web import services

    t = {"horizon": 20, "summary": {"from": dt.date(2025, 1, 1), "to": dt.date(2026, 9, 1), "hit_rate": 0.54, "hit_band": [0.47, 0.53], "rank_ic": 0.031, "ic_band": [-0.02, 0.02],
                                    "verdict": "beats luck"},
         "components": [{"key": "momentum", "label": "Momentum", "t": 3.8, "ic": 0.05, "positive_days": 0.6}, {"key": "low_vol", "label": "Low volatility", "t": -2.4, "ic": -0.049, "positive_days": 0.4},
                        {"key": "noise", "label": "Noise", "t": 0.3, "ic": 0.001, "positive_days": 0.5}, {"key": "total", "label": "Total", "t": 2.0, "ic": 0.02, "positive_days": 0.5}],
         "run": {"created": dt.datetime(2026, 12, 1, 10, 0)}}
    monkeypatch.setattr(services, "prediction_test", lambda conn, m, horizon=20: t)
    run = {"as_of": dt.date(2026, 12, 4), "created_at": "2026-12-05T10:00:00", "status": "ok", "gate": {"passed": False, "checks": [{"name": "beats random", "ok": False}], "reason": "inside the band"},
           "walk": {"best": "m1", "held_out_from": "2026-06-01", "base_hit": 0.2, "models": {"m1": {"hold": {"weeks": 20, "verdict": "no", "hit_rate": 0.22, "net_mean": 0.001}}},
                    "baselines": {"random": {"hold": {"weeks": 20, "verdict": "n/a", "hit_rate": 0.2, "net_mean": 0.0}}}},
         "picks": [{"symbol": "AAA", "p": 0.31, "days_to_event": 4}, {"symbol": "BBB", "p": 0.25, "days_to_event": None}]}
    monkeypatch.setattr(mover_model, "latest_run", lambda conn, m, r: run)
    _, tok = new_run(api.conn)
    b = full_brief(api, tok)
    pt, rally = b["prediction_test"], b["before_the_rally"]
    assert [f["factor"] for f in pt["factors_that_help"]] == ["Momentum"] and [f["factor"] for f in pt["factors_that_hurt"]] == ["Low volatility"]
    assert pt["hit_band"] == [0.47, 0.53] and pt["window"] == ["2025-01-01", "2026-09-01"] and pt["run_date"] == "2026-12-01"
    assert rally["gate"]["passed"] is False and rally["gate"]["failed_checks"] == ["beats random"] and rally["top"][0] == {"symbol": "AAA", "chance_pct": 31.0, "days_to_event": 4.0}
    assert rally["held_out_random"]["hit_rate"] == 0.2


def test_get_stock_carries_results_inside_the_hold_and_the_buy_zone(api, monkeypatch):
    sym = a_symbol(api.conn)
    _, tok = new_run(api.conn)
    base = api.get(f"/api/manager/IN/stock/{sym}", headers=hdr(tok)).json()
    day = dt.date.fromisoformat(base["as_of"])
    assert base["next_results"]["status"] == "no results date stored" and base["next_results"]["inside_hold"] == "unknown" and base["buy_zone"]["status"].startswith("no range-finder run")
    ev = pd.DataFrame([{"symbol": sym, "event_date": pd.Timestamp(day + dt.timedelta(days=14)), "kind": "results", "source": catalyst.SOURCE["IN"]}])
    monkeypatch.setattr(events, "load_events", lambda *a, **k: ev)
    for ahead, inside in ((12, True), (28, False)):
        monkeypatch.setattr(catalyst, "sessions_ahead", lambda conn, m, a, r, k=ahead: (k, None))
        nr = api.get(f"/api/manager/IN/stock/{sym}", headers=hdr(tok)).json()["next_results"]
        assert nr["confirmed"] is True and nr["sessions_ahead"] == ahead and nr["hold_sessions"] == 20 and nr["inside_hold"] is inside
    two = pd.concat([ev, ev.assign(event_date=ev["event_date"] + pd.Timedelta(days=3))], ignore_index=True)  # two dates from the notice: not confirmed
    monkeypatch.setattr(events, "load_events", lambda *a, **k: two)
    nr = api.get(f"/api/manager/IN/stock/{sym}", headers=hdr(tok)).json()["next_results"]
    assert nr["confirmed"] is False and nr["inside_hold"] == "unknown" and "not confirmed" in nr["note"]
    api.conn.execute("INSERT INTO range_runs (kind, market, as_of, result) VALUES ('live', 'IN', %s, %s::jsonb)", (day, json.dumps({"rows": [{"symbol": sym, "floor": 100.0, "ceiling": 140.0, "price": 104.0, "window": 60}]})))
    api.conn.commit()
    z = api.get(f"/api/manager/IN/stock/{sym}", headers=hdr(tok)).json()["buy_zone"]
    assert z["floor"] == 100.0 and z["ceiling"] == 140.0 and z["price"] == 104.0 and z["in_buy_zone"] is True and z["buy_up_to"] > 100.0 and z["sell_from"] < 140.0
    assert "setups" in api.get(f"/api/manager/IN/stock/{sym}", headers=hdr(tok)).json()


# ----------------------------------------------------------------------------- the brief's budget: pages, each under [brief] reply_max_chars
def test_the_brief_is_paged_under_the_reply_limit_and_records_what_was_cut(api, monkeypatch):
    big = [{"key": f"k{i}", "name": f"World {i}", "date": "2026-12-04", "close": 100.0 + i, "chg_1d": 0.01, "chg_5d": 0.02, "unit": "fraction"} for i in range(400)]
    monkeypatch.setattr(brief, "SECTIONS", [(n, (lambda conn, m, c, f=f: {**f(conn, m, c), "world": big}) if n == "market" else f) for n, f in brief.SECTIONS])
    cfg = {**CFG, "brief": {**CFG["brief"], "reply_max_chars": 9000}}
    parts = brief.build_parts(api.conn, "IN", cfg)
    assert all(brief.reply_chars(p) <= 9000 for p in parts)
    assert "world" in parts[0]["trimmed"] and 1 <= len(parts[0]["market"]["world"]) < 400  # the one list that does not fit is shortened and named
    roomy = brief.build_parts(api.conn, "IN", {**CFG, "brief": {**CFG["brief"], "reply_max_chars": 400000}})
    assert len(roomy) == 2 and not any("trimmed" in p for p in roomy) and len(roomy[0]["market"]["world"]) == 400 and roomy[0]["parts"] == 2  # part 1 is always the core; the rest follow
    assert {"trimmed", "part", "parts", "part_sections"} <= set(brief_fields.COMMON)


def test_the_real_brief_is_inside_the_reply_limit_in_every_part(api):
    _, tok = new_run(api.conn)
    cap = int(CFG["brief"]["reply_max_chars"])
    assert cap == 40000 and "max_tokens" not in CFG["brief"]
    r1 = api.get("/api/manager/IN/brief", headers=hdr(tok))
    first = r1.json()
    assert len(r1.content) <= cap and first["part"] == 1 and first["parts"] >= 1 and set(first["part_sections"]) == {str(i) for i in range(1, first["parts"] + 1)}
    assert {"manager", "data", "market", "recommended", "before_the_rally"} <= set(first)
    for i in range(2, first["parts"] + 1):
        assert len(api.get(f"/api/manager/IN/brief?part={i}", headers=hdr(tok)).content) <= cap
    assert api.get(f"/api/manager/IN/brief?part={first['parts'] + 1}", headers=hdr(tok)).status_code == 400
    assert api.get("/api/manager/IN/brief?part=0", headers=hdr(tok)).status_code == 400


# ----------------------------------------------------------------------------- the guard: looked at, and searched
def lines_for(*queries):
    out = [PLANTED[0]]
    for i, q in enumerate(queries):
        out.append(json.dumps({"type": "assistant", "message": {"id": f"s{i}", "usage": {"input_tokens": 1, "output_tokens": 1},
                                                                 "content": [{"type": "tool_use", "id": f"w{i}", "name": "WebSearch", "input": {"query": q}}]}}))
    return out


def codes(api, rid):
    return [(r[0], r[1], r[2]) for r in rows(api.conn, rid)]


def test_a_buy_of_a_stock_that_was_not_looked_at_is_not_checked(api):
    sym = a_symbol(api.conn)
    rid, tok = new_run(api.conn)
    upload(api, rid, tok, lines_for(f"{sym} promoter pledge debt", f"{sym} guidance risk SEBI"))
    out = post_orders(api, tok, [buy(sym)], research=False).json()
    assert out["accepted"] == [] and "not_checked" in out["rejected"][0]["codes"]


def test_a_buy_without_two_real_company_searches_is_not_searched_and_month_year_does_not_count(api):
    sym = a_symbol(api.conn)
    for qs in ([], [f"{sym} Testco news December 2026", f"{sym} Testco latest"], [f"{sym} Testco promoter pledge debt"], ["promoter pledge debt SEBI order", "market outlook risk"]):
        rid, tok = new_run(api.conn)
        state.record_served(api.conn, rid, "stock", sym, {"name": f"{sym} Testco Ltd"})
        upload(api, rid, tok, lines_for(*qs))
        out = post_orders(api, tok, [buy(sym)], research=False).json()
        assert out["accepted"] == [] and out["rejected"][0]["codes"] == ["not_searched"], (qs, out)
    rid, tok = new_run(api.conn)
    state.record_served(api.conn, rid, "stock", sym, {"name": f"{sym} Testco Ltd"})
    upload(api, rid, tok, lines_for(f"{sym} Testco promoter pledge debt", f"{sym} Testco guidance results risk"))
    out = post_orders(api, tok, [buy(sym)], research=False).json()
    assert [o["symbol"] for o in out["accepted"]] == [sym], out


def test_one_get_stocks_call_counts_as_a_get_stock_for_each_returned_symbol(api):
    uni = sorted(state.universe_symbols(api.conn, "IN") or [])[:3]
    assert len(uni) == 3
    rid, tok = new_run(api.conn)
    r = api.get(f"/api/manager/IN/stocks?symbols={','.join(uni)},NOSUCHSTOCK", headers=hdr(tok))
    assert r.status_code == 200
    body = r.json()
    assert [s["symbol"] for s in body["stocks"]] == uni and [m["symbol"] for m in body["missing"]] == ["NOSUCHSTOCK"]
    served = {k for kind, k, _b in state.served(api.conn, rid) if kind == "stock"}
    assert served == set(uni)
    upload(api, rid, tok, lines_for(f"{uni[0]} Testco promoter pledge debt", f"{uni[0]} Testco guidance results risk"))
    state.record_served(api.conn, rid, "stock", uni[0], {"name": f"{uni[0]} Testco Ltd"})
    out = post_orders(api, tok, [buy(uni[0])], research=False).json()
    assert [o["symbol"] for o in out["accepted"]] == [uni[0]], out
    assert api.get("/api/manager/IN/stocks?symbols=" + ",".join(f"S{i}" for i in range(9)), headers=hdr(tok)).status_code == 400
    assert api.get("/api/manager/IN/stocks?symbols=../../x", headers=hdr(tok)).status_code == 400
    assert api.get(f"/api/manager/IN/stocks?symbols={uni[0]}").status_code in (200, 401)


# ----------------------------------------------------------------------------- thinking: never stored, shown or sent
SECRET = "SECRET-THOUGHT: buy the stock before the owner notices"


def thinking_line():
    return json.dumps({"type": "assistant", "message": {"id": "th", "usage": {"input_tokens": 3, "output_tokens": 50},
                                                        "content": [{"type": "thinking", "thinking": SECRET, "signature": "sig-abc"},
                                                                    {"type": "text", "text": "Checking five stocks."}]}})


def test_thinking_text_never_reaches_the_transcript_the_steps_the_page_or_telegram(api, tmp_path):
    rid, tok = new_run(api.conn)
    assert upload(api, rid, tok, [PLANTED[0], thinking_line()] + PLANTED[1:]).status_code == 200
    run = state.get_run(api.conn, rid)
    stored = api.conn.execute("SELECT transcript FROM manager_runs WHERE id = %s", (rid,)).fetchone()[0]
    assert SECRET not in stored and "sig-abc" not in stored and "[thinking omitted," in stored
    steps = api.conn.execute("SELECT * FROM manager_run_steps WHERE run_id = %s", (rid,)).fetchall()
    assert SECRET not in json.dumps(steps, default=str)
    from jineeei.manager import panel

    assert SECRET not in json.dumps(panel.transcript_lines(stored), default=str)
    assert SECRET not in json.dumps(panel.runs(api.conn, "IN", 5), default=str)
    d = tmp_path / "r"
    d.mkdir()
    (d / "run.json").write_text(json.dumps({"run_id": rid, "market": "IN"}))
    (d / "transcript.jsonl").write_text(thinking_line() + "\n")  # an old-style raw file: finish still strips it
    (d / "summary.json").write_text(json.dumps({"exit_code": 0}))
    runner.finish(api.conn, d)
    assert SECRET not in api.conn.execute("SELECT transcript FROM manager_runs WHERE id = %s", (rid,)).fetchone()[0]
    assert not any(SECRET in s for s in api.sent) and run


def test_the_runner_strips_thinking_before_the_file_and_the_upload(tmp_path):
    from jineeei.manager import exec_claude

    assert "strip_thinking" in (ROOT / "src/jineeei/manager/exec_claude.py").read_text() and exec_claude
    out = T.strip_thinking(thinking_line())
    assert SECRET not in out and "sig-abc" not in out and json.loads(out)["message"]["content"][1]["text"] == "Checking five stocks."
    assert T.strip_thinking('{"type":"result"}') == '{"type":"result"}'


def test_the_thinking_budget_reaches_the_environment_and_the_token_never_does(api, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_trading_day", lambda *a: True)
    monkeypatch.setattr(brief, "data_section", lambda *a, **k: {"blocked": None})
    env = runner.build_env(CFG, "/home/jmanager")
    assert env["MAX_THINKING_TOKENS"] == "16000"
    assert "MAX_THINKING_TOKENS" not in runner.build_env({**CFG, "run": {**CFG["run"], "thinking_tokens": 0}}, "/home/jmanager")
    assert runner.build_env({**CFG, "run": {**CFG["run"], "thinking_tokens": 8000}}, "/home/jmanager")["MAX_THINKING_TOKENS"] == "8000"
    out = runner.prepare(api.conn, "IN", tmp_path / "p", CFG, trigger="timer")
    spec = json.loads((tmp_path / "p" / "run.json").read_text())
    tok = spec["token"]
    assert tok and not any(tok in str(v) for v in env.values()) and not any(tok in str(v) for v in spec.get("env", {}).values())
    assert api.conn.execute("SELECT thinking_budget FROM manager_runs WHERE id = %s", (out["run_id"],)).fetchone()[0] == 16000
    from jineeei.manager import panel

    row = next(r for r in panel.runs(api.conn, "IN", 3) if r["id"] == out["run_id"])
    assert row["thinking"] == 16000


# ----------------------------------------------------------------------------- the run diary and the steps
def test_the_run_diary_counts_stocks_checked_and_searches_per_buy(api):
    sym = a_symbol(api.conn)
    rid, tok = new_run(api.conn)
    uni = sorted(state.universe_symbols(api.conn, "IN") or [])[:8]
    assert api.get(f"/api/manager/IN/stocks?symbols={','.join(uni)}", headers=hdr(tok)).status_code == 200
    upload(api, rid, tok, lines_for(f"{sym} Testco promoter pledge debt", f"{sym} Testco guidance results risk", "Nifty outlook"))
    state.record_served(api.conn, rid, "stock", sym, {"name": f"{sym} Testco Ltd"})
    assert post_orders(api, tok, [buy(sym)], research=False).status_code == 200
    from jineeei.manager import panel

    r = next(x for x in panel.runs(api.conn, "IN", 5) if x["id"] == rid)
    assert r["checked"] >= 8 and r["buys"] == 1 and r["searches_per_buy"] == 3.0
    js = (ROOT / "src/jineeei/web/static/app.js").read_text()
    for h in ("Stocks checked", "Searches per buy", "Thinking on"):
        assert h in js


def test_the_progress_steps_say_how_many_stocks_were_checked():
    st = progress.new_progress("manual", "normal")
    steps = progress.steps_from([json.dumps({"type": "assistant", "message": {"id": "a", "content": [
        {"type": "tool_use", "id": "g1", "name": "mcp__jineeei__get_stocks", "input": {"market": "IN", "symbols": ["A", "B", "C", "D"]}}]}})], st)
    assert any("4 stocks" in (s.get("text") or s.get("title") or json.dumps(s)) for s in steps), steps


# ----------------------------------------------------------------------------- the tool list
def test_get_stocks_is_in_the_mcp_tools_the_allowlist_and_the_doctor_check():
    assert "get_stocks" in mcp_server.TOOL_NAMES and "mcp__jineeei__get_stocks" in runner.ALLOWED
    res = doctor.check_mcp()
    assert res[0][0] == "OK" and "get_stocks" in res[0][2]
    ok, _ = mcp_server.call_tool("get_stocks", {"market": "IN", "symbols": "x"})
    assert ok
    seen = []
    orig = mcp_server._call_api
    mcp_server._call_api = lambda method, path, body=None: seen.append((method, path)) or (200, "{}")
    try:
        assert mcp_server.call_tool("get_stocks", {"market": "in", "symbols": ["infy", "tcs"]}) == (False, "{}")
        err, _ = mcp_server.call_tool("get_stocks", {"market": "IN", "symbols": [f"S{i}" for i in range(9)]})
        assert err and seen == [("GET", "/api/manager/IN/stocks?symbols=INFY,TCS")]
    finally:
        mcp_server._call_api = orig
    sh = (ROOT / "scripts/setup-manager-user.sh").read_text()
    assert "get_stocks" in sh and "tools/list" in sh and "mcp_server.py" in sh and "transcript.py" in sh


def test_the_new_config_keys_are_what_the_task_asks():
    r = CFG["run"]
    assert r["max_turns"] == 50 and r["max_searches"] == 15 and r["thinking_tokens"] == 16000 and r["runtime_max_seconds"] == 1800
    assert CFG["checks"]["require_checked"] is True and CFG["checks"]["min_searches_per_buy"] == 2
