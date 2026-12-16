"""Reads Claude Code's `--output-format stream-json --verbose` lines. Stdlib only (the same file runs as `jmanager` and on the web server).

What it extracts, incrementally (`ingest` takes the state so far and new lines, so the server can add a batch at a time):
  * the web searches the model really made (WebSearch tool_use inputs) and every URL in what WebSearch returned: the set a cited
    source must come from (a URL the model typed itself, or found in a news item, is NOT in it);
  * denied tool attempts: a tool the run was not given, a permission denial, an error that says a tool was not allowed;
  * turns, token usage, the cost Claude Code reports, the duration, and whether the output says a usage limit was hit.
The format is Claude Code's, not ours: every field is read defensively and anything unknown is ignored, never fatal."""

from __future__ import annotations

import json
import re

ALLOWED_TOOLS = ("mcp__jineeei__get_brief", "mcp__jineeei__get_stock", "mcp__jineeei__get_stocks", "mcp__jineeei__submit_paper_orders", "WebSearch", "ToolSearch")
URL = re.compile(r"https?://[^\s\"'<>\\\]\)\}\[\{,|]+")
# Claude Code's own limit message, which is the WHOLE text of an error result ("Claude AI usage limit reached|1733500000", "5-hour limit reached ∙ resets 3pm",
# "You've hit your limit ∙ resets ..."): anchored at the start and short. Words like "limits" inside the model's own prose never match.
LIMIT = re.compile(r"^\W{0,3}(?:claude(?: ai)? usage limit reached|(?:5-hour|five-hour|weekly|session|usage|opus weekly|sonnet weekly) limit reached|you(?:'|\u2019)ve (?:hit|reached) your (?:[\w-]+ ){0,2}limit|"
                   r"you(?:'|\u2019)ve exceeded your (?:[\w-]+ ){0,2}limit|api error: 429|rate_limit_error)", re.IGNORECASE)
LIMIT_MAX = 300
DENIED = re.compile(r"permission|not allowed|denied|disallowed|not available|no such tool|unknown tool", re.IGNORECASE)
QUERY_CAP = 300


def is_limit(text) -> bool:
    """True only for Claude Code's real limit message: short, and starting with one of its fixed phrases. Never used on the model's own text."""
    t = (text or "").strip() if isinstance(text, str) else ""
    return 0 < len(t) <= LIMIT_MAX and bool(LIMIT.match(t))


def strip_thinking(line: str) -> str:
    """A stream-json line without the model's thinking text: a `thinking` block keeps its type and a length but no text and no signature. The thinking is
    never stored, never shown on the page, in a step or in Telegram (only a fixed marker stays)."""
    if '"thinking"' not in line and '"redacted_thinking"' not in line:
        return line
    try:
        ev = json.loads(line)
    except ValueError:
        return line
    msg = ev.get("message") if isinstance(ev, dict) and isinstance(ev.get("message"), dict) else None
    blocks = msg.get("content") if msg and isinstance(msg.get("content"), list) else None
    if not blocks:
        return line
    changed = False
    for b in blocks:
        if isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking"):
            n = len(str(b.get("thinking") or b.get("data") or ""))
            b.clear()
            b.update({"type": "thinking", "thinking": f"[thinking omitted, {n} characters]"})
            changed = True
    return json.dumps(ev) if changed else line


def final_text(lines) -> str:
    """The model's final text from transcript lines: the result event's text, else the last assistant text block."""
    res, last = "", ""
    for raw in lines:
        try:
            ev = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        if ev.get("type") == "result" and isinstance(ev.get("result"), str):
            res = ev["result"]
        elif ev.get("type") == "assistant" and isinstance(ev.get("message"), dict):
            for b in ev["message"].get("content") or []:
                if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str) and b["text"].strip():
                    last = b["text"]
    return (res or last).strip()


def new_state() -> dict:
    return {"search_ids": [], "queries": [], "checked": [], "urls": [], "denied": [], "turns": 0, "msg_usage": {}, "tool_calls": {}, "limit_hit": False,
            "result": None, "init": None, "lines": 0, "bad_lines": 0}  # fmt: skip


def _text(content) -> str:
    """All the text inside a tool_result's content (a string, or a list of blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(_text(c.get("text") if isinstance(c, dict) and "text" in c else c) for c in content)
    if isinstance(content, dict):
        return _text(content.get("text") or content.get("content") or "")
    return "" if content is None else str(content)


TOO_LARGE = ("<persisted-output>", "Output too large")


def too_large_chars(text: str) -> int | None:
    """When `text` is Claude Code's "output too large, saved to a file" stand-in for a tool result: the size of the reply it replaced (read from its
    "(55.6KB)"; the stand-in's own length when it names none). None for any other text."""
    if not any(m in (text or "") for m in TOO_LARGE):
        return None
    m = re.search(r"\(\s*([\d.,]+)\s*(KB|MB|B)\s*\)", text)
    if m:
        try:
            return int(float(m.group(1).replace(",", "")) * {"B": 1, "KB": 1000, "MB": 1_000_000}[m.group(2)])
        except ValueError:
            pass
    return len(text)


def oversized_results(lines) -> list[dict]:
    """[{tool, chars}] for every tool result in the stream-json `lines` that Claude Code replaced with a file pointer because it was too large for the model
    (the model has no file tool, so it never saw the rest: run #12)."""
    names: dict[str, str] = {}
    out: list[dict] = []
    for raw in lines or []:
        try:
            ev = json.loads(raw)
        except (ValueError, TypeError):
            continue
        msg = ev.get("message") if isinstance(ev, dict) and isinstance(ev.get("message"), dict) else {}
        blocks = msg.get("content") if isinstance(msg.get("content"), list) else []
        for b in blocks:
            if not isinstance(b, dict):
                continue
            if b.get("type") in ("tool_use", "server_tool_use"):
                names[str(b.get("id") or "")] = str(b.get("name") or "")
            elif b.get("type") == "tool_result":
                n = too_large_chars(_text(b.get("content")))
                if n is not None:
                    tool = names.get(str(b.get("tool_use_id") or ""), "a tool")
                    out.append({"tool": tool.split("__")[-1][:40] or "a tool", "chars": n})
    return out


def _urls_in(content) -> list[str]:
    out: list[str] = []
    if isinstance(content, dict):
        u = content.get("url")
        if isinstance(u, str):
            out.append(u)
        for v in content.values():
            if isinstance(v, (list, dict)):
                out += _urls_in(v)
    elif isinstance(content, list):
        for c in content:
            out += _urls_in(c)
    out += [u.rstrip(".;:!?") for u in URL.findall(_text(content))]
    return out


def _add(lst: list, items) -> None:
    for x in items:
        if x not in lst:
            lst.append(x)


def _deny(state: dict, tool: str, why: str, key: str) -> None:
    if not any(d.get("key") == key for d in state["denied"]):
        state["denied"].append({"tool": tool[:80], "why": why[:200], "key": key})


def ingest(state: dict, lines) -> dict:
    """Adds the lines to `state` (a dict from new_state(), mutated and returned)."""
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        state["lines"] += 1
        try:
            ev = json.loads(raw)
        except ValueError:
            state["bad_lines"] += 1
            continue
        if not isinstance(ev, dict):
            continue
        kind = ev.get("type")
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
        if kind == "system" and ev.get("subtype") == "init":
            state["init"] = {"tools": ev.get("tools"), "mcp_servers": ev.get("mcp_servers"), "model": ev.get("model")}
        elif kind == "assistant":
            if msg.get("id") and isinstance(msg.get("usage"), dict):
                state["msg_usage"][msg["id"]] = msg["usage"]
            blocks = msg.get("content") if isinstance(msg.get("content"), list) else []
            state["turns"] += 1  # assistant events; `turns()` prefers the result's own count, then distinct message ids
            for b in blocks:
                if not isinstance(b, dict):
                    continue
                if b.get("type") in ("tool_use", "server_tool_use"):
                    name = str(b.get("name") or "")
                    state["tool_calls"][name] = state["tool_calls"].get(name, 0) + 1
                    if name == "WebSearch" or (b.get("type") == "server_tool_use" and name == "web_search"):
                        if b.get("id"):
                            _add(state["search_ids"], [b["id"]])
                        q = (b.get("input") or {}).get("query") if isinstance(b.get("input"), dict) else None
                        if isinstance(q, str):
                            state["queries"].append(q[:QUERY_CAP])
                    elif name.endswith(("__get_stock", "__get_stocks")) and isinstance(b.get("input"), dict):
                        inp = b["input"]
                        syms = [inp.get("symbol")] if name.endswith("__get_stock") else (inp.get("symbols") if isinstance(inp.get("symbols"), list) else [])
                        _add(state.setdefault("checked", []), [s.strip().upper()[:20] for s in syms if isinstance(s, str) and s.strip()])
                    elif name not in ALLOWED_TOOLS:
                        _deny(state, name, "a tool this run was not given", str(b.get("id") or name))
                elif b.get("type") == "web_search_tool_result":
                    _add(state["urls"], _urls_in(b.get("content")))
        elif kind == "user":
            blocks = msg.get("content") if isinstance(msg.get("content"), list) else []
            for b in blocks:
                if not isinstance(b, dict) or b.get("type") != "tool_result":
                    continue
                tid = b.get("tool_use_id")
                if tid in state["search_ids"]:
                    _add(state["urls"], _urls_in(b.get("content")))
                if b.get("is_error") and DENIED.search(_text(b.get("content"))[:400]):
                    _deny(state, "tool_result", _text(b.get("content"))[:200], f"res:{tid}")
        elif kind == "result":
            state["result"] = {k: ev.get(k) for k in ("subtype", "is_error", "duration_ms", "num_turns", "total_cost_usd", "usage", "session_id")}
            res = ev.get("result") if isinstance(ev.get("result"), str) else ""
            state["result"]["text"] = res[:400]
            state["result"]["full_text"] = res[:2000]
            if (ev.get("is_error") or str(ev.get("subtype", "")).startswith("error")) and is_limit(res):
                state["limit_hit"] = True
            for d in ev.get("permission_denials") or []:
                if isinstance(d, dict):
                    _deny(state, str(d.get("tool_name") or "?"), "permission denied", str(d.get("tool_use_id") or d.get("tool_name")))
        elif kind == "error" and (is_limit(_text(ev.get("error") or ev.get("message") or ev.get("text"))) or is_limit(ev.get("error") if isinstance(ev.get("error"), str) else "")):
            state["limit_hit"] = True
        elif kind == "rate_limit_event":
            # Claude Code emits this on every run with status "allowed"; only a refusal is a limit.
            info = ev.get("rate_limit_info") if isinstance(ev.get("rate_limit_info"), dict) else {}
            if str(info.get("status", "")).lower() in ("rejected", "blocked", "exceeded", "limit_reached"):
                state["limit_hit"] = True
    return state


def usage_totals(state: dict) -> dict:
    """Tokens: the final result's usage when the run got that far, else the sum over assistant messages."""
    u = (state.get("result") or {}).get("usage")
    if not isinstance(u, dict):
        us = list(state.get("msg_usage", {}).values())
        u = {k: sum(int(x.get(k) or 0) for x in us) for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")}
    return {"tokens_in": int(u.get("input_tokens") or 0), "tokens_out": int(u.get("output_tokens") or 0),
            "tokens_cache": int(u.get("cache_read_input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0)}  # fmt: skip


def tokens_total(tin, tout, cache) -> int:
    """THE token definition (the Done row, the run diary and Telegram all use it): "tokens (incl. cache)" = input + output + cache (read and creation)."""
    return int(tin or 0) + int(tout or 0) + int(cache or 0)


def tokens_split(tin, tout, cache) -> str:
    """The split behind the total, for a tooltip: '14 in + 3,450 out + 169,150 cache'."""
    return f"{int(tin or 0):,} in + {int(tout or 0):,} out + {int(cache or 0):,} cache"


def turns(state: dict) -> int:
    r = state.get("result") or {}
    return int(r.get("num_turns") or len(state.get("msg_usage") or {}) or state.get("turns") or 0)


def normalize_url(u: str) -> str:
    """Comparable form: scheme and host lower case, no fragment, no utm_* parameters, no trailing slash."""
    u = (u or "").strip()
    m = re.match(r"^(https?)://([^/?#]+)([^?#]*)(\?[^#]*)?", u, re.IGNORECASE)
    if not m:
        return u
    scheme, host, path, query = m.group(1).lower(), m.group(2).lower(), m.group(3), m.group(4) or ""
    if query:
        keep = [p for p in query[1:].split("&") if p and not p.lower().startswith("utm_")]
        query = "?" + "&".join(keep) if keep else ""
    return f"{scheme}://{host}{path.rstrip('/')}{query}"


# ----------------------------------------------------------------------------- how many searches a run made (the run diary's "Searches")
SEARCH_TOOLS = ("WebSearch", "web_search")


def search_count(state: dict | None, raw: str | None = None) -> int:
    """WebSearch calls of a run: from its parsed state (the queries, or the tool-call counter), else counted from the stored transcript itself."""
    st = state or {}
    n = max(len(st.get("queries") or []), sum(int((st.get("tool_calls") or {}).get(t, 0)) for t in SEARCH_TOOLS))
    if n or not raw:
        return n
    fresh = new_state()
    ingest(fresh, raw.splitlines())
    return max(len(fresh["queries"]), sum(int(fresh["tool_calls"].get(t, 0)) for t in SEARCH_TOOLS))
