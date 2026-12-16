"""`jineeei manager-doctor`: is the sandbox what it should be? Prints one line per check (OK / WARN / FAIL), nothing secret. Run it as root (sudo) on
HORCRUX after the one-time setup (docs/manager-setup.md); the checks that need another user's view use `runuser -u jmanager`."""

from __future__ import annotations

import json
import os
import pwd
import shutil
import socket
import subprocess
import sys
from pathlib import Path

from . import config as mcfg
from . import mcp_server

USER = "jmanager"
INSTALL = Path("/opt/jineeei-manager")
FORBIDDEN_GROUPS = {"sudo", "wheel", "admin", "docker", "root", "adm"}
PROXY_ALLOW = ("api.anthropic.com",)
PROXY_DENY = ("example.com",)


def _run(argv: list[str], timeout: int = 15) -> tuple[int, str]:
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
        return p.returncode, (p.stdout + p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, f"{type(e).__name__}: {e}"


def _as_user(argv: list[str]) -> list[str]:
    return ["runuser", "-u", USER, "--", *argv] if os.geteuid() == 0 else ["sudo", "-n", "-u", USER, *argv]


def check_user() -> list[tuple[str, str, str]]:
    try:
        pw = pwd.getpwnam(USER)
    except KeyError:
        return [("FAIL", "user", f"{USER} does not exist (run scripts/setup-manager-user.sh)")]
    out = [("OK", "user", f"{USER} uid {pw.pw_uid}, home {pw.pw_dir}, shell {pw.pw_shell}")]
    rc, groups = _run(["id", "-Gn", USER])
    bad = sorted(set(groups.split()) & FORBIDDEN_GROUPS) if rc == 0 else []
    out.append(("FAIL" if bad else "OK", "no privileged groups", f"member of: {', '.join(bad)}" if bad else f"groups: {groups}"))
    rc, text = _run(["sudo", "-n", "-l", "-U", USER])
    out.append(("OK", "no sudo", "sudo says it may run nothing") if "not allowed" in text.lower() or "may not run" in text.lower()
               else ("WARN", "no sudo", f"could not confirm: {text[:120]}"))
    return out


def check_perms() -> list[tuple[str, str, str]]:
    out = []
    for p in ("/opt/jineeei/.env", "/opt/jineeei/src", "/opt/jineeei/config"):
        if not os.path.exists(p):
            out.append(("WARN", f"cannot read {p}", "path does not exist on this machine"))
            continue
        rc, text = _run(_as_user(["test", "-r", p]))
        out.append(("OK", f"{USER} cannot read {p}", "") if rc != 0 and "not allowed" not in text.lower() else ("FAIL", f"{USER} can read {p}", text[:120] or "readable"))
    for p in sorted(INSTALL.glob("*.py")) if INSTALL.exists() else []:
        st = p.stat()
        out.append(("OK" if st.st_uid == 0 and not st.st_mode & 0o022 else "FAIL", f"{p} is root-owned and not writable", f"uid {st.st_uid}, mode {oct(st.st_mode & 0o777)}"))
    return out


def _connect_ok(host: str, port: int, timeout: float = 3.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _proxy_connect(proxy_host: str, proxy_port: int, target: str) -> str:
    """The proxy's answer line to CONNECT target:443."""
    try:
        with socket.create_connection((proxy_host, proxy_port), timeout=5) as s:
            s.sendall(f"CONNECT {target}:443 HTTP/1.1\r\nHost: {target}:443\r\n\r\n".encode())
            return s.recv(200).decode("latin1").split("\r\n", 1)[0]
    except OSError as e:
        return f"error {type(e).__name__}"


def check_proxy(cfg: dict) -> list[tuple[str, str, str]]:
    host, port = cfg["run"]["proxy"].split("//")[-1].rsplit(":", 1)
    port = int(port)
    if not _connect_ok(host, port):
        return [("FAIL", "proxy", f"nothing listens on {host}:{port} (sudo systemctl status tinyproxy)")]
    out = [("OK", "proxy", f"tinyproxy answers on {host}:{port}")]
    for t in PROXY_ALLOW:
        line = _proxy_connect(host, port, t)
        out.append(("OK" if " 200" in line else "FAIL", f"proxy allows {t}", line))
    for t in PROXY_DENY:
        line = _proxy_connect(host, port, t)
        out.append(("OK" if any(c in line for c in (" 403", " 404", " 400", " 502")) else "FAIL", f"proxy refuses {t}", line))
    return out


def check_firewall(cfg: dict) -> list[tuple[str, str, str]]:
    port = int(cfg["run"]["api_base"].rsplit(":", 1)[-1])

    def probe(host: str, p: int) -> bool:
        code = f"import socket;socket.create_connection(('{host}',{p}),timeout=3)"
        return _run(_as_user(["/usr/bin/python3", "-c", code]), 10)[0] == 0

    out = []
    rc, text = _run(["nft", "list", "table", "inet", "jineeei_manager"]) if shutil.which("nft") else (127, "")
    if rc == 0 and "skuid" in text and "drop" in text:
        out.append(("OK", "egress rule for jmanager", "nftables table inet jineeei_manager"))
    else:
        rc, text = _run(["iptables", "-S", "OUTPUT"]) if shutil.which("iptables") else (127, "")
        has = rc == 0 and "JMANAGER_OUT" in text
        out.append(("OK" if has else "FAIL", "egress rule for jmanager", "iptables owner-match chain JMANAGER_OUT" if has else "no nftables table and no JMANAGER_OUT chain (sudo systemctl restart jineeei-manager-firewall)"))
    out.append(("OK" if probe("127.0.0.1", 8888) else "FAIL", f"{USER} reaches the proxy 127.0.0.1:8888", ""))
    out.append(("OK" if probe("127.0.0.1", port) else "FAIL", f"{USER} reaches the API 127.0.0.1:{port}", ""))
    direct = probe("1.1.1.1", 443)
    out.append(("FAIL" if direct else "OK", f"{USER} cannot reach the internet directly", "1.1.1.1:443 connects" if direct else "1.1.1.1:443 is dropped"))
    return out


def check_claude() -> list[tuple[str, str, str]]:
    want_f = INSTALL / "CLAUDE_CODE_VERSION"
    want = want_f.read_text().strip() if want_f.exists() else None
    rc, text = _run(_as_user(["claude", "--version"]))
    if rc != 0:
        return [("FAIL", "Claude Code", f"claude --version failed for {USER}: {text[:120]}")]
    have = text.split()[0] if text else "?"
    out = [("OK" if want and have == want else "WARN", "Claude Code version", f"{have}" + (f" (pinned {want})" if want else " (no pin file)"))]
    try:
        home = Path(pwd.getpwnam(USER).pw_dir)
        cred = home / ".claude" / ".credentials.json"
        cj = json.loads(cred.read_text()) if cred.exists() else None
    except (KeyError, OSError, ValueError):
        cj = None
    if cj is None:
        out.append(("FAIL", "Claude login", f"no credentials for {USER}: sudo -iu {USER}, run claude, /login with the Pro account"))
    else:
        exp = (cj.get("claudeAiOauth") or {}).get("expiresAt")
        import time

        left = (exp / 1000 - time.time()) / 3600 if isinstance(exp, (int, float)) else None
        out.append(("OK" if left is None or left > 0 else "WARN", "Claude login", "credentials present" + (f", access token expires in {left:.1f} h (refreshes by itself)" if left is not None else "")))
    return out


def tool_list(script: str | None = None) -> list[str]:
    """Starts the MCP server over stdio and asks it for its tools."""
    script = script or str(INSTALL / "mcp_server.py")
    if not os.path.exists(script):
        script = mcp_server.__file__
    msgs = "\n".join(json.dumps(m) for m in (
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "doctor", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})) + "\n"  # fmt: skip
    p = subprocess.run([sys.executable, script], input=msgs, capture_output=True, text=True, timeout=20, check=False, env={"PATH": os.environ.get("PATH", "")})
    for line in p.stdout.splitlines():
        r = json.loads(line)
        if r.get("id") == 2:
            return [t["name"] for t in r["result"]["tools"]]
    return []


def check_mcp() -> list[tuple[str, str, str]]:
    try:
        names = tool_list()
    except Exception as e:  # noqa: BLE001
        return [("FAIL", "MCP tools", f"could not list: {type(e).__name__}: {e}")]
    ok = sorted(names) == sorted(mcp_server.TOOL_NAMES) and len(names) == 4 and "get_stocks" in names
    detail = ", ".join(names) + ("" if ok else "; the installed server is out of date: sudo bash scripts/setup-manager-user.sh (it must offer get_stocks)")
    return [("OK" if ok else "FAIL", "MCP tools (exactly four, incl. get_stocks)", detail)]


def check_server(cfg: dict) -> list[tuple[str, str, str]]:
    import urllib.request

    out = [("OK" if mcfg.token_key() else "FAIL", "MANAGER_TOKEN_KEY", "set in the environment" if mcfg.token_key() else "not set (add to /opt/jineeei/.env, restart jineeei-web)")]
    try:
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with op.open(cfg["run"]["api_base"] + "/api/manager/status", timeout=5) as r:
            s = json.loads(r.read())
        out.append(("OK", "API", f"up; manager stopped: {s['stopped'] or 'no'}; token key on the server: {s['token_key_set']}"))
    except Exception as e:  # noqa: BLE001
        out.append(("FAIL", "API", f"{cfg['run']['api_base']} not reachable ({type(e).__name__}): sudo systemctl status jineeei-web"))
    out += check_timers()
    return out


TIMERS = ("jineeei-manager-in", "jineeei-manager-us", "jineeei-manager-review-in", "jineeei-manager-review-us", "jineeei-manager-settle-in", "jineeei-manager-settle-us", "jineeei-manager-requests",
          "jineeei-manager-size-in", "jineeei-manager-size-us", "jineeei-manager-retry-in", "jineeei-manager-retry-us",
          "jineeei-manager-watch-in", "jineeei-manager-watch-us")  # fmt: skip
ENABLE_CMD = "sudo systemctl enable --now " + " ".join(t + ".timer" for t in TIMERS)


def check_timers() -> list[tuple[str, str, str]]:
    """Each of the six manager timers: installed, enabled, active and with a next run. A missing one is a FAIL with the exact command (the US review
    timer was never enabled once: the weekly US review silently did not run)."""
    rc, _ = _run(["systemctl", "--version"])
    if rc != 0:
        return [("WARN", "timers", "systemctl not available here")]
    out = []
    for t in TIMERS:
        rc, text = _run(["systemctl", "show", f"{t}.timer", "-p", "LoadState,UnitFileState,ActiveState,NextElapseUSecRealtime"])
        kv = dict(x.split("=", 1) for x in text.splitlines() if "=" in x) if rc == 0 else {}
        info = {"load": kv.get("LoadState", ""), "active": kv.get("ActiveState", ""), "next": kv.get("NextElapseUSecRealtime", ""), "enabled": kv.get("UnitFileState", "")}
        if info["load"] != "loaded":
            out.append(("FAIL", t, f"not installed: sudo bash scripts/update.sh (then {ENABLE_CMD})"))
        elif info["enabled"] != "enabled":
            out.append(("FAIL", t, f"installed but NOT enabled ({info['enabled'] or '?'}): {ENABLE_CMD}"))
        elif info["active"] != "active":
            out.append(("FAIL", t, f"enabled but not active ({info['active'] or '?'}): sudo systemctl start {t}.timer"))
        elif not info["next"] or info["next"] == "n/a":
            out.append(("WARN", t, "active but no next run is scheduled"))
        else:
            out.append(("OK", t, f"enabled, next run {info['next']}"))
    return out


def size_problems(conn, market: str, cfg: dict | None = None) -> tuple[list[str], str]:
    """Builds every part of today's brief and a get_stocks of the Recommended top 8 for `market`, exactly as the API would, and returns ([problems], summary).
    A problem is any reply over [brief] reply_max_chars (Claude Code would write it to a file the model cannot open), a part that had to be cut, or a failure to build."""
    from . import accounting as A
    from . import brief
    from . import config as _c

    base = cfg or _c.load()
    row = A.account_row(conn, market, "manager")
    cfg = _c.for_account(base, row, "manager")
    cap = int(cfg["brief"]["reply_max_chars"])
    problems: list[str] = []
    try:
        parts = brief.build_parts(conn, market, cfg)
    except Exception as e:  # noqa: BLE001
        return [f"{market} brief could not be built ({type(e).__name__})"], "build failed"
    sizes = [brief.reply_chars(p) for p in parts]
    for i, (p, n) in enumerate(zip(parts, sizes, strict=True), start=1):
        if n > cap:
            problems.append(f"{market} brief part {i} of {len(parts)} is {n:,} chars (limit {cap:,})")
        if p.get("trimmed"):
            problems.append(f"{market} brief part {i} had to be cut: {', '.join(p['trimmed'][:4])}")
    rows = ((parts[0].get("recommended") or {}).get("rows") or []) if parts else []
    syms = [r["symbol"] for r in rows if isinstance(r, dict) and r.get("symbol")][:8]
    n_stocks, left = 0, 0
    if syms:
        reply, _stocks = brief.stocks_reply(conn, market, syms, cfg)
        n_stocks, left = brief.reply_chars(reply), len(reply.get("left_out") or [])
        if n_stocks > cap:
            problems.append(f"{market} get_stocks of the top {len(syms)} is {n_stocks:,} chars (limit {cap:,})")
        for m_ in reply.get("missing") or []:
            if "reply limit" in str(m_.get("error")):  # one pack alone is over the limit: it can never be served
                problems.append(f"{market} {m_.get('symbol')}'s fact pack is larger than the reply limit")
    return problems, (f"{len(parts)} parts: " + ", ".join(f"{n:,}" for n in sizes) + f" chars (limit {cap:,}); get_stocks top {len(syms)}: {n_stocks:,}"
                      + (f" (+{left} left out of the first call: the model asks again, by design)" if left else ""))


def check_sizes() -> list[tuple[str, str, str]]:
    """Every reply the model gets stays under the limit, for both markets, today."""
    from ..db import connect

    out = []
    try:
        with connect() as conn:
            for m in mcfg.MARKETS:
                problems, summary = size_problems(conn, m)
                out.append(("FAIL" if problems else "OK", f"{m} replies fit the limit", "; ".join(problems) if problems else summary))
    except Exception as e:  # noqa: BLE001
        out.append(("FAIL", "reply sizes", f"could not be measured: {type(e).__name__}: {e}"))
    return out


def run_all(out=print) -> int:
    cfg = mcfg.load()
    out(f"jineeei manager-doctor · running as {pwd.getpwuid(os.geteuid()).pw_name}" + ("" if os.geteuid() == 0 else "  (run with sudo for the full check)"))
    fails = 0
    for title, fn in (("user", check_user), ("permissions", check_perms), ("proxy", lambda: check_proxy(cfg)), ("firewall", lambda: check_firewall(cfg)),
                      ("Claude Code", check_claude), ("MCP", check_mcp), ("server", lambda: check_server(cfg)), ("reply sizes", check_sizes)):
        out(f"\n[{title}]")
        for level, name, detail in fn():
            fails += level == "FAIL"
            out(f"  {level:<4} {name}" + (f": {detail}" if detail else ""))
    out(f"\n{'ALL CHECKS PASSED' if not fails else str(fails) + ' check(s) FAILED'}")
    return 1 if fails else 0
