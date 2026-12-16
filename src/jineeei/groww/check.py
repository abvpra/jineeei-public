"""`jineeei groww-check`: a step-by-step check of the Groww setup that never prints a secret.

  1 login (TOTP) and when the token ends       3 holdings count          5 live quote: NIFTY 50 and one holding
  2 profile                                     4 trades in the last 30 days   6 no order endpoint reachable from the code

Exit code 0 when steps 1-4 pass. Step 5 says "not on your plan" on the free trial (expected) and OK on the monthly
plan; step 6 is a static check of the code and the client's allowlist.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable
from pathlib import Path

from .client import IST, GrowwClient, GrowwError, ReadOnlyViolation, read_kind, redact

SRC = Path(__file__).resolve().parents[1]
# Built from pieces so this file does not contain the strings it looks for.
_ORDER_WORDS = ["place", "modify", "cancel", "create_smart", "modify_smart", "cancel_smart"]
FORBIDDEN = [re.compile(re.escape(w + "_" + "order") + r"\b") for w in _ORDER_WORDS] + [
    re.compile(re.escape("/order/" + w)) for w in ("create", "modify", "cancel")
] + [re.compile(re.escape("smart" + "-order")), re.compile(re.escape("/gtt" + "/"))]
ORDER_PATHS = ["/order/" + w for w in ("create", "modify", "cancel")] + ["/order-advance/" + "create", "/smart" + "-orders/create"]


def scan_for_order_endpoints(root: Path = SRC) -> list[str]:
    """Every place under `root` (Python and JavaScript) that names an order endpoint or an SDK order method."""
    hits = []
    for p in sorted([*root.rglob("*.py"), *root.rglob("*.js")]):
        try:
            text = p.read_text(errors="replace")
        except OSError:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if any(rx.search(line) for rx in FORBIDDEN):
                hits.append(f"{p.relative_to(root.parent)}:{n}")
    return hits


def allowlist_refuses_orders() -> list[str]:
    """Order paths the client would NOT refuse (should be empty)."""
    leaks = []
    for path in ORDER_PATHS:
        try:
            read_kind(path)
            leaks.append(path)
        except ReadOnlyViolation:
            pass
    return leaks


def _plan_note(e: Exception) -> str | None:
    m = str(e).lower()
    if "403" in m or "subscri" in m or "plan" in m or "not authorised" in m or "not authorized" in m:
        return "not on your plan (expected on the free trial; OK on the monthly plan)"
    return None


def run(conn=None, *, client: GrowwClient | None = None, out: Callable[[str], None] = print,
        now: dt.datetime | None = None) -> int:  # fmt: skip
    client = client or GrowwClient()
    now = now or dt.datetime.now(dt.UTC)
    ok: dict[int, bool] = {}

    def line(n: int, good: bool | None, text: str) -> None:
        tag = "OK  " if good else ("FAIL" if good is False else "NOTE")
        out(f"[{tag}] {n}. {redact(text)}")
        if good is not None:
            ok[n] = good

    env = client.status().get("env_warning")
    if env:
        out(f"[WARN] {redact(env)}")
    # 1
    if not client.configured:
        line(1, False, "login: GROWW_API_KEY and GROWW_TOTP_SECRET are not set in /opt/jineeei/.env")
    else:
        try:
            client.invalidate()
            client.token(manual=True)
            exp = client.token_expiry()
            line(1, True, "login with TOTP" + (f"; the token is valid until {exp.astimezone(IST):%Y-%m-%d %H:%M} IST" if exp else ""))
        except GrowwError as e:
            line(1, False, f"login: {e}")
    logged = ok.get(1, False)
    # 2
    if logged:
        try:
            p = client.get("/user/detail", manual=True)
            line(2, bool(p), f"profile fetched ({len(p)} fields; not printed)" if p else "profile: empty answer")
        except GrowwError as e:
            line(2, False, f"profile: {e}")
    else:
        line(2, False, "profile: skipped (no login)")
    # 3
    holdings: list[dict] = []
    if logged:
        from .sync import parse_holdings

        try:
            holdings = parse_holdings(client.get("/holdings/user", manual=True))
            line(3, True, f"holdings: {len(holdings)} stock{'s' if len(holdings) != 1 else ''}")
        except GrowwError as e:
            line(3, False, f"holdings: {e}")
    else:
        line(3, False, "holdings: skipped (no login)")
    # 4
    if logged:
        from .sync import fetch_trades

        try:
            since = (now.astimezone(IST) - dt.timedelta(days=30)).date()
            rows, notes = fetch_trades(client, pages=8, manual=True, since=since)
            orders = len({r["order_id"] for r in rows})
            line(4, True, f"trades in the last 30 days: {len(rows)} (from {orders} executed order{'s' if orders != 1 else ''}; "
                          "Groww's order list may cover recent days only)")  # fmt: skip
            for n in notes[:3]:
                out(f"       {redact(n)}")
        except GrowwError as e:
            line(4, False, f"trade history: {e}")
    else:
        line(4, False, "trade history: skipped (no login)")
    # 5 (informational)
    if logged:
        names = ["NIFTY"] + ([holdings[0]["symbol"]] if holdings and holdings[0]["symbol"] else [])
        for sym in names:
            label = "NIFTY 50" if sym == "NIFTY" else sym
            try:
                q = client.get("/live-data/quote", {"exchange": "NSE", "segment": "CASH", "trading_symbol": sym}, manual=True)
                px = q.get("last_price") or q.get("ltp")
                line(5, None, f"live quote {label}: OK ({px})" if px else f"live quote {label}: answered without a price")
            except GrowwError as e:
                note = _plan_note(e)
                line(5, None, f"live quote {label}: {note or e}")
    else:
        line(5, None, "live quote: skipped (no login)")
    # 6 (static)
    hits, leaks = scan_for_order_endpoints(), allowlist_refuses_orders()
    if not hits and not leaks:
        line(6, True, "no order endpoint is named in the code, and the client refuses order paths")
    else:
        line(6, False, "order endpoint reachable: " + ", ".join(hits[:5] + leaks))
    passed = all(ok.get(n) for n in (1, 2, 3, 4))
    out("Groww check: " + ("steps 1-4 passed." if passed else "a required step failed (1-4)."))
    return 0 if passed else 1
