"""Lane registry: what is trusted (focus plan 2026-11-02, section 1).

A lane is any source that can put a stock in front of the owner: a Movers rule, a pool source, a model, the catalyst lane,
the new-listings wildcard, the owner's own picks. `config/lanes.toml` lists them with a starting status and the evidence;
the owner's later decisions are rows in `lane_log` (who, when, why), and the latest row wins. Nothing here changes a status
by itself: studies and the live review (lane_review.py) only propose.

  trusted       above the luck band on held-out data after costs, and the owner approved it
  lead          above the band, but many variants were tried or it is not confirmed
  experimental  untested, or inside the band (the default for anything not listed)
  failed        below the band, or dropped by the live review

Lane id = "<market>:<key>", e.g. "IN:rule:momentum". A Recommended row carries the lanes that put it there (its pool entries
and the model that ranked it); its status is the best of them. Trades buy days take only the allowed statuses.
"""

from __future__ import annotations

import datetime as dt
import tomllib

import pandas as pd

from ..config import CONFIG_DIR
from . import data, movers, paper

STATUSES = ("trusted", "lead", "experimental", "failed")
RANK = {"trusted": 3, "lead": 2, "experimental": 1, "failed": 0}
STATUS_LABEL = {"trusted": "Trusted", "lead": "Lead", "experimental": "Experimental", "failed": "Failed"}
MARKETS = ("IN", "US")
NOT_BUY_RULES = {"fingerprint"}  # a learned combination, never picked from


class Invalid(Exception):
    pass


def load_config() -> dict:
    with open(CONFIG_DIR / "lanes.toml", "rb") as f:
        return tomllib.load(f)


def lane_id(market: str, key: str) -> str:
    return f"{market}:{key}"


def split_id(lid: str) -> tuple[str, str]:
    m, _, key = lid.partition(":")
    return m, key


def best_status(statuses) -> str:
    """The best of several lanes' statuses (a stock picked by a trusted and an experimental lane counts as trusted)."""
    got = [s for s in statuses if s in RANK]
    return max(got, key=RANK.__getitem__) if got else "experimental"


def allowed_statuses(settings: dict | None = None, cfg: dict | None = None) -> list[str]:
    """Statuses Trades buy days take: the account's `lanes_allowed` setting, else config/trades.toml [buy_day], else lanes.toml."""
    cfg = cfg or load_config()
    got = (settings or {}).get("lanes_allowed")
    if got is None:
        try:
            with open(CONFIG_DIR / "trades.toml", "rb") as f:
                got = tomllib.load(f).get("buy_day", {}).get("lanes_allowed")
        except FileNotFoundError:
            got = None
    got = got if got is not None else cfg.get("trade_default", {}).get("lanes_allowed", ["trusted"])
    bad = [s for s in got if s not in RANK]
    if bad:
        raise Invalid(f"Unknown lane status in lanes_allowed: {', '.join(bad)}.")
    return list(got)


# ----------------------------------------------------------------------------- what the code can produce
def code_lanes() -> list[dict]:
    """Every lane the code can put a stock in: [{key, kind, label, markets}]. Used to flag lanes missing from lanes.toml."""
    from . import mover_model

    out = [{"key": f"rule:{r}", "kind": "rule", "label": meta["label"], "markets": list(MARKETS)}
           for r, meta in movers.RULES.items() if not meta.get("avoid") and r not in NOT_BUY_RULES]  # fmt: skip
    out += [{"key": "source:event_rule", "kind": "source", "label": "Event-study rule", "markets": list(MARKETS)},
            {"key": "source:results", "kind": "source", "label": "Strong results", "markets": list(MARKETS)},
            {"key": "source:nowcast", "kind": "source", "label": "Nowcast", "markets": list(MARKETS)},
            {"key": "owner:own_picks", "kind": "owner", "label": "The owner's own picks", "markets": list(MARKETS)},
            {"key": "model:ensemble", "kind": "model", "label": "Models' ensemble", "markets": list(MARKETS)},
            {"key": "model:integrated", "kind": "model", "label": "Integrated LightGBM", "markets": list(MARKETS)},
            {"key": "lane:catalyst", "kind": "lane", "label": "Results in 10 sessions", "markets": list(MARKETS)},
            {"key": "lane:new_listings", "kind": "lane", "label": "New listings (wildcard)", "markets": list(MARKETS)},
            {"key": "news:catalyst", "kind": "lane", "label": "News catalysts (tomorrow's list)", "markets": list(MARKETS)},
            {"key": "news:intraday", "kind": "lane", "label": "News catalysts, day-1 intraday (paper)", "markets": ["IN"]}]  # fmt: skip
    for recipe, spec in mover_model.load_config()["recipes"].items():
        out.append({"key": f"model:{recipe}", "kind": "model", "label": f"Before the rally ({spec['horizon']} sessions)",
                    "markets": [spec["market"]]})  # fmt: skip
    return out


def _label(key: str, kind: str, given: str | None) -> str:
    if given:
        return given
    if kind == "rule":
        return movers.RULES.get(key.split(":", 1)[1], {}).get("label", key)
    return key


# ----------------------------------------------------------------------------- the registry
def latest_log(conn) -> dict[str, dict]:
    rows = conn.execute("SELECT DISTINCT ON (lane) lane, new_status, at, actor, reason, via FROM lane_log ORDER BY lane, id DESC").fetchall()
    return {r[0]: {"status": r[1], "at": r[2], "actor": r[3], "reason": r[4], "via": r[5]} for r in rows}


def registry(conn=None, market: str | None = None) -> dict[str, dict]:
    """{lane id: lane}. Each lane: id, market, key, kind, label, status (effective), seed_status, approved_by_owner, evidence,
    registered (False when the code has the lane but lanes.toml does not), changed {at, actor, reason, via} when the owner has
    changed it since the seed. `conn=None` gives the file only."""
    cfg = load_config()
    default = cfg.get("status", {}).get("default", "experimental")
    out: dict[str, dict] = {}
    for ln in cfg.get("lane", []):
        for m in ln.get("markets", MARKETS):
            mk = ln.get(m, {})
            st = mk.get("status", default)
            if st not in RANK:
                raise Invalid(f"lanes.toml: {m}:{ln['key']} has the unknown status {st!r}.")
            out[lane_id(m, ln["key"])] = {
                "id": lane_id(m, ln["key"]), "market": m, "key": ln["key"], "kind": ln.get("kind", "rule"),
                "label": _label(ln["key"], ln.get("kind", "rule"), ln.get("label")), "status": st, "seed_status": st,
                "approved_by_owner": bool(mk.get("approved_by_owner", False)), "evidence": dict(mk.get("evidence", {})),
                "evidence_verdict": mk.get("evidence_verdict"), "proposal": mk.get("proposal"),
                "registered": True, "changed": None}  # fmt: skip
    for c in code_lanes():
        for m in c["markets"]:
            lid = lane_id(m, c["key"])
            if lid not in out:
                out[lid] = {"id": lid, "market": m, "key": c["key"], "kind": c["kind"], "label": c["label"], "status": default,
                            "seed_status": default, "approved_by_owner": False, "evidence": {},
                            "registered": False, "changed": None}  # fmt: skip
    if conn is not None:
        for ln in out.values():  # evidence kept fresh by the verdict board: it replaces the hand-written note
            if ln.get("evidence_verdict"):
                ln["evidence"] = verdict_evidence(conn, ln["market"], ln["evidence_verdict"]) or ln["evidence"]
        for lid, row in latest_log(conn).items():
            if lid in out:
                out[lid] |= {"status": row["status"], "approved_by_owner": True,
                             "changed": {k: row[k] for k in ("at", "actor", "reason", "via")}}  # fmt: skip
    return {k: v for k, v in out.items() if market is None or v["market"] == market}


def verdict_evidence(conn, market: str, vlane: str) -> dict:
    """The lane's evidence from the newest good verdict row of `vlane` (e.g. results:runup10): check average, luck band, filings, the verdict and when
    it ran. {} when no such row exists. Read each time, so a weekly `jineeei verdicts` refreshes the Lanes panel without editing lanes.toml."""
    r = conn.execute("SELECT verdict, headline, numbers, ran_at FROM verdict_rows WHERE market = %s AND lane = %s AND status = 'ok' ORDER BY ran_at DESC, id DESC LIMIT 1",
                     (market, vlane)).fetchone()  # fmt: skip
    if r is None:
        return {}
    verdict, headline, nums, at = r
    nums = nums or {}
    ev = {"study": "Verdicts board", "verdict": verdict, "verdict_lane": vlane, "verdict_at": at.date().isoformat(), "note": headline or ""}
    if nums.get("avg") is not None:
        ev["check_avg_trade"] = nums["avg"]
    if nums.get("band"):
        ev["luck_band"] = list(nums["band"])
    if nums.get("n") is not None:
        ev["trades"] = nums["n"]
    return ev


def status_map(conn, market: str) -> dict[str, str]:
    return {lid: ln["status"] for lid, ln in registry(conn, market).items()}


def set_status(conn, lid: str, status: str, reason: str, actor: str = "owner", via: str = "cli",
               proposal_id: int | None = None) -> dict:  # fmt: skip
    """The owner's decision: logs who, when and why, and the lane has the new status from now on. A reason is required."""
    if status not in RANK:
        raise Invalid(f"Status must be one of: {', '.join(STATUSES)}.")
    if not (reason or "").strip():
        raise Invalid("Give a reason: every status change is logged with why.")
    if not (actor or "").strip():
        raise Invalid("Say who is deciding.")
    reg = registry(conn)
    if lid not in reg:
        close = [k for k in reg if lid.lower() in k.lower()][:5]
        raise Invalid(f"No lane called {lid!r}." + (f" Did you mean: {', '.join(close)}?" if close else ""))
    old = reg[lid]["status"]
    if old == status:
        raise Invalid(f"{lid} is already {status}.")
    conn.execute("INSERT INTO lane_log (lane, actor, old_status, new_status, reason, via, proposal_id) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                 (lid, actor.strip(), old, status, reason.strip(), via, proposal_id))  # fmt: skip
    conn.commit()
    return registry(conn)[lid]


def log_rows(conn, lane: str | None = None, limit: int = 100) -> list[dict]:
    q = "SELECT id, lane, at, actor, old_status, new_status, reason, via, proposal_id FROM lane_log"
    args: list = []
    if lane:
        q += " WHERE lane = %s"
        args.append(lane)
    cols = ("id", "lane", "at", "actor", "old_status", "new_status", "reason", "via", "proposal_id")
    return [dict(zip(cols, r, strict=True)) for r in conn.execute(q + " ORDER BY id DESC LIMIT %s", [*args, limit]).fetchall()]


# ----------------------------------------------------------------------------- which lanes put a stock there
def entry_lane(source: str, detail: str) -> str | None:
    """Lane key of one recommended_pool entry (source, detail)."""
    if source in ("movers", "algo", "new_listing"):
        return f"rule:{detail}" if detail in movers.RULES else None
    if source in ("event_rule", "results", "nowcast"):
        return f"source:{source}"
    if source in ("prediction", "manual"):
        return "owner:own_picks"
    return None


def rule_lane(rule: str) -> str | None:
    """Lane key for the name a paper pick stores in `rules` (a Movers rule, a mover recipe, the catalyst recipe, the wildcard)."""
    if rule in movers.RULES:
        return None if movers.RULES[rule].get("avoid") or rule in NOT_BUY_RULES else f"rule:{rule}"
    if rule.startswith("mover_"):
        return f"model:{rule}"
    if rule.startswith("catalyst_"):
        return "lane:catalyst"
    if rule.startswith("news_catalyst_"):
        return "news:catalyst"
    if rule == "integrated":
        return "model:integrated"
    if rule == "wildcard":
        return "lane:new_listings"
    return None


def model_key(conn, market: str) -> str:
    """`model:integrated` while the integrated LightGBM has taken over the ranking, else `model:ensemble`."""
    r = conn.execute("SELECT walk -> 'integrated' ->> 'status' FROM pool_runs WHERE market = %s ORDER BY created_at DESC LIMIT 1", (market,)).fetchone()
    return "model:integrated" if r and r[0] == "approved" else "model:ensemble"


def pool_entries(conn, market: str, symbols: list[str], as_of: dt.date, created_before: dt.datetime | None = None) -> dict[str, list[tuple[str, str]]]:
    """{symbol: [(source, detail)]} of the pool entries active at `as_of` (and, for a frozen list, existing before `created_before`)."""
    if not symbols:
        return {}
    from .pool import ACTIVE_DAYS

    q = ("SELECT symbol, source, detail FROM recommended_pool WHERE market = %s AND symbol = ANY(%s) AND added_on <= %s AND added_on >= %s")
    args: list = [market, list(symbols), as_of, as_of - dt.timedelta(days=ACTIVE_DAYS)]
    if created_before is not None:
        q += " AND created_at < %s AND (removed_at IS NULL OR removed_at >= %s)"
        args += [created_before, created_before]
    else:
        q += " AND removed_at IS NULL"
    out: dict[str, list[tuple[str, str]]] = {}
    for sym, source, detail in conn.execute(q, args).fetchall():
        out.setdefault(sym, []).append((source, detail))
    return out


def describe(market: str, keys: list[str], reg: dict[str, dict]) -> dict:
    """The compact lane info stored with a row: {ids, status, items: [{id, label, status}]} (status = the best of them)."""
    items = []
    for k in dict.fromkeys(keys):
        lid = lane_id(market, k)
        ln = reg.get(lid)
        items.append({"id": lid, "label": ln["label"] if ln else k, "status": ln["status"] if ln else "experimental"})
    return {"ids": [i["id"] for i in items], "status": best_status(i["status"] for i in items), "items": items}


def for_symbols(conn, market: str, symbols: list[str], as_of: dt.date, created_before: dt.datetime | None = None,
                reg: dict | None = None) -> dict[str, dict]:  # fmt: skip
    """The lanes behind Recommended rows: each symbol's pool entries plus the model that ranked it."""
    reg = reg if reg is not None else registry(conn, market)
    entries = pool_entries(conn, market, symbols, as_of, created_before)
    model = model_key(conn, market)
    return {s: describe(market, [model, *[k for k in (entry_lane(a, b) for a, b in entries.get(s, [])) if k]], reg) for s in symbols}


def for_rule_source(market: str, rule: str, reg: dict[str, dict]) -> dict:
    """A list ranked by one Movers rule or a signal (the Trades shadows): that rule's lane (a signal is an unregistered model lane)."""
    key = rule_lane(rule) or f"model:{rule}"
    return describe(market, [key], reg)


def attach(conn, market: str, rows: list[dict], as_of: dt.date, created_before: dt.datetime | None = None) -> None:
    """Puts `lanes` on each Recommended row (in place): {ids, status, items}."""
    got = for_symbols(conn, market, [r["symbol"] for r in rows], as_of, created_before)
    for r in rows:
        r["lanes"] = got[r["symbol"]]


def for_picks(conn, market: str, picks: list[dict], signal_date: dt.date) -> dict[str, list[str]]:
    """Lane ids of paper picks being saved (stored with the pick, so the record is point in time). Names in `rules` map to
    their lanes; a Recommended pick also gets its pool entries' lanes and the model's."""
    reg = registry(conn, market)
    rec = [p["symbol"] for p in picks if "recommended" in p["rules"]]
    via = for_symbols(conn, market, rec, signal_date, reg=reg) if rec else {}
    out: dict[str, list[str]] = {}
    for p in picks:
        keys = [k for k in (rule_lane(r) for r in p["rules"]) if k]
        ids = [lane_id(market, k) for k in keys if lane_id(market, k) in reg] + list(via.get(p["symbol"], {}).get("ids", []))
        out[p["symbol"]] = list(dict.fromkeys(ids))
    return out


# ----------------------------------------------------------------------------- the live record of a lane
def _derived(market: str, rules) -> list[str]:
    return [lane_id(market, k) for k in (rule_lane(r) for r in rules or []) if k]


def paper_table(conn, market: str) -> pd.DataFrame:
    """Every paper pick (algo and control) with its list's exits and the lane ids it belongs to. Picks saved after the
    registry existed carry their lanes; older ones are read from their rule names (rule, mover, catalyst and wildcard lanes only)."""
    paper.float_numeric(conn)
    df = data.query(
        "SELECT p.signal_date, p.list_key, p.symbol, p.kind, p.rules, p.reasons, p.status, p.ret_net, p.exit_reason, p.exit_date, "
        "b.target, b.stop, b.horizon FROM paper_picks p JOIN paper_batches b USING (market, signal_date, list_key) WHERE p.market = %(m)s "
        "AND b.exit_policy = 'fixed'",
        {"m": market}, conn)  # fmt: skip
    if df.empty:
        return df.assign(lanes=[])
    stored = df["reasons"].apply(lambda r: (r or {}).get("lanes"))
    df["lanes"] = [s if s else _derived(market, rl) for s, rl in zip(stored, df["rules"], strict=True)]
    df["signal_date"] = pd.to_datetime(df["signal_date"]).dt.date
    return df


def _stats(rets: list[float]) -> dict:
    n = len(rets)
    return {"n": n, "avg": (sum(rets) / n) if n else None, "win": (sum(r > 0 for r in rets) / n) if n else None}


def trade_rows(conn, market: str) -> list[dict]:
    """The account's closed trades with the lanes behind them: a system trade's lanes are those frozen on its buy-day candidate,
    the owner's own stocks are `owner:own_picks`. return = realised result / cost of what was bought."""
    paper.float_numeric(conn)
    rows = conn.execute(
        "SELECT t.id, t.symbol, t.origin, t.entry_avg, t.qty_bought, t.realised_pnl, t.closed_on, b.signal_date, b.candidates "
        "FROM trades t JOIN trade_accounts a ON a.id = t.account_id LEFT JOIN buy_days b ON b.id = t.buy_day_id "
        "WHERE a.market = %s AND t.status = 'closed' AND t.moved_to_holding_id IS NULL ORDER BY t.closed_on, t.id", (market,)).fetchall()  # fmt: skip
    out = []
    for tid, sym, origin, entry, qty, pnl, closed, sig, cands in rows:
        cost = float(entry) * float(qty)
        if origin == "mine":
            ids = [lane_id(market, "owner:own_picks")]
        else:
            c = next((x for x in cands or [] if x.get("symbol") == sym), None)
            ids = list((c or {}).get("lanes", {}).get("ids", []))
        out.append({"id": tid, "symbol": sym, "origin": origin, "signal_date": sig, "closed_on": closed, "lanes": ids,
                    "ret": float(pnl) / cost if cost else None})  # fmt: skip
    return out


def records(conn, market: str) -> dict[str, dict]:
    """Per lane id: the paper shadow (closed algo picks, deduplicated per day, stock and exit setting) against the random control on
    the same lists, and the real Trades closed in the lane. `closed` counts each (day, stock) once: a paper pick, or a real trade
    that has no paper pick; `progress` is closed % review size."""
    df, trades = paper_table(conn, market), trade_rows(conn, market)
    every = int(load_config().get("review", {}).get("every_closed", 30))
    out: dict[str, dict] = {}
    ids = {lid for lid in registry(conn, market)}
    if not df.empty:
        for lst in df["lanes"]:
            ids |= set(lst)
    for t in trades:
        ids |= set(t["lanes"])
    algo = df[df["kind"] == "algo"] if not df.empty else df
    ctrl = df[df["kind"] == "control"] if not df.empty else df
    dedup = ["signal_date", "symbol", "target", "stop", "horizon"]
    for lid in sorted(ids):
        a = algo[algo["lanes"].apply(lambda x, lid=lid: lid in x)] if not algo.empty else algo
        closed = a[a["status"] == "closed"].drop_duplicates(dedup) if not a.empty else a
        lists = set(zip(a["signal_date"], a["list_key"], strict=True)) if not a.empty else set()
        c = ctrl[[(d, k) in lists for d, k in zip(ctrl["signal_date"], ctrl["list_key"], strict=True)]] if lists else ctrl.iloc[0:0]
        c = c[c["status"] == "closed"].drop_duplicates(dedup) if not c.empty else c
        paper_rets = [float(x) for x in closed["ret_net"]] if not closed.empty else []
        ctrl_rets = [float(x) for x in c["ret_net"]] if not c.empty else []
        have = set(zip(a["signal_date"], a["symbol"], strict=True)) if not a.empty else set()
        tr = [t for t in trades if lid in t["lanes"] and t["ret"] is not None]
        only_trades = [t for t in tr if (t["signal_date"], t["symbol"]) not in have]
        n_closed = len(set(zip(closed["signal_date"], closed["symbol"], strict=True))) if not closed.empty else 0
        n_closed += len(only_trades)
        pa, ca = _stats(paper_rets), _stats(ctrl_rets)
        out[lid] = {"paper": pa, "control": ca, "trades": _stats([t["ret"] for t in tr]),
                    "diff": (pa["avg"] - ca["avg"]) if pa["avg"] is not None and ca["avg"] is not None else None,
                    "closed": n_closed, "review_every": every, "progress": n_closed % every if n_closed else 0,
                    "reviews_done": n_closed // every}  # fmt: skip
    return out


# ----------------------------------------------------------------------------- the panel
def view(conn, market: str) -> dict:
    """Everything the Lanes panel and the `lanes` command show: each lane's status, evidence, live record, last change."""
    reg, rec = registry(conn, market), records(conn, market)
    empty = {"paper": _stats([]), "control": _stats([]), "trades": _stats([]), "diff": None, "closed": 0,
             "review_every": int(load_config().get("review", {}).get("every_closed", 30)), "progress": 0, "reviews_done": 0}  # fmt: skip
    order = {"trusted": 0, "lead": 1, "experimental": 2, "failed": 3}

    def iso(r: dict) -> dict:
        return r | {"at": r["at"].isoformat(timespec="seconds")} if hasattr(r.get("at"), "isoformat") else r

    lanes = [ln | {"record": rec.get(lid, empty), "changed": iso(ln["changed"]) if ln["changed"] else None} for lid, ln in reg.items()]
    lanes.sort(key=lambda ln: (order[ln["status"]], ln["kind"], ln["label"]))
    from . import lane_review

    def stamp(r: dict) -> dict:  # JSON-friendly timestamps
        return {k: (v.isoformat(timespec="seconds") if hasattr(v, "isoformat") else v) for k, v in r.items()}

    props = [stamp(r) for r in lane_review.listing(conn, market, "open")]
    return {"market": market, "lanes": lanes, "allowed": allowed_statuses(), "statuses": list(STATUSES), "proposals": props,
            "review": lane_review.settings(),
            "log": [iso(r) for r in log_rows(conn, limit=200) if r["lane"].startswith(market + ":")][:30]}  # fmt: skip


def text_report(v: dict) -> str:
    L = [f"Lanes · {v['market']} · Trades buy days take: {', '.join(v['allowed'])}"]
    for r in v.get("proposals") or []:
        L.append(f"PROPOSAL #{r['id']}: {r['lane']} {r['current_status']} -> {r['proposed_status']}. {r['summary']}")
    if v.get("proposals"):
        L.append("  (decide with: jineeei lanes --approve ID  |  --dismiss ID --reason ...; nothing changes until you do)")
    L.append(f"{'status':<13}{'lane':<34}{'closed':>7}{'paper avg':>11}{'control':>9}{'trades':>8}  evidence")
    for ln in v["lanes"]:
        r, ev = ln["record"], ln["evidence"]
        pa = f"{r['paper']['avg']:+.2%}" if r["paper"]["avg"] is not None else "-"
        ca = f"{r['control']['avg']:+.2%}" if r["control"]["avg"] is not None else "-"
        tr = f"{r['trades']['n']}" if r["trades"]["n"] else "-"
        bits = []
        if ev.get("check_avg_trade") is not None:
            bits.append(f"check {ev['check_avg_trade']:+.2%}" + (f" ({ev['trades']} trades)" if ev.get("trades") else ""))
        if ev.get("luck_band"):
            bits.append(f"band {ev['luck_band'][0]:+.2%}..{ev['luck_band'][1]:+.2%}")
        if ln["changed"]:
            bits.append(f"set by {ln['changed']['actor']} {str(ln['changed']['at'])[:10]}: {ln['changed']['reason']}")
        elif not ln["registered"]:
            bits.append("not in lanes.toml")
        L.append(f"{ln['status']:<13}{ln['id']:<34}{r['closed']:>7}{pa:>11}{ca:>9}{tr:>8}  {'; '.join(bits)}")
    return "\n".join(L)
