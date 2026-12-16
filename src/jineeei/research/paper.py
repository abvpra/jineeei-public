"""Paper picks: a forward test of the Movers lead rules and of the owner's own selection.

Every week (the week's last session) the lead rules' picks for the next session are written
to `paper_picks` BEFORE anyone knows how they turn out ("algo"), together with the same
number of random liquid stocks ("control"). Until the entry session opens, the owner can mark
the algo picks they would actually buy after their own research ("mine", a subset), with a
note. Then every pick is tracked with real prices:

  entry   the open of the session after the signal day (adjusted for splits/bonuses)
  exits   first close at +target (take profit) or at -stop (stop loss), else the close of the
          `horizon`-th session counting the entry session; round-trip costs deducted

The record compares, on the same batches: all algo picks, the owner's picks, the algo picks
the owner skipped, the random control, and every liquid stock bought the same way. If "mine"
beats "skipped" over many batches, the owner's research adds something; if "algo" beats
"control", the rules do.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from psycopg.types.numeric import FloatLoader

from ..calendars import expected_sessions
from . import data, entry_plan, movers

LEAD_RULES = ("momentum", "post_event", "pre_event")  # the Movers study's check-period leads
TOP = 5  # picks per rule
P_HOLD_SINCE = dt.date(2026, 11, 24)  # owner approval: from this day new paper lists use the p_hold exits (config/exits.toml [paper])
PARAMS = {"target": 0.10, "stop": 0.05, "horizon": 20}
OPENS = {"IN": ("Asia/Kolkata", dt.time(9, 15)), "US": ("America/New_York", dt.time(9, 30))}
ENTRY_GRACE = 3  # sessions to wait for a first bar (suspended stock) before giving up


def float_numeric(conn):
    conn.adapters.register_loader("numeric", FloatLoader)
    return conn


# ----------------------------------------------------------------------------- calendar


def next_session(conn, market: str, d: dt.date) -> dt.date:
    s = expected_sessions(conn, market, d + dt.timedelta(days=1), d + dt.timedelta(days=20))
    return s[0]


def week_end(conn, market: str, d: dt.date) -> bool:
    """True if `d` is the last session of its week (the next session is in a later week)."""
    return next_session(conn, market, d).isocalendar()[:2] != d.isocalendar()[:2]


def now_utc() -> dt.datetime:
    """The clock used for locks (patched in tests)."""
    return dt.datetime.now(dt.UTC)


def opens_at(market: str, day: dt.date) -> dt.datetime:
    tz, t = OPENS[market]
    return dt.datetime.combine(day, t, tzinfo=ZoneInfo(tz))


def last_session(conn, market: str) -> dt.date | None:
    """The newest stored session. The last 45 days are searched first: ohlcv_daily is a compressed hypertable, and an unbounded max() reads every
    yearly chunk (about 0.7 s on HORCRUX, 7 times per Jineeei trades page)."""
    q = "SELECT max(o.trade_date) FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s"
    recent = conn.execute(q + " AND o.trade_date >= current_date - 45", (market,)).fetchone()[0]
    return recent if recent is not None else conn.execute(q, (market,)).fetchone()[0]


# ----------------------------------------------------------------------------- picking

REASON_KEYS = ("mom12_1", "ret5", "excess5", "vol_ratio5", "near_high", "volat")


def _event_info(events: pd.DataFrame | None, symbol: str, as_of: pd.Timestamp) -> dict:
    if events is None or events.empty:
        return {}
    e = events[events["symbol"] == symbol]
    out = {}
    nxt = e[e["event_date"] > as_of].sort_values("event_date").head(1)
    if len(nxt):
        r = nxt.iloc[0]
        out["next_event"] = {"date": r["event_date"].date().isoformat(), "kind": r["kind"],
                             "source": r["source"]}  # fmt: skip
    last = e[(e["event_date"] <= as_of) & (e["event_date"] > as_of - pd.Timedelta(days=8))]
    if len(last):
        r = last.sort_values("event_date").iloc[-1]
        out["last_event"] = {"date": r["event_date"].date().isoformat(), "kind": r["kind"],
                             "source": r["source"]}  # fmt: skip
    return out


def _snapshot(conn, market: str, as_of: dt.date) -> dict | None:
    """Features of the liquid universe at `as_of`'s close (the same ones the study uses)."""
    px = data.prices(market, as_of - dt.timedelta(days=20), as_of, universe=f"{market}_LIQ",
                     history_days=420, conn=conn)  # fmt: skip
    if px.empty:
        return None
    w = movers.wide_frames(px)
    symbols = px.drop_duplicates("instrument_id", keep="last").set_index("instrument_id")["symbol"]
    events, sectors = movers.inputs(conn, market, as_of - dt.timedelta(days=400), as_of)
    f = movers.features(w, events, symbols, sectors, movers.listing_dates(px))
    ts = pd.Timestamp(as_of)
    if ts not in w["close"].index:
        return None
    t = w["close"].index.get_loc(ts)
    close = w["close"].to_numpy(dtype=float)
    ids = np.flatnonzero(w["member"].to_numpy()[t] & np.isfinite(close[t]))
    cols = w["close"].columns
    raw = px[px["trade_date"] == ts].set_index("instrument_id")["close"]
    return {"f": f, "t": t, "ids": ids, "cols": cols, "symbols": symbols, "raw": raw,
            "events": events, "ts": ts,
            "eligible": [symbols[cols[i]] for i in ids]}  # fmt: skip


def _describe(snap: dict, k: int) -> tuple[float, dict]:
    """(raw close, reasons) of the k-th eligible stock."""
    iid = snap["cols"][snap["ids"][k]]
    reasons = {}
    for key in REASON_KEYS:
        if key in snap["f"]:
            v = float(snap["f"][key].iat[snap["t"], snap["ids"][k]])
            reasons[key] = v if np.isfinite(v) else None
    reasons |= _event_info(snap["events"], snap["symbols"][iid], snap["ts"])
    return float(snap["raw"].get(iid, np.nan)), reasons


def latest_picks(conn, market: str, as_of: dt.date, rules=LEAD_RULES, top: int = TOP,
                 chosen: dict[str, list[str]] | None = None) -> dict:  # fmt: skip
    """Picks using data up to `as_of`'s close: each rule's top `top`, or, with `chosen`
    ({rule: [symbols in rank order]}, e.g. from a study run), exactly those. Returns
    {"picks": [{symbol, rules, ranks, close, reasons}], "eligible": [symbols]}."""
    snap = _snapshot(conn, market, as_of)
    if snap is None:
        return {"picks": [], "eligible": []}
    ids, cols, symbols = snap["ids"], snap["cols"], snap["symbols"]
    if len(ids) < movers.MIN_ELIGIBLE:
        return {"picks": [], "eligible": snap["eligible"]}
    pos = {symbols[cols[i]]: k for k, i in enumerate(ids)}
    if chosen is None:
        chosen = {}
        for rule in rules:
            sel = movers.picks(movers.rule_scores(rule, snap["f"], snap["t"], ids), top)
            chosen[rule] = [symbols[cols[ids[k]]] for k in sel]
    by_sym: dict[str, dict] = {}
    for rule, syms in chosen.items():
        for rank, sym in enumerate(syms, 1):
            if sym not in pos:
                continue  # not in today's liquid universe
            if sym not in by_sym:
                close, reasons = _describe(snap, pos[sym])
                by_sym[sym] = {"symbol": sym, "rules": [], "ranks": {}, "close": close,
                               "reasons": reasons}  # fmt: skip
            by_sym[sym]["rules"].append(rule)
            by_sym[sym]["ranks"][rule] = rank
    return {"picks": list(by_sym.values()), "eligible": snap["eligible"]}


WEEKLY = "weekly"


def list_exits(market: str, params: dict | None = None) -> tuple[dict, str]:
    """(list parameters, exit policy) for a new weekly / Recommended list: the fixed target / stop / horizon (`params` over PARAMS), or, when
    config/exits.toml [paper] exits is "p_hold" for the market, hold until profit: the gain as target, no stop, the maximum hold in sessions."""
    from . import exits

    x = exits.load_config(market=market, policy=False)
    if x.get("paper", {}).get("exits", "fixed") == "p_hold":
        h = x["p_hold"]
        return {"target": float(h["gain"]), "stop": 0.0, "horizon": int(h["months"]) * int(h.get("sessions_per_month", exits.SESSIONS_PER_MONTH))}, "p_hold"
    return PARAMS | (params or {}), "fixed"


def list_key(params: dict) -> str:
    return (
        f"t{round(params['target'] * 100)}-s{round(params['stop'] * 100)}-h{int(params['horizon'])}"
    )


def _pct(v: float) -> str:
    return f"{v * 100:g}%"


def list_label(source: str, params: dict, exit_policy: str = "fixed") -> str:
    hz = {5: "1 week", 10: "2 weeks", 20: "1 month", 40: "2 months"}.get(
        int(params["horizon"]), f"{int(params['horizon'])} sessions"
    )
    exits = (f"+{_pct(params['target'])} / "
             f"{'no stop' if not params['stop'] else '−' + _pct(params['stop'])} / {hz}")  # fmt: skip
    if exit_policy == "p_hold":
        exits = f"hold until profit: +{_pct(params['target'])} or the first target / no stop / {hz}"
    name = {WEEKLY: "Weekly lead rules", "pool": "Recommended stocks"}.get(
        source, "From Movers study"
    )
    return f"{name} ({exits})"


def save_list(conn, market: str, signal_date: dt.date, key: str, label: str, source: str,
              params: dict, picks: list[dict], eligible: list[str],
              now: dt.datetime | None = None, entry: str = "E0", exit_policy: str = "fixed") -> dict:  # fmt: skip
    """Creates the list (or adds to it if it exists and hasn't locked): new algo picks, rules
    merged into picks already there, and random control picks topped up to the same count.

    `entry`: "E0" (buy at the entry session's open, the default) or "plan" (the approved entry plan: a limit order below the
    signal close, stored on each pick now; used only when config/entry.toml is approved with a limit variant, else E0).
    `exit_policy`: "fixed" (the list's target / stop / horizon) or "p_hold" (hold until profit: `params` carries the gain as target, no stop
    and the maximum hold in sessions as horizon; each pick's sell level is the lower of entry +gain and its v0 first target)."""
    from . import entry_plan

    eplan = entry_plan.plan(market) if entry == "plan" else None
    if not picks:
        return {"created": False, "added": 0, "reason": "no picks"}
    row = conn.execute(
        "SELECT lock_at FROM paper_batches WHERE market = %s AND signal_date = %s AND list_key = %s",
        (market, signal_date, key)).fetchone()  # fmt: skip
    created = row is None
    if created:
        entry = next_session(conn, market, signal_date)
        if (now or now_utc()) >= opens_at(market, entry):
            raise Locked(
                f"The {signal_date:%d %b} picks were for buying at the {entry:%d %b} open, which has "
                "already passed, so a new list from them would be decided with hindsight. "
                "After tonight's data update the study shows the next session's picks."
            )
        conn.execute(
            """INSERT INTO paper_batches (market, signal_date, list_key, label, source, entry_date,
                   lock_at, target, stop, horizon, cost, rules, entry, entry_plan, exit_policy)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (market, signal_date, key, label, source, entry, opens_at(market, entry),
             params["target"], params["stop"], params["horizon"], movers.COSTS.get(market, 0.002),
             sorted({r for x in picks for r in x["rules"]}), "plan" if eplan else "E0", json.dumps(eplan) if eplan else None, exit_policy),
        )  # fmt: skip
    elif (now or now_utc()) >= row[0]:
        raise Locked(f"The {signal_date} list ({label}) locked when the market opened; "
                     "it can't take new stocks.")  # fmt: skip
    if not created:  # a list keeps the entry it was made with
        got = conn.execute("SELECT entry, entry_plan FROM paper_batches WHERE market = %s AND signal_date = %s AND list_key = %s",
                           (market, signal_date, key)).fetchone()  # fmt: skip
        eplan = got[1] if got and got[0] == "plan" else None
    existing = {r[0]: r[1] for r in conn.execute(
        "SELECT symbol, rules FROM paper_picks WHERE market = %s AND signal_date = %s "
        "AND list_key = %s AND kind = 'algo'", (market, signal_date, key))}  # fmt: skip
    from . import stage

    timing = stage.annotate(conn, market, signal_date, [x["symbol"] for x in picks if x["symbol"] not in existing])
    from . import lanes

    # the lanes behind each new pick are stored with it, so the lane record is point in time
    lane_ids = lanes.for_picks(conn, market, [x for x in picks if x["symbol"] not in existing], signal_date)
    added = 0
    for x in picks:
        if x["symbol"] in existing:
            merged = sorted(set(existing[x["symbol"]]) | set(x["rules"]))
            conn.execute(
                """UPDATE paper_picks SET rules = %s, reasons = reasons || %s
                   WHERE market = %s AND signal_date = %s AND list_key = %s AND symbol = %s
                   AND kind = 'algo'""",
                (merged, json.dumps({"ranks": x["ranks"]}), market, signal_date, key, x["symbol"]),
            )  # fmt: skip
            continue
        ent = entry_plan.pick_entry(conn, market, signal_date, timing.get(x["symbol"]), eplan)  # the limit is fixed now
        conn.execute(
            """INSERT INTO paper_picks (market, signal_date, list_key, symbol, kind, rules, reasons,
                   signal_close, entry_limit, entry_expires) VALUES (%s, %s, %s, %s, 'algo', %s, %s, %s, %s, %s)""",
            (market, signal_date, key, x["symbol"], x["rules"],
             json.dumps({"ranks": x["ranks"], **x["reasons"], "timing": stage.compact(timing.get(x["symbol"])),
                         "lanes": lane_ids.get(x["symbol"], [])}), _num(x["close"]),
             ent and ent["limit"], ent and ent["expires"]),
        )  # fmt: skip
        added += 1
    conn.execute(
        "UPDATE paper_batches SET rules = (SELECT array_agg(DISTINCT r) FROM paper_picks p, "
        "unnest(p.rules) r WHERE p.market = %s AND p.signal_date = %s AND p.list_key = %s "
        "AND p.kind = 'algo') WHERE market = %s AND signal_date = %s AND list_key = %s",
        (market, signal_date, key, market, signal_date, key))  # fmt: skip
    # random control: as many as the algo picks, from liquid stocks not in the list
    taken = {r[0]: r[1] for r in conn.execute(
        "SELECT symbol, kind FROM paper_picks WHERE market = %s AND signal_date = %s "
        "AND list_key = %s", (market, signal_date, key))}  # fmt: skip
    n_algo = sum(k == "algo" for k in taken.values())
    need = n_algo - sum(k == "control" for k in taken.values())
    pool = sorted(set(eligible) - set(taken))
    seed = int(hashlib.sha256(f"{market}{signal_date}{key}{n_algo}".encode()).hexdigest()[:8], 16)
    control = (np.random.default_rng(seed).choice(pool, size=min(need, len(pool)), replace=False)
               if need > 0 and pool else [])  # fmt: skip
    ctl_timing = stage.annotate(conn, market, signal_date, [str(c) for c in control]) if eplan and len(control) else {}
    for sym in control:
        # the control is bought the same way (same plan, its own stage hint) so the comparison stays like for like
        ent = entry_plan.pick_entry(conn, market, signal_date, ctl_timing.get(str(sym)), eplan)
        conn.execute(
            """INSERT INTO paper_picks (market, signal_date, list_key, symbol, kind, entry_limit, entry_expires)
               VALUES (%s, %s, %s, %s, 'control', %s, %s)""",
            (market, signal_date, key, str(sym), ent and ent["limit"], ent and ent["expires"]),
        )
    conn.commit()
    n_control = sum(k == "control" for k in taken.values()) + len(control)
    return {"created": created, "added": added, "algo": n_algo, "control": n_control,
            "signal_date": signal_date, "list_key": key, "label": label,
            "entry_date": next_session(conn, market, signal_date)}  # fmt: skip


def create_batch(conn, market: str, signal_date: dt.date | None = None, rules=LEAD_RULES,
                 top: int = TOP, params: dict | None = None,
                 now: dt.datetime | None = None) -> dict:  # fmt: skip
    """The weekly lead-rules list for `signal_date` (default: the last stored session), with a
    random control. Does nothing if it exists."""
    float_numeric(conn)
    p, pol = list_exits(market, params)
    signal_date = signal_date or last_session(conn, market)
    if signal_date is None:
        return {"created": False, "reason": f"no {market} prices yet"}
    if conn.execute("SELECT 1 FROM paper_batches WHERE market = %s AND signal_date = %s "
                    "AND list_key = %s", (market, signal_date, WEEKLY)).fetchone():  # fmt: skip
        return {"created": False, "reason": "exists", "signal_date": signal_date}
    entry = next_session(conn, market, signal_date)
    if (now or now_utc()) >= opens_at(market, entry):
        return {"created": False, "signal_date": signal_date,
                "reason": f"the {signal_date:%d %b} picks were for the {entry:%d %b} open, which has "
                          "passed; the next list is saved after tonight's data update"}  # fmt: skip
    got = latest_picks(conn, market, signal_date, rules, top)
    if not got["picks"]:
        return {"created": False, "reason": "no picks (universe or history too small)",
                "signal_date": signal_date}  # fmt: skip
    r = save_list(conn, market, signal_date, WEEKLY, list_label(WEEKLY, p, pol), WEEKLY, p,
                  got["picks"], got["eligible"], now=now, exit_policy=pol)  # fmt: skip
    return r | {"algo": r["algo"]}


def from_study(conn, market: str, study: dict, rules: list[str] | None = None) -> dict:
    """Saves a study run's latest picks (all rules, or `rules`) as a list tracked with that
    run's take profit / stop / horizon. The study must be from the last stored session."""
    float_numeric(conn)
    last = last_session(conn, market)
    latest = study.get("latest") or {}
    as_of = dt.date.fromisoformat(str(latest.get("date"))[:10]) if latest.get("date") else None
    if as_of is None or as_of != last:
        raise ValueError(f"This study run is from the {as_of} close but the last stored session "
                         f"is {last}. Run the study again.")  # fmt: skip
    chosen = {r: syms for r, syms in (latest.get("picks") or {}).items()
              if syms and (rules is None or r in rules)
              and not movers.RULES.get(r, {}).get("avoid")}  # fmt: skip
    if not chosen:
        return {"created": False, "added": 0, "reason": "these rules have no picks today"}
    sp = study["params"]
    p = {"target": float(sp["target"]), "stop": float(sp["stop"]), "horizon": int(sp["horizon"])}
    got = latest_picks(conn, market, as_of, chosen=chosen)
    key = list_key(p)
    return save_list(conn, market, as_of, key, list_label("study", p), "study", p,
                     got["picks"], got["eligible"])  # fmt: skip


def from_pool(
    conn, market: str, symbols: list[str] | None = None, now: dt.datetime | None = None
) -> dict:
    """Saves the Recommended pool's chosen stocks (or the given subset of them) from the latest model
    run as a paper list, tracked with the pool's own exits (+10% / -5% / 1 month), next to a random
    control, so the models' picks are checked on what happens next. The run must be for the last
    stored session: an older ranking would be decided with hindsight."""
    float_numeric(conn)
    last = last_session(conn, market)
    row = conn.execute("SELECT as_of, picks FROM pool_runs WHERE market = %s ORDER BY created_at DESC LIMIT 1",
                       (market,)).fetchone()  # fmt: skip
    if row is None:
        raise ValueError("The pool hasn't been ranked yet. Press Rank with the models first.")
    as_of, ranked = row
    if as_of != last:
        raise ValueError(f"The last ranking is from the {as_of} close but the last stored session is {last}. "
                         "Rank again first.")  # fmt: skip
    ranked = [p for p in ranked if p.get("scored") and p.get("chosen")]
    if symbols is not None:
        want = {x.upper() for x in symbols}
        unknown = want - {p["symbol"] for p in ranked}
        if unknown:
            raise ValueError(f"Not among the chosen stocks: {', '.join(sorted(unknown))}.")
        ranked = [p for p in ranked if p["symbol"] in want]
    if not ranked:
        return {"created": False, "added": 0, "reason": "no chosen stocks to send"}
    ranked.sort(key=lambda p: -p["ensemble_pct"])
    p, pol = list_exits(market)
    got = latest_picks(conn, market, as_of, chosen={"recommended": [x["symbol"] for x in ranked]})
    return save_list(conn, market, as_of, "rec-" + ("hold" if pol == "p_hold" else list_key(p)), list_label("pool", p, pol), "pool", p,
                     got["picks"], got["eligible"], now=now, exit_policy=pol)  # fmt: skip


def _num(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 4)


# ----------------------------------------------------------------------------- owner's list


class Locked(Exception):
    """The owner's selection for a batch closed when its entry session opened."""


def delete_list(conn, market: str, signal_date: dt.date, key: str = WEEKLY,
                now: dt.datetime | None = None) -> dict:  # fmt: skip
    """Removes a list and its picks, only until it locks: after the entry session opens the
    list is part of the record (deleting losers later would flatter it)."""
    row = conn.execute("SELECT lock_at, label FROM paper_batches WHERE market = %s "
                       "AND signal_date = %s AND list_key = %s", (market, signal_date, key)).fetchone()  # fmt: skip
    if row is None:
        raise KeyError(f"no {market} list '{key}' for {signal_date}")
    if (now or now_utc()) >= row[0]:
        raise Locked(f"The {signal_date} list ({row[1]}) locked when the market opened; it is "
                     "part of the record now and can't be deleted.")  # fmt: skip
    n = conn.execute("DELETE FROM paper_picks WHERE market = %s AND signal_date = %s "
                     "AND list_key = %s", (market, signal_date, key)).rowcount  # fmt: skip
    conn.execute("DELETE FROM paper_batches WHERE market = %s AND signal_date = %s AND list_key = %s",
                 (market, signal_date, key))  # fmt: skip
    conn.commit()
    return {"deleted": True, "picks": n, "label": row[1]}


def set_owner_pick(conn, market: str, signal_date: dt.date, symbol: str, pick: bool,
                   note: str | None = None, now: dt.datetime | None = None,
                   key: str = WEEKLY) -> dict:  # fmt: skip
    """Adds an algo pick to (or removes it from) the owner's list. Only algo picks of the
    list, and only before the entry session opens."""
    row = conn.execute("SELECT lock_at FROM paper_batches WHERE market = %s AND signal_date = %s "
                       "AND list_key = %s", (market, signal_date, key)).fetchone()  # fmt: skip
    if row is None:
        raise KeyError(f"no {market} list '{key}' for {signal_date}")
    now = now or now_utc()
    if now >= row[0]:
        raise Locked(f"The {signal_date} list locked when the market opened on "
                     f"{row[0].astimezone(ZoneInfo(OPENS[market][0])):%d %b %H:%M}.")  # fmt: skip
    note = (note or "").strip()[:500] or None
    cur = conn.execute(
        """UPDATE paper_picks SET owner_pick = %s,
               owner_note = CASE WHEN %s THEN coalesce(%s, owner_note) ELSE owner_note END,
               owner_picked_at = CASE WHEN %s THEN now() ELSE NULL END
           WHERE market = %s AND signal_date = %s AND list_key = %s AND symbol = %s
             AND kind = 'algo'""",
        (pick, pick, note, pick, market, signal_date, key, symbol),
    )
    if cur.rowcount == 0:
        conn.rollback()
        raise KeyError(f"{symbol} isn't one of the algo picks for {signal_date}")
    conn.commit()
    return {"symbol": symbol, "owner_pick": pick, "note": note}


def set_note(conn, market: str, signal_date: dt.date, symbol: str, note: str,
             key: str = WEEKLY) -> None:  # fmt: skip
    """Notes stay editable after the lock (they don't change the outcome)."""
    cur = conn.execute(
        """UPDATE paper_picks SET owner_note = %s WHERE market = %s AND signal_date = %s
           AND list_key = %s AND symbol = %s AND kind = 'algo'""",
        ((note or "").strip()[:500] or None, market, signal_date, key, symbol),
    )
    if cur.rowcount == 0:
        conn.rollback()
        raise KeyError(f"{symbol} isn't one of the algo picks for {signal_date}")
    conn.commit()


# ----------------------------------------------------------------------------- tracking


def outcome(opens: np.ndarray, closes: np.ndarray, target: float, stop: float, horizon: int,
            cost: float) -> dict | None:  # fmt: skip
    """One trade from a stock's adjusted bars starting at the entry session (row 0). Returns
    None if there is no usable entry bar."""
    if not len(opens) or not np.isfinite(opens[0]) or opens[0] <= 0:
        return None
    c = pd.Series(closes[:horizon]).ffill().to_numpy()
    path = c / opens[0] - 1
    hit_t = np.flatnonzero(path >= target)
    hit_s = np.flatnonzero(path <= -stop) if stop > 0 else np.array([], dtype=int)
    first = min([*hit_t[:1], *hit_s[:1]], default=None)
    n = int(np.isfinite(path).sum())
    out = {"max_up": float(np.nanmax(path)), "max_down": float(np.nanmin(path))}
    if first is not None:
        reason = "target" if len(hit_t) and hit_t[0] == first else "stop"
        return out | {"status": "closed", "exit_idx": int(first), "exit_reason": reason,
                      "ret_net": float(path[first] - cost), "days_held": int(first) + 1}  # fmt: skip
    if n >= horizon:
        return out | {"status": "closed", "exit_idx": horizon - 1, "exit_reason": "time",
                      "ret_net": float(path[horizon - 1] - cost), "days_held": horizon}  # fmt: skip
    return out | {"status": "open", "exit_idx": n - 1, "exit_reason": None,
                  "ret_net": float(path[n - 1] - cost), "days_held": n}  # fmt: skip


def hold_target_pct(conn, market: str, symbol: str, signal_date: dt.date, gain: float) -> float:
    """The sell level of a p_hold pick as a share over its entry: the lower of `gain` and the v0 first target the stock would have had
    (from the bars up to the signal close, so nothing later is used); `gain` when there are too few bars."""
    from . import exits, trades

    xcfg = exits.load_config(market=market, as_policy="p_hold")
    xcfg["levels"]["t1_gain"] = float(gain)
    bars = trades.load_bars(conn, market, symbol, signal_date, n=300, adjust=True)
    if len(bars) < 30:
        return float(gain)
    ind = exits.indicators(bars, xcfg)
    return float(exits.make_levels(ind, len(ind) - 1, 100.0, xcfg)["t1"]) / 100.0 - 1.0


def track(conn, market: str) -> dict:
    """Rule-based outcomes for every pick, then the owner's own exits for his picks."""
    done = _track_rules(conn, market)
    done["my_trades"] = my_track(conn, market)
    return done


def _track_rules(conn, market: str) -> dict:
    """Updates every unfinished pick (and each batch's whole-universe baseline once its
    holding period is over) from stored prices."""
    float_numeric(conn)
    last = last_session(conn, market)
    batches = data.query(
        """SELECT b.* FROM paper_batches b WHERE b.market = %(m)s AND (b.universe_n IS NULL OR
             EXISTS (SELECT 1 FROM paper_picks p WHERE p.market = b.market
                     AND p.signal_date = b.signal_date AND p.list_key = b.list_key
                     AND p.status IN ('pending', 'open')))
           ORDER BY signal_date, list_key""",
        {"m": market}, conn,
    )  # fmt: skip
    done = {"batches": len(batches), "updated": 0, "baselines": 0}
    if batches.empty or last is None:
        return done
    for b in batches.itertuples():
        entry = pd.Timestamp(b.entry_date)
        if last < b.entry_date:
            continue
        end = b.entry_date + dt.timedelta(days=int(b.horizon * 2.2) + 20)
        picks = data.query(
            "SELECT id, symbol, entry_limit, entry_expires FROM paper_picks WHERE market = %(m)s AND signal_date = %(s)s "
            "AND list_key = %(k)s AND status IN ('pending', 'open')",
            {"m": market, "s": b.signal_date, "k": b.list_key}, conn)  # fmt: skip
        px = (data.prices(market, b.entry_date, min(end, last), symbols=list(picks["symbol"]),
                          conn=conn) if len(picks) else pd.DataFrame())  # fmt: skip
        sessions_since = len(expected_sessions(conn, market, b.entry_date, last))
        for pk in picks.itertuples():
            s = px[px["symbol"] == pk.symbol].sort_values("trade_date") if len(px) else px
            s = s[s["trade_date"] >= entry] if len(s) else s
            first_ok = len(s) and (s["trade_date"].iloc[0] - entry).days <= ENTRY_GRACE * 2
            if not first_ok:
                status = "no_entry" if sessions_since > ENTRY_GRACE else "pending"
                conn.execute("UPDATE paper_picks SET status = %s, updated_at = now() WHERE id = %s",
                             (status, pk.id))  # fmt: skip
                continue
            raw_entry = float(s["open"].iloc[0])
            if pk.entry_limit is not None and not pd.isna(pk.entry_limit):
                # the approved entry plan: a limit set from the signal close, filled at the limit (or at the open if the stock
                # gaps below it) on the first valid session that touches it; never touched = no fill, counted, not a trade
                w = s[s["trade_date"] <= pd.Timestamp(pk.entry_expires)]
                f = entry_plan.fill(w["open"].to_numpy(dtype=float), w["low"].to_numpy(dtype=float), float(pk.entry_limit))
                if f is None:
                    status = "no_fill" if last >= pk.entry_expires else "pending"
                    conn.execute("UPDATE paper_picks SET status = %s, updated_at = now() WHERE id = %s", (status, pk.id))
                    continue
                k0, raw_entry = f
                s = s.iloc[k0:]
            opens = (s["open"] * s["adj_factor"]).to_numpy(dtype=float, copy=True)
            closes = s["adj_close"].to_numpy(dtype=float)
            if pk.entry_limit is not None and not pd.isna(pk.entry_limit):
                opens[0] = raw_entry * float(s["adj_factor"].iloc[0])
            target = float(b.target)
            if b.exit_policy == "p_hold":
                target = hold_target_pct(conn, market, pk.symbol, b.signal_date, target)
            r = outcome(
                opens, closes, target, float(b.stop), int(b.horizon), float(b.cost)
            )
            if r is None:
                continue
            ex = s.iloc[r["exit_idx"]]
            conn.execute(
                """UPDATE paper_picks SET status = %s, entry_date = %s, entry_price = %s,
                       exit_date = %s, exit_price = %s, exit_reason = %s, ret_net = %s,
                       days_held = %s, max_up = %s, max_down = %s, updated_at = now()
                   WHERE id = %s""",
                (r["status"], s["trade_date"].iloc[0].date(), _num(raw_entry),
                 ex["trade_date"].date() if r["status"] == "closed" else None,
                 _num(ex["close"]) if r["status"] == "closed" else None, r["exit_reason"],
                 round(r["ret_net"], 6), r["days_held"], round(r["max_up"], 6),
                 round(r["max_down"], 6), pk.id),
            )  # fmt: skip
            done["updated"] += 1
        if b.universe_n is None and b.exit_policy == "p_hold" and sessions_since >= b.horizon:
            conn.execute("UPDATE paper_batches SET universe_n = 0 WHERE market = %s AND signal_date = %s AND list_key = %s",
                         (market, b.signal_date, b.list_key))  # no whole-universe baseline for a per-stock sell level
            continue
        if b.universe_n is None and sessions_since >= b.horizon:
            base = universe_baseline(conn, market, b)
            if base:
                conn.execute(
                    """UPDATE paper_batches SET universe_n = %s, universe_avg = %s,
                           universe_win = %s WHERE market = %s AND signal_date = %s
                           AND list_key = %s""",
                    (base["n"], round(base["avg"], 6), round(base["win"], 4), market,
                     b.signal_date, b.list_key),
                )  # fmt: skip
                done["baselines"] += 1
    conn.commit()
    return done


def universe_baseline(conn, market: str, b) -> dict | None:
    """Every stock in the liquid universe on the signal day, bought and sold the same way."""
    end = b.entry_date + dt.timedelta(days=int(b.horizon * 2.2) + 20)
    px = data.prices(market, b.signal_date, end, universe=f"{market}_LIQ", conn=conn)
    if px.empty:
        return None
    members = set(px.loc[(px["trade_date"] == pd.Timestamp(b.signal_date)) & px["in_universe"],
                         "instrument_id"])  # fmt: skip
    rets = []
    for iid, s in px[px["instrument_id"].isin(members)].groupby("instrument_id"):
        s = s[s["trade_date"] >= pd.Timestamp(b.entry_date)].sort_values("trade_date")
        r = outcome((s["open"] * s["adj_factor"]).to_numpy(dtype=float),
                    s["adj_close"].to_numpy(dtype=float), float(b.target), float(b.stop),
                    int(b.horizon), float(b.cost))  # fmt: skip
        if r and r["status"] == "closed":
            rets.append(r["ret_net"])
    if not rets:
        return None
    a = np.array(rets)
    return {"n": len(a), "avg": float(a.mean()), "win": float((a > 0).mean())}


# ----------------------------------------------------------------------------- my exits
#
# The owner's own handling of a stock in his list, next to the rule-based outcome:
#   entry   his buy price if he typed one, else the entry session's open
#   exits   each of take profit / stop loss / time limit is Auto (the rule closes it at that
#           day's close) or Manual (it waits for him); a manual close is a date and the price
#           he typed. Whatever comes first wins; a manual close on a day beats that day's
#           close-based exits (it happened during the session).
#   switch  turning an exit back to Auto takes effect from the next session (no hindsight);
#           switches set before the buying day's open apply from the start.

MY_EXITS = ("target", "stop", "time")


def _auto_on(auto: dict, name: str, day: dt.date, entry_lock: dt.datetime, market: str) -> bool:
    """Whether exit `name` was on Auto at `day`'s close. The last change applies from the next
    session (before that the opposite setting held), so a change never rewrites the past."""
    a = (auto or {}).get(name) or {}
    on = bool(a.get("on", True))
    since = a.get("since")
    if not since:
        return on
    t = pd.Timestamp(since).to_pydatetime()
    if t < entry_lock:
        return on
    return on if day > t.astimezone(ZoneInfo(OPENS[market][0])).date() else not on


def my_outcome(bars: pd.DataFrame, entry_price: float, target: float, stop: float, horizon: int,
               cost: float, auto: dict, close_date: dt.date | None, close_price: float | None,
               entry_lock: dt.datetime, market: str) -> dict:  # fmt: skip
    """`bars`: the stock's sessions from the entry session on (trade_date, close, adj_factor)."""
    if bars.empty or not entry_price:
        return {"status": "pending"}
    f0 = float(bars["adj_factor"].iloc[0])
    rel = lambda price, f: price * f / (entry_price * f0) - 1
    for i, row in enumerate(bars.itertuples()):
        day = row.trade_date.date()
        if close_date and day >= close_date:
            f = float(row.adj_factor) if day == close_date else f0
            return {"status": "closed", "reason": "manual", "date": close_date, "price": close_price,
                    "ret": rel(close_price, f) - cost, "days": i + 1}  # fmt: skip
        r = rel(float(row.close), float(row.adj_factor))
        for name, hit in (("target", r >= target), ("stop", stop > 0 and r <= -stop),
                          ("time", i + 1 >= horizon)):  # fmt: skip
            if hit and _auto_on(auto, name, day, entry_lock, market):
                return {"status": "closed", "reason": name, "date": day, "price": float(row.close),
                        "ret": r - cost, "days": i + 1}  # fmt: skip
    if close_date:  # closed by hand after the last stored session
        return {"status": "closed", "reason": "manual", "date": close_date, "price": close_price,
                "ret": rel(close_price, float(bars["adj_factor"].iloc[-1])) - cost,
                "days": len(bars) + 1}  # fmt: skip
    last = bars.iloc[-1]
    return {"status": "open", "reason": None, "date": None, "price": None,
            "ret": rel(float(last["close"]), float(last["adj_factor"])) - cost, "days": len(bars)}  # fmt: skip


def my_track(conn, market: str) -> int:
    """Recomputes the owner's own trades (all his picks; cheap and deterministic)."""
    rows = data.query(
        """SELECT p.id, p.symbol, p.entry_date, p.entry_price, p.my_entry_price, p.my_auto,
                  p.my_close_date, p.my_close_price, b.entry_date AS b_entry, b.target, b.stop,
                  b.horizon, b.cost, b.lock_at
           FROM paper_picks p JOIN paper_batches b USING (market, signal_date, list_key)
           WHERE p.market = %(m)s AND p.owner_pick AND p.kind = 'algo'""",
        {"m": market}, conn)  # fmt: skip
    if rows.empty:
        return 0
    last = last_session(conn, market)
    start = min(rows["b_entry"])
    px = data.prices(market, start, last, symbols=list(rows["symbol"].unique()), conn=conn) \
        if last and last >= start else pd.DataFrame()  # fmt: skip
    for r in rows.itertuples():
        entry_day = r.entry_date or r.b_entry
        bars = (px[(px["symbol"] == r.symbol) & (px["trade_date"] >= pd.Timestamp(entry_day))]
                .sort_values("trade_date") if len(px) else pd.DataFrame())  # fmt: skip
        entry = r.my_entry_price if pd.notna(r.my_entry_price) else r.entry_price
        if pd.isna(entry) and len(bars):  # not tracked yet: the entry session's open
            entry = bars["open"].iloc[0]
        o = my_outcome(bars, float(entry) if pd.notna(entry) else None, float(r.target),
                       float(r.stop), int(r.horizon), float(r.cost), r.my_auto or {},
                       r.my_close_date if pd.notna(r.my_close_date) else None,
                       float(r.my_close_price) if pd.notna(r.my_close_price) else None,
                       pd.Timestamp(r.lock_at).to_pydatetime(), market)  # fmt: skip
        conn.execute(
            """UPDATE paper_picks SET my_status = %s, my_exit_reason = %s, my_exit_date = %s,
                   my_exit_price = %s, my_ret_net = %s, my_days_held = %s WHERE id = %s""",
            (o["status"], o.get("reason"), o.get("date"), _num(o.get("price")),
             None if o.get("ret") is None else round(o["ret"], 6), o.get("days"), r.id),
        )  # fmt: skip
    conn.commit()
    return len(rows)


def set_my_trade(conn, market: str, signal_date: dt.date, symbol: str, key: str = WEEKLY, *,
                 entry_price: float | None = None, clear_entry: bool = False,
                 auto: dict[str, bool] | None = None, close_date: dt.date | None = None,
                 close_price: float | None = None, reopen: bool = False,
                 now: dt.datetime | None = None) -> dict:  # fmt: skip
    """Changes the owner's own handling of one of his picks: buy price, Auto/Manual switches,
    a manual close (date + price) or undoing it."""
    float_numeric(conn)
    row = conn.execute(
        """SELECT p.owner_pick, p.my_auto, p.my_status, b.entry_date, p.my_close_date,
                  p.my_exit_date, p.my_exit_reason
           FROM paper_picks p JOIN paper_batches b USING (market, signal_date, list_key)
           WHERE p.market = %s AND p.signal_date = %s AND p.list_key = %s AND p.symbol = %s
             AND p.kind = 'algo'""", (market, signal_date, key, symbol)).fetchone()  # fmt: skip
    if row is None or not row[0]:
        raise KeyError(f"{symbol} isn't in your list for {signal_date}")
    my_auto, my_status, entry_date = dict(row[1] or {}), row[2], row[3]
    now = now or now_utc()
    today = now.astimezone(ZoneInfo(OPENS[market][0])).date()
    if entry_price is not None or clear_entry:
        conn.execute("UPDATE paper_picks SET my_entry_price = %s WHERE market = %s AND signal_date = %s "
                     "AND list_key = %s AND symbol = %s AND kind = 'algo'",
                     (None if clear_entry else entry_price, market, signal_date, key, symbol))  # fmt: skip
    if auto:
        for name, on in auto.items():
            if name not in MY_EXITS:
                raise ValueError(f"unknown exit '{name}'")
            cur = my_auto.get(name) or {"on": True}
            if bool(cur.get("on", True)) != bool(on):
                my_auto[name] = {"on": bool(on), "since": now.isoformat()}
        conn.execute("UPDATE paper_picks SET my_auto = %s WHERE market = %s AND signal_date = %s "
                     "AND list_key = %s AND symbol = %s AND kind = 'algo'",
                     (json.dumps(my_auto), market, signal_date, key, symbol))  # fmt: skip
    if close_date is not None:
        if close_price is None or close_price <= 0:
            raise ValueError("Enter the price you sold at.")
        if close_date < entry_date:
            raise ValueError(f"The trade starts on {entry_date}; it can't close before that.")
        if close_date > today:
            raise ValueError("The close date can't be in the future.")
        if my_status == "closed" and row[6] != "manual" and row[5] and row[5] < close_date:
            raise Locked(f"This trade already closed automatically on {row[5]} ({row[6]}). "
                         "Set that exit to Manual if you want to close it yourself later.")  # fmt: skip
        conn.execute("UPDATE paper_picks SET my_close_date = %s, my_close_price = %s, "
                     "my_closed_at = now() WHERE market = %s AND signal_date = %s AND list_key = %s "
                     "AND symbol = %s AND kind = 'algo'",
                     (close_date, close_price, market, signal_date, key, symbol))  # fmt: skip
    if reopen:
        conn.execute("UPDATE paper_picks SET my_close_date = NULL, my_close_price = NULL, "
                     "my_closed_at = NULL WHERE market = %s AND signal_date = %s AND list_key = %s "
                     "AND symbol = %s AND kind = 'algo'", (market, signal_date, key, symbol))  # fmt: skip
    conn.commit()
    my_track(conn, market)
    out = conn.execute(
        """SELECT my_status, my_exit_reason, my_ret_net, my_entry_price, my_auto FROM paper_picks
           WHERE market = %s AND signal_date = %s AND list_key = %s AND symbol = %s
           AND kind = 'algo'""", (market, signal_date, key, symbol)).fetchone()  # fmt: skip
    return {"symbol": symbol, "status": out[0], "reason": out[1], "ret": out[2],
            "entry_price": out[3], "auto": out[4]}  # fmt: skip


# ----------------------------------------------------------------------------- record

GROUPS = {
    "algo": "All algo picks",
    "mine": "My picks",
    "skipped": "Algo picks I skipped",
    "control": "Random control",
}


def _stats(df: pd.DataFrame) -> dict:
    closed = df[df["status"] == "closed"]
    open_ = df[df["status"] == "open"]
    r = closed["ret_net"].astype(float)
    return {
        "picks": len(df), "closed": len(closed), "open": len(open_),
        "waiting": int((df["status"] == "pending").sum()),
        "no_entry": int((df["status"] == "no_entry").sum()),
        "no_fill": int((df["status"] == "no_fill").sum()),
        "avg": float(r.mean()) if len(r) else None,
        "median": float(r.median()) if len(r) else None,
        "win": float((r > 0).mean()) if len(r) else None,
        "target": float((closed["exit_reason"] == "target").mean()) if len(r) else None,
        "stop": float((closed["exit_reason"] == "stop").mean()) if len(r) else None,
        "open_avg": float(open_["ret_net"].astype(float).mean()) if len(open_) else None,
    } | _marked(df)  # fmt: skip


def _marked(df: pd.DataFrame) -> dict:
    """What the closed average hides when a policy only closes winners (p_hold): every traded pick counts, the open ones at their last close.
    `hit` / `hit_of` = picks that reached the target of those that could trade (not `no_entry` / `no_fill`; a list of 10 reads x/10),
    `hit_days` = median sessions it took them, `mtm_avg` = average of closed (their result) and open picks (their mark at the last close, which the
    tracker keeps in ret_net), `under_water` = open picks below their buy price now, `worst_open_dd` = the deepest drop below the buy price any open
    pick has had since entry (its max_down), `worst_open_mark` = the lowest mark among the open picks today."""
    col = lambda name: df[name].astype(float) if name in df.columns else pd.Series(np.nan, index=df.index)  # fmt: skip
    st = df["status"]
    closed, open_ = st == "closed", st == "open"
    hit = closed & (df["exit_reason"] == "target")
    ret, down, days = col("ret_net"), col("max_down"), col("days_held")
    traded = ret[closed | open_].dropna()
    return {
        "hit": int(hit.sum()), "hit_of": int(len(df) - (st.isin(["no_entry", "no_fill"])).sum()),
        "hit_days": float(days[hit].median()) if hit.any() and days[hit].notna().any() else None,
        "mtm_avg": float(traded.mean()) if len(traded) else None,
        "under_water": int((ret[open_] < 0).sum()),
        "worst_open_dd": float(down[open_].min()) if open_.any() and down[open_].notna().any() else None,
        "worst_open_mark": float(ret[open_].min()) if open_.any() and ret[open_].notna().any() else None,
    }  # fmt: skip


def p_hold_summary(conn, market: str, batches: pd.DataFrame, algo_all: pd.DataFrame, ctrl_all: pd.DataFrame,
                   since: dt.date | None = None) -> dict:
    """The p_hold lists since the switch, algo vs random control vs the market's benchmark (NIFTY 500 / SPY, config/returns.toml). Only winners
    close under p_hold, so the closed average is biased up: the comparison is the mark-to-market average of every traded pick (open ones at the
    last close). The benchmark is held over each list's own days, from the open of its entry day to the benchmark's last close, with the list's
    round-trip cost taken off, so it is like for like; `excess` = the average over lists of (group - benchmark), lists with no traded pick or no
    benchmark rows for their window left out."""
    from . import returns

    since = since or P_HOLD_SINCE
    sel = batches[(batches["exit_policy"] == "p_hold") & (pd.to_datetime(batches["signal_date"]).dt.date >= since)]
    keys = set(sel["lst"])
    a, c = algo_all[algo_all["lst"].isin(keys)], ctrl_all[ctrl_all["lst"].isin(keys)]
    out = {"since": str(since), "lists": len(sel), "algo": _stats(a), "control": _stats(c), "bench": None}
    if sel.empty:
        return out
    cfg = returns.load_config()
    entries = pd.to_datetime(sel["entry_date"])
    bars = returns.benchmark_bars(conn, market, entries.min().date(), now_utc().date(), cfg)
    if not len(bars):
        return out
    last = bars.index.max()
    rows = []
    for b in sel.itertuples():
        w = returns.bench_window(bars, b.entry_date, last) if pd.Timestamp(b.entry_date) <= last else None
        if not w:
            continue
        bret = w["exit"] / w["entry"] - 1 - float(b.cost)
        rec = {"lst": b.lst, "bench": bret}
        for name, grp in (("algo", a), ("control", c)):
            m = _marked(grp[grp["lst"] == b.lst])["mtm_avg"]
            rec[name] = m
            rec[name + "_x"] = None if m is None else m - bret
        rows.append(rec)
    if rows:
        d = pd.DataFrame(rows)
        mean = lambda col: None if d[col].dropna().empty else float(d[col].dropna().mean())  # fmt: skip
        out["bench"] = {"name": returns.benchmark_name(cfg, market), "lists": len(d), "avg": mean("bench"),
                        "algo_excess": mean("algo_x"), "control_excess": mean("control_x"),
                        "last": str(last.date())}  # fmt: skip
    return out


def record(conn, market: str) -> dict:
    """Comparison of the groups: all algo picks and the random control over every list; the
    owner's picks; and the algo picks he skipped in the lists he picked from (same days as his)."""
    float_numeric(conn)
    picks = data.query(
        "SELECT * FROM paper_picks WHERE market = %(m)s ORDER BY signal_date DESC, kind, symbol",
        {"m": market}, conn)  # fmt: skip
    batches = data.query(
        "SELECT * FROM paper_batches WHERE market = %(m)s "
        "ORDER BY signal_date DESC, (list_key = 'weekly') DESC, list_key",
        {"m": market}, conn)  # fmt: skip
    if picks.empty:
        return {"groups": {}, "all_batches": {}, "batches": [], "rules": [], "p_hold": None}
    picks["lst"] = picks["signal_date"].astype(str) + "|" + picks["list_key"]
    batches["lst"] = batches["signal_date"].astype(str) + "|" + batches["list_key"]
    algo_all = picks[picks["kind"] == "algo"]
    ctrl_all = picks[picks["kind"] == "control"]
    held = set(batches.loc[batches["exit_policy"] != "fixed", "lst"])  # p_hold lists: same picks as a fixed list, other exits: not in the totals
    algo, ctrl = algo_all[~algo_all["lst"].isin(held)], ctrl_all[~ctrl_all["lst"].isin(held)]
    taken = set(algo.loc[algo["owner_pick"], "lst"])
    in_taken = lambda d: d[d["lst"].isin(taken)]
    # all algo / control: every list; skipped: the lists you picked from (same days as yours)
    groups = {
        "algo": _stats(algo),
        "mine": _stats(algo[algo["owner_pick"]]),
        "skipped": _stats(in_taken(algo[~algo["owner_pick"]])),
        "control": _stats(ctrl),
    }
    mine = algo[algo["owner_pick"]]
    groups["mine_exits"] = _stats(pd.DataFrame({
        "status": mine["my_status"].fillna("pending"), "ret_net": mine["my_ret_net"],
        "exit_reason": mine["my_exit_reason"]}))  # fmt: skip
    groups["mine_exits"]["manual"] = int((mine["my_exit_reason"] == "manual").sum())
    closed_b = batches[batches["universe_avg"].notna()]
    groups["universe"] = {"batches": len(closed_b),
                          "avg": float(closed_b["universe_avg"].mean()) if len(closed_b) else None,
                          "win": float(closed_b["universe_win"].mean()) if len(closed_b) else None}  # fmt: skip
    all_b = batches[batches["universe_avg"].notna()]
    all_batches = {"algo": _stats(algo), "control": _stats(ctrl),
                   "universe": {"batches": len(all_b),
                                "avg": float(all_b["universe_avg"].mean()) if len(all_b) else None}}  # fmt: skip
    # mine vs algo, batch by batch (closed picks only)
    paired = []
    for d in sorted(taken):
        a = algo[(algo["lst"] == d) & (algo["status"] == "closed")]["ret_net"]
        m = algo[(algo["lst"] == d) & algo["owner_pick"] & (algo["status"] == "closed")]["ret_net"]  # fmt: skip
        if len(a) and len(m):
            paired.append(float(m.mean() - a.mean()))
    rules = []
    for rule in sorted({r for rs in algo["rules"] for r in rs}):
        sub = algo[algo["rules"].apply(lambda rs, rule=rule: rule in rs)]
        rules.append({"rule": rule, "label": movers.RULES.get(rule, {}).get("label", "Before the rally (mover model)"
                                                                        if rule.startswith("mover_") else rule)}
                     | _stats(sub))  # fmt: skip
    by_stage = []
    stg = algo["reasons"].apply(lambda r: ((r or {}).get("timing") or {}).get("stage"))
    from . import stage as stage_mod

    for key, label in stage_mod.LABELS.items():
        sub = algo[stg == key]
        if len(sub):
            by_stage.append({"stage": key, "label": label} | _stats(sub))
    no_stage = int(stg.isna().sum())
    blist = []
    for b in batches.itertuples():
        a = algo_all[algo_all["lst"] == b.lst]
        c = ctrl_all[ctrl_all["lst"] == b.lst]
        blist.append({
            "signal_date": str(b.signal_date)[:10], "entry_date": str(b.entry_date)[:10],
            "list_key": b.list_key, "label": b.label, "source": b.source, "exit_policy": b.exit_policy,
            "algo": _stats(a), "mine": _stats(a[a["owner_pick"]]), "control": _stats(c),
            "universe_avg": None if pd.isna(b.universe_avg) else float(b.universe_avg),
        })  # fmt: skip
    # the record splits by entry type (focus plan step 3): lists bought at the open (E0) and lists using the approved limit plan
    ent_of = dict(zip(batches["lst"], batches["entry"], strict=False))
    by_entry = {}
    for e in ("E0", "plan"):
        a_e, c_e = algo[algo["lst"].map(ent_of) == e], ctrl[ctrl["lst"].map(ent_of) == e]
        if len(a_e):
            by_entry[e] = {"algo": _stats(a_e), "control": _stats(c_e)}
    return {
        "groups": groups, "all_batches": all_batches, "rules": rules, "batches": blist,
        "by_stage": by_stage, "no_stage": no_stage, "by_entry": by_entry,
        "paired": {"batches": len(paired), "mine_better": int(sum(x > 0 for x in paired)),
                   "avg_diff": float(np.mean(paired)) if paired else None},
        "p_hold": p_hold_summary(conn, market, batches, algo_all, ctrl_all),
    }  # fmt: skip


def lane_record(conn, market: str, recipe: str, like: str | None = None) -> dict:
    """The paper shadow of a lane (hub plan): every run's top picks as saved before the outcome was known, and their
    random control, over all the lane's lists."""
    float_numeric(conn)
    picks = data.query("SELECT * FROM paper_picks WHERE market = %(m)s AND list_key LIKE %(k)s",
                       {"m": market, "k": like or f"lane-{recipe}-%"}, conn)  # fmt: skip
    if picks.empty:
        return {"lists": 0, "algo": _stats(picks.assign(status=[], ret_net=[], exit_reason=[])), "control": None}
    algo, ctrl = picks[picks["kind"] == "algo"], picks[picks["kind"] == "control"]
    return {"lists": int(picks["signal_date"].nunique()), "algo": _stats(algo), "control": _stats(ctrl)}


def batch_detail(conn, market: str, signal_date: dt.date, key: str = WEEKLY) -> dict | None:
    float_numeric(conn)
    q = {"m": market, "s": signal_date, "k": key}
    b = data.query("SELECT * FROM paper_batches WHERE market = %(m)s AND signal_date = %(s)s "
                   "AND list_key = %(k)s", q, conn)  # fmt: skip
    if b.empty:
        return None
    rows = data.query(
        "SELECT * FROM paper_picks WHERE market = %(m)s AND signal_date = %(s)s "
        "AND list_key = %(k)s ORDER BY kind, symbol", q, conn)  # fmt: skip
    batch = b.iloc[0].to_dict()
    batch["lock_at"] = pd.Timestamp(batch["lock_at"]).isoformat()
    batch["locked"] = now_utc() >= pd.Timestamp(batch["lock_at"]).to_pydatetime()
    picks = rows.to_dict("records")
    for r in picks:
        if r.get("owner_picked_at") is not None and not isinstance(r["owner_picked_at"], str):
            r["owner_picked_at"] = (
                None
                if pd.isna(r["owner_picked_at"])
                else pd.Timestamp(r["owner_picked_at"]).isoformat()
            )
    return {"batch": batch, "picks": picks}
