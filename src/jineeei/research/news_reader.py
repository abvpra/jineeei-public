"""News reader (ML brain plan Step 3): a local model turns each headline into numbers; LightGBM stays the brain.

  classify   Ollama (or the Anthropic API) labels an item `{type, sentiment -2..+2, confidence}` into `news_labels`.
             Resumable (labels are keyed by item and model), newest first, skipped cleanly when the reader is off.
  bakeoff    the same random sample labelled by each candidate model: seconds per item, parse failures, and how often
             the models agree. The owner's spot-check page then says which one is right.
  spot-check the owner marks labels right or wrong (`news_label_checks`); accuracy per model.
  features   labels of the last 1-5 sessions per stock-day (`news_features_daily`): type counts, sentiment, the day's
             reaction and the market-wide mean sentiment. An item counts from the session it could first be traded:
             after the close it counts from the next session.
  decay      the news effect by age (day 0, +1, +2, ... after the item), signed by sentiment, against a shuffled band.
             Only news after the model's knowledge cutoff is used, so the model can't have learned the outcome.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import re
import time
import tomllib
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests

from ..config import CONFIG_DIR

log = logging.getLogger(__name__)

TYPES = ["results", "order_win", "guidance", "mna", "management_change", "pledge", "fund_raise", "dividend_buyback",
         "legal_regulatory", "credit_rating", "routine"]  # fmt: skip
TZ = {"IN": "Asia/Kolkata", "US": "America/New_York"}
CLOSE = {"IN": dt.time(15, 30), "US": dt.time(16, 0)}
FEATURE_TYPES = {  # feature column suffix -> label types
    "results": ("results",), "order": ("order_win",), "guidance": ("guidance",), "dilution": ("fund_raise",),
    "legal": ("legal_regulatory",), "rating": ("credit_rating",), "mgmt": ("management_change",), "mna": ("mna",),
}  # fmt: skip
FEATURE_COLS = ["llm_n5", "llm_sent_mean5", "llm_sent_min5", "llm_sent_max5", "llm_pos5", "llm_neg5",
                *[f"llm_{k}5" for k in FEATURE_TYPES], "llm_sent_day", "llm_react", "llm_mkt_sent"]  # fmt: skip

PROMPT = (
    "You read one stock-market news item and label it for its effect on the company's share price.\n"
    "Reply with JSON only: {\"type\": <one of the types>, \"sentiment\": <integer -2..2>, \"confidence\": <0..1>}.\n"
    "Types: results (quarterly/annual results), order_win (orders, contracts, approvals won), guidance (outlook, "
    "forecasts, targets), mna (acquisition, merger, stake sale, demerger), management_change (CEO/CFO/auditor/director "
    "joins or leaves), pledge (promoter share pledge or invocation), fund_raise (QIP, rights, preferential issue, OFS, "
    "debt raise, dilution), dividend_buyback (dividend, bonus, split, buyback), legal_regulatory (court, probe, penalty, "
    "licence, recall, regulator), credit_rating (rating action), routine (meeting intimation, trading window, "
    "compliance certificates, anything with no price effect).\n"
    "Sentiment: -2 strongly negative, -1 negative, 0 neutral or unclear, +1 positive, +2 strongly positive, for the "
    "stock's price. Be sparing with +-2. Routine items are 0."
)


class ReaderError(RuntimeError):
    """The reader could not label one item (server down, bad reply)."""


# ------------------------------------------------------------------ config
def load_config(path=None) -> dict:
    with open(path or CONFIG_DIR / "news_reader.toml", "rb") as f:
        cfg = tomllib.load(f)
    cfg["backend"] = os.environ.get("READER_BACKEND", cfg.get("backend", "ollama"))
    cfg["ollama_url"] = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    return cfg


def knowledge_cutoff(model: str, cfg: dict | None = None) -> dt.date | None:
    """The date the model's training data ends (config, approximate); news after it can't have been learned."""
    cfg = cfg or load_config()
    v = (cfg.get("models") or {}).get(model)
    return dt.date.fromisoformat(v) if v else None


# ------------------------------------------------------------------ parsing
def parse_label(text: str) -> dict:
    """The first JSON object in a reply -> {type, sentiment, confidence}; raises ReaderError when unusable."""
    m = re.search(r"\{.*?\}", text or "", re.DOTALL)
    if not m:
        raise ReaderError(f"no JSON in reply: {(text or '')[:80]!r}")
    try:
        d = json.loads(m.group(0))
        typ = str(d["type"]).strip().lower().replace(" ", "_").replace("/", "_")
        sent = round(float(d["sentiment"]))
    except (ValueError, KeyError, TypeError) as e:
        raise ReaderError(f"bad JSON in reply: {m.group(0)[:80]!r}") from e
    if typ not in TYPES:
        raise ReaderError(f"unknown type {typ!r}")
    try:
        conf = float(d.get("confidence", 0.5))
    except (ValueError, TypeError):
        conf = 0.5
    return {"type": typ, "sentiment": max(-2, min(2, sent)), "confidence": max(0.0, min(1.0, conf))}


def item_text(headline: str | None, summary: str | None, max_chars: int = 700) -> str:
    text = (headline or "").strip()
    if summary and summary.strip() and summary.strip() != text:
        text += "\n" + summary.strip()
    return text[:max_chars]


# ------------------------------------------------------------------ readers
@dataclass
class OllamaReader:
    model: str
    url: str = "http://localhost:11434"
    timeout: float = 60
    name: str = "ollama"

    def available(self) -> tuple[bool, str]:
        try:
            r = requests.get(f"{self.url}/api/tags", timeout=3)
            r.raise_for_status()
            have = [m["name"] for m in r.json().get("models", [])]
        except (requests.RequestException, ValueError):
            return False, f"Ollama is not answering at {self.url}"
        if self.model not in have and f"{self.model}:latest" not in have:
            return False, f"model {self.model} isn't pulled (ollama pull {self.model}); have: {', '.join(have) or 'none'}"
        return True, ""

    def label(self, text: str) -> dict:
        body = {
            "model": self.model, "stream": False, "think": False, "format": "json",
            "options": {"temperature": 0, "num_predict": 80},
            "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": text}],
        }  # fmt: skip
        try:
            r = requests.post(f"{self.url}/api/chat", json=body, timeout=self.timeout)
            r.raise_for_status()
            return parse_label(r.json().get("message", {}).get("content", ""))
        except (requests.RequestException, ValueError) as e:
            if isinstance(e, ReaderError):
                raise
            raise ReaderError(f"{type(e).__name__}: {e}"[:200]) from e


@dataclass
class AnthropicReader:
    model: str
    timeout: float = 60
    name: str = "anthropic"

    def available(self) -> tuple[bool, str]:
        return (True, "") if os.environ.get("ANTHROPIC_API_KEY") else (False, "ANTHROPIC_API_KEY is not set")

    def label(self, text: str) -> dict:
        try:
            r = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": os.environ.get("ANTHROPIC_API_KEY", ""), "anthropic-version": "2023-06-01"},
                json={"model": self.model, "max_tokens": 80, "temperature": 0, "system": PROMPT,
                      "messages": [{"role": "user", "content": text}]},
                timeout=self.timeout,
            )  # fmt: skip
            r.raise_for_status()
            return parse_label("".join(b.get("text", "") for b in r.json().get("content", [])))
        except (requests.RequestException, ValueError) as e:
            if isinstance(e, ReaderError):
                raise
            raise ReaderError(f"{type(e).__name__}: {e}"[:200]) from e


def make_reader(model: str | None = None, cfg: dict | None = None):
    cfg = cfg or load_config()
    model = model or cfg["model"]
    if cfg["backend"] == "anthropic" or model.startswith("claude"):
        return AnthropicReader(model, timeout=cfg.get("timeout", 60))
    return OllamaReader(model, url=cfg["ollama_url"], timeout=cfg.get("timeout", 60))


# ------------------------------------------------------------------ labelling
def _bucket(news_id: str) -> int:
    return int(hashlib.sha1(news_id.encode()).hexdigest()[:8], 16)


def pending(conn, model: str, *, market: str | None = None, since: dt.date | None = None, limit: int = 200,
            sample: bool = False, seed: int = 0, priority: bool = False, days: int | None = None, today: dt.date | None = None) -> list[dict]:
    """Items this model hasn't labelled yet. Newest first; with `sample` a random but repeatable draw instead.
    `priority` = the nightly set (review fixes C, 24 Nov 2026): only stocks in the liquid universe (the only ones the pool and Trades can pick), no routine filings
    (trading-window notices and the like), published in the last `days` (config [priority] days, 30) - the rest waits for an explicit backfill."""
    where, params = ["l.news_id IS NULL"], {"model": model, "lim": limit}
    join = ""
    if priority:
        from ..collectors.news import ROUTINE

        days = days if days is not None else int(load_config().get("priority", {}).get("days", 30))
        join = "JOIN v_universe_latest u ON u.symbol = n.symbol AND u.universe = n.market || '_LIQ'"
        where.append("NOT (lower(n.headline) LIKE ANY(%(routine)s))")
        params["routine"] = [f"%{r}%" for r in ROUTINE]
        where.append("n.published_at >= %(recent)s")
        params["recent"] = (today or dt.date.today()) - dt.timedelta(days=days)
    if market:
        where.append("n.market = %(m)s")
        params["m"] = market
    if since:
        where.append("n.published_at >= %(since)s")
        params["since"] = since
    order = "n.published_at DESC"
    if sample:
        order = "md5(n.id || %(seed)s)"
        params["seed"] = str(seed)
    rows = conn.execute(
        f"""SELECT n.id, n.market, n.symbol, n.published_at, n.headline, n.summary
            FROM news_items n {join} LEFT JOIN news_labels l ON l.news_id = n.id AND l.model = %(model)s
            WHERE {" AND ".join(where)} ORDER BY {order} LIMIT %(lim)s""",
        params,
    ).fetchall()
    return [dict(zip(("id", "market", "symbol", "published_at", "headline", "summary"), r, strict=True)) for r in rows]


def sample_items(conn, model: str, n: int, *, market: str | None = None, since: dt.date | None = None,
                 seed: int = 0) -> list[dict]:
    """The bake-off draw: the same `seed` gives the same items for every model (unlabelled ones for this model)."""
    return pending(conn, model, market=market, since=since, limit=n, sample=True, seed=seed)


def save_labels(conn, rows: list[tuple]) -> None:
    """rows: (news_id, model, version, type, sentiment, confidence, seconds, sample)."""
    with conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO news_labels (news_id, model, prompt_version, type, sentiment, confidence, seconds, sample)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (news_id, model) DO NOTHING""",
            rows,
        )
    conn.commit()


def classify(conn, reader, items: list[dict], *, version: int = 1, sample: bool = False, batch: int = 50,
             max_chars: int = 700, max_failures: int = 20, progress=None) -> dict:
    """Labels `items` with `reader`, saving every `batch`. Stops early after `max_failures` failures in a row."""
    buf: list[tuple] = []
    done = failed = streak = 0
    secs: list[float] = []
    for it in items:
        t0 = time.monotonic()
        try:
            lab = reader.label(item_text(it["headline"], it["summary"], max_chars))
        except ReaderError as e:
            failed += 1
            streak += 1
            log.warning("news-classify %s: %s", it["id"], e)
            if streak >= max_failures:
                break
            continue
        streak = 0
        s = time.monotonic() - t0
        secs.append(s)
        buf.append((it["id"], reader.model, version, lab["type"], lab["sentiment"], lab["confidence"], round(s, 3), sample))
        done += 1
        if len(buf) >= batch:
            save_labels(conn, buf)
            buf = []
            if progress:
                progress(done, len(items))
    if buf:
        save_labels(conn, buf)
    return {"model": reader.model, "labelled": done, "failed": failed, "asked": len(items),
            "stopped_early": streak >= max_failures,
            "seconds_per_item": round(float(np.mean(secs)), 3) if secs else None,
            "median_seconds": round(float(np.median(secs)), 3) if secs else None}  # fmt: skip


def bakeoff(conn, models: list[str], n: int, *, market: str | None = None, since: dt.date | None = None, seed: int = 0,
            cfg: dict | None = None) -> dict:
    """Labels one repeatable random sample with every model; returns speed and agreement between models."""
    cfg = cfg or load_config()
    out: dict = {"models": [], "n": n, "agreement": []}
    for m in models:
        reader = make_reader(m, cfg)
        ok, why = reader.available()
        if not ok:
            out["models"].append({"model": m, "skipped": why})
            continue
        items = sample_items(conn, m, n, market=market, since=since, seed=seed)
        out["models"].append(classify(conn, reader, items, version=cfg["version"], sample=True, batch=cfg["batch"],
                                      max_chars=cfg["max_chars"]))  # fmt: skip
    ran = [r["model"] for r in out["models"] if "skipped" not in r]
    for i, a in enumerate(ran):
        for b in ran[i + 1:]:
            out["agreement"].append(agreement(conn, a, b))
    return out


def agreement(conn, a: str, b: str) -> dict:
    """On the items both models labelled: same type, same sentiment, same sentiment sign."""
    rows = conn.execute(
        """SELECT x.type, y.type, x.sentiment, y.sentiment FROM news_labels x
           JOIN news_labels y ON y.news_id = x.news_id AND y.model = %s WHERE x.model = %s""",
        (b, a),
    ).fetchall()
    n = len(rows)
    if not n:
        return {"a": a, "b": b, "n": 0}
    return {"a": a, "b": b, "n": n,
            "same_type": round(sum(r[0] == r[1] for r in rows) / n, 3),
            "same_sentiment": round(sum(r[2] == r[3] for r in rows) / n, 3),
            "same_direction": round(sum(np.sign(r[2]) == np.sign(r[3]) for r in rows) / n, 3)}  # fmt: skip


# ------------------------------------------------------------------ spot-check
def next_to_check(conn, model: str | None = None, limit: int = 1) -> list[dict]:
    """Labels the owner hasn't checked, bake-off samples first, spread evenly over models when none is named."""
    where, params = ["c.news_id IS NULL"], {"lim": limit}
    if model:
        where.append("l.model = %(model)s")
        params["model"] = model
    rows = conn.execute(
        f"""SELECT l.news_id, l.model, l.type, l.sentiment, l.confidence, n.market, n.symbol, n.published_at,
                   n.headline, n.summary, n.url
            FROM news_labels l JOIN news_items n ON n.id = l.news_id
            LEFT JOIN news_label_checks c ON c.news_id = l.news_id AND c.model = l.model
            WHERE {" AND ".join(where)}
            ORDER BY l.sample DESC, md5(l.news_id), l.model LIMIT %(lim)s""",
        params,
    ).fetchall()
    cols = ("news_id", "model", "type", "sentiment", "confidence", "market", "symbol", "published_at", "headline",
            "summary", "url")  # fmt: skip
    return [dict(zip(cols, r, strict=True)) for r in rows]


def save_check(conn, news_id: str, model: str, verdict: str, correct_type: str | None = None,
               correct_sentiment: int | None = None) -> None:
    """`right`: type and sentiment both right. `wrong`: say which part was wrong by giving its correct value; a part left
    empty was fine. A `wrong` with neither given doesn't say which, so it counts in neither part's accuracy."""
    if verdict not in ("right", "wrong"):
        raise ValueError("verdict must be right or wrong")
    if correct_type is not None and correct_type not in TYPES:
        raise ValueError(f"unknown type {correct_type!r}")
    if correct_sentiment is not None and not -2 <= int(correct_sentiment) <= 2:
        raise ValueError("sentiment must be between -2 and 2")
    ok = conn.execute("SELECT 1 FROM news_labels WHERE news_id = %s AND model = %s", (news_id, model)).fetchone()
    if not ok:
        raise LookupError("no such label")
    conn.execute(
        """INSERT INTO news_label_checks (news_id, model, verdict, correct_type, correct_sentiment) VALUES (%s,%s,%s,%s,%s)
           ON CONFLICT (news_id, model) DO UPDATE SET verdict = EXCLUDED.verdict, correct_type = EXCLUDED.correct_type,
                                                       correct_sentiment = EXCLUDED.correct_sentiment, checked_at = now()""",
        (news_id, model, verdict, correct_type if verdict == "wrong" else None,
         int(correct_sentiment) if verdict == "wrong" and correct_sentiment is not None else None),
    )
    conn.commit()


def summary(conn) -> dict:
    """Per model: labels, checked, accuracy, speed, failures aren't stored. Plus label counts by type."""
    rows = conn.execute(
        """SELECT l.model, count(*), count(c.news_id), count(*) FILTER (WHERE c.verdict = 'right'),
                  avg(l.seconds), max(l.labelled_at),
                  count(*) FILTER (WHERE c.verdict = 'right' OR c.correct_type IS NOT NULL OR c.correct_sentiment IS NOT NULL),
                  count(*) FILTER (WHERE c.verdict = 'right' OR c.correct_type = l.type
                                   OR (c.correct_type IS NULL AND c.correct_sentiment IS NOT NULL)),
                  count(*) FILTER (WHERE c.verdict = 'right' OR c.correct_sentiment = l.sentiment
                                   OR (c.correct_sentiment IS NULL AND c.correct_type IS NOT NULL)),
                  count(*) FILTER (WHERE c.verdict = 'right' OR sign(c.correct_sentiment) = sign(l.sentiment)
                                   OR (c.correct_sentiment IS NULL AND c.correct_type IS NOT NULL))
           FROM news_labels l LEFT JOIN news_label_checks c ON c.news_id = l.news_id AND c.model = l.model
           GROUP BY l.model ORDER BY l.model"""
    ).fetchall()
    models = []
    for m, n, checked, right, secs, last, both_n, t_ok, s_ok, s_dir in rows:
        models.append({"model": m, "labels": n, "checked": checked, "right": right,
                       "accuracy": round(right / checked, 3) if checked else None,
                       "parts_checked": both_n, "type_accuracy": round(t_ok / both_n, 3) if both_n else None,
                       "sentiment_accuracy": round(s_ok / both_n, 3) if both_n else None,
                       "direction_accuracy": round(s_dir / both_n, 3) if both_n else None,
                       "seconds_per_item": round(float(secs), 3) if secs is not None else None,
                       "last": last.isoformat() if last else None,
                       "enough": checked >= 100})  # fmt: skip
    types = conn.execute("SELECT model, type, count(*) FROM news_labels GROUP BY 1, 2 ORDER BY 1, 3 DESC").fetchall()
    total = conn.execute("SELECT count(*) FROM news_items").fetchone()[0]
    return {"models": models, "types": [{"model": a, "type": b, "n": c} for a, b, c in types], "items": total}


# ------------------------------------------------------------------ session mapping
def effective_sessions(published_at: pd.Series, index: pd.DatetimeIndex, market: str) -> np.ndarray:
    """Position in `index` of the first session each item could be acted on: same day if published before the close,
    otherwise the next session. Items after the last session get len(index)."""
    t = pd.to_datetime(published_at, utc=True).dt.tz_convert(TZ[market])
    day = t.dt.tz_localize(None).dt.normalize()
    late = (t.dt.time >= CLOSE[market]).to_numpy()
    day = day + pd.to_timedelta(late.astype(int), unit="D")
    return np.searchsorted(index.to_numpy("datetime64[ns]"), day.to_numpy("datetime64[ns]"))


# ------------------------------------------------------------------ features
def compute_features(labels: pd.DataFrame, index: pd.DatetimeIndex, close: pd.DataFrame, market: str,
                     min_conf: float = 0.5, window: int = 5) -> pd.DataFrame:
    """Per stock-day features from labelled items.

    labels  columns symbol, published_at, type, sentiment, confidence
    close   dates x symbol closes (adjusted), for the day's reaction
    Returns rows only for stock-days that have labelled news in the window (the rest read as zero)."""
    cols = ["as_of", "symbol", *FEATURE_COLS]
    lab = labels[labels["confidence"].fillna(0) >= min_conf]
    if lab.empty or not len(index):
        return pd.DataFrame(columns=cols)
    pos = effective_sessions(lab["published_at"], index, market)
    lab = lab.assign(pos=pos)
    lab = lab[lab["pos"] < len(index)]
    if lab.empty:
        return pd.DataFrame(columns=cols)
    ret = close.pct_change(fill_method=None)
    react = ret.sub(ret.median(axis=1), axis=0)
    mkt = lab.groupby("pos")["sentiment"].mean()
    out = []
    for sym, g in lab.groupby("symbol"):
        first, last = int(g["pos"].min()), int(g["pos"].max()) + window - 1
        days = np.arange(first, min(last, len(index) - 1) + 1)
        per = g.groupby("pos")
        sent_sum = per["sentiment"].sum().reindex(days, fill_value=0.0)
        n = per.size().reindex(days, fill_value=0.0)
        pos_n = per["sentiment"].apply(lambda s: float((s > 0).sum())).reindex(days, fill_value=0.0)
        neg_n = per["sentiment"].apply(lambda s: float((s < 0).sum())).reindex(days, fill_value=0.0)
        smin = per["sentiment"].min().reindex(days)
        smax = per["sentiment"].max().reindex(days)
        row = pd.DataFrame({"pos": days, "n": n.to_numpy(), "sum": sent_sum.to_numpy(), "pos_n": pos_n.to_numpy(),
                            "neg_n": neg_n.to_numpy(), "smin": smin.to_numpy(), "smax": smax.to_numpy()})  # fmt: skip
        r = row.set_index("pos")
        roll = lambda s, f="sum": getattr(s.rolling(window, min_periods=1), f)()
        res = pd.DataFrame(index=r.index)
        res["llm_n5"] = roll(r["n"])
        res["llm_sent_mean5"] = roll(r["sum"]) / res["llm_n5"].where(res["llm_n5"] > 0)
        res["llm_sent_min5"] = roll(r["smin"], "min")
        res["llm_sent_max5"] = roll(r["smax"], "max")
        res["llm_pos5"] = roll(r["pos_n"])
        res["llm_neg5"] = roll(r["neg_n"])
        for key, types in FEATURE_TYPES.items():
            sel = g[g["type"].isin(types)].groupby("pos").size().reindex(days, fill_value=0.0)
            res[f"llm_{key}5"] = sel.rolling(window, min_periods=1).sum().to_numpy()
        res["llm_sent_day"] = np.where(r["n"] > 0, r["sum"] / r["n"].where(r["n"] > 0), np.nan)
        res = res[res["llm_n5"] > 0]
        if sym in react.columns:
            res["llm_react"] = react[sym].to_numpy()[res.index.to_numpy()]
        else:
            res["llm_react"] = np.nan
        res["llm_mkt_sent"] = mkt.reindex(res.index).to_numpy()
        res["as_of"] = index[res.index.to_numpy()]
        res["symbol"] = sym
        out.append(res)
    if not out:
        return pd.DataFrame(columns=cols)
    df = pd.concat(out, ignore_index=True)
    for c in FEATURE_COLS:
        if c not in df:
            df[c] = np.nan
    return df[cols]


def build_features(rconn, wconn, market: str, model: str, *, start: dt.date | None = None, end: dt.date | None = None,
                   universe: str | None = None, cfg: dict | None = None) -> dict:
    """Reads labels, writes `news_features_daily` for [start, end] (default: the last 120 days)."""
    from . import data

    cfg = cfg or load_config()
    end = end or dt.date.today()
    start = start or end - dt.timedelta(days=120)
    universe = universe or {"IN": "IN_LIQ", "US": "US_LIQ"}[market]
    rows = rconn.execute(
        """SELECT n.symbol, n.published_at, l.type, l.sentiment, l.confidence
           FROM news_labels l JOIN news_items n ON n.id = l.news_id
           WHERE n.market = %s AND l.model = %s AND n.published_at >= %s AND n.published_at < %s""",
        (market, model, start - dt.timedelta(days=10), end + dt.timedelta(days=1)),
    ).fetchall()
    labels = pd.DataFrame(rows, columns=["symbol", "published_at", "type", "sentiment", "confidence"])
    if labels.empty:
        return {"ok": True, "market": market, "model": model, "labels": 0, "rows": 0}
    px = data.prices(market, start, end, universe=universe, history_days=10, conn=rconn)
    if px.empty:
        return {"ok": False, "market": market, "model": model, "labels": len(labels), "rows": 0,
                "error": f"no prices for {universe}"}  # fmt: skip
    close = px.pivot_table(index="trade_date", columns="symbol", values="adj_close", aggfunc="last").sort_index()
    close.index = pd.to_datetime(close.index)
    feats = compute_features(labels, close.index, close, market, cfg["features"]["min_confidence"],
                             cfg["features"]["window"])  # fmt: skip
    feats = feats[(feats["as_of"] >= pd.Timestamp(start)) & (feats["as_of"] <= pd.Timestamp(end))]
    with wconn.cursor() as cur:
        cur.execute("DELETE FROM news_features_daily WHERE market = %s AND model = %s AND as_of BETWEEN %s AND %s",
                    (market, model, start, end))  # fmt: skip
        if len(feats):
            cols = ["market", "as_of", "symbol", "model", *FEATURE_COLS]
            recs = [(market, r.as_of.date(), r.symbol, model, *[None if pd.isna(getattr(r, c)) else float(getattr(r, c))
                                                                for c in FEATURE_COLS]) for r in feats.itertuples()]  # fmt: skip
            cur.executemany(
                f"INSERT INTO news_features_daily ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))})", recs
            )
    wconn.commit()
    return {"ok": True, "market": market, "model": model, "labels": len(labels), "rows": len(feats),
            "from": str(start), "to": str(end)}  # fmt: skip


# ------------------------------------------------------------------ decay test
BUCKETS = [("day 0 (the reaction)", 0, 0), ("+1", 1, 1), ("+2", 2, 2), ("+3 to +5", 3, 5), ("+6 to +10", 6, 10),
           ("+11 to +20", 11, 20)]  # fmt: skip


def decay_events(labels: pd.DataFrame, close: pd.DataFrame, market: str, min_abs: int = 1) -> pd.DataFrame:
    """One row per strong labelled item: sign, and the stock's excess return (vs the day's median) in each age bucket."""
    index = close.index
    lab = labels[labels["sentiment"].abs() >= min_abs].copy()
    if lab.empty:
        return pd.DataFrame()
    lab["pos"] = effective_sessions(lab["published_at"], index, market)
    lab = lab[lab["pos"] < len(index) - 1]
    ret = close.pct_change(fill_method=None)
    exc = ret.sub(ret.median(axis=1), axis=0)
    arr = exc.to_numpy()
    col = {s: i for i, s in enumerate(exc.columns)}
    recs = []
    for sym, p, s in zip(lab["symbol"], lab["pos"], lab["sentiment"], strict=True):
        j = col.get(sym)
        if j is None:
            continue
        row = {"symbol": sym, "pos": int(p), "sign": float(np.sign(s))}
        for name, a, b in BUCKETS:
            lo, hi = p + a, min(p + b, len(index) - 1)
            seg = arr[lo : hi + 1, j] if lo <= hi else np.array([])
            seg = seg[~np.isnan(seg)]
            row[name] = float(np.sum(seg)) if len(seg) else np.nan  # compounded ~ summed; the buckets are short
        recs.append(row)
    return pd.DataFrame(recs)


def decay(ev: pd.DataFrame, min_events: int = 30, reps: int = 300, seed: int = 7) -> list[dict]:
    """Mean sentiment-signed excess return per age bucket vs a band from shuffling the signs across events."""
    rng = np.random.default_rng(seed)
    out = []
    sign = ev["sign"].to_numpy() if len(ev) else np.array([])
    for name, _a, _b in BUCKETS:
        if not len(ev) or name not in ev:
            out.append({"bucket": name, "n": 0, "verdict": "no data"})
            continue
        v = ev[name].to_numpy()
        ok = ~np.isnan(v)
        n = int(ok.sum())
        if n < min_events:
            out.append({"bucket": name, "n": n, "verdict": f"under {min_events} events"})
            continue
        v, sg = v[ok], sign[ok]
        mean = float(np.mean(v * sg))
        null = np.array([np.mean(v * rng.permutation(sg)) for _ in range(reps)])
        lo, hi = np.percentile(null, [2.5, 97.5])
        verdict = "real effect" if mean > hi else ("reversal" if mean < lo else "nothing")
        out.append({"bucket": name, "n": n, "mean_pct": round(100 * mean, 3), "band_lo": round(100 * float(lo), 3),
                    "band_hi": round(100 * float(hi), 3), "verdict": verdict})  # fmt: skip
    return out


def run_decay(rconn, market: str, model: str, *, after: dt.date | None = None, end: dt.date | None = None,
              cfg: dict | None = None) -> dict:
    from . import data

    cfg = cfg or load_config()
    after = after or knowledge_cutoff(model, cfg)
    if after is None:
        return {"ok": False, "error": f"no knowledge cutoff for {model}: add it to config/news_reader.toml or pass --after"}
    end = end or dt.date.today()
    rows = rconn.execute(
        """SELECT n.symbol, n.published_at, l.type, l.sentiment, l.confidence
           FROM news_labels l JOIN news_items n ON n.id = l.news_id
           WHERE n.market = %s AND l.model = %s AND n.published_at > %s AND n.published_at < %s
             AND l.confidence >= %s""",
        (market, model, after, end + dt.timedelta(days=1), cfg["features"]["min_confidence"]),
    ).fetchall()
    labels = pd.DataFrame(rows, columns=["symbol", "published_at", "type", "sentiment", "confidence"])
    if labels.empty:
        return {"ok": True, "market": market, "model": model, "after": str(after), "events": 0, "buckets": [],
                "note": "no labelled news after the model's cutoff"}  # fmt: skip
    start = pd.to_datetime(labels["published_at"], utc=True).min().date()
    px = data.prices(market, start, end + dt.timedelta(days=30), universe={"IN": "IN_LIQ", "US": "US_LIQ"}[market],
                     history_days=5, conn=rconn)  # fmt: skip
    close = px.pivot_table(index="trade_date", columns="symbol", values="adj_close", aggfunc="last").sort_index()
    close.index = pd.to_datetime(close.index)
    d = cfg["decay"]
    ev = decay_events(labels, close, market, d["min_abs_sentiment"])
    return {"ok": True, "market": market, "model": model, "after": str(after), "events": len(ev),
            "buckets": decay(ev, d["min_events"], d["reps"])}  # fmt: skip


def text_decay(r: dict) -> str:
    if not r.get("ok"):
        return f"news-decay {r.get('market', '')}: {r.get('error')}"
    lines = [f"News effect by age — {r['market']}, {r['model']}, news after {r['after']}, {r['events']} strong items",
             "(sentiment-signed excess return vs the day's median stock; band = shuffled signs)"]
    if r.get("note"):
        lines.append(r["note"])
    for b in r["buckets"]:
        if "mean_pct" in b:
            lines.append(f"  {b['bucket']:<22} n={b['n']:<6} {b['mean_pct']:+.3f}%  band {b['band_lo']:+.3f}..{b['band_hi']:+.3f}"
                         f"  {b['verdict']}")  # fmt: skip
        else:
            lines.append(f"  {b['bucket']:<22} n={b['n']:<6} {b['verdict']}")
    return "\n".join(lines)


def text_bakeoff(r: dict) -> str:
    lines = [f"Bake-off on {r['n']} items per model"]
    for m in r["models"]:
        if "skipped" in m:
            lines.append(f"  {m['model']}: skipped — {m['skipped']}")
        else:
            lines.append(f"  {m['model']}: {m['labelled']} labelled, {m['failed']} failed, "
                         f"{m['seconds_per_item']} s/item (median {m['median_seconds']})")  # fmt: skip
    for a in r["agreement"]:
        if a["n"]:
            lines.append(f"  {a['a']} vs {a['b']} (n={a['n']}): same type {a['same_type']:.0%}, same sentiment "
                         f"{a['same_sentiment']:.0%}, same direction {a['same_direction']:.0%}")  # fmt: skip
    lines.append("Next: mark ~100 labels per model right/wrong in Research → News reader; accuracy shows there.")
    return "\n".join(lines)
