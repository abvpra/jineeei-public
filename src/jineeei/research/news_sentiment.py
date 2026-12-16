"""Good news / bad news from headlines, for the Marks "Positive news" and "Negative news" parts.

A deliberately simple first pass: a keyword list with a strength of 1 (mild) or 2 (strong) per
phrase, applied to the headline plus the filing text we store. An item's net strength is
(positive - negative), capped at 3 (up to two different phrases count per strength), so "profit falls despite higher revenue" nets out. Items
count less as they age (half-life 7 days). It reads words, not meaning, so expect mistakes;
the owner's weights decide how much to trust it, and the test says whether it helped.

  news_pos  percentile of the recency-weighted positive points, among stocks that have any
  news_neg  0-100 "badness": 100 * (1 - exp(-negative points / 2.5)); 0 = no bad news.
            It is a deduction: the total loses  badness/100 x its weight share  marks points.
"""

from __future__ import annotations

import datetime as dt
import math
import re

import numpy as np
import pandas as pd

HALF_LIFE_DAYS = 7.0
ITEM_CAP = 3.0
NEG_SCALE = 2.5

_POS = [
    (
        2,
        (
            r"record (profit|revenue|sales|high|order|quarter)|bags? (an? )?order|wins? (an? )?(order|contract)"
            r"|order win|secures? (an? )?(order|contract)|buy-?back|upgrade[sd]?|raises? (its )?(guidance|outlook)"
            r"|beats?|surges?|soars?|jumps?|rall(y|ies)|fda approv|usfda approv|approval (received|granted)"
            r"|profit (rises|rose|jumps|jumped|surges|up)|bonus (issue|shares)|special dividend|debt[- ]free"
            r"|outperform|strong (results|demand|growth)|raises? (full-year )?forecast|all-time high"
        ),
    ),
    (
        1,
        (
            r"dividend|expansion|new orders?|orders? worth|awarded|letter of award|launch(es|ed)?|partnership"
            r"|collaboration|growth|gains?|rises?|positive outlook|reaffirm|capacity addition|acquisition of"
            r"|commissioning|price target (raised|increased)"
        ),
    ),
]
_NEG = [
    (
        2,
        (
            r"fraud|default(s|ed)?|insolvency|cirp|bankrupt|winding up|penalt(y|ies)|show[- ]cause|investigation"
            r"|probe|raid|downgrade[sd]?|cuts? (its )?(guidance|outlook|forecast)|misses?|plunges?|crash(es|ed)?"
            r"|slump(s|ed)?|tumbles?|lawsuit|class action|sued|recall|auditor resign|resignation of (the )?"
            r"(ceo|cfo|md|managing director|chairman|statutory auditor|auditor)|qualified opinion|net loss"
            r"|losses|fire (at|broke)|shut-?down|suspend(s|ed)?|delist|sebi order|attachment of|tax demand"
            r"|demand notice|adverse|going concern|profit warning"
        ),
    ),
    (
        1,
        (
            r"resign(s|ed|ation)?|declines?|declined|falls?|fell|drops?|dropped|lower (profit|revenue|sales)"
            r"|decrease|delays?|warning|cautious|weak(er|ness)?|layoffs?|job cuts|strike|dispute|litigation"
            r"|rating (cut|withdrawn|lowered)|pledge[sd]?|price target (cut|lowered|reduced)|\bloss\b"
        ),
    ),
]
POS = [(w, re.compile(rf"\b(?:{p})\b")) for w, p in _POS]
NEG = [(w, re.compile(rf"\b(?:{p})\b")) for w, p in _NEG]


def _strength(rules, text: str) -> int:
    """Strength x number of different phrases found (two count, more don't add)."""
    return sum(w * min(2, len({m.group(0) for m in rx.finditer(text)})) for w, rx in rules)


def item_sentiment(headline: str | None, summary: str | None = None) -> float:
    """Net strength of one item: > 0 good news, < 0 bad news, 0 neutral (capped at +-3)."""
    text = f"{headline or ''} {summary or ''}".lower()
    pos, neg = _strength(POS, text), _strength(NEG, text)
    return float(np.clip(pos - neg, -ITEM_CAP, ITEM_CAP))


def annotate(news: pd.DataFrame) -> pd.DataFrame:
    """Adds a `sent` column (net strength per item) once, so scoring many days stays cheap."""
    if news.empty:
        return news.assign(sent=pd.Series(dtype=float))
    if "sent" in news:
        return news
    summ = news["summary"] if "summary" in news else pd.Series("", index=news.index)
    sent = [item_sentiment(h, s) for h, s in zip(news["headline"], summ.fillna(""), strict=True)]
    return news.assign(sent=sent)


def points(
    news: pd.DataFrame, as_of: dt.date, symbols: pd.Index, market: str = "IN"
) -> pd.DataFrame:
    """Recency-weighted good and bad points per stock from the last weeks' items."""
    cols = ["news_pos_pts", "news_neg_pts", "news_pos_n", "news_neg_n"]
    if news.empty:
        return pd.DataFrame(index=symbols, columns=cols, dtype=float)
    news = annotate(news)
    tz = "Asia/Kolkata" if market == "IN" else "America/New_York"
    t = pd.to_datetime(news["published_at"], utc=True).dt.tz_convert(tz).dt.tz_localize(None)
    age = (pd.Timestamp(as_of) + pd.Timedelta(days=1) - t).dt.total_seconds() / 86400
    decay = 0.5 ** (age.clip(lower=0) / HALF_LIFE_DAYS)
    d = pd.DataFrame({"symbol": news["symbol"].to_numpy(), "sent": news["sent"].to_numpy(),
                      "decay": decay.to_numpy()})  # fmt: skip
    d["pos"] = d["sent"].clip(lower=0) * d["decay"]
    d["neg"] = (-d["sent"]).clip(lower=0) * d["decay"]
    d["pos_n"] = (d["sent"] > 0).astype(float)
    d["neg_n"] = (d["sent"] < 0).astype(float)
    g = d.groupby("symbol")[["pos", "neg", "pos_n", "neg_n"]].sum()
    g.columns = cols
    return g.reindex(symbols)


def badness(neg_pts: pd.Series, have_news: bool) -> pd.Series:
    """0-100 from negative points. With no stored news at all there is no signal (NaN)."""
    if not have_news:
        return pd.Series(np.nan, index=neg_pts.index)
    return (100 * (1 - np.exp(-neg_pts.fillna(0).astype(float) / NEG_SCALE))).clip(0, 100)


def goodness_points(pos_pts: pd.Series) -> pd.Series:
    """Positive points only for stocks that have positive news (others carry no data)."""
    p = pos_pts.astype(float)
    return p.where(p > 0)


def example_scale() -> list[tuple[float, float]]:
    """(negative points, badness) for the help text."""
    return [(p, round(100 * (1 - math.exp(-p / NEG_SCALE)))) for p in (1, 2, 4, 8)]
