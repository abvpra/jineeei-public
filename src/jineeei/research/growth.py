"""One rule for "profit growth" everywhere a growth % is shown (Stock page Overview, Marks, Stock Chat), so the same quarter never reads
+200% on one card and "n/m" on the next.

The % is p0 / base - 1, and it is shown only when a ratio means something:
  - both quarters profitable and the base quarter's profit is at least 2% of the BASE quarter's own revenue -> the real %;
  - a loss in the base quarter, a loss this quarter, or a base profit under 2% of the base quarter's own revenue -> "n/m" (not meaningful),
    with the net-margin change in points shown instead;
  - the base quarter is not stored -> "no base".
The near-zero test uses the base quarter's own revenue (not the current quarter's): a base that is small against today's revenue can still be
a normal margin for its own quarter (SSWL, 35.5 -> 116.9 cr)."""

from __future__ import annotations

import math

NEAR_ZERO = 0.02  # a base profit under 2% of the base quarter's own revenue is "n/m"


def _f(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def profit_growth(p0, base, r0, rb) -> dict:
    """{"value": p0/base-1 or None, "why": None | "no base" | "no profit" | "n/m: ...", "margin_chg": net margin now minus then (points as a fraction) or None}.
    p0, base = net profit this quarter and in the base quarter; r0, rb = their revenue. Never raises on missing or non-finite numbers."""
    p0, base, r0, rb = _f(p0), _f(base), _f(r0), _f(rb)
    mchg = (p0 / r0 - base / rb) if None not in (p0, base, r0, rb) and r0 > 0 and rb > 0 else None
    if p0 is None or base is None:
        return {"value": None, "why": "no base" if base is None else "no profit", "margin_chg": mchg}
    if base <= 0 or p0 < 0:
        return {"value": None, "why": "n/m: loss in the base quarter" if base <= 0 else "n/m: loss this quarter", "margin_chg": mchg}
    if rb is not None and rb > 0 and base < NEAR_ZERO * rb:
        return {"value": None, "why": "n/m: base near zero", "margin_chg": mchg}
    return {"value": p0 / base - 1, "why": None, "margin_chg": mchg}


def label(g: dict, pct) -> str:
    """The text of one growth cell: the % through `pct`, or "n/m" / "n/a" (with the margin change in points when there is one)."""
    if g["value"] is not None:
        return pct(g["value"])
    pts = f" (margin {g['margin_chg'] * 100:+.1f} pts)" if g.get("margin_chg") is not None else ""
    return ("n/m" if (g.get("why") or "").startswith("n/m") else "n/a") + pts
