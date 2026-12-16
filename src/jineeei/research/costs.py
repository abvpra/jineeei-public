"""Broker cost models for the Trades test (Groww delivery, INDmoney Global / Direct Access).

All rates live in config/costs.toml (versioned). A fill's fees are an estimate until the owner copies the
real ones from the contract note; the estimate is used for the planned quantity, the plan shadow, the
paper shadows and the Exit study.
"""

from __future__ import annotations

import tomllib

from ..config import CONFIG_DIR

DEFAULT_MODEL = {"IN": "groww_delivery", "US": "indmoney_global"}
INTRADAY_MODEL = {"IN": "groww_intraday", "US": "indmoney_global"}
ASSUMED_VALUE = {"IN": 30000.0, "US": 300.0}  # the owner's Trades budget: a typical position, for turning fees into a percent of the trade


def load_config(path=None) -> dict:
    with open(path or CONFIG_DIR / "costs.toml", "rb") as f:
        return tomllib.load(f)


def model_for(market: str, settings: dict | None = None, cfg: dict | None = None) -> str:
    name = (settings or {}).get("cost_model") or DEFAULT_MODEL[market]
    if cfg is not None and name not in cfg:
        raise KeyError(f"No cost model called {name}.")
    return name


def fee(
    cfg: dict, model: str, side: str, qty: float, price: float, new_sell_day: bool = True
) -> dict:
    """Fees of one fill: {"total", "detail", "model", "version"}. `new_sell_day` is False for a second sell
    of the same stock on the same day, which does not pay the India depository charge again."""
    m = cfg[model]
    value = float(qty) * float(price)
    d: dict[str, float] = {}
    if m["currency"] == "INR":
        d["brokerage"] = max(
            m["brokerage_min"], min(m["brokerage_cap"], m["brokerage_pct"] * value)
        )
        d["stt"] = m.get("stt_buy_pct" if side == "buy" else "stt_sell_pct", m["stt_pct"]) * value  # intraday: STT on the sell side only
        if side == "buy":
            d["stamp_duty"] = m["stamp_buy_pct"] * value
        d["exchange"] = m["exchange_pct"] * value
        d["sebi"] = m["sebi_pct"] * value
        d["ipft"] = m["ipft_pct"] * value
        if side == "sell" and new_sell_day and m.get("dp_base", 0):  # no depository charge on an intraday sale (nothing reaches the demat)
            d["dp"] = m["dp_base"] + m.get("dp_extra", 0.0)
        d["gst"] = m["gst"] * (
            d["brokerage"] + d.get("dp", 0.0) + d["exchange"] + d["sebi"] + d["ipft"]
        )
    else:
        brokerage = min(m["fee_cap"], m["fee_pct"] * value)
        d["brokerage"] = brokerage
        d["gst"] = m["gst"] * brokerage
        if side == "sell":
            d["sec_fee"] = round(value * m["sec_fee_per_million"] / 1e6, 2)
            d["finra_taf"] = round(
                min(m["finra_taf_cap"], float(qty) * m["finra_taf_per_share"]), 2
            )
    d = {k: round(v, 4) for k, v in d.items() if v}
    return {
        "total": round(sum(d.values()), 2),
        "detail": d,
        "model": model,
        "version": cfg["version"],
    }


def round_trip(
    cfg: dict, model: str, qty: float, buy_price: float, sell_price: float | None = None
) -> dict:
    """Estimated fees of buying and later selling everything at once."""
    b = fee(cfg, model, "buy", qty, buy_price)
    s = fee(cfg, model, "sell", qty, sell_price or buy_price)
    value = qty * buy_price
    return {"buy": b["total"], "sell": s["total"], "total": round(b["total"] + s["total"], 2),
            "pct": (b["total"] + s["total"]) / value if value else None}  # fmt: skip


def cost_fn(cfg: dict, model: str):
    """A function for `exits.replay`: (side, qty, price, new_sell_day) -> fee."""
    return lambda side, qty, price, new_sell_day=True: fee(
        cfg, model, side, qty, price, new_sell_day
    )["total"]


def intraday_pct(market: str, value: float | None = None, cfg: dict | None = None) -> float:
    """Round-trip cost of buying and selling the same day, as a fraction of the position's value, from the intraday model of config/costs.toml
    (Groww intraday: brokerage, STT on the sell side only, stamp duty and exchange charges; no depository charge). `value` defaults to the
    owner's Trades budget, because the brokerage cap makes the percent depend on the size."""
    cfg = cfg or load_config()
    value = float(value or ASSUMED_VALUE[market])
    return round_trip(cfg, INTRADAY_MODEL[market], value, 1.0)["pct"]
