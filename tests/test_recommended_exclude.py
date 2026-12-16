# ruff: noqa: F811
"""PR C (24 Nov 2026): the Recommended top 10 leaves Late and Falling stocks out (the paper test shows them losing 5-7% with 94% stopped
out). One list serves the page, the Trades buy day and Telegram, so they stay out of all three; they stay visible in the pool."""

import datetime as dt

from test_recommended_stage import plant_late
from test_trade_record import BEFORE_OPEN, BUY, SIG
from test_trades import (  # noqa: F401  (fixtures)
    SYMS,
    UTC,
    acct,
    fixed_clock,
    mkt,
    no_diversify,
    put_eval,
    put_run,
)

from jineeei.research import pool_eval, trades
from jineeei.web import services

ON = {"enabled": True, "stages": ["late", "falling"]}


def make_run(mkt):
    at_ = dt.datetime(2026, 10, 9, 14, 0, tzinfo=UTC)
    put_run(mkt, as_of=SIG, at=at_)
    for s in SYMS:
        put_eval(mkt, s, as_of=SIG, at=at_)
    mkt.commit()
    plant_late(mkt, SYMS[0], SIG)  # the first pick has run +34% in the week: Late
    return at_


def test_a_late_stock_is_left_out_of_the_list_and_named_with_its_old_rank(mkt, monkeypatch):
    make_run(mkt)
    before = pool_eval.recommended_top(mkt, "IN")  # the test default: exclusion off
    assert before["rows"][0]["symbol"] == SYMS[0] and before["stage_excluded"] == []
    monkeypatch.setattr(pool_eval, "exclude_config", lambda: ON)
    rec = pool_eval.recommended_top(mkt, "IN")
    assert SYMS[0] not in [r["symbol"] for r in rec["rows"]]
    assert [r["rank"] for r in rec["rows"]] == list(range(1, len(rec["rows"]) + 1))  # renumbered: no hole at the top
    ex = rec["stage_excluded"]
    assert [(x["symbol"], x["orig_rank"], x["stage"]) for x in ex if x["symbol"] == SYMS[0]] == [(SYMS[0], 1, "late")]
    assert [r["symbol"] for r in rec["rows"][:3]] == [r["symbol"] for r in before["rows"][1:4]]  # the others keep their order
    off = pool_eval.recommended_top(mkt, "IN", timing=False)  # works without the chips too
    assert SYMS[0] not in [r["symbol"] for r in off["rows"]]


def test_the_switch_brings_them_back_and_a_stage_not_listed_stays(mkt, monkeypatch):
    make_run(mkt)
    monkeypatch.setattr(pool_eval, "exclude_config", lambda: {"enabled": True, "stages": ["falling"]})
    rec = pool_eval.recommended_top(mkt, "IN")
    assert rec["rows"][0]["symbol"] == SYMS[0] and rec["rows"][0]["timing"]["stage"] == "late" and rec["stage_excluded"] == []


def test_the_buy_day_and_the_page_use_the_same_list_without_the_late_stock(acct, mkt, monkeypatch):
    trades.update_account(mkt, "IN", {"slot_size": 100000})
    make_run(mkt)
    monkeypatch.setattr(pool_eval, "exclude_config", lambda: ON)
    day = trades.build_buy_day(mkt, "IN", BUY, now=BEFORE_OPEN)
    top = {c["symbol"] for c in day["candidates"] if c.get("in_top")}
    assert SYMS[0] not in top and top
    page = services.pool_view(mkt, "IN")
    assert SYMS[0] not in [r["symbol"] for r in page["recommended"]]
    assert any(x["symbol"] == SYMS[0] and x["stage"] in ("late", "falling") for x in page["stage_excluded"])  # the run-up has faded by the run's close
    pool = {r["symbol"]: r for r in page["pool"] + page["top"]}
    assert SYMS[0] in pool and pool[SYMS[0]]["timing"]["stage"] in ("late", "falling")  # still visible in the pool, with its chip


def test_the_live_config_excludes_late_and_falling_by_default():
    import tomllib

    from jineeei.config import CONFIG_DIR

    c = tomllib.loads((CONFIG_DIR / "recommended.toml").read_text())["exclude"]
    assert c["enabled"] is True and c["stages"] == ["late", "falling"]
    import importlib

    real = importlib.import_module("jineeei.research.pool_eval").__dict__["exclude_config"]
    assert callable(real)
