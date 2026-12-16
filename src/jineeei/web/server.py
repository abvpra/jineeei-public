"""Jineeei dashboard: a local web app over the research database.

    jineeei web            # http://localhost:8080

Security model (it is meant for one person on one machine):
  * binds to 127.0.0.1 only;
  * rejects requests whose Host header isn't localhost (blocks DNS-rebinding attacks);
  * state-changing requests (starting a job) need the X-Jineeei-Action header and a
    localhost Origin, which a malicious web page in the same browser cannot send;
  * data access uses a read-only database session; jobs are a fixed whitelist.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import logging
import threading
import time
from pathlib import Path

import psycopg
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..collectors import business_updates
from ..research import (
    data,
    evaluator,
    exit_review,
    lane_review,
    lanes,
    paper,
    pool,
    predictions,
    stock_brief,
    stock_chat,
    stock_verdict,
    thesis_exit,
    trade_advice,
    trades,
)
from . import live, pricebook, services, studies, trades_service, world_service
from .jobs import JOBS, RESEARCH_FINDINGS, RESEARCH_REPORT, JobRunner, QueueRunner, job_minutes

log = logging.getLogger(__name__)
OPS_FRESH = 45  # seconds the Data page numbers are reused
OPS_WATCH = 600  # seconds after the last visit during which they are kept warm in the background
DB_HINT = (
    "Is the database container running? cd /opt/jineeei && sudo -u jineeei docker compose ps "
    "(start it with: sudo -u jineeei docker compose --env-file .env up -d)"
)


class LiveAlertMuteBody(BaseModel):
    muted: bool


class FillBody(BaseModel):
    market: str
    item: str


class StudyRunBody(BaseModel):
    kind: str
    market: str
    params: dict | None = None


class StudyBody(BaseModel):
    years: int = Field(5, ge=2, le=10)
    target: float = Field(0.10, ge=0.03, le=0.5)
    stop: float = Field(0.05, ge=0, le=0.5)
    top: int = Field(5, ge=1, le=20)
    horizon: int = Field(20, ge=5, le=60)
    rules: list[str] | None = None  # None = every rule's picks


class ListBody(BaseModel):
    key: str = Field("weekly", max_length=40)
    date: dt.date


class MyTradeBody(BaseModel):
    key: str = Field("weekly", max_length=40)
    date: dt.date  # the list's signal date
    symbol: str = Field(min_length=1, max_length=40)
    entry_price: float | None = Field(None, gt=0, lt=1e7)
    clear_entry: bool = False
    auto: dict[str, bool] | None = None  # {"target": true, "stop": false, "time": true}
    close_date: dt.date | None = None
    close_price: float | None = Field(None, gt=0, lt=1e7)
    reopen: bool = False


class PoolSendBody(BaseModel):
    symbols: list[str] | None = None  # None = every chosen stock


class BusinessUpdateBody(BaseModel):
    symbol: str = Field(min_length=1, max_length=40)
    kind: str = Field(pattern="^(monthly|quarterly)$")
    period_end: dt.date
    metric: str = Field(min_length=1, max_length=20)
    segment: str = Field("", max_length=40)
    value: float | None = None
    yoy_pct: float | None = None
    prior_value: float | None = None
    reject: bool = False


class PoolBody(BaseModel):
    symbol: str = Field(min_length=1, max_length=40)
    note: str = Field("", max_length=200)


class LaneBody(BaseModel):
    lane: str = Field(min_length=3, max_length=80)
    status: str = Field(min_length=3, max_length=20)
    reason: str = Field(min_length=1, max_length=500)
    by: str = Field("owner", min_length=1, max_length=40)


class LaneReviewBody(BaseModel):
    decision: str = Field(pattern="^(approve|dismiss)$")
    note: str = Field("", max_length=500)
    by: str = Field("owner", min_length=1, max_length=40)


class ChatBody(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    provider: str | None = Field(None, max_length=20)
    thread: int | None = Field(None, ge=1)


class PickBody(BaseModel):
    key: str = Field("weekly", max_length=40)
    date: dt.date
    symbol: str = Field(min_length=1, max_length=40)
    pick: bool | None = None  # None = only save the note
    note: str | None = Field(None, max_length=500)


class LegBody(BaseModel):
    kind: str = Field(max_length=20)
    level: float | None = None
    pct: float | None = None  # a fraction: 0.05 = 5%
    window_start: dt.date
    window_end: dt.date


class PlanBody(BaseModel):
    entry: float | None = None
    target: float | None = None
    stop: float | None = None
    exit_by: dt.date | None = None


class PredictionBody(BaseModel):
    market: str = Field(max_length=2)
    symbol: str = Field(min_length=1, max_length=40)
    legs: list[LegBody] = Field(min_length=1, max_length=8)
    thesis: str = Field("", max_length=2000)
    tags: list[str] = Field(default_factory=list, max_length=10)
    plan: PlanBody | None = None
    stated_at: dt.datetime | None = None  # only for a forecast made earlier and entered now


class LabelCheckBody(BaseModel):
    news_id: str = Field(max_length=200)
    model: str = Field(max_length=100)
    verdict: str = Field(pattern="^(right|wrong)$")
    correct_type: str | None = Field(None, max_length=40)
    correct_sentiment: int | None = Field(None, ge=-2, le=2)


class SwingBody(BaseModel):
    market: str = Field(pattern="^(IN|US)$")
    symbol: str = Field(min_length=1, max_length=20)
    sell_up: float | None = Field(None, gt=0, le=1)
    rebuy_down: float | None = Field(None, gt=0, lt=1)
    mode: str | None = Field(None, pattern="^(day|run|range)$")
    max_hold: int | None = Field(None, ge=1, le=500)
    stop: float | None = Field(None, gt=0, lt=1)
    max_out: int | None = Field(None, ge=1, le=500)
    state: str | None = Field(None, pattern="^(holding|out)$")
    ref_price: float | None = Field(None, gt=0)
    note: str | None = Field(None, max_length=200)
    range_floor: float | None = Field(None, gt=0)
    range_ceiling: float | None = Field(None, gt=0)
    sell_level: float | None = Field(None, gt=0)
    rebuy_level: float | None = Field(None, gt=0)
    stop_level: float | None = Field(None, gt=0)
    break_up_level: float | None = Field(None, gt=0)
    range_window: int | None = Field(None, ge=10, le=500)


class RangeAddBody(BaseModel):
    market: str = Field(pattern="^(IN|US)$")
    symbol: str = Field(min_length=1, max_length=20)
    stop_pct: float | None = Field(None, gt=0, lt=0.5)


class MBAssignBody(BaseModel):
    holding_id: int
    bucket: str | None = Field(None, max_length=20)
    theme_id: int | None = None
    note: str | None = Field(None, max_length=500)


class MBAcceptBody(BaseModel):
    symbol: str | None = Field(None, max_length=20)


class MBLogBody(BaseModel):
    holding_id: int
    kind: str = Field(max_length=5)
    qty: float = Field(gt=0, lt=1e12)
    price: float = Field(gt=0, lt=1e9)
    reason: str | None = Field(None, max_length=1000)
    preview: bool = False
    on: dt.date | None = None


class MBPositionBody(BaseModel):
    symbol: str = Field(min_length=1, max_length=20)
    bucket: str = Field(max_length=20)
    qty: float = Field(gt=0, lt=1e12)
    price: float = Field(gt=0, lt=1e9)
    reason: str | None = Field(None, max_length=1000)
    theme_id: int | None = None


class MBFactBody(BaseModel):
    symbol: str = Field(min_length=1, max_length=20)
    key: str = Field(min_length=1, max_length=40)
    value: float | None = None
    text: str | None = Field(None, max_length=200)
    as_of: dt.date | None = None
    note: str | None = Field(None, max_length=300)


class MBThemeBody(BaseModel):
    name: str | None = Field(None, max_length=80)
    thesis: str | None = Field(None, max_length=4000)
    keywords: list[str] | None = None
    review_date: dt.date | None = None
    active: bool | None = None


class MBMemberBody(BaseModel):
    symbol: str = Field(min_length=1, max_length=20)
    add: bool = True
    note: str | None = Field(None, max_length=300)


class MBAdoptBody(BaseModel):
    key: str = Field(min_length=1, max_length=120)
    symbols: list[str] | None = None
    name: str | None = Field(None, max_length=80)


class TAccountBody(BaseModel):
    start_capital: float | None = Field(None, gt=0, lt=1e9)
    slots: int | None = Field(None, ge=1, le=50)
    slot_size: float | None = Field(None, gt=0, lt=1e9)
    broker: str | None = Field(None, max_length=40)
    settings: dict | None = None


class TFillBody(BaseModel):
    symbol: str = Field(min_length=1, max_length=40)
    side: str = Field(pattern="^(buy|sell)$")
    qty: float = Field(gt=0, lt=1e9)
    price: float = Field(gt=0, lt=1e9)
    filled_at: dt.datetime | None = None
    fees: float | None = Field(None, ge=0, lt=1e9)
    origin: str | None = Field(None, pattern="^(system|mine)$")
    buy_day_id: int | None = None
    thesis: str | None = Field(None, max_length=2000)
    advice_id: int | None = None
    confirm_over: bool = False
    force: bool = False
    size_reason: str | None = Field(None, max_length=500)


class TFillEditBody(BaseModel):
    qty: float | None = Field(None, gt=0, lt=1e9)
    price: float | None = Field(None, gt=0, lt=1e9)
    fees: float | None = Field(None, ge=0, lt=1e9)
    filled_at: dt.datetime | None = None
    reason: str | None = Field(None, max_length=300)


class TReasonBody(BaseModel):
    reason: str | None = Field(None, max_length=300)


class TChooseBody(BaseModel):
    buy_day_id: int
    symbols: list[str] = Field(max_length=10)


class TBuildBody(BaseModel):
    session: dt.date | None = None
    source: str | None = Field(None, max_length=60)
    latest: bool = False  # no run for the expected day yet: use the newest one


class TAdviceBody(BaseModel):
    state: str = Field(max_length=20)
    reason: str | None = Field(None, max_length=300)
    note: str | None = Field(None, max_length=1000)


class THoldingBody(BaseModel):
    symbol: str = Field(min_length=1, max_length=40)
    qty: float = Field(gt=0, lt=1e9)
    avg_price: float = Field(gt=0, lt=1e9)
    buy_date: dt.date | None = None
    added_on: dt.date | None = None
    broker: str | None = Field(None, max_length=40)
    note: str | None = Field(None, max_length=500)
    exit_mode: str = Field("thesis", pattern="^(v0|thesis)$")
    review_date: dt.date | None = None
    thesis: str | None = Field(None, max_length=500)


class THoldingEditBody(BaseModel):
    qty: float | None = Field(None, gt=0, lt=1e9)
    avg_price: float | None = Field(None, gt=0, lt=1e9)
    buy_date: dt.date | None = None
    broker: str | None = Field(None, max_length=40)
    note: str | None = Field(None, max_length=500)
    exit_mode: str | None = Field(None, pattern="^(v0|thesis)$")
    review_date: dt.date | None = None
    thesis: str | None = Field(None, max_length=500)


class TMoveBody(BaseModel):
    mode: str = Field("thesis", pattern="^(v0|thesis)$")
    review_date: dt.date | None = None
    thesis: str | None = Field(None, max_length=500)


class TIncidentBody(BaseModel):
    note: str = Field(min_length=1, max_length=500)


class TAdjustBody(BaseModel):
    symbol: str = Field(min_length=1, max_length=40)
    qty: float = Field(gt=0, lt=1e9)
    avg: float = Field(gt=0, lt=1e9)
    note: str | None = Field(None, max_length=500)
    target: str | None = Field(None, pattern="^(trade|holding)$")


class TGrowwChoiceBody(BaseModel):
    choice: str = Field(pattern="^(groww|mine)$")


class THoldingTradeBody(BaseModel):
    side: str = Field(pattern="^(buy|sell)$")
    qty: float = Field(gt=0, lt=1e9)
    price: float = Field(gt=0, lt=1e9)


class THoldingUploadBody(BaseModel):
    filename: str = Field(max_length=200)
    content: str = Field(max_length=8_000_000)  # base64


class THoldingImportBody(BaseModel):
    rows: list[THoldingBody] = Field(max_length=300)


class TCashBody(BaseModel):
    kind: str = Field(pattern="^(deposit|withdrawal|dividend|fee|adjustment)$")
    amount: float = Field(lt=1e10, gt=-1e10)
    on: dt.date | None = None
    fx_rate: float | None = Field(None, gt=0, lt=1e5)
    note: str | None = Field(None, max_length=300)


class TNoteBody(BaseModel):
    thesis: str | None = Field(None, max_length=2000)
    notes: str | None = Field(None, max_length=4000)


class TJournalBody(BaseModel):
    note: str = Field(min_length=1, max_length=2000)
    tag: str | None = Field(None, pattern="^(plan|fear|greed|fomo)$")


def _clean_dict(d: dict) -> dict:
    return {k: (v.isoformat() if isinstance(v, dt.date) else v) for k, v in d.items()}


def err(status: int, message: str, hint: str | None = None, code: str = "error") -> JSONResponse:
    """Every API error has the same shape: what went wrong, and what to do about it."""
    return JSONResponse({"error": message, "hint": hint, "code": code}, status_code=status)


STATIC = Path(__file__).parent / "static"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1", "testserver"}


@contextlib.contextmanager
def db():
    conn = data.research_connection()
    try:
        yield conn
    finally:
        conn.close()


def create_app(runner: JobRunner | None = None) -> FastAPI:
    app = FastAPI(title="Jineeei", docs_url=None, redoc_url=None, openapi_url=None)
    runner = runner or QueueRunner()  # nothing runs in this process: jobs are queued for `jineeei job-runner`

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = (request.headers.get("host") or "").rsplit(":", 1)[0].lower()
        if host.startswith("[") and "]" in host:
            host = host[: host.index("]") + 1]
        if host not in LOCAL_HOSTS:
            return PlainTextResponse("forbidden host", status_code=400)
        if request.headers.get("x-manager-token") and not request.url.path.startswith("/api/manager/"):
            return PlainTextResponse("forbidden", status_code=403)  # a run token reaches the manager routes and nothing else
        if request.method not in ("GET", "HEAD"):
            origin = request.headers.get("origin")
            origin_host = (origin or "").split("://")[-1].rsplit(":", 1)[0].lower()
            if request.headers.get("x-jineeei-action") != "1" or (
                origin and origin_host not in LOCAL_HOSTS
            ):
                return PlainTextResponse("forbidden", status_code=403)
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; "
            "connect-src 'self'; frame-ancestors 'none'"
        )
        return response

    def market_param(m: str) -> str:
        m = m.upper()
        if m not in ("IN", "US"):
            raise HTTPException(404, "market must be IN or US")
        return m

    @app.get("/api/overview")
    def overview():
        with db() as conn:
            return services.overview(conn)

    @app.get("/api/market/{m}")
    def market(m: str):
        with db() as conn:
            return services.market(conn, market_param(m))

    # ---- Markets > World (read-only; series keys are checked against config/world.toml)
    def world_call(fn, *a):
        try:
            with db() as conn:
                return fn(conn, *a)
        except world_service.BadRequest as e:
            return err(400, str(e), "Pick from the lists on the page.", "bad_request")

    @app.get("/api/world/catalog")
    def world_catalog():
        return world_call(world_service.catalog)

    @app.get("/api/world/chart")
    def world_chart(
        keys: str = "",
        range: str = "1Y",
        view: str = "rebased",
        num: str | None = None,
        den: str | None = None,
        log: bool = False,
        rebase: bool = False,
    ):
        return world_call(world_service.chart, keys, range, view, num, den, log, rebase)

    @app.get("/api/world/correlations")
    def world_correlations(keys: str, window: str = "1Y", freq: str = "daily"):
        return world_call(world_service.correlations, keys, window, freq)

    @app.get("/api/world/rolling")
    def world_rolling(a: str, b: str, window: int = 60, span: str = "3Y", basis: str = "aligned"):
        return world_call(world_service.rolling, a, b, window, span, basis)

    @app.get("/api/world/decoupling")
    def world_decoupling(a: str = "nifty50", b: str = "spx"):
        return world_call(world_service.decoupling, a, b)

    @app.get("/api/world/leadlag")
    def world_leadlag_card():
        return world_call(world_service.leadlag_card)

    @app.get("/api/symbols/{m}")
    def symbols(m: str, q: str = ""):
        with db() as conn:
            return services.symbols(conn, market_param(m), q)

    @app.get("/api/stock/{m}/{symbol}")
    def stock(m: str, symbol: str, years: float = Query(2, gt=0, le=30)):
        with db() as conn:
            out = services.stock(conn, market_param(m), symbol.upper(), years)
        if not out["found"]:
            return err(404, f"No stock called {symbol.upper()} in {services.MKT_NAME[m.upper()]}.",
                       "Check the spelling, or type part of the company name and pick a match.",
                       "not_found")  # fmt: skip
        return out

    @app.get("/api/stock/{m}/{symbol}/intraday")
    def intraday(m: str, symbol: str):
        mk = market_param(m)
        if mk == "IN":  # Groww's 1-minute prices first (the paid live plan); NSE's chart feed only when Groww has nothing
            try:
                from ..groww import live as glive

                with db() as conn:
                    g = glive.intraday(conn, symbol)
                    if g:
                        return pricebook.stitch_intraday(conn, mk, symbol, g)
            except Exception as e:  # noqa: BLE001 - the NSE fallback must always be tried
                log.warning("groww intraday unavailable: %s", type(e).__name__)
        d = live.intraday(mk, symbol.upper())
        with db() as conn:  # while open the last point is the price book's price, the same the tiles show
            return pricebook.stitch_intraday(conn, mk, symbol, d)

    @app.get("/api/live/IN")
    def live_in():
        """The Groww feed's state and NIFTY 50 live, for the sidebar and the Markets page."""
        from ..groww import live as glive

        with db() as conn:
            return glive.index_live(conn)

    @app.get("/api/live/US")
    def live_us():
        """SPY, QQQ, IWM and DIA from Alpaca's IEX feed (real time), with the US market hours, for the Markets page."""
        from .. import alpaca_live

        with db() as conn:
            hrs = trades_service.market_hours(conn, "US")
        return {**alpaca_live.index_live(), "hours": {"open": hrs["open"], "opens": hrs["opens"], "closes": hrs["closes"]}}

    @app.get("/api/live/IN/movers")
    def live_in_movers():
        """Top gainers and losers and the breadth of the Groww-subscribed stocks now (the last session's when the market is shut)."""
        from ..groww import live as glive

        with db() as conn:
            return glive.movers_in(conn)

    @app.get("/api/live/US/movers")
    def live_us_movers():
        """The same for the 100 most liquid US stocks (IEX prints, cached 60 s)."""
        from .. import alpaca_live

        with db() as conn:
            return alpaca_live.movers(conn)

    @app.get("/api/live/IN/range")
    def live_in_range(symbols: str = Query("", max_length=6000)):
        """Opening-range state (above / inside / below the first 15 minutes) from the stored 1-minute bars."""
        from . import live_pages

        with db() as conn:
            return live_pages.opening_range(conn, symbols.split(","))

    @app.get("/api/live/{m}/books")
    def live_books(m: str):
        """Held quantities of My Book, Trades and Jineeei trades, for the Overview's live tiles."""
        from . import live_pages

        with db() as conn:
            return live_pages.books(conn, market_param(m))

    @app.get("/api/stock/{m}/{symbol}/news")
    def news(m: str, symbol: str):
        m = market_param(m)
        items = live.news(m, symbol.upper())
        with db() as conn:
            return {"items": services.news_with_reaction(conn, m, symbol.upper(), items),
                    "source": "NSE corporate announcements" if m == "IN"
                    else "Alpaca news (Benzinga)"}  # fmt: skip

    @app.get("/api/stock/{m}/{symbol}/analysts")
    def analysts(m: str, symbol: str):
        if market_param(m) != "US":
            return err(404, "No free source of analyst targets for Indian stocks.",
                       "Broker research (e.g. via your broker's app) is the usual source.",
                       "not_available")  # fmt: skip
        return live.analysts(symbol.upper())

    @app.get("/api/research/event-study/{m}")
    def event_study(
        m: str,
        years: int = Query(3, ge=1, le=10),
        vol: float = Query(2.0, ge=0, le=20),
        horizon: int = Query(20, ge=1, le=120),
        deliv: float | None = Query(None, ge=-100, le=100),
    ):
        with db() as conn:
            return studies.view(conn, "event-study", market_param(m), {"years": years, "vol": vol, "horizon": horizon, "deliv": deliv})

    @app.get("/api/research/movers/{m}")
    def movers_study(
        m: str,
        years: int = Query(5, ge=2, le=10),
        target: float = Query(0.10, ge=0.03, le=0.5),
        stop: float = Query(0.05, ge=0, le=0.5),
        top: int = Query(5, ge=1, le=20),
        horizon: int = Query(20, ge=5, le=60),
        exit_before: bool = False,
    ):
        with db() as conn:
            return studies.view(conn, "movers", market_param(m), {"years": years, "target": target, "stop": stop, "top": top, "horizon": horizon, "exit_before": exit_before})

    @app.get("/api/research/entry-timing/{m}")
    def entry_timing_study(
        m: str,
        years: int = Query(5, ge=2, le=10),
        target: float = Query(0.10, ge=0.03, le=0.5),
        stop: float = Query(0.05, ge=0.01, le=0.5),
        top: int = Query(5, ge=1, le=20),
        horizon: int = Query(20, ge=5, le=60),
    ):
        with db() as conn:
            return studies.view(conn, "entry-timing", market_param(m), {"years": years, "target": target, "stop": stop, "top": top, "horizon": horizon})

    @app.get("/api/research/news-reader")
    def news_reader_page(model: str = Query("", max_length=100)):
        with db() as conn:
            return services.news_reader_view(conn, model)

    @app.post("/api/research/news-reader/check")
    def news_reader_check(body: LabelCheckBody):
        from ..research import news_reader

        with _write() as wconn:
            try:
                news_reader.save_check(wconn, body.news_id, body.model, body.verdict, body.correct_type, body.correct_sentiment)
            except LookupError as e:
                raise HTTPException(404, "That label no longer exists.") from e
            except ValueError as e:
                raise HTTPException(422, str(e)) from e
        services.CACHE.clear()
        return {"ok": True}

    @app.get("/api/research/market-direction/{m}")
    def market_direction_latest(m: str):
        with db() as conn:
            return services.market_direction_view(conn, market_param(m))

    @app.get("/api/swing")
    def swing_page():
        with db() as conn:
            return services.swing_page(conn)

    @app.get("/api/swing/record")
    def swing_record(m: str | None = Query(None, pattern="^(IN|US)$")):
        with db() as conn:
            return services.swing_record_view(conn, m)

    @app.get("/api/alerts/live")
    def live_alerts_state():
        """The Data page's rows: each live Telegram alert kind, muted or not, and how many went out in 24 hours."""
        from ..research import live_alerts

        with db() as conn:
            return {"kinds": live_alerts.settings(conn)}

    @app.post("/api/alerts/live/{kind}")
    def live_alerts_mute(kind: str, body: LiveAlertMuteBody):
        from ..research import live_alerts

        with _write() as wconn:
            try:
                r = live_alerts.set_mute(wconn, kind, body.muted)
            except ValueError as e:
                raise HTTPException(404, str(e)) from e
        return r

    @app.post("/api/swing/watch")
    def swing_watch(body: SwingBody):
        from ..research import swing

        with _write() as wconn:
            try:
                w = swing.add_watch(wconn, body.market, body.symbol, **body.model_dump(exclude={"market", "symbol"}, exclude_unset=True))
            except LookupError as e:
                raise HTTPException(404, str(e)) from e
            except ValueError as e:
                raise HTTPException(422, str(e)) from e
        services.CACHE.clear()
        return _clean_dict(w)

    @app.get("/api/range-finder/{m}")
    def range_finder_live(m: str):
        with db() as conn:
            return services.range_finder_view(conn, market_param(m))

    @app.get("/api/range-finder/{m}/study")
    def range_finder_study(m: str):
        with db() as conn:
            return services.range_finder_study_view(conn, market_param(m))

    @app.get("/api/range-finder/{m}/why")
    def range_finder_why(m: str, symbol: str = Query(..., min_length=1, max_length=20, pattern="^[A-Za-z0-9.&_-]+$")):
        with db() as conn:
            return services.range_finder_why_view(conn, market_param(m), symbol)

    @app.post("/api/range-finder/add")
    def range_finder_add(body: RangeAddBody):
        from ..research import range_finder

        with _write() as wconn:
            try:
                w = range_finder.add_to_watchlist(wconn, body.market, body.symbol, stop_pct=body.stop_pct)
            except LookupError as e:
                raise HTTPException(404, str(e)) from e
            except ValueError as e:
                raise HTTPException(422, str(e)) from e
        services.CACHE.clear()
        return _clean_dict(w)

    @app.post("/api/swing/{m}/{symbol}/remove")
    def swing_remove(m: str, symbol: str):
        with _write() as wconn:
            wconn.execute("DELETE FROM swing_watch WHERE market = %s AND symbol = %s", (market_param(m), symbol.upper()))
            wconn.commit()
        services.CACHE.clear()
        return {"ok": True}

    @app.get("/api/swing/{m}/{symbol}/study")
    def swing_study(m: str, symbol: str, sell_up: float | None = Query(None, gt=0, le=1), rebuy_down: float | None = Query(None, gt=0, lt=1),
                    mode: str | None = Query(None, pattern="^(day|run)$")):
        owner = {k: v for k, v in (("sell_up", sell_up), ("rebuy_down", rebuy_down), ("mode", mode)) if v is not None}
        with db() as conn:
            try:
                return services.swing_study_view(conn, market_param(m), symbol, owner)
            except KeyError as e:
                raise HTTPException(404, "No prices stored for that stock.") from e

    @app.get("/api/research/verdicts/{m}")
    def verdicts_board(m: str):
        with db() as conn:
            return services.verdicts_view(conn, market_param(m))

    @app.get("/api/research/observe/{m}")
    def observe_latest(m: str):
        with db() as conn:
            return services.observe_view(conn, market_param(m))

    @app.get("/api/research/exits/{m}")
    def exit_study_latest(m: str):
        with db() as conn:
            return services.exit_study_view(conn, market_param(m))

    @app.get("/api/research/pullback/{m}")
    def pullback_latest(m: str, source: str = Query("strong", pattern="^(strong|results)$")):
        with db() as conn:
            return services.pullback_view(conn, market_param(m), source)

    @app.get("/api/research/eve-rally/{m}")
    def eve_rally_latest(m: str):
        with db() as conn:
            return services.eve_rally_view(conn, market_param(m))

    @app.get("/api/market/{m}/catalysts")
    def market_catalysts(m: str):
        with db() as conn:
            return services.news_catalysts_view(conn, market_param(m))

    @app.get("/api/ml-challengers/{m}")
    def ml_challengers(m: str):
        with db() as conn:
            return services.ml_challengers_view(conn, market_param(m))

    @app.get("/api/market/{m}/movers-explained")
    def market_movers_explained(m: str):
        with db() as conn:
            return services.movers_explained_view(conn, market_param(m))

    @app.get("/api/paper/{m}/catalyst-intraday")
    def paper_catalyst_intraday(m: str):
        with db() as conn:
            return services.catalyst_intraday_view(conn, market_param(m))

    @app.post("/api/paper/{m}/catalyst-intraday/refresh")
    def paper_catalyst_intraday_refresh(m: str):
        """Scores the finished catalyst-intraday sessions again from the latest stored prices (no Telegram) and returns the page's data."""
        with _write() as wconn:
            return services.catalyst_intraday_refresh(wconn, market_param(m))

    @app.get("/api/research/news-catalysts/{m}")
    def news_catalysts_study(m: str):
        with db() as conn:
            return services.news_study_view(conn, market_param(m))

    @app.get("/api/research/intraday-study/{m}")
    def intraday_study_latest(m: str):
        with db() as conn:
            return services.intraday_study_view(conn, market_param(m))

    @app.get("/api/research/low-break/{m}")
    def low_break_latest(m: str):
        with db() as conn:
            return services.low_break_view(conn, market_param(m))

    @app.get("/api/research/results/{m}")
    def results_study(m: str, years: int = Query(5, ge=2, le=10)):
        with db() as conn:
            return studies.view(conn, "results", market_param(m), {"years": years})

    @app.get("/api/research/strong-results/{m}")
    def strong_results(
        m: str,
        years: int = Query(5, ge=2, le=10),
        growth: float = Query(0.30, ge=0.05, le=3),
        drop: float = Query(0.20, ge=0.05, le=1),
        target: float = Query(0.15, ge=0.03, le=0.5),
        stop: float = Query(0.08, ge=0, le=0.5),
        hold: int = Query(20, ge=5, le=40),
        entry: str = Query("close_t0", pattern="^(close_t0|open_t1|confirm)$"),
    ):
        with db() as conn:
            return studies.view(conn, "strong-results", market_param(m), {"years": years, "growth": growth, "drop": drop, "target": target, "stop": stop, "hold": hold, "entry": entry})

    @app.get("/api/research/nowcast/{m}")
    def nowcast_study(
        m: str,
        years: int = Query(5, ge=2, le=10),
        growth: float = Query(0.25, ge=0.05, le=2),
        need_accel: bool = True,
        need_margin: bool = True,
    ):
        market = market_param(m)
        if market != "IN":
            return err(422, "The results nowcast is India only for now.",
                       "US companies don't publish monthly sales or provisional numbers this way.", "bad_input")  # fmt: skip
        with db() as conn:
            return studies.view(conn, "nowcast", market, {"years": years, "growth": growth, "need_accel": need_accel, "need_margin": need_margin})

    @app.get("/api/nowcast/{m}/review")
    def nowcast_review_queue(m: str):
        with db() as conn:
            return services.nowcast_review(conn, market_param(m))

    @app.post("/api/nowcast/{m}/review")
    def nowcast_review_row(m: str, body: BusinessUpdateBody):
        """Confirms a low-confidence number (optionally corrected) or throws it away."""
        market = market_param(m)
        with _write() as wconn:
            n = business_updates.review(wconn, market, body.symbol, body.kind, body.period_end, body.metric,
                                        body.segment, body.value, body.yoy_pct, body.prior_value, body.reject)  # fmt: skip
            wconn.commit()
        services.CACHE.clear()
        return {"changed": n}

    @app.get("/api/predictions")
    def predictions_list(
        status: str = "open", market: str | None = None, symbol: str | None = None
    ):
        if status not in services.PREDICTION_STATUSES:
            return err(
                422,
                f"Unknown status '{status}'.",
                "Use open, scored, cancelled or all.",
                "bad_input",
            )
        with db() as conn:
            return services.predictions_view(conn, status, market_param(market) if market else None,
                                             symbol.upper() if symbol else None)  # fmt: skip

    @app.post("/api/predictions")
    def predictions_create(body: PredictionBody):
        """Saves a forecast now (server time is the record) and scores what can already be scored."""
        market = market_param(body.market)
        with _write() as wconn:
            try:
                r = predictions.create(wconn, market, body.symbol, [x.model_dump() for x in body.legs], body.thesis,
                                       body.tags, body.plan.model_dump() if body.plan else None, body.stated_at)  # fmt: skip
            except predictions.Invalid as e:
                return err(422, str(e), None, "bad_input")
            predictions.score_all(wconn)  # fills base rates, and scores a back-dated one at once
        return _clean_dict(
            {"id": r["id"], "ref_price": r["ref_price"], "created_at": r["created_at"].isoformat()}
        )

    @app.post("/api/predictions/score")
    def predictions_score():
        with _write() as wconn:
            return predictions.score_all(wconn)

    @app.post("/api/predictions/{pid}/cancel")
    def predictions_cancel(pid: int):
        with _write() as wconn:
            try:
                return predictions.cancel(wconn, pid)
            except predictions.Locked as e:
                return err(409, str(e), None, "locked")
            except KeyError as e:
                return err(404, str(e.args[0]), None, "not_found")

    @app.get("/api/stock/{m}/{symbol}/predictions")
    def stock_predictions(m: str, symbol: str):
        with db() as conn:
            return services.predictions_view(conn, "all", market_param(m), symbol.upper())

    @app.get("/api/pool/{m}")
    def pool_get(m: str):
        with db() as conn:
            return services.pool_view(conn, market_param(m))

    @app.get("/api/lanes/{m}")
    def lanes_get(m: str):
        """The lane registry for the Recommended page: each lane's status, evidence and live record, and the change log."""
        with db() as conn:
            return services._clean_all(lanes.view(conn, market_param(m)))

    @app.post("/api/lanes/{m}/status")
    def lanes_set(m: str, body: LaneBody):
        """The owner's decision on a lane's status (logged: who, when, why). Nothing else changes a status."""
        market = market_param(m)
        if not body.lane.startswith(market + ":"):
            return err(422, f"{body.lane} is not a {market} lane.", None, "bad_input")
        with _write() as wconn:
            try:
                lanes.set_status(wconn, body.lane, body.status, body.reason, actor=body.by + " (page)", via="page")
            except lanes.Invalid as e:
                return err(422, str(e), None, "bad_input")
            return services._clean_all(lanes.view(wconn, market))

    @app.post("/api/trades/{m}/exit-review/{rid}")
    def exit_policy_review(m: str, rid: int, body: LaneReviewBody):
        """The owner's answer to an exit policy proposal: approving records it and returns the config edit (nothing is switched by itself),
        dismissing needs a reason."""
        market = market_param(m)
        with _write() as wconn:
            try:
                r = exit_review.decide(wconn, rid, body.decision == "approve", body.by + " (page)", body.note, market)
            except exit_review.Invalid as e:
                wconn.rollback()
                return err(422, str(e), None, "bad_input")
            return services._clean_all(r)

    @app.post("/api/lanes/{m}/review/{rid}")
    def lanes_review(m: str, rid: int, body: LaneReviewBody):
        """The owner's answer to a live-review proposal: approving sets the status (logged), dismissing needs a reason."""
        market = market_param(m)
        with _write() as wconn:
            try:
                r = lane_review.decide(wconn, rid, body.decision == "approve", body.by + " (page)", body.note, via="page")
            except lanes.Invalid as e:
                wconn.rollback()
                return err(422, str(e), None, "bad_input")
            if not r["lane"].startswith(market + ":"):
                return err(422, f"Review #{rid} is not a {market} lane.", None, "bad_input")
            return services._clean_all(lanes.view(wconn, market))

    @app.post("/api/pool/{m}/refresh")
    def pool_refresh(m: str):
        """Collects today's picks from every source (no models; the Rank job runs those)."""
        with _write() as wconn:
            r = pool.refresh(wconn, market_param(m))
        if r.get("as_of") is None:
            return err(
                409,
                f"Couldn't fill the pool: {r.get('reason')}.",
                "Collect today's prices first.",
                "no_data",
            )
        return _clean_dict(r)

    @app.post("/api/pool/{m}/strong-results")
    def pool_strong_results(m: str):
        """Adds the stocks that pass the Strong-results rule now (filed in the last 14 days)."""
        with _write() as wconn:
            return _clean_dict(pool.add_strong_results(wconn, market_param(m)))

    @app.post("/api/pool/{m}/nowcast")
    def pool_nowcast(m: str):
        """Adds the stocks whose business updates point to a strong quarter (results not out yet)."""
        with _write() as wconn:
            return _clean_dict(pool.add_nowcast(wconn, market_param(m)))

    @app.post("/api/pool/{m}/to-paper")
    def pool_to_paper(m: str, body: PoolSendBody):
        """Saves the chosen stocks as a Paper test list (with a random control) to check them later."""
        market = market_param(m)
        with _write() as wconn:
            try:
                r = paper.from_pool(wconn, market, body.symbols)
            except paper.Locked as e:
                return err(
                    409, str(e), "Send it after tonight's data update, for the next list.", "locked"
                )
            except ValueError as e:
                return err(409, str(e), None, "stale")
        if not r.get("algo"):
            return err(409, "Nothing to add: " + r.get("reason", "no picks") + ".", None, "no_data")
        return _clean_dict(r)

    @app.post("/api/pool/{m}/add")
    def pool_add(m: str, body: PoolBody):
        with _write() as wconn:
            try:
                return _clean_dict(pool.add_manual(wconn, market_param(m), body.symbol, body.note))
            except predictions.Invalid as e:
                return err(422, str(e), None, "bad_input")

    @app.post("/api/pool/{m}/remove")
    def pool_remove(m: str, body: PoolBody):
        with _write() as wconn:
            return {"removed": pool.remove(wconn, market_param(m), body.symbol)}

    @app.post("/api/evaluate/{m}")
    def evaluate_pool(m: str, hold: int = Query(20, ge=5, le=60)):
        """The Evaluator on the whole pool and the models' top list: checklist and a 0-100 mark each."""
        market = market_param(m)
        with _write() as wconn:
            r = evaluator.run_pool(wconn, market, hold)
        if not r.get("ok"):
            return err(409, f"Nothing to evaluate: {r.get('reason')}.", "Fill and rank the pool first.", "no_data")
        services.CACHE.clear()
        return services._clean_all({k: v for k, v in r.items() if k != "rows"})

    @app.get("/api/evaluate/{m}/{symbol}")
    def evaluate_card(m: str, symbol: str):
        """The latest stored evaluation of a stock with every check and its evidence."""
        with db() as conn:
            c = evaluator.card(conn, market_param(m), symbol)
        if c is None:
            return err(404, f"{symbol.upper()} has not been evaluated yet.", "Press Evaluate in Recommended stocks.", "not_found")
        return services._clean_all(c)

    @app.post("/api/evaluate/{m}/{symbol}")
    def evaluate_one(m: str, symbol: str, hold: int = Query(20, ge=5, le=60)):
        """Evaluates any stock now (not only pool stocks) and stores it."""
        market = market_param(m)
        sym = symbol.upper()
        with _write() as wconn:
            if not wconn.execute("SELECT 1 FROM instruments WHERE market = %s AND symbol = %s", (market, sym)).fetchone():
                return err(404, f"No stock called {sym}.", None, "not_found")
            info, run = evaluator.pool_targets(wconn, market, evaluator.paper.last_session(wconn, market))
            rows = evaluator.evaluate(wconn, market, [sym], hold=hold, pool_info=info, run=run)
            evaluator.store(wconn, market, rows, {sym: info.get(sym) or {"context": "manual"}}, evaluator.load_config()["version"])
            c = evaluator.card(wconn, market, sym)
        if c is None:
            return err(409, f"No prices stored for {sym}.", None, "no_data")
        services.CACHE.clear()
        return services._clean_all(c)

    @app.get("/api/paper/{m}")
    def paper_view(m: str, date: dt.date | None = None, key: str | None = None):
        with db() as conn:
            return services.paper_view(conn, market_param(m), date, key)

    def _write():
        from ..db import connect

        return paper.float_numeric(connect())

    @app.post("/api/paper/{m}/create")
    def paper_create(m: str):
        """Saves the algo list (and random control) for the last stored session now."""
        market = market_param(m)
        with _write() as wconn:
            r = paper.create_batch(wconn, market)
        if not r.get("created") and r.get("reason") != "exists":
            return err(409, f"Couldn't make the list: {r.get('reason')}.",
                       "Check that today's prices and universe were collected (Data page).",
                       "no_data")  # fmt: skip
        return _clean_dict(r)

    @app.post("/api/paper/{m}/pick")
    def paper_pick(m: str, body: PickBody):
        market = market_param(m)
        with _write() as wconn:
            try:
                if body.pick is None:
                    paper.set_note(wconn, market, body.date, body.symbol.upper(), body.note or "",
                                   key=body.key)  # fmt: skip
                    return {"ok": True}
                return paper.set_owner_pick(wconn, market, body.date, body.symbol.upper(),
                                            body.pick, body.note, key=body.key)  # fmt: skip
            except paper.Locked as e:
                return err(409, str(e), "Later lists can still be changed until their market open.",
                           "locked")  # fmt: skip
            except KeyError as e:
                return err(404, str(e.args[0]), None, "not_found")

    @app.post("/api/paper/{m}/from-study")
    def paper_from_study(m: str, body: StudyBody):
        """Saves a Movers study run's latest picks (all rules, or the given ones) as a paper
        list tracked with that run's take profit / stop / holding period."""
        market = market_param(m)
        with db() as conn:  # the last stored run with these settings (the web process never computes a study)
            study = studies.view(conn, "movers", market, {"years": body.years, "target": body.target, "stop": body.stop,
                                                          "top": body.top, "horizon": body.horizon})  # fmt: skip
        unknown = set(body.rules or []) - {r["rule"] for r in study["rules"]}
        if unknown:
            return err(422, f"Unknown rule: {', '.join(sorted(unknown))}", None, "bad_rule")
        with _write() as wconn:
            try:
                r = paper.from_study(wconn, market, study, body.rules)
            except paper.Locked as e:
                return err(409, str(e), "Send it after tonight's data update, for the next list.",
                           "locked")  # fmt: skip
            except ValueError as e:
                return err(409, str(e), "Press Run study, then send again.", "stale")
        if not r.get("algo"):
            return err(409, "Nothing to add: " + r.get("reason", "no picks") + ".", None, "no_data")
        return _clean_dict(r)

    @app.post("/api/paper/{m}/delete")
    def paper_delete(m: str, body: ListBody):
        market = market_param(m)
        with _write() as wconn:
            try:
                return paper.delete_list(wconn, market, body.date, body.key)
            except paper.Locked as e:
                return err(409, str(e), None, "locked")
            except KeyError as e:
                return err(404, str(e.args[0]), None, "not_found")

    @app.post("/api/paper/{m}/my-trade")
    def paper_my_trade(m: str, body: MyTradeBody):
        """The owner's own handling of one of his picks: buy price, Auto/Manual exits, a
        manual close (date + price) or undoing it."""
        market = market_param(m)
        with _write() as wconn:
            try:
                return paper.set_my_trade(
                    wconn,
                    market,
                    body.date,
                    body.symbol.upper(),
                    body.key,
                    entry_price=body.entry_price,
                    clear_entry=body.clear_entry,
                    auto=body.auto,
                    close_date=body.close_date,
                    close_price=body.close_price,
                    reopen=body.reopen,
                )
            except paper.Locked as e:
                return err(409, str(e), None, "closed")
            except ValueError as e:
                return err(422, str(e), None, "bad_input")
            except KeyError as e:
                return err(404, str(e.args[0]), None, "not_found")

    @app.post("/api/paper/{m}/track")
    def paper_track(m: str):
        with _write() as wconn:
            return paper.track(wconn, market_param(m))


    # ------------------------------------------------------------------ Trades (the real-money test)
    @app.exception_handler(trades.TradesError)
    async def trades_error(request: Request, exc: trades.TradesError):
        table = {trades.NotFound: (404, "not_found"), trades.NoSlot: (409, "no_slot"), trades.Paused: (409, "paused"), trades.Oversize: (409, "needs_reason"),
                 trades.Locked: (409, "locked")}  # fmt: skip
        code = next((table[c] for c in type(exc).__mro__ if c in table), (422, "bad_input"))  # subclasses (My Book's errors) map like their parent
        return err(code[0], str(exc), None, code[1])

    @app.get("/api/trades/{m}")
    def trades_page(m: str, full: bool = False):
        """The fast summary (header, slots, advice, cards). `full=1` adds the lazy sections in one call."""
        with db() as conn:
            return trades_service.page(conn, market_param(m), full=full)

    @app.get("/api/trades/{m}/section/{name}")
    def trades_section(m: str, name: str):
        """A lazy section of the Trades page: chart, allocation, record or tax. Cached until the next write or the nightly run."""
        with db() as conn:
            return trades_service.lazy(conn, market_param(m), name)

    @app.get("/api/trades/{m}/prices")
    def trades_prices(m: str, symbols: str = Query("", max_length=6000)):
        with db() as conn:
            return trades_service.prices(conn, market_param(m), [x for x in symbols.split(",") if x.strip()])

    @app.get("/api/trades/{m}/advice-scorecard")
    def trades_advice_scorecard(m: str):
        with db() as conn:
            return services.advice_scorecard_view(conn, market_param(m))

    @app.get("/api/trades/{m}/buy-day")
    def trades_buy_day(m: str, session: dt.date | None = None):
        with db() as conn:
            return trades_service.buy_day(conn, market_param(m), session)

    @app.get("/api/trades/{m}/position/{kind}/{rid}")
    def trades_position(m: str, kind: str, rid: int):
        if kind not in ("trade", "holding"):
            raise HTTPException(404, "kind must be trade or holding")
        with db() as conn:
            return trades_service.position(conn, market_param(m), kind, rid)

    @app.get("/api/trades/{m}/export")
    def trades_export(m: str, what: str = "trades"):
        with db() as conn:
            body = trades_service.export_csv(conn, market_param(m), what)
        return PlainTextResponse(body, media_type="text/csv",
                                 headers={"Content-Disposition": f"attachment; filename=trades-{m.lower()}-{what}.csv"})  # fmt: skip

    @app.post("/api/trades/{m}/account")
    def trades_account(m: str, body: TAccountBody):
        market = market_param(m)
        with _write() as wconn:
            if trades.get_account(wconn, market) is None:
                over = {k: v for k, v in body.model_dump().items() if v is not None and k != "settings"}
                trades.ensure_account(wconn, market, settings=body.settings, **over)
            else:
                changes = {k: v for k, v in body.model_dump().items() if v is not None and k not in ("settings", "start_capital")}
                changes |= body.settings or {}
                trades.update_account(wconn, market, changes)
            services.CACHE.clear()
            return _clean_dict(trades.summary(wconn, market) | {"ok": True})

    # ------------------------------------------------------------------------------------------------ My Book (advice only: nothing here trades)
    @app.get("/api/mybook/{m}")
    def mybook_page(m: str):
        from ..research import mybook

        with _write() as wconn:  # the page records the opening position of new holdings, so it needs a write connection
            return services._clean_all(mybook.build(wconn, market_param(m)))

    @app.post("/api/mybook/{m}/assign")
    def mybook_assign(m: str, body: MBAssignBody):
        from ..research import mybook

        with _write() as wconn:
            out = mybook.assign(wconn, market_param(m), body.holding_id, body.bucket or None, theme_id=body.theme_id, note=body.note)
        services.CACHE.clear()
        return services._clean_all(out | {"ok": True})

    @app.post("/api/mybook/{m}/reconcile/accept")
    def mybook_reconcile_accept(m: str, body: MBAcceptBody):
        """You confirm the assumed opening balances (all, or one stock's): the book stops being marked provisional for them."""
        from ..research import mybook_reconcile

        with _write() as wconn:
            n = mybook_reconcile.accept(wconn, market_param(m), body.symbol)
        services.CACHE.clear()
        return {"ok": True, "confirmed": n}

    @app.post("/api/mybook/{m}/log")
    def mybook_log(m: str, body: MBLogBody):
        """A buy / add / sell of a holding. `preview` returns the plan warnings only; a trade beyond the plan needs a typed reason."""
        from ..research import mybook

        with _write() as wconn:
            out = mybook.log_event(wconn, market_param(m), body.holding_id, body.kind, body.qty, body.price, reason=body.reason, preview=body.preview, on=body.on)
        services.CACHE.clear()
        return services._clean_all(out | {"ok": True})

    @app.post("/api/mybook/{m}/position")
    def mybook_position(m: str, body: MBPositionBody):
        from ..research import mybook

        with _write() as wconn:
            out = mybook.add_position(wconn, market_param(m), body.symbol, body.bucket, body.qty, body.price, reason=body.reason, theme_id=body.theme_id)
        services.CACHE.clear()
        return services._clean_all(out | {"ok": True})

    @app.post("/api/mybook/{m}/fact")
    def mybook_fact(m: str, body: MBFactBody):
        from ..research import mybook

        with _write() as wconn:
            out = mybook.set_fact(wconn, market_param(m), body.symbol, body.key, body.value, as_of=body.as_of, text=body.text, note=body.note)
        return services._clean_all(out | {"ok": True})

    @app.get("/api/mybook/{m}/check/{symbol}")
    def mybook_check(m: str, symbol: str):
        from ..research import mybook

        with db() as conn:
            return services._clean_all(mybook.check_stock(conn, market_param(m), symbol.upper()))

    @app.post("/api/mybook/{m}/screen")
    def mybook_screen(m: str):
        """Candidates for buckets 1-3 now (the cheap price filters first, then results and the Evaluator for the few that pass)."""
        from ..research import mybook

        with _write() as wconn:
            out = mybook.run_screens(wconn, market_param(m))
        services.CACHE.clear()
        return services._clean_all(out | {"ok": True})

    @app.post("/api/mybook/{m}/theme")
    def mybook_theme_new(m: str, body: MBThemeBody):
        from ..research import mybook

        if not body.name or not body.thesis:
            return err(422, "A theme needs a name and a written thesis.", code="bad_input")
        with _write() as wconn:
            out = mybook.create_theme(wconn, market_param(m), body.name, body.thesis, body.keywords or [], body.review_date)
        return services._clean_all(out | {"ok": True})

    @app.post("/api/mybook/{m}/theme/{theme_id}")
    def mybook_theme_edit(m: str, theme_id: int, body: MBThemeBody):
        from ..research import mybook

        with _write() as wconn:
            out = mybook.update_theme(wconn, market_param(m), theme_id, body.model_dump(exclude_none=True))
        return services._clean_all(out | {"ok": True})

    @app.post("/api/mybook/{m}/theme/{theme_id}/member")
    def mybook_theme_member(m: str, theme_id: int, body: MBMemberBody):
        from ..research import mybook

        with _write() as wconn:
            out = mybook.theme_member(wconn, market_param(m), theme_id, body.symbol, body.add, note=body.note)
        return services._clean_all(out | {"ok": True})

    @app.get("/api/mybook/{m}/radar")
    def mybook_radar_latest(m: str):
        from ..research import mybook_radar

        with db() as conn:
            return services._clean_all(mybook_radar.latest(conn, market_param(m)) or {"ok": False, "reason": "No radar run yet: press Run radar."})

    @app.post("/api/mybook/{m}/radar")
    def mybook_radar_run(m: str):
        from ..research import mybook_radar

        with _write() as wconn:
            out = mybook_radar.radar(wconn, market_param(m))
        return services._clean_all(out)

    @app.post("/api/mybook/{m}/radar/adopt")
    def mybook_radar_adopt(m: str, body: MBAdoptBody):
        """One click: the radar's theme becomes a bucket 5 theme with a thesis draft, evidence to track and its top screened stocks."""
        from ..research import mybook_radar

        with _write() as wconn:
            out = mybook_radar.adopt(wconn, market_param(m), body.key, symbols=body.symbols, name=body.name)
        services.CACHE.clear()
        return services._clean_all(out | {"ok": True})

    @app.post("/api/trades/{m}/run")
    def trades_run(m: str):
        """Tonight's trades step now: advice for open trades and holdings, and the next buy day's list."""
        market = market_param(m)
        with _write() as wconn:
            from ..research import trade_run

            out = trade_run.run(wconn, market, notify=False)
        services.CACHE.clear()
        return services._clean_all(out)

    @app.post("/api/trades/{m}/buy-day/build")
    def trades_build(m: str, body: TBuildBody):
        market = market_param(m)
        with _write() as wconn:
            session = body.session or trades.next_buy_session(wconn, market, paper.last_session(wconn, market))
            return services._clean_all(trades.build_buy_day(wconn, market, session, source=body.source, latest=body.latest))

    @app.post("/api/trades/{m}/buy-day/choose")
    def trades_choose(m: str, body: TChooseBody):
        market = market_param(m)
        with _write() as wconn:
            return services._clean_all(trades.choose_buys(wconn, market, body.buy_day_id, body.symbols))

    @app.post("/api/trades/{m}/fills")
    def trades_fill(m: str, body: TFillBody):
        market = market_param(m)
        with _write() as wconn:
            r = trades.record_fill(wconn, market, **body.model_dump())
            services.CACHE.clear()
            fid = wconn.execute("SELECT id FROM fills WHERE trade_id = %s AND deleted_at IS NULL ORDER BY created_at DESC, id DESC LIMIT 1", (r["id"],)).fetchone()
            done = {"kind": "fill", "side": body.side, "symbol": r["symbol"], "qty": body.qty, "price": body.price,  # the toast's undo removes this very fill
                    "undo": {"path": f"/fills/{fid[0]}/delete", "body": {"reason": "undone from the toast"}} if fid else None}  # fmt: skip
            return services._clean_all(trades_service.patched(wconn, market, r["symbol"], r, done=done))

    @app.post("/api/trades/{m}/adjust")
    def trades_adjust(m: str, body: TAdjustBody):
        """"Update": set a Trades position or an Existing holding to the broker's total quantity and average price (an adjustment, not a trade)."""
        market = market_param(m)
        with _write() as wconn:
            r = trade_advice.adjust_position(wconn, market, body.symbol, qty=body.qty, avg=body.avg, note=body.note, target=body.target)
            services.CACHE.clear()
            done = {"kind": "adjust", "symbol": r["symbol"], "qty": body.qty, "price": body.avg,
                    "undo": {"path": f"/adjust/{r['adjustment_id']}/undo", "body": {}}}  # fmt: skip
            return services._clean_all(trades_service.patched(wconn, market, r["symbol"], r, done=done, ledger=r["kind"] == "trade"))

    @app.post("/api/trades/{m}/adjust/{aid}/undo")
    def trades_adjust_undo(m: str, aid: int):
        market = market_param(m)
        with _write() as wconn:
            r = trade_advice.undo_adjustment(wconn, market, aid)
            services.CACHE.clear()
            return services._clean_all(trades_service.patched(wconn, market, r["symbol"], r, done={"kind": "undo_adjust", "symbol": r["symbol"]}, ledger=r["kind"] == "trade"))

    @app.post("/api/trades/{m}/adjust/{aid}/groww")
    def trades_adjust_groww(m: str, aid: int, body: TGrowwChoiceBody):
        """The answer to "Groww says X, you set Y": use Groww's numbers, or keep the hand numbers."""
        market = market_param(m)
        with _write() as wconn:
            r = trade_advice.resolve_groww_notice(wconn, market, aid, body.choice)
            services.CACHE.clear()
            return services._clean_all(trades_service.patched(wconn, market, r["symbol"], r, done={"kind": "groww_choice", "symbol": r["symbol"], "choice": body.choice}))

    @app.post("/api/trades/{m}/fills/undo")
    def trades_undo(m: str):
        market = market_param(m)
        with _write() as wconn:
            r = trades.undo_last_fill(wconn, market)
            services.CACHE.clear()
            return services._clean_all(trades_service.patched(wconn, market, r["symbol"], r, done={"kind": "undo", "symbol": r["symbol"]}, ledger=True))

    @app.post("/api/trades/{m}/fills/{fid}/edit")
    def trades_fill_edit(m: str, fid: int, body: TFillEditBody):
        market = market_param(m)
        with _write() as wconn:
            ch = {k: v for k, v in body.model_dump().items() if k != "reason" and v is not None}
            r = trades.edit_fill(wconn, market, fid, ch, body.reason)
            services.CACHE.clear()
            return services._clean_all(trades_service.patched(wconn, market, r["symbol"], r, done={"kind": "edit", "symbol": r["symbol"]}))

    @app.post("/api/trades/{m}/fills/{fid}/delete")
    def trades_fill_delete(m: str, fid: int, body: TReasonBody):
        market = market_param(m)
        with _write() as wconn:
            r = trades.delete_fill(wconn, market, fid, body.reason)
            services.CACHE.clear()
            return services._clean_all(trades_service.patched(wconn, market, r["symbol"], r, done={"kind": "undo", "symbol": r["symbol"]}, ledger=True))

    @app.post("/api/trades/{m}/trade/{tid}/note")
    def trades_note(m: str, tid: int, body: TNoteBody):
        with _write() as wconn:
            return services._clean_all(trades.update_trade(wconn, market_param(m), tid, thesis=body.thesis, notes=body.notes))

    @app.post("/api/trades/{m}/trade/{tid}/journal")
    def trades_journal(m: str, tid: int, body: TJournalBody):
        with _write() as wconn:
            return {"id": trades.add_journal(wconn, market_param(m), tid, body.note, body.tag)}

    @app.get("/api/groww/status")
    def groww_status():
        """Is Groww set up, is the live plan switched on, and the last sync (no secrets)."""
        from ..groww import client as gclient
        from ..groww import sync as groww_sync

        cfg = gclient.load_config()
        st = gclient.GrowwClient(cfg).status()
        with db() as conn:
            last = groww_sync.last_run(conn)
        line = None
        if last:
            when = last["finished_at"] or last["started_at"]
            line = f"last sync {when.astimezone(gclient.IST):%d %b %H:%M}: " + groww_sync.summary_line(last).split(": ", 1)[-1]
        return services._clean_all({"enabled": gclient.enabled(cfg), "live": gclient.live_enabled(cfg), "configured": st["configured"],
                                    "logged_in_today": st["logged_in_today"], "login_failed_at": st["failed_at"],
                                    "env_warning": st["env_warning"], "last": last, "last_line": line})  # fmt: skip

    @app.get("/api/groww/health")
    def groww_health():
        """The Data page: the live feed's age, today's 1-minute bars, Groww API usage against the rate limits, the catalyst backfill (no secrets)."""
        from ..groww import client as gclient
        from ..groww import live as glive

        cfg = gclient.load_config()
        with db() as conn:
            h = glive.health(conn, cfg=cfg)
        st = gclient.GrowwClient(cfg).status()
        return services._clean_all(h | {"enabled": gclient.enabled(cfg), "configured": st["configured"], "logged_in_today": st["logged_in_today"],
                                        "login_failed_at": st["failed_at"]})  # fmt: skip

    @app.post("/api/groww/sync")
    def groww_sync_now():
        """The Trades page button: one read-only sync now (holdings and executed trades)."""
        from ..groww import sync as groww_sync

        with _write() as wconn:
            r = groww_sync.run(wconn, trigger="button")
        return services._clean_all({"id": r.get("id"), "status": r["status"], "counts": r.get("counts"),
                                    "line": groww_sync.summary_line(r), "holdings": r.get("holdings"), "trades": r.get("trades")})  # fmt: skip

    @app.post("/api/trades/{m}/advice/run")
    def trades_advice_run(m: str):
        """The nightly check on demand: every open trade and existing holding against the exit rules, at the last close."""
        with _write() as wconn:
            return services._clean_all(trade_advice.run_advice(wconn, market_param(m)))

    @app.post("/api/trades/{m}/advice/{aid}")
    def trades_advice(m: str, aid: int, body: TAdviceBody):
        market = market_param(m)
        with _write() as wconn:
            r = trade_advice.resolve_advice(wconn, market, aid, body.state, body.reason, body.note)
            row = wconn.execute("SELECT t.symbol FROM exit_advice a JOIN trades t ON t.id = a.trade_id WHERE a.id = %s UNION ALL "
                                "SELECT h.symbol FROM exit_advice a JOIN holdings_existing h ON h.id = a.holding_id WHERE a.id = %s", (aid, aid)).fetchone()  # fmt: skip
            sym = row[0] if row else None
            done = {"kind": "advice", "state": body.state, "symbol": sym,
                    "undo": None if body.state == "undone" else {"path": f"/advice/{aid}", "body": {"state": "undone"}}}  # fmt: skip
            return services._clean_all(trades_service.patched(wconn, market, sym, r, done=done))

    @app.post("/api/trades/{m}/holdings")
    def trades_holding_add(m: str, body: THoldingBody):
        market = market_param(m)
        with _write() as wconn:
            r = trade_advice.add_holding(wconn, market, **body.model_dump())
            return services._clean_all(trades_service.patched(wconn, market, r["symbol"], r, done={"kind": "holding", "symbol": r["symbol"]}))

    @app.post("/api/trades/{m}/holdings/parse")
    def trades_holding_parse(m: str, body: THoldingUploadBody):
        market = market_param(m)
        with db() as conn:
            return services._clean_all(trade_advice.parse_holdings_file(trade_advice.decode_upload(body.content), body.filename, conn, market))

    @app.post("/api/trades/{m}/holdings/import")
    def trades_holding_import(m: str, body: THoldingImportBody):
        market = market_param(m)
        added, failed = [], []
        with _write() as wconn:
            for r in body.rows:
                try:
                    added.append(trade_advice.add_holding(wconn, market, **r.model_dump())["symbol"])
                except trades.TradesError as e:
                    wconn.rollback()
                    failed.append({"symbol": r.symbol, "error": str(e)})
        return {"added": added, "failed": failed}

    @app.post("/api/trades/{m}/holdings/{hid}/edit")
    def trades_holding_edit(m: str, hid: int, body: THoldingEditBody):
        with _write() as wconn:
            return services._clean_all(trade_advice.update_holding(wconn, market_param(m), hid, body.model_dump(exclude_none=True)))

    @app.post("/api/trades/{m}/holdings/{hid}/incident")
    def trades_holding_incident(m: str, hid: int, body: TIncidentBody):
        with _write() as wconn:
            return services._clean_all(thesis_exit.add_incident(wconn, market_param(m), hid, body.note))

    @app.post("/api/trades/{m}/trade/{tid}/move")
    def trades_move_to_holding(m: str, tid: int, body: TMoveBody):
        market = market_param(m)
        with _write() as wconn:
            r = trade_advice.move_trade_to_holding(wconn, market, tid, **body.model_dump())
            sym = r["holding"]["symbol"]
            return services._clean_all(trades_service.patched(wconn, market, sym, r, done={"kind": "move", "symbol": sym}))

    @app.post("/api/trades/{m}/holdings/{hid}/trade")
    def trades_holding_trade(m: str, hid: int, body: THoldingTradeBody):
        market = market_param(m)
        with _write() as wconn:
            r = trade_advice.trade_holding(wconn, market, hid, body.side, body.qty, body.price)
            done = {"kind": "holding_trade", "side": body.side, "symbol": r["symbol"], "qty": body.qty, "price": body.price, "left": r["left"]}
            return services._clean_all(trades_service.patched(wconn, market, r["symbol"], r, done=done))

    @app.post("/api/trades/{m}/holdings/{hid}/remove")
    def trades_holding_remove(m: str, hid: int, body: TReasonBody):
        market = market_param(m)
        with _write() as wconn:
            row = wconn.execute("SELECT symbol FROM holdings_existing WHERE id = %s", (hid,)).fetchone()
            trade_advice.remove_holding(wconn, market, hid, body.reason)
            sym = row[0] if row else None
            return services._clean_all(trades_service.patched(wconn, market, sym, {"ok": True}, done={"kind": "holding_removed", "symbol": sym}))

    @app.post("/api/trades/{m}/cash")
    def trades_cash(m: str, body: TCashBody):
        market = market_param(m)
        with _write() as wconn:
            rid = trades.add_cash(wconn, market, body.kind, body.amount, body.on, body.fx_rate, body.note)
            done = {"kind": "cash", "what": body.kind, "amount": body.amount, "undo": {"path": f"/cash/{rid}/delete", "body": {"reason": "undone from the toast"}}}
            return services._clean_all(trades_service.patched(wconn, market, None, {"id": rid}, done=done, ledger=True, stale=trades_service.STALE_CASH))

    @app.post("/api/trades/{m}/cash/{lid}/delete")
    def trades_cash_delete(m: str, lid: int, body: TReasonBody):
        market = market_param(m)
        with _write() as wconn:
            trades.delete_cash(wconn, market, lid, body.reason)
            return services._clean_all(trades_service.patched(wconn, market, None, {"ok": True}, done={"kind": "cash_removed"}, ledger=True,
                                                              stale=trades_service.STALE_CASH))

    @app.get("/api/prediction/{m}")
    def prediction(m: str):
        with db() as conn:
            return services.prediction(conn, market_param(m))

    @app.get("/api/prediction-test/{m}")
    def prediction_test(m: str, model: str | None = None, horizon: int = Query(20, ge=1, le=250)):
        with db() as conn:
            return services.prediction_test(conn, market_param(m), model, horizon)

    @app.get("/api/prediction-test/{m}/whatif")
    def prediction_whatif(m: str, model: str | None = None, horizon: int = Query(5, ge=1, le=250),
                          w: str = "", symbol: str | None = None):  # fmt: skip
        weights = {}
        for part in filter(None, w.split(",")):
            k, _, v = part.partition(":")
            try:
                weights[k.strip()] = min(max(float(v), 0.0), 100.0)
            except ValueError:
                return err(
                    422,
                    f"Bad weight “{part}”.",
                    "Use name:number, e.g. momentum:20,quality:15.",
                    "bad_weight",
                )
        with db() as conn:
            return services.prediction_whatif(
                conn, market_param(m), model, horizon, weights, symbol.upper() if symbol else None
            )

    @app.get("/api/prediction-test/{m}/stocks")
    def prediction_stocks(m: str, model: str = "marks", horizon: int = Query(20, ge=1, le=250)):
        with db() as conn:
            return services.prediction_stocks(conn, market_param(m), model, horizon)

    @app.get("/api/prediction-test/{m}/stocks.csv")
    def prediction_stocks_csv(m: str, model: str = "marks", horizon: int = Query(20, ge=1, le=250)):
        with db() as conn:
            body = services.prediction_stocks_csv(conn, market_param(m), model, horizon)
        name = f"jineeei-{market_param(m)}-{model}-{horizon}d-stocks.csv".replace(" ", "_")
        return PlainTextResponse(
            body,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    @app.get("/api/prediction-test/{m}/day/{day}")
    def prediction_test_day(m: str, day: dt.date, model: str = "marks",
                            horizon: int = Query(20, ge=1, le=250)):  # fmt: skip
        with db() as conn:
            return services.prediction_test_day(conn, market_param(m), model, horizon, day)

    @app.get("/api/stock/{m}/{symbol}/fundamentals")
    def stock_fundamentals(m: str, symbol: str):
        with db() as conn:
            out = services.stock_fundamentals(conn, market_param(m), symbol.upper())
        if not out["found"]:
            return err(404, f"No stock called {symbol.upper()} in {services.MKT_NAME[m.upper()]}.",
                       "Check the spelling.", "not_found")  # fmt: skip
        return out

    @app.get("/api/stock/{m}/{symbol}/marks")
    def stock_marks(m: str, symbol: str):
        with db() as conn:
            return services.stock_marks(conn, market_param(m), symbol.upper())

    @app.get("/api/stock/{m}/{symbol}/ranking")
    def stock_ranking(m: str, symbol: str):
        with db() as conn:
            return services.stock_ranking(conn, market_param(m), symbol.upper())

    # ---- Stock > Chat: advice only (no order, exit, lane or config is touched). The key never leaves the server; holdings leave it only with provider = anthropic.
    def _chat_state(conn, market: str, symbol: str, thread: int | None = None) -> dict:
        cfg = stock_brief.load_config()
        return {"symbol": symbol, "market": market, "history": stock_chat.history(conn, market, symbol, thread), "thread": thread or stock_chat.latest_thread(conn, market, symbol),
                "usage": stock_chat.usage(conn, cfg), "providers": stock_chat.providers_status(cfg), "chips": stock_chat.CHIPS,
                "verdicts": stock_verdict.history(conn, market, symbol), "hit_rate": stock_verdict.summary(conn, market, cfg)}  # fmt: skip

    @app.get("/api/stock/{m}/{symbol}/chat")
    def stock_chat_state(m: str, symbol: str, thread: int | None = Query(None, ge=1)):
        market, symbol = market_param(m), symbol.upper()
        with db() as conn:
            return _clean_dict(_chat_state(conn, market, symbol, thread))

    @app.post("/api/stock/{m}/{symbol}/chat/verdict")
    def stock_chat_verdict(m: str, symbol: str):
        """The rules' verdict for the tab (stored once per day and content, to be scored later)."""
        market, symbol = market_param(m), symbol.upper()
        from ..db import connect

        with paper.float_numeric(connect()) as wconn:
            try:
                shown = stock_chat.show_verdict(wconn, market, symbol)
            except stock_brief.NotFound as e:
                return err(404, str(e), "Check the spelling, or pick the stock from the search box.", "not_found")
            return _clean_dict(shown | {"hit_rate": stock_verdict.summary(wconn, market), "verdicts": stock_verdict.history(wconn, market, symbol)})

    @app.post("/api/stock/{m}/{symbol}/chat/new")
    def stock_chat_new(m: str, symbol: str):
        market, symbol = market_param(m), symbol.upper()
        with db() as conn:
            return {"thread": stock_chat.latest_thread(conn, market, symbol) + 1}

    @app.post("/api/stock/{m}/{symbol}/chat/refresh-news")
    def stock_chat_refresh_news(m: str, symbol: str):
        market, symbol = market_param(m), symbol.upper()
        with _write() as wconn:
            try:
                return stock_chat.refresh_news(wconn, market, symbol)
            except Exception as e:
                log.warning("chat news refresh %s %s failed", market, symbol, exc_info=True)
                return err(502, f"Could not refresh the news for {symbol} ({type(e).__name__}).", "The source may be busy; try again in a minute.", "news_refresh_failed")

    @app.post("/api/stock/{m}/{symbol}/chat")
    def stock_chat_ask(m: str, symbol: str, body: ChatBody):
        """The answer streams as server-sent events: start, text..., tool, check, end (or refused / error / fallback)."""
        market, symbol = market_param(m), symbol.upper()
        provider = body.provider or None
        if provider is not None and provider not in stock_chat.PROVIDERS:
            return err(422, "provider must be ollama or anthropic.", None, "bad_provider")

        def stream():
            wconn = _write()
            try:
                for ev in stock_chat.ask(wconn, market, symbol, body.question, provider, body.thread):
                    yield "data: " + json.dumps(_clean_dict(ev) if isinstance(ev, dict) else ev, default=str) + "\n\n"
            except Exception as e:
                log.warning("stock chat %s %s failed", market, symbol, exc_info=True)
                yield "data: " + json.dumps({"type": "error", "message": stock_chat.redact(f"The answer failed ({type(e).__name__}).")}) + "\n\n"
            finally:
                wconn.close()

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.post("/api/stock/{m}/{symbol}/pe")
    def set_manual_pe(m: str, symbol: str, value: float | None = Query(None, gt=0, lt=1000),
                      clear: bool = False):  # fmt: skip
        """Type in a P/E for a stock that has none (or remove the typed one with clear=1)."""
        market, symbol = market_param(m), symbol.upper()
        if value is None and not clear:
            return err(422, "Give a P/E between 0 and 1000.", "Example: ?value=18.5", "bad_pe")
        from ..db import connect

        with connect() as wconn:
            if wconn.execute("SELECT 1 FROM instruments WHERE market = %s AND symbol = %s LIMIT 1",
                             (market, symbol)).fetchone() is None:  # fmt: skip
                return err(404, f"{symbol} isn't a known {market} stock.", None, "not_found")
            wconn.execute(
                "INSERT INTO manual_pe (market, symbol, entered_on, pe) VALUES (%s, %s, CURRENT_DATE, %s) "
                "ON CONFLICT (market, symbol, entered_on) DO UPDATE SET pe = EXCLUDED.pe",
                (market, symbol, None if clear else value),
            )
            wconn.commit()
        services.CACHE.clear()
        return {"ok": True, "symbol": symbol, "pe": None if clear else value}

    @app.get("/api/stock/{m}/{symbol}/prediction")
    def stock_prediction(m: str, symbol: str, model: str = "marks"):
        with db() as conn:
            return services.stock_prediction(conn, market_param(m), symbol.upper(), model)

    @app.get("/api/stock/{m}/{symbol}/best-weights")
    def stock_best_weights(m: str, symbol: str, horizon: int = 5, model: str = "marks"):
        with db() as conn:
            return services.stock_best_weights(
                conn, market_param(m), symbol.upper(), horizon, model
            )

    @app.get("/api/research/report")
    def report():
        if not RESEARCH_REPORT.exists():
            return {"text": None, "updated": None, "problems": None}
        st = RESEARCH_REPORT.stat()
        findings = None
        with contextlib.suppress(OSError, ValueError):
            findings = json.loads(RESEARCH_FINDINGS.read_text())
        if findings is None:  # report from before structured findings: parse its last lines
            text = RESEARCH_REPORT.read_text()
            tail = (
                text.split("\nProblems:", 1)[-1].splitlines()[1:] if "\nProblems:" in text else []
            )
            findings = {"problems": [{"text": x.strip()[2:], "fix": None}
                                     for x in tail if x.strip().startswith("- ")]}  # fmt: skip
        return {
            "text": RESEARCH_REPORT.read_text(),
            "updated": dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="minutes"),
            "problems": findings.get("problems", []),
        }

    # The Data page's numbers (rows per day, gap reports, fundamentals status, table sizes) took about 9 s to work out and every visit and every job end
    # asked again. The answer is kept for OPS_FRESH seconds, and while the page has been looked at in the last OPS_WATCH seconds a background thread keeps it
    # warm, so opening the page is instant and a page left idle for a while costs one slow first load.
    ops_cache: dict[int, tuple[float, dict]] = {}
    ops_seen: dict[int, float] = {}
    ops_lock = threading.Lock()
    ops_state = {"warmer": False}

    def ops_value(days: int) -> dict:
        with ops_lock:  # one computation at a time: a second visitor waits for the first one's result instead of repeating it
            hit = ops_cache.get(days)
            if hit and time.monotonic() - hit[0] < OPS_FRESH:
                return hit[1]
            with db() as conn:
                val = services.ops(conn, days)
            ops_cache[days] = (time.monotonic(), val)
            if val.get("timing_ms", {}).get("total", 0) > 3000:
                log.warning("the Data page numbers took %s ms (cumulative per part: %s)", val["timing_ms"]["total"], val["timing_ms"])
            return val

    def ops_warmer() -> None:
        while True:
            time.sleep(OPS_FRESH / 2)
            for days, seen in list(ops_seen.items()):
                if time.monotonic() - seen < OPS_WATCH:
                    try:
                        ops_value(days)
                    except Exception:
                        log.exception("could not refresh the Data page numbers")

    @app.get("/api/ops")
    def ops(days: int = Query(90, ge=7, le=730)):
        ops_seen[days] = time.monotonic()
        if not ops_state["warmer"]:
            ops_state["warmer"] = True
            threading.Thread(target=ops_warmer, daemon=True, name="ops-warmer").start()
        return ops_value(days)

    @app.get("/api/signals/{m}")
    def signals(m: str):
        with db() as conn:
            return services.signals(conn, market_param(m))

    @app.get("/api/orders")
    def orders():
        g = services.goals()
        return {"enabled": False, **g.get("orders", {}), "enabled_in_config": g.get("orders", {})
                .get("enabled", False)}  # fmt: skip

    @app.get("/api/jobs")
    def jobs():
        return {"available": {k: v["label"] for k, v in JOBS.items()}, "jobs": runner.list()}

    @app.post("/api/jobs/{name}")
    def start_job(name: str):
        if name not in JOBS:
            return err(404, f"Unknown job {name!r}.", code="not_found")
        j = runner.start(name)
        return j if isinstance(j, dict) else j.as_dict()

    @app.get("/api/jobs/{job_id}")
    def job_one(job_id: str):
        for j in runner.list():
            if j["id"] == job_id:
                return j
        return err(404, "No such job.", code="not_found")

    @app.post("/api/studies/run")
    def study_run(body: StudyRunBody):
        """The Run button of a stored study: queue it for the job runner (never computed here). One copy of the same study at a time."""
        try:
            p = studies.normalise(body.kind, body.market.upper(), body.params)
        except studies.UnknownStudy as e:
            return err(422, f"Nothing queued: {e}.", code="bad_input")
        j = runner.start(f"study:{body.kind}", {"market": body.market.upper(), "params": p})
        return j if isinstance(j, dict) else j.as_dict()

    @app.get("/api/schedule-health")
    def schedule_health_api():
        from .. import schedule_health

        with db() as conn:
            res = schedule_health.evaluate(conn)
        return res | {"queues": runner.queues_list(), "available": {k: v["label"] for k, v in JOBS.items()},
                      "job_minutes": job_minutes(res.get("typical", {}))}

    @app.post("/api/schedule-health/run")
    async def schedule_health_run(request: Request):
        """Queue the fix in dependency order: the body is {"jobs": ["collect-in", "process-in"]}; only jobs in the fixed list start."""
        try:
            body = await request.json()
            names = [str(x) for x in body.get("jobs", [])]
            return runner.queue(names)
        except (KeyError, ValueError, AttributeError, TypeError) as e:
            return err(422, f"Nothing queued: unknown or missing job ({e}).", code="bad_input")

    @app.post("/api/completeness/fill")
    def completeness_fill(body: FillBody):
        """The "Fill missing" button of the Data page: works out the missing days of one item itself (never from the browser), then queues the job
        that fills them for those days. Items whose job only knows the latest session are queued as the plain job and say so."""
        from .. import completeness

        with db() as conn:
            try:
                plan = completeness.fill_plan(conn, body.market, body.item)
            except KeyError as e:
                return err(404, f"No such item: {e}.", code="not_found")
            except ValueError as e:
                return err(409, f"Nothing queued: {e}.", code="nothing_to_fill")
        try:
            j = runner.start(plan["name"], plan["params"])
        except (KeyError, ValueError) as e:
            return err(422, f"Nothing queued: {e}.", code="bad_input")
        return {"queued": j if isinstance(j, dict) else j.as_dict(), "item": body.item, "market": body.market.upper(), "dates": plan["fill"]["dates"],
                "hint": plan["fill"]["hint"]}  # fmt: skip

    @app.exception_handler(services.NoData)
    async def no_data(request: Request, exc: services.NoData):
        r = err(409, exc.message, exc.hint, "no_data")
        if getattr(exc, "run", None):  # a stored study that has not been run: the page offers a Run button that queues it
            r = JSONResponse({"error": exc.message, "hint": exc.hint, "code": "no_data", "run": exc.run}, status_code=409)
        return r

    @app.exception_handler(live.LiveError)
    async def live_error(request: Request, exc: live.LiveError):
        return err(exc.status, exc.message, exc.hint, "source")

    @app.exception_handler(psycopg.OperationalError)
    async def db_down(request: Request, exc: psycopg.OperationalError):
        log.warning("database unreachable: %s", exc)
        return err(503, "The database isn't reachable.", DB_HINT, "db_down")

    @app.exception_handler(RequestValidationError)
    async def bad_input(request: Request, exc: RequestValidationError):
        parts = []
        for e in exc.errors():
            where = ".".join(str(x) for x in e.get("loc", [])[1:]) or "input"
            parts.append(f"{where}: {e.get('msg', 'invalid')}")
        return err(422, "Invalid input — " + "; ".join(parts), code="bad_input")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        return err(exc.status_code, str(exc.detail), code="http")

    @app.exception_handler(Exception)
    async def errors(request: Request, exc: Exception):
        log.exception("unhandled error on %s", request.url.path)
        return err(500, f"Server error: {type(exc).__name__}: {exc}"[:500],
                   "Details are in the server log: journalctl -u jineeei-web -n 50 --no-pager",
                   "server")  # fmt: skip

    from ..manager import api as manager_api

    manager_api.register(app, err)  # the AI manager's brief, orders and kill switch (TASK 2); every check is server-side

    from . import jsbundle

    @app.get("/static/app.js")
    def app_js():
        return Response(jsbundle.bundle_text(), media_type="application/javascript", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        # Stamp app.js / app.css with their content hash, so a browser fetches the new files
        # right after an update instead of reusing an old cached copy.
        html = (STATIC / "index.html").read_text()
        for name in ("app.js", "app.css"):
            h = jsbundle.bundle_hash() if name == "app.js" else hashlib.sha256((STATIC / name).read_bytes()).hexdigest()[:10]
            html = html.replace(f"/static/{name}", f"/static/{name}?v={h}")
        return HTMLResponse(html, headers={"Cache-Control": "no-cache"})

    return app


def serve(host: str = "127.0.0.1", port: int = 8080) -> None:
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port, log_level="info", proxy_headers=False)
