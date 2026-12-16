"""Readiness report before installing the ML models (LightGBM and the Ollama news reader).

`jineeei prep-check` prints what the server has (disk, memory, GPU, installed pieces) and what the
database holds (price span, news span, results depth, VIX, events, feature/label tables), then a
checklist of what is ready and what is still to do. Read-only; every query is independent, so one
missing table never hides the rest.
"""

from __future__ import annotations

import datetime as dt
import decimal
import importlib.metadata
import os
import shutil
import subprocess

import requests

NEWS_MONTHS = 24  # news history wanted for training the reader
NEWS_MIN_PER_MONTH = 30  # items a month must hold to count as covered
NEWS_MONTHS_OK = 22  # covered months (of 24) that count as a full history
MIN_FREE_GB = 20
MIN_RESULT_QUARTERS = 8  # per stock, for a model to learn from fundamentals


def _gb(n: float) -> float:
    return round(n / 1e9, 1)


def system() -> dict:
    out: dict = {"cpus": os.cpu_count()}
    du = shutil.disk_usage("/")
    out["disk_free_gb"], out["disk_total_gb"] = _gb(du.free), _gb(du.total)
    try:
        with open("/proc/meminfo") as f:
            lines = f.read().splitlines()[:3]
        mem = {k: int(v.split()[0]) * 1024 for k, v in (line.split(":", 1) for line in lines)}
        out["ram_total_gb"], out["ram_free_gb"] = _gb(mem["MemTotal"]), _gb(mem["MemAvailable"])
    except (OSError, KeyError, ValueError):
        out["ram_total_gb"] = out["ram_free_gb"] = None
    # in WSL the tool lives in /usr/lib/wsl/lib, which a service user's PATH does not include
    out["gpu"], out["gpu_error"] = None, "nvidia-smi not found in this Linux"
    for exe in ("nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"):
        try:
            r = subprocess.run([exe, "--query-gpu=name,memory.total,memory.used,driver_version",
                                "--format=csv,noheader"], capture_output=True, text=True, timeout=10, check=False)  # fmt: skip
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
        if r.returncode == 0 and r.stdout.strip():
            out["gpu"], out["gpu_error"] = r.stdout.strip(), None
            break
        out["gpu_error"] = (r.stderr.strip() or r.stdout.strip() or "no GPU reported")[:120]
    try:
        out["lightgbm"] = importlib.metadata.version("lightgbm")
    except importlib.metadata.PackageNotFoundError:
        out["lightgbm"] = None
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    try:
        r = requests.get(f"{url}/api/tags", timeout=3)
        r.raise_for_status()
        out["ollama"] = [
            f"{m['name']} ({_gb(m.get('size', 0))} GB)" for m in r.json().get("models", [])
        ]
    except (requests.RequestException, ValueError):
        out["ollama"] = None
    out["ollama_url"] = url
    return out


def _q(conn, sql: str, params=None) -> list[tuple]:
    try:
        return conn.execute(sql, params or ()).fetchall()
    except Exception as e:  # noqa: BLE001 - a missing table must not hide the other sections
        conn.rollback()
        return [("error", str(e).splitlines()[0][:100])]


def database(conn) -> dict:
    d: dict = {}
    d["size"] = _q(conn, "SELECT pg_size_pretty(pg_database_size(current_database()))")[0][0]
    d["prices"] = _q(conn, "SELECT i.market, min(o.trade_date), max(o.trade_date) FROM ohlcv_daily o "
                           "JOIN instruments i ON i.id = o.instrument_id GROUP BY 1 ORDER BY 1")  # fmt: skip
    d["vix"] = _q(conn, "SELECT index_name, min(trade_date), max(trade_date), count(*) FROM index_daily "
                        "WHERE index_name ILIKE '%%VIX%%' GROUP BY 1")  # fmt: skip
    d["news"] = _q(conn, "SELECT market, source, count(*), min(published_at)::date, max(published_at)::date "
                         "FROM news_items GROUP BY 1, 2 ORDER BY 1, 2")  # fmt: skip
    d["news_months"] = _q(conn, "SELECT market, count(*) FROM (SELECT market, date_trunc('month', published_at) m "
                                "FROM news_items WHERE published_at >= now() - interval '24 months' "
                                "GROUP BY 1, 2 HAVING count(*) >= %s) t GROUP BY 1", (NEWS_MIN_PER_MONTH,))  # fmt: skip
    d["results"] = _q(conn, "SELECT market, count(DISTINCT symbol), min(period_end), max(period_end), "
                            "(SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY n) FROM (SELECT count(*) n "
                            "FROM quarterly_results q2 WHERE q2.market = q.market GROUP BY symbol) t) "
                            "FROM quarterly_results q GROUP BY market ORDER BY 1")  # fmt: skip
    d["holdings"] = _q(conn, "SELECT market, count(DISTINCT symbol), min(period_end), max(period_end) "
                             "FROM shareholding GROUP BY 1 ORDER BY 1")  # fmt: skip
    d["events"] = _q(conn, "SELECT market, kind, count(*), min(event_date), max(event_date) FROM event_dates "
                           "GROUP BY 1, 2 ORDER BY 1, 2")  # fmt: skip
    d["features"] = _q(conn, "SELECT market, count(*), count(DISTINCT as_of), min(as_of), max(as_of) "
                             "FROM features_daily GROUP BY 1 ORDER BY 1")  # fmt: skip
    d["labels"] = _q(conn, "SELECT market, count(*), avg((fwd_ret_20 IS NOT NULL)::int) FROM labels_daily "
                           "GROUP BY 1 ORDER BY 1")  # fmt: skip
    return d


def _fmt(rows: list[tuple]) -> list[str]:
    if rows and rows[0][0] == "error":
        return [f"  (not available: {rows[0][1]})"]
    return [
        "  "
        + " | ".join(
            ""
            if v is None
            else (f"{float(v):.2f}" if isinstance(v, (float, decimal.Decimal)) else str(v))
            for v in r
        )
        for r in rows
    ] or ["  (nothing stored)"]


def checklist(s: dict, d: dict, today: dt.date | None = None) -> list[tuple[bool, str]]:
    today = today or dt.date.today()
    ok = lambda rows: bool(rows) and rows[0][0] != "error"
    checks = [
        (
            s["disk_free_gb"] >= MIN_FREE_GB,
            f"disk free {s['disk_free_gb']} GB (want {MIN_FREE_GB}+)",
        ),
        (
            s["lightgbm"] is not None,
            "LightGBM installed" if s["lightgbm"] else "LightGBM not installed yet",
        ),
        (
            s["gpu"] is not None,
            "GPU visible in WSL" if s["gpu"] else f"GPU not visible ({s['gpu_error']})",
        ),
        (
            s["ollama"] is not None,
            "Ollama answering"
            if s["ollama"] is not None
            else f"Ollama not running at {s['ollama_url']}",
        ),
        (
            any(r[0] not in ("VIX", "error") for r in d["vix"] or []),
            "India VIX stored"
            if any(r[0] not in ("VIX", "error") for r in d["vix"] or [])
            else "no India VIX in index_daily",
        ),
        (
            any(r[0] == "VIX" for r in d["vix"] or []),
            "US VIX stored"
            if any(r[0] == "VIX" for r in d["vix"] or [])
            else "no US VIX yet: run `jineeei us-vix`",
        ),
        (
            ok(d["features"]),
            "feature table filled" if ok(d["features"]) else "run `jineeei features` first",
        ),
    ]
    for market in ("IN", "US"):
        rows = [r for r in d["news_months"] if ok(d["news_months"]) and r[0] == market]
        n = int(rows[0][1]) if rows else 0
        msg = (f"{market} news: {n} of {NEWS_MONTHS} months covered "
               f"(want {NEWS_MONTHS_OK}+, {NEWS_MIN_PER_MONTH}+ items a month)")  # fmt: skip
        checks.append((n >= NEWS_MONTHS_OK, msg))
        res = [r for r in d["results"] if ok(d["results"]) and r[0] == market]
        med = res[0][4] if res else None
        checks.append(
            (
                med is not None and med >= MIN_RESULT_QUARTERS,
                f"{market} results: median {med:.0f} quarters per stock (want {MIN_RESULT_QUARTERS}+)"
                if med is not None
                else f"{market}: no results stored",
            )
        )
    return checks


def report(s: dict, d: dict, today: dt.date | None = None) -> str:
    L = ["== Server ==",
         (f"  CPUs {s['cpus']} | RAM {s['ram_free_gb']} free of {s['ram_total_gb']} GB | "
         f"disk {s['disk_free_gb']} free of {s['disk_total_gb']} GB"),
         f"  GPU: {s['gpu'] or 'none (' + str(s['gpu_error']) + ')'}",
         f"  LightGBM: {s['lightgbm'] or 'not installed'}",
         f"  Ollama ({s['ollama_url']}): "
         + ("not running" if s["ollama"] is None else ", ".join(s["ollama"]) or "running, no model pulled"),
         "== Database ==", f"  size {d['size']}"]  # fmt: skip
    for title, key in (("Prices (market | first | last)", "prices"),
                       ("VIX series (name | first | last | rows)", "vix"),
                       ("News (market | source | rows | first | last)", "news"),
                       ("Results (market | stocks | first | last | median quarters per stock)", "results"),
                       ("Shareholding (market | stocks | first | last)", "holdings"),
                       ("Event dates (market | kind | rows | first | last)", "events"),
                       ("Features (market | rows | days | first | last)", "features"),
                       ("Labels (market | rows | share with 20-day label)", "labels")):  # fmt: skip
        L += [f"{title}:", *_fmt(d[key])]
    L.append("== Checklist ==")
    L += [f"  [{'ok' if good else 'TODO'}] {msg}" for good, msg in checklist(s, d, today)]
    return "\n".join(L)
