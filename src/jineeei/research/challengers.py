"""Tabular challengers (ML step 5, part C1): TabICL and TabPFN judged on the mover model's own walk-forward. REPORT ONLY.

Both are pretrained tabular foundation models: "fit" stores the training rows as context and "predict" reads the test rows against
them. They are slow and capped to a few thousand rows, so each fold's training window is sampled down to `tabicl_rows` /
`tabpfn_rows` (seeded, time order kept). The fair comparison is LightGBM on the same sample (`lgbm_same_rows`).

Everything else is the mover model's: the same table, the same folds (`pool_eval.walk_forward` with `mover_model.evaluate`'s own
arguments), the same development / held-out split and the same luck-band verdicts. What is NOT done: no best model is chosen, no
ensemble, no gate, and nothing is written to signals, paper shadows or picks. The only output is the `ml_challenger_runs` row and a
text report. The TabPFN token (env TABPFN_TOKEN) is read by the package itself; this module never reads its value into a record.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import logging
import os
import time
import warnings

import numpy as np
import pandas as pd

from . import mover_model, paper, pool_eval

log = logging.getLogger(__name__)

NAMES = {"tabicl": "TabICL", "tabpfn": "TabPFN", "lgbm_same_rows": "LightGBM, same rows as TabPFN"}
PACKAGES = {"tabicl": "tabicl", "tabpfn": "tabpfn"}
TOKEN_ENV = "TABPFN_TOKEN"
HEADLINE = "Report only: challengers never change picks"


def _scrub(text: str) -> str:
    """Error text and anything else that is stored or printed: the token's value is never allowed through."""
    tok = os.environ.get(TOKEN_ENV)
    return text.replace(tok, "***") if tok else text


def sample_rows(X: np.ndarray, y: np.ndarray, cap: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A seeded random sample of at most `cap` rows, back in time order (the rows arrive time-ordered)."""
    if len(X) <= cap:
        return X, y
    idx = np.sort(np.random.default_rng(seed).choice(len(X), size=cap, replace=False))
    return X[idx], y[idx]


class _Capped:
    """fit / predict like `pool_eval.Logit`: sample to the row cap, median-impute (medians from that sample, reused in predict)."""

    name = ""
    cap_key = ""

    def __init__(self, cfg: dict, stats: dict | None = None):
        self.cfg = cfg
        self.cap = int(cfg[self.cap_key])
        self.seed = int(cfg["seed"])
        self.stats = stats if stats is not None else {}

    def _prep(self, X: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(X), X, self.med).astype(np.float32)

    def fit(self, X: np.ndarray, y: np.ndarray):
        X, y = sample_rows(X, y, self.cap, self.seed)
        clean = np.where(np.isfinite(X), X, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a column with no data at all
            med = np.nanmedian(clean, axis=0) if len(X) else np.zeros(X.shape[1])
        self.med = np.where(np.isfinite(med), med, 0.0)  # a column with no data at all
        self.stats["rows_used"] = max(self.stats.get("rows_used", 0), len(X))
        self.stats["fits"] = self.stats.get("fits", 0) + 1
        self._fit(self._prep(X), y.astype(int))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._predict(self._prep(X))

    def _kwargs(self) -> dict:
        kw = {"random_state": self.seed}
        if str(self.cfg.get("device", "auto")) != "auto":
            kw["device"] = self.cfg["device"]
        return kw

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        raise NotImplementedError

    def _predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.m.predict_proba(X)
        return np.asarray(proba)[:, 1]


class TabIcl(_Capped):
    name, cap_key = "tabicl", "tabicl_rows"

    def _fit(self, X, y):
        # imported here: torch is only loaded when the challenger really runs
        from tabicl import TabICLClassifier

        self.m = TabICLClassifier(**self._kwargs()).fit(X, y)


class TabPfn(_Capped):
    name, cap_key = "tabpfn", "tabpfn_rows"

    def _fit(self, X, y):
        # the package reads TABPFN_TOKEN from the environment itself
        from tabpfn import TabPFNClassifier

        self.m = TabPFNClassifier(**self._kwargs()).fit(X, y)


class LgbmSameRows(mover_model.MoverLgbm):
    """The mover model's LightGBM on the same row sample TabPFN gets."""

    def __init__(self, cfg: dict, lgbm_cfg: dict, stats: dict | None = None):
        super().__init__(lgbm_cfg)
        self.cap, self.seed = int(cfg["tabpfn_rows"]), int(cfg["seed"])
        self.stats = stats if stats is not None else {}

    def fit(self, X: np.ndarray, y: np.ndarray):
        X, y = sample_rows(X, y, self.cap, self.seed)
        self.stats["rows_used"] = max(self.stats.get("rows_used", 0), len(X))
        self.stats["fits"] = self.stats.get("fits", 0) + 1
        return super().fit(X, y)


def lgbm_same_rows(cfg: dict, stats: dict | None = None) -> LgbmSameRows:
    return LgbmSameRows(cfg["challengers"], cfg["lgbm"], stats)


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def available(cfg: dict | None = None) -> dict[str, str | None]:
    """{name: None when it can run, else the reason}, for the enabled challengers and the LightGBM reference. Nothing is imported."""
    cfg = cfg or mover_model.load_config()
    out: dict[str, str | None] = {}
    for name in cfg["challengers"].get("enabled", []):
        if name not in PACKAGES:
            out[name] = f"not available: unknown challenger {name!r}"
        elif not _has_module(PACKAGES[name]):
            out[name] = f"not available: the {PACKAGES[name]} package is not installed (pip install -e .[challengers])"
        elif name == "tabpfn" and not os.environ.get(TOKEN_ENV):
            out[name] = f"not available: {TOKEN_ENV} is not set"
        else:
            out[name] = None
    out["lgbm_same_rows"] = None if pool_eval.lightgbm_available() else "not available: the lightgbm package is not installed"
    return out


def make_factories(cfg: dict, avail: dict, stats: dict) -> dict:
    """{name: factory} of the challengers that can run; each factory shares that model's `stats` dict (rows used, fits)."""
    cc = cfg["challengers"]
    makers = {"tabicl": lambda: TabIcl(cc, stats["tabicl"]), "tabpfn": lambda: TabPfn(cc, stats["tabpfn"]),
              "lgbm_same_rows": lambda: lgbm_same_rows(cfg, stats["lgbm_same_rows"])}  # fmt: skip
    return {n: makers[n] for n, why in avail.items() if why is None and n in makers}


def run(conn, market: str, horizon: int = 10, now: dt.datetime | None = None, cfg: dict | None = None, progress=None) -> dict:
    """Judges the challengers beside the mover model's own models on the same table and folds, and stores the report."""
    paper.float_numeric(conn)
    cfg = cfg or mover_model.load_config()
    recipe = mover_model.recipe_of(market, horizon)
    if recipe not in cfg["recipes"]:
        return {"ok": False, "reason": f"unknown recipe {recipe}"}
    now = now or dt.datetime.now(dt.UTC)
    table = mover_model.load_table(conn, market, horizon, cfg["years"], step=mover_model.STEP)
    if table.empty:
        return {"ok": False, "reason": f"mover_daily is empty for {market}: run `jineeei mover-features --market {market}` first"}
    avail = available(cfg)
    stats = {n: {} for n in [*NAMES]}
    facts = {**mover_model.factories(cfg), **make_factories(cfg, avail, stats)}
    gap = int(np.ceil((horizon + 1) / mover_model.STEP)) + 1  # exactly mover_model.evaluate's walk-forward arguments
    models: dict[str, dict] = {}
    errors: dict[str, str] = {}
    cut = None
    ref: dict | None = None
    for name, make in facts.items():  # one walk-forward per model: the folds do not depend on the model, and one failure costs only itself
        t0 = time.time()
        say = progress or (lambda text: None)
        say(f"{NAMES.get(name, name)}: started ({len(table)} rows in the table)")
        tick = lambda i, n, month, _n=name, _t=t0, _say=say: _say(f"{NAMES.get(_n, _n)}: fold {i} of {n} ({month}), {(time.time() - _t) / 60:.1f} min")
        try:
            test, folds = pool_eval.walk_forward(table, {name: make}, cfg["test_months"], cols=mover_model.INPUT_COLS, horizon=gap,
                                                 min_train_days=cfg["min_train_weeks"], max_rows=cfg["max_train_rows"], on_fold=tick)  # fmt: skip
        except Exception as e:  # noqa: BLE001 - a challenger that breaks is reported, the others still run
            errors[name] = _scrub(f"{type(e).__name__}: {e}")[:300]
            log.warning("challenger %s failed for %s %s: %s", name, market, horizon, errors[name])  # no traceback: it could carry the token
            say(f"{NAMES.get(name, name)}: failed: {errors[name]}")
            continue
        say(f"{NAMES.get(name, name)}: done in {(time.time() - t0) / 60:.1f} min")
        if test.empty:
            return {"ok": False, "reason": "not enough labelled weeks yet: the mover model's walk-forward has nothing to score"}
        cut, dev, hold = mover_model._split(test, cfg["held_out_months"])
        models[name] = {"dev": mover_model._verdicts(dev, name), "hold": mover_model._verdicts(hold, name),
                        "all": mover_model._verdicts(test, name), "seconds": round(time.time() - t0, 1),
                        "rows_used": stats.get(name, {}).get("rows_used") or int(min(len(table), cfg["max_train_rows"])),
                        "fold_months": [f["month"] for f in folds]}  # fmt: skip
        if ref is None:
            ref = {"folds": folds, "from": test["as_of"].min().date().isoformat(), "to": test["as_of"].max().date().isoformat(),
                   "base_hit": float(test["hit"].mean()), "held_out_from": None if cut is None else cut.date().isoformat()}  # fmt: skip
    if ref is None:
        return {"ok": False, "reason": "no model could be judged: " + "; ".join(f"{n}: {w}" for n, w in errors.items())}
    record = {"ok": True, "report_only": True, "market": market, "recipe": recipe, "horizon": horizon, **ref, "models": models,
              "unavailable": {n: w for n, w in avail.items() if w}, "errors": errors, "rows": len(table),
              "caps": {"tabicl_rows": cfg["challengers"]["tabicl_rows"], "tabpfn_rows": cfg["challengers"]["tabpfn_rows"],
                       "seed": cfg["challengers"]["seed"]}, "run_at": now.isoformat(timespec="seconds")}  # fmt: skip
    as_of = pd.Timestamp(table["as_of"].max()).date()
    row = conn.execute("INSERT INTO ml_challenger_runs (market, recipe, horizon, as_of, record) VALUES (%s,%s,%s,%s,%s) RETURNING id",
                       (market, recipe, horizon, as_of, mover_model._dumps(record))).fetchone()  # fmt: skip
    conn.commit()
    return {"ok": True, "id": row[0], "recipe": recipe, "as_of": as_of, "record": record}


def latest(conn, market: str) -> dict:
    """{horizon: the newest stored record} for a market (the API and the Recommended page)."""
    rows = conn.execute("SELECT DISTINCT ON (horizon) horizon, id, as_of, run_at, record FROM ml_challenger_runs WHERE market = %s "
                        "ORDER BY horizon, run_at DESC", (market,)).fetchall()  # fmt: skip
    return {int(h): {"id": i, "as_of": a.isoformat(), "run_at": r.isoformat(timespec="seconds"), **rec} for h, i, a, r, rec in rows}


def text_report(run: dict | None) -> str:
    """model | dev hit/trade | held-out hit/trade | luck verdict | seconds | rows. `run` is a stored record (or `run()`'s result)."""
    if not run:
        return f"{HEADLINE}\nNo challenger run yet."
    rec = run.get("record", run)
    if not rec.get("ok"):
        return f"{HEADLINE}\n{rec.get('reason') or 'The run did not finish.'}"
    pct = lambda v: "—" if v is None else f"{v:.1%}"
    net = lambda v: "—" if v is None else f"{v:+.2%}"
    top = (f"{rec['recipe']} · +target before -stop within {rec['horizon']} sessions · tested {rec['from']}..{rec['to']}, "
           f"held out from {rec.get('held_out_from') or '—'} · base rate {pct(rec.get('base_hit'))}")
    L = [HEADLINE, top, "", f"{'model':32} {'dev hit':>8} {'dev trade':>10} | {'held hit':>8} {'held trade':>10}  {'luck verdict':14} {'seconds':>8} {'rows':>7}"]  # fmt: skip
    for name, m in rec["models"].items():
        d, h = m["dev"], m["hold"]
        L.append(f"{NAMES.get(name, name):32} {pct(d.get('hit_rate')):>8} {net(d.get('net_mean')):>10} | {pct(h.get('hit_rate')):>8} "
                 f"{net(h.get('net_mean')):>10}  {h.get('verdict')!s:14} {m.get('seconds', 0):>8.1f} {m.get('rows_used', 0):>7}")  # fmt: skip
    for name, why in (rec.get("unavailable") or {}).items():
        L.append(f"{NAMES.get(name, name):32} {why}")
    for name, why in (rec.get("errors") or {}).items():
        L.append(f"{NAMES.get(name, name):32} failed: {why}")
    return "\n".join(L)
