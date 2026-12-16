"""config/manager.toml (read fresh on every call, so the kill switch in the file takes effect at once) and the token key."""

from __future__ import annotations

import os
import tomllib

from ..config import CONFIG_DIR

PATH = CONFIG_DIR / "manager.toml"
PROMPT_PATH = CONFIG_DIR / "manager_prompt.md"
MARKETS = ("IN", "US")


def load(path=None) -> dict:
    with open(path or PATH, "rb") as f:
        return tomllib.load(f)


def token_key() -> str | None:
    """MANAGER_TOKEN_KEY: held by the web server (and the root-side prepare step), never by the jmanager user."""
    k = os.environ.get("MANAGER_TOKEN_KEY", "").strip()
    return k or None


def market_param(m: str) -> str:
    m = (m or "").upper()
    if m not in MARKETS:
        raise ValueError("market must be IN or US")
    return m


def for_account(cfg: dict, row: dict | None, kind: str = "manager") -> dict:
    """The config one account runs under: its own guardrails (already checked against [account_caps] when they were saved) and model over the defaults.
    `_kind` tells the brief, the guard and the engine which account a run belongs to ("test" for a Replay run)."""
    out = dict(cfg)
    out["guardrails"] = {**cfg["guardrails"], **((row or {}).get("guardrails") or {})}
    out["run"] = {**cfg["run"], **({"model": row["model"]} if row and row.get("model") else {})}
    out["_kind"] = kind
    return out


def kind_of(cfg: dict) -> str:
    return cfg.get("_kind", "manager")
