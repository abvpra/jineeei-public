"""Settings loaded from environment (.env in the repo root is read automatically)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"
MIGRATIONS_DIR = REPO_ROOT / "db" / "migrations"

load_dotenv(REPO_ROOT / ".env")
# Per-user read-only access for notebooks (written by scripts/research_access.sh).
load_dotenv(Path.home() / ".config" / "jineeei" / "research.env")


@dataclass(frozen=True)
class Settings:
    database_url: str
    alpaca_key_id: str
    alpaca_secret_key: str
    alpaca_feed: str
    alphavantage_api_key: str
    telegram_bot_token: str
    telegram_chat_id: str
    nse_request_delay: float
    log_level: str


def get_settings() -> Settings:
    return Settings(
        database_url=os.environ.get("DATABASE_URL", "postgresql://jineeei@127.0.0.1:5432/jineeei"),
        alpaca_key_id=os.environ.get("ALPACA_KEY_ID", ""),
        alpaca_secret_key=os.environ.get("ALPACA_SECRET_KEY", ""),
        alpaca_feed=os.environ.get("ALPACA_FEED", "sip"),
        alphavantage_api_key=os.environ.get("ALPHAVANTAGE_API_KEY", ""),
        telegram_bot_token=os.environ.get("TELEGRAM_BOT_TOKEN", ""),
        telegram_chat_id=os.environ.get("TELEGRAM_CHAT_ID", ""),
        nse_request_delay=float(os.environ.get("NSE_REQUEST_DELAY", "1.0")),
        log_level=os.environ.get("LOG_LEVEL", "INFO"),
    )
