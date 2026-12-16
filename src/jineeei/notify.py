"""Telegram alerts. Silently logs instead when no bot is configured."""

from __future__ import annotations

import logging
import os

import requests

from . import netpolicy
from .config import get_settings

log = logging.getLogger(__name__)


def send(text: str) -> bool:
    s = get_settings()
    if not (s.telegram_bot_token and s.telegram_chat_id):
        log.warning("telegram not configured; alert was: %s", text)
        return False
    try:
        r = netpolicy.post(
            None,
            f"https://api.telegram.org/bot{s.telegram_bot_token}/sendMessage",
            policy=netpolicy.QUICK,
            json={
                "chat_id": s.telegram_chat_id,
                "text": text[:4000],
                "disable_web_page_preview": True,
            },
            timeout=15,
        )
        r.raise_for_status()
        return True
    except requests.RequestException as e:
        # the bot token sits in the URL, and requests puts the URL in its error text: it must never reach the journal
        log.error("telegram send failed: %s", netpolicy.scrub(e))
        return False


def heartbeat(job: str, ok: bool) -> None:
    """Dead-man's switch: pings HEALTHCHECK_URL_<JOB> (e.g. healthchecks.io).
    If the machine is off or the job never runs, the external service alerts you."""
    url = os.environ.get(f"HEALTHCHECK_URL_{job.upper()}", "")
    if not url:
        return
    try:
        requests.get(url if ok else url.rstrip("/") + "/fail", timeout=10)
    except requests.RequestException as e:
        log.warning("heartbeat %s failed: %s", job, e)
