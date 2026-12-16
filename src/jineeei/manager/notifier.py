"""One notifier interface for every message of the manager, so the channel can be swapped (Telegram today, the planned app later) without touching
the messages: alerts.py builds the text, this module delivers it.

A notifier has one method, `send(text, kind) -> bool` (never raises). `kind` is "order", "fill", "exit", "nav" (the account's messages: the owner can
mute them) or "security" (denied tools, rejected citations, kill switch, run problems: never muted).
Adapters: TelegramNotifier (notify.send; logs instead when no bot is configured) and FakeNotifier (records, for tests). `use(n)` swaps the channel."""

from __future__ import annotations

import logging
from typing import Protocol

log = logging.getLogger(__name__)

MUTABLE = frozenset({"order", "fill", "exit", "nav"})


class Notifier(Protocol):
    def send(self, text: str, kind: str = "security") -> bool: ...


class TelegramNotifier:
    name = "telegram"

    def send(self, text: str, kind: str = "security") -> bool:
        from .. import notify

        try:
            return bool(notify.send(text))
        except Exception:
            log.warning("telegram notifier failed", exc_info=True)
            return False


class FakeNotifier:
    """Records what would be sent: the second adapter, and what the tests use."""

    name = "fake"

    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    def send(self, text: str, kind: str = "security") -> bool:
        self.sent.append((kind, text))
        return True


_current: Notifier = TelegramNotifier()


def get() -> Notifier:
    return _current


def use(n: Notifier) -> Notifier:
    """Swaps the channel; returns the one that was in use (so a test can put it back)."""
    global _current
    old, _current = _current, n
    return old


def deliver(text: str, kind: str = "security", muted: bool = False) -> bool:
    """Sends through the current channel. A muted account's order / fill / exit / NAV messages are dropped; a security message never is."""
    if muted and kind in MUTABLE:
        return False
    return get().send(text, kind)
