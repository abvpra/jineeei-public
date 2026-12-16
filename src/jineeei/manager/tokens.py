"""One-time run tokens. Stdlib only.

The runner asks for a token per run; the web server (which alone holds MANAGER_TOKEN_KEY) checks it. A token is
    v1.<run id>.<market>.<expiry epoch>.<nonce>.<HMAC-SHA256 hex>
over everything before the last dot. It is bound to one run and one market, expires (90 minutes by default), and the orders endpoint
redeems it exactly once (state.redeem_orders): a second use is a 409. The token is never stored, only its nonce."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass

MIN_KEY_BYTES = 16
VERSION = "v1"


class TokenError(Exception):
    """`code` is bad (malformed or wrong signature), expired, or market (a token for the other market)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Token:
    run_id: int
    market: str
    expires: int
    nonce: str


def _key(key: str | bytes) -> bytes:
    k = key.encode() if isinstance(key, str) else key
    if len(k) < MIN_KEY_BYTES:
        raise ValueError(f"MANAGER_TOKEN_KEY must be at least {MIN_KEY_BYTES} characters")
    return k


def _sig(key: bytes, body: str) -> str:
    return hmac.new(key, body.encode(), hashlib.sha256).hexdigest()


def issue(key: str | bytes, run_id: int, market: str, ttl_seconds: int = 90 * 60, now: float | None = None) -> tuple[str, Token]:
    k = _key(key)
    market = market.upper()
    if market not in ("IN", "US"):
        raise ValueError("market must be IN or US")
    t = Token(int(run_id), market, int((time.time() if now is None else now) + ttl_seconds), secrets.token_hex(8))
    body = f"{VERSION}.{t.run_id}.{t.market}.{t.expires}.{t.nonce}"
    return f"{body}.{_sig(k, body)}", t


def verify(key: str | bytes, token: str | None, market: str | None = None, now: float | None = None) -> Token:
    """The token's content when its signature is right and it has not expired (and is for `market`, when given)."""
    k = _key(key)
    parts = (token or "").strip().split(".")
    if len(parts) != 6 or parts[0] != VERSION:
        raise TokenError("bad", "not a run token")
    body = ".".join(parts[:5])
    if not hmac.compare_digest(_sig(k, body), parts[5]):
        raise TokenError("bad", "the run token's signature is wrong")
    try:
        t = Token(int(parts[1]), parts[2], int(parts[3]), parts[4])
    except ValueError:
        raise TokenError("bad", "not a run token") from None
    if (time.time() if now is None else now) >= t.expires:
        raise TokenError("expired", "the run token has expired")
    if market is not None and t.market != market.upper():
        raise TokenError("market", f"this run token is for {t.market}, not {market.upper()}")
    return t
