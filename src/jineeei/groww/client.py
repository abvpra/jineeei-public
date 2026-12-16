"""Read-only Groww Trade API client: automatic TOTP login, the day's session token, rate limits, redaction.

Login (SEBI requires a fresh login every trading day; Groww's access tokens end at 06:00 IST):
  * before the first call after `daily_reset` and whenever Groww answers 401, the client logs in with
    GROWW_API_KEY (the TOTP token from Groww Cloud) and a code from GROWW_TOTP_SECRET (pyotp);
  * the token is kept in memory and in <state_dir>/session.json (chmod 600, owned by the user running Jineeei),
    so the nightly job, the dashboard and the timers share one login a day;
  * a failed login sends ONE Telegram alert a day and is not retried in a loop: automatic calls wait
    `relogin_cooldown_min`; a manual sync (button / CLI) tries once more.

Secrets (key, TOTP secret, codes, tokens) never reach a log or an error message: every message goes through
`redact`, and the `jineeei.groww` logger carries a redacting filter.

Read-only: `get` only accepts the paths in READ_ENDPOINTS (all GET). The only POSTs are the two fixed
authentication URLs (access token, WebSocket token). Anything else is refused before a request is made.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import logging
import os
import re
import stat
import threading
import time
import tomllib
import uuid
from collections import deque
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from ..config import CONFIG_DIR, REPO_ROOT

IST = ZoneInfo("Asia/Kolkata")
log = logging.getLogger("jineeei.groww")

TOKEN_URL = "https://api.groww.in/v1/token/api/access"
SOCKET_TOKEN_URL = "https://api.groww.in/v1/api/apex/v1/socket/token/create/"
# path prefix -> rate-limit type. GET only. Nothing that creates, modifies or cancels anything.
READ_ENDPOINTS: dict[str, str] = {
    "/user/detail": "non_trading",
    "/holdings/user": "non_trading",
    "/order/list": "non_trading",
    "/order/trades/": "non_trading",
    "/order/detail/": "non_trading",
    "/live-data/ltp": "live_data",
    "/live-data/quote": "live_data",
    "/live-data/ohlc": "live_data",
    "/historical/candles": "historical",
}
DEFAULT_ENV_FILE = Path("/opt/jineeei/.env")


class GrowwError(Exception):
    """A Groww call failed. The message is already redacted."""


class GrowwUnavailable(GrowwError):
    """No usable session (not configured, login failed, cooling down): callers fall back."""


class ReadOnlyViolation(GrowwError):
    """Something tried to reach a Groww endpoint that is not a read endpoint."""


def load_config() -> dict:
    """config/groww.toml, with two switches you can set in /opt/jineeei/.env instead of editing a tracked file:
    GROWW_LIVE=1 (the paid live-data plan) and GROWW_ENABLED=0 (turn the sync off)."""
    with open(CONFIG_DIR / "groww.toml", "rb") as f:
        cfg = tomllib.load(f)
    for env, key in (("GROWW_LIVE", "live"), ("GROWW_ENABLED", "enabled")):
        v = os.environ.get(env, "").strip().lower()
        if v in ("1", "true", "yes", "on"):
            cfg["groww"][key] = True
        elif v in ("0", "false", "no", "off"):
            cfg["groww"][key] = False
    return cfg


# ------------------------------------------------------------------ redaction
_BEARER = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+")
_JWT = re.compile(r"eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]*")
_KV = re.compile(r'(?i)("?(?:token|totp|secret|api_key|apikey|authorization|checksum)"?\s*[:=]\s*"?)([^",\s}]+)')
_SECRETS: set[str] = set()
_SECRETS_LOCK = threading.Lock()


def remember_secret(value: str | None) -> None:
    """Every secret the process handles is added here, so `redact` removes it wherever it appears."""
    if value and len(value) >= 4:
        with _SECRETS_LOCK:
            _SECRETS.add(value)


def redact(text) -> str:
    s = str(text)
    with _SECRETS_LOCK:
        secrets = sorted(_SECRETS, key=len, reverse=True)
    for v in secrets:
        s = s.replace(v, "***")
    s = _BEARER.sub(r"\1***", s)
    s = _JWT.sub("***", s)
    return _KV.sub(r"\1***", s)


class RedactFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            msg = str(record.msg)
        record.msg, record.args = redact(msg), ()
        if record.exc_info:
            record.exc_text = redact(logging.Formatter().formatException(record.exc_info))
            record.exc_info = None
        return True


if not any(isinstance(f, RedactFilter) for f in log.filters):
    log.addFilter(RedactFilter())


# ------------------------------------------------------------------ .env check
def check_env_file(path: Path | None = None) -> str | None:
    """A warning when the .env (which holds the Groww key and TOTP secret) can be read by other users."""
    path = Path(path) if path else (DEFAULT_ENV_FILE if DEFAULT_ENV_FILE.exists() else REPO_ROOT / ".env")
    try:
        st = path.stat()
    except OSError:
        return None
    if st.st_mode & (stat.S_IRGRP | stat.S_IROTH | stat.S_IWGRP | stat.S_IWOTH):
        return (f"{path} can be read by other users (mode {stat.S_IMODE(st.st_mode):o}). It holds your broker key and "
                f"TOTP secret: run  sudo chmod 600 {path}")  # fmt: skip
    return None


_ENV_WARNED = False


def warn_env_once(path: Path | None = None) -> str | None:
    global _ENV_WARNED
    w = check_env_file(path)
    if w and not _ENV_WARNED:
        log.warning(w)
        _ENV_WARNED = True
    return w


# ------------------------------------------------------------------ rate limits
class RateLimiter:
    """Sliding windows per type (per second and per minute), shared by every client in the process."""

    def __init__(self, limits: dict, clock=time.monotonic, sleep=time.sleep):
        self.limits, self.clock, self.sleep = limits, clock, sleep
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def acquire(self, kind: str) -> float:
        per_sec = int(self.limits.get(f"{kind}_per_sec") or 0)
        per_min = int(self.limits.get(f"{kind}_per_min") or 0)
        waited = 0.0
        while True:
            with self._lock:
                now = self.clock()
                q = self._hits.setdefault(kind, deque())
                while q and now - q[0] >= 60:
                    q.popleft()
                last_sec = sum(1 for t in q if now - t < 1)
                wait = 0.0
                if per_min and len(q) >= per_min:
                    wait = max(wait, 60 - (now - q[0]))
                if per_sec and last_sec >= per_sec:
                    first = next(t for t in q if now - t < 1)
                    wait = max(wait, 1 - (now - first))
                if wait <= 0:
                    q.append(now)
                    return waited
            self.sleep(wait)
            waited += wait


_LIMITER: RateLimiter | None = None


def limiter(cfg: dict) -> RateLimiter:
    global _LIMITER
    if _LIMITER is None:
        _LIMITER = RateLimiter(cfg.get("rate_limits", {}))
    return _LIMITER


# ------------------------------------------------------------------ API usage (Data page)
class UsageLog:
    """Counts each Groww request per minute and type in groww_api_usage, shared by every process (the timers, the nightly job, the
    dashboard), so the Data page can show the usage against the rate limits. Counts only. Never raises: when the database is not
    reachable it stays quiet for a few minutes and tries again."""

    def __init__(self, connect=None, clock=None):
        self._connect = connect
        self._clock = clock or (lambda: dt.datetime.now(dt.UTC))
        self._conn = None
        self._lock = threading.Lock()
        self._pause_until: dt.datetime | None = None

    def __call__(self, kind: str, status: int | None) -> None:
        now = self._clock()
        if self._pause_until and now < self._pause_until:
            return
        minute = now.replace(second=0, microsecond=0)
        err = 1 if status is None or status >= 400 else 0
        with self._lock:
            try:
                if self._conn is None or self._conn.closed:
                    if self._connect is None:
                        import psycopg

                        from ..config import get_settings

                        self._conn = psycopg.connect(get_settings().database_url, autocommit=True, connect_timeout=3)
                    else:
                        self._conn = self._connect()
                        self._conn.autocommit = True
                self._conn.execute(
                    "INSERT INTO groww_api_usage (minute, kind, calls, errors, throttled) VALUES (%s,%s,1,%s,%s) ON CONFLICT (minute, kind) "
                    "DO UPDATE SET calls = groww_api_usage.calls + 1, errors = groww_api_usage.errors + EXCLUDED.errors, "
                    "throttled = groww_api_usage.throttled + EXCLUDED.throttled", (minute, kind, err, 1 if status == 429 else 0))  # fmt: skip
            except Exception as e:  # noqa: BLE001 - counting must never break a Groww call
                log.debug("groww usage not recorded: %s", type(e).__name__)
                with contextlib.suppress(Exception):
                    self._conn.close()
                self._conn = None
                self._pause_until = now + dt.timedelta(minutes=5)


_USAGE: UsageLog | None = None


def default_usage():
    """The shared usage counter, or a no-op when JINEEEI_GROWW_USAGE=0 (the test suite sets it)."""
    global _USAGE
    if os.environ.get("JINEEEI_GROWW_USAGE", "1").strip() in ("0", "false", "no", "off"):
        return lambda kind, status: None
    if _USAGE is None:
        _USAGE = UsageLog()
    return _USAGE


# ------------------------------------------------------------------ secret files
def state_dir(cfg: dict) -> Path:
    return Path(os.environ.get("JINEEEI_GROWW_STATE_DIR") or cfg["groww"]["state_dir"]).expanduser()


def write_private(path: Path, data: dict) -> None:
    """Writes JSON readable only by the current user (directory 700, file 600)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(path.parent, 0o700)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:6]}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, json.dumps(data).encode())
    finally:
        os.close(fd)
    os.replace(tmp, path)


def read_private(path: Path) -> dict | None:
    """Reads a file written by write_private; a file anyone else could read (or owned by someone else) is deleted
    and not used."""
    try:
        st = path.stat()
    except OSError:
        return None
    if stat.S_IMODE(st.st_mode) & 0o077 or st.st_uid != os.geteuid():
        log.warning("%s had loose permissions or another owner; deleted, a fresh login will follow", path.name)
        with contextlib.suppress(OSError):
            path.unlink()
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def last_reset(now: dt.datetime, reset: str) -> dt.datetime:
    """The most recent daily token reset (IST wall clock) at or before `now`."""
    hh, mm = (int(x) for x in reset.split(":"))
    local = now.astimezone(IST)
    r = local.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if r > local:
        r -= dt.timedelta(days=1)
    return r


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


# ------------------------------------------------------------------ client
class GrowwClient:
    """One per process is enough (see `shared()`). `http` and `clock` are injectable for tests."""

    def __init__(self, cfg: dict | None = None, *, api_key: str | None = None, totp_secret: str | None = None,
                 http=None, clock=_now, notify_fn=None, rate: RateLimiter | None = None, usage=None):  # fmt: skip
        self.cfg = cfg or load_config()
        g = self.cfg["groww"]
        self.base = g.get("base_url", "https://api.groww.in/v1").rstrip("/")
        self._key = api_key if api_key is not None else os.environ.get("GROWW_API_KEY", "")
        self._secret = totp_secret if totp_secret is not None else os.environ.get("GROWW_TOTP_SECRET", "")
        remember_secret(self._key)
        remember_secret(self._secret)
        self.http = http or requests
        self.clock = clock
        self.rate = rate or limiter(self.cfg)
        self._usage = usage or default_usage()
        self._notify = notify_fn
        self._token: str | None = None
        self._token_at: dt.datetime | None = None
        self._lock = threading.Lock()
        self.dir = state_dir(self.cfg)
        self.timeout = float(g.get("timeout_s", 15))

    # -- state
    @property
    def configured(self) -> bool:
        return bool(self._key and self._secret)

    def _session_file(self) -> Path:
        return self.dir / "session.json"

    def _state_file(self) -> Path:
        return self.dir / "state.json"

    def _state(self) -> dict:
        return read_private(self._state_file()) or {}

    def _save_state(self, st: dict) -> None:
        write_private(self._state_file(), st)

    def _valid(self, at: dt.datetime | None) -> bool:
        return at is not None and at >= last_reset(self.clock(), self.cfg["groww"].get("daily_reset", "06:00"))

    def token_expiry(self) -> dt.datetime | None:
        """When today's token ends: the JWT's own `exp` when it carries one, else the next daily reset."""
        tok = self._token
        exp = None
        if tok and tok.count(".") == 2:
            import base64

            try:
                part = tok.split(".")[1]
                claims = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
                if isinstance(claims.get("exp"), int | float):
                    exp = dt.datetime.fromtimestamp(claims["exp"], dt.UTC)
            except (ValueError, TypeError):
                exp = None
        if exp is None and self._token_at is not None:
            exp = last_reset(self.clock(), self.cfg["groww"].get("daily_reset", "06:00")) + dt.timedelta(days=1)
        return exp

    def status(self) -> dict:
        st = self._state()
        sess = read_private(self._session_file()) or {}
        at = dt.datetime.fromisoformat(sess["login_at"]) if sess.get("login_at") else None
        return {"configured": self.configured, "logged_in_today": self._valid(at),
                "login_at": at.isoformat() if at else None, "failed_at": st.get("failed_at"),
                "failure": st.get("failure"), "env_warning": check_env_file()}  # fmt: skip

    # -- login
    def token(self, *, manual: bool = False) -> str:
        with self._lock:
            if self._token and self._valid(self._token_at):
                return self._token
            sess = read_private(self._session_file()) or {}
            at = dt.datetime.fromisoformat(sess["login_at"]) if sess.get("login_at") else None
            if sess.get("token") and self._valid(at):
                self._token, self._token_at = sess["token"], at
                remember_secret(self._token)
                return self._token
            return self._login(manual=manual)

    def invalidate(self) -> None:
        with self._lock:
            self._token = self._token_at = None
            with contextlib.suppress(OSError):
                self._session_file().unlink()

    def _login(self, *, manual: bool) -> str:
        if not self.configured:
            raise GrowwUnavailable("Groww isn't set up: GROWW_API_KEY and GROWW_TOTP_SECRET are not in /opt/jineeei/.env.")
        warn_env_once()
        g = self.cfg["groww"]
        now = self.clock()
        st = self._state()
        failed = dt.datetime.fromisoformat(st["failed_at"]) if st.get("failed_at") else None
        cool = dt.timedelta(minutes=float(g.get("relogin_cooldown_min", 60)))
        if failed and not manual and now - failed < cool:
            raise GrowwUnavailable(f"Groww login failed at {failed.astimezone(IST):%H:%M} IST; the next automatic try is after "
                                   f"{(failed + cool).astimezone(IST):%H:%M}. ({st.get('failure') or 'see the log'})")  # fmt: skip
        today = now.astimezone(IST).date().isoformat()
        n = int((st.get("logins") or {}).get(today, 0))
        if n >= int(g.get("max_logins_per_day", 10)):
            raise GrowwUnavailable(f"Groww login skipped: already {n} logins today (the cap is in config/groww.toml).")
        st["logins"] = {today: n + 1}
        self._save_state(st)
        try:
            import pyotp
        except ImportError as e:  # pragma: no cover - a dependency
            raise GrowwUnavailable("pyotp isn't installed (pip install pyotp).") from e
        code = None
        try:
            code = pyotp.TOTP(self._secret).now()
            remember_secret(code)
            self.rate.acquire("auth")
            try:
                r = self.http.post(TOKEN_URL, headers=self._headers(self._key), json={"key_type": "totp", "totp": code},
                                   timeout=self.timeout)  # fmt: skip
            except Exception:
                self._count("auth", None)
                raise
            self._count("auth", r.status_code)
            if r.status_code != 200:
                raise GrowwError(f"HTTP {r.status_code}: {_error_text(r)}")
            tok = (r.json() or {}).get("token")
            if not tok:
                raise GrowwError("the answer had no token")
        except Exception as e:  # noqa: BLE001 - every failure path: alert once, fall back
            msg = redact(f"{type(e).__name__}: {e}")[:300]
            self._fail(now, msg, today)
            raise GrowwUnavailable(f"Groww login failed: {msg}") from None
        remember_secret(tok)
        self._token, self._token_at = tok, now
        write_private(self._session_file(), {"token": tok, "login_at": now.isoformat()})
        st = self._state()
        st.pop("failed_at", None)
        st.pop("failure", None)
        self._save_state(st)
        log.info("groww: logged in")
        return tok

    def _fail(self, now: dt.datetime, msg: str, today: str) -> None:
        st = self._state()
        st |= {"failed_at": now.isoformat(), "failure": msg}
        first = st.get("alerted_on") != today
        st["alerted_on"] = today
        self._save_state(st)
        log.error("groww login failed: %s", msg)
        if first:
            text = (f"⚠ Jineeei: Groww login failed ({msg}). Prices fall back to the NSE feed and the sync waits. "
                    "Check GROWW_API_KEY / GROWW_TOTP_SECRET and the server clock; `jineeei groww-sync` tries once more.")  # fmt: skip
            try:
                (self._notify or _default_notify)(redact(text))
            except Exception:  # noqa: BLE001 - an alert must never break the caller
                log.warning("groww: the login alert could not be sent")

    def _count(self, kind: str, status: int | None) -> None:
        try:
            self._usage(kind, status)
        except Exception:  # noqa: BLE001 - counting must never break a call
            log.debug("groww usage counter failed")

    @staticmethod
    def _headers(bearer: str) -> dict:
        return {"Authorization": "Bearer " + bearer, "Content-Type": "application/json", "Accept": "application/json",
                "x-request-id": str(uuid.uuid4()), "x-api-version": "1.0"}  # fmt: skip

    # -- reads
    def get(self, path: str, params: dict | None = None, *, manual: bool = False) -> dict:
        kind = read_kind(path)
        tok = self.token(manual=manual)
        for attempt in (0, 1):
            self.rate.acquire(kind)
            try:
                r = self.http.get(self.base + path, params=params or {}, headers=self._headers(tok), timeout=self.timeout)
            except requests.RequestException as e:
                self._count(kind, None)
                raise GrowwError(redact(f"Groww isn't reachable ({type(e).__name__}: {e})")[:300]) from None
            self._count(kind, r.status_code)
            if r.status_code == 401 and attempt == 0:
                self.invalidate()  # token ended early (or the daily reset): log in once more, then retry once
                tok = self.token(manual=manual)
                continue
            if r.status_code == 429:
                if attempt == 0:  # another process shares Groww's limits: wait a little and try once more
                    self.rate.sleep(float(self.cfg["groww"].get("throttle_wait_s", 2)))
                    continue
                raise GrowwError("Groww rate limit reached; try again in a minute.")
            if r.status_code == 403:
                raise GrowwError(f"Groww refused {path} (HTTP 403): {_error_text(r)}. Live data needs the paid plan.")
            try:
                body = r.json()
            except ValueError:
                raise GrowwError(f"Groww sent a non-JSON answer (HTTP {r.status_code}).") from None
            if (isinstance(body, dict) and body.get("status") == "FAILURE") or r.status_code >= 400:
                raise GrowwError(f"Groww error on {path} (HTTP {r.status_code}): {_error_text(r)}")
            return body.get("payload", body) if isinstance(body, dict) else {"data": body}
        raise GrowwError("Groww kept refusing the session.")

    def socket_token(self, public_key: str) -> dict:
        """For the WebSocket feed only (Phase 2): the second fixed authentication POST."""
        tok = self.token()
        self.rate.acquire("auth")
        r = self.http.post(SOCKET_TOKEN_URL, headers=self._headers(tok), json={"socketKey": public_key}, timeout=self.timeout)
        self._count("auth", r.status_code)
        if r.status_code != 200:
            raise GrowwError(f"Groww WebSocket token refused (HTTP {r.status_code}): {_error_text(r)}")
        body = r.json() or {}
        out = body.get("payload", body)
        remember_secret(out.get("token"))
        return out


def read_kind(path: str) -> str:
    """The rate-limit type of a read endpoint; anything else is refused before any request is made."""
    if not isinstance(path, str) or "?" in path or ".." in path:
        raise ReadOnlyViolation(f"Refused a Groww call to {path!r}: not a plain read path.")
    for prefix, kind in READ_ENDPOINTS.items():
        if path == prefix or (prefix.endswith("/") and path.startswith(prefix) and "/" not in path[len(prefix):]):
            return kind
    raise ReadOnlyViolation(f"Refused a Groww call to {path!r}: Jineeei is read-only and only knows the read endpoints.")


def _error_text(r) -> str:
    try:
        j = r.json()
        e = (j.get("error") or {}) if isinstance(j, dict) else {}
        t = e.get("displayMessage") or e.get("message") or e.get("code") or json.dumps(j)[:200]
    except Exception:  # noqa: BLE001
        t = (getattr(r, "text", "") or "")[:200]
    return redact(t)


def _default_notify(text: str) -> None:
    from .. import notify

    notify.send(text)


_SHARED: GrowwClient | None = None
_SHARED_LOCK = threading.Lock()


def shared() -> GrowwClient:
    global _SHARED
    with _SHARED_LOCK:
        if _SHARED is None:
            _SHARED = GrowwClient()
        return _SHARED


def enabled(cfg: dict | None = None) -> bool:
    cfg = cfg or load_config()
    return bool(cfg["groww"].get("enabled", True))


def live_enabled(cfg: dict | None = None) -> bool:
    cfg = cfg or load_config()
    return bool(cfg["groww"].get("enabled", True) and cfg["groww"].get("live", False))
