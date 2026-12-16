"""HTTP helpers. NSE blocks non-browser clients, so requests carry browser headers,
the API host gets a cookie warm-up, and everything is rate-limited and retried."""

from __future__ import annotations

import logging
import random
import time

import requests

from . import netpolicy
from .config import get_settings

log = logging.getLogger(__name__)

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/128.0 Safari/537.36"
    ),
    "Accept": "text/html,application/json,text/csv,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}


# What a browser sends for the site's own data calls (fetch from a page on the same site).
XHR_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "sec-fetch-dest": "empty",
    "sec-fetch-mode": "cors",
    "sec-fetch-site": "same-origin",
}


class NseForbidden(RuntimeError):
    """NSE refused this URL (HTTP 401/403) even with fresh cookies: blocked or retired."""


class NseStalled(RuntimeError):
    """NSE didn't answer at all (timeouts): usually its bot protection slowing this IP down."""


class NseClient:
    """`stalled` counts requests in a row that got no answer at all (timeouts, dropped
    connections): NSE's bot protection stalls an IP that asks too much. While stalled, each
    request is tried once instead of `retries` times, so a blocked run fails fast."""

    HOME = "https://www.nseindia.com/"

    def __init__(self, delay: float | None = None, retries: int = 4, jitter: float = 0.0):
        self.session = requests.Session()
        self.session.headers.update(BROWSER_HEADERS)
        self.delay = get_settings().nse_request_delay if delay is None else delay
        self.jitter = jitter  # +/- share of delay, so requests don't arrive like a metronome
        self.retries = retries
        self._last = 0.0
        self._warm = False
        self.stalled = 0

    def reset(self) -> None:
        """New session and cookies, e.g. after a cool-down."""
        self.session = requests.Session()
        self.session.headers.update(BROWSER_HEADERS)
        self._warm = False

    def _throttle(self) -> None:
        delay = self.delay * (1 + random.uniform(-self.jitter, self.jitter))
        wait = delay - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    def _warmup(self) -> None:
        if not self._warm:
            self._throttle()
            try:
                netpolicy.get(self.session, self.HOME, timeout=20)  # DNS / connection errors wait and retry; the text says what happened
            except netpolicy.NetworkDown:
                raise
            except (requests.Timeout, requests.ConnectionError) as e:
                self.stalled += 1
                raise NseStalled(f"no answer from the NSE home page: {e}") from e
            self._warm = True

    def get(self, url: str, *, api: bool = False, xhr: bool = False,
            referer: str | None = None) -> requests.Response | None:  # fmt: skip
        """Returns the response, or None on 404 (file not published / holiday).
        A 401/403 that survives one cookie refresh raises NseForbidden at once (retrying a
        refusal only wastes time). `xhr` sends the headers of the site's own data calls."""
        if api:
            self._warmup()
        headers = dict(XHR_HEADERS) if xhr else {}
        if referer:
            headers["Referer"] = referer
        last = "no response"
        refused = 0
        tries = 1 if self.stalled >= 2 else self.retries
        for attempt in range(1, tries + 1):
            self._throttle()
            try:
                r = netpolicy.get(self.session, url, timeout=30, headers=headers or None)
            except netpolicy.NetworkDown:
                raise  # the machine is cut off: not NSE's bot protection, and the policy has already waited
            except (requests.Timeout, requests.ConnectionError) as e:
                last = f"{type(e).__name__}: {e}"
                log.warning("GET %s failed (%s), attempt %d", url, e, attempt)
                if attempt == tries:
                    self.stalled += 1
                    raise NseStalled(f"no answer from NSE after {tries} attempt(s): {url}") from e
            except requests.RequestException as e:
                last = f"{type(e).__name__}: {e}"
                log.warning("GET %s failed (%s), attempt %d", url, e, attempt)
            else:
                self.stalled = 0
                if r.status_code == 404:
                    return None
                if r.status_code == 200 and r.content:
                    return r
                last = f"HTTP {r.status_code}, {len(r.content)} bytes"
                log.warning("GET %s -> %s, attempt %d", url, last, attempt)
                if r.status_code in (401, 403) and api:
                    refused += 1
                    if refused >= 2:
                        raise NseForbidden(f"NSE refused ({last}): {url}")
                    self._warm = False
                    self._warmup()
                    continue
            time.sleep(2**attempt)
        raise RuntimeError(f"NSE request failed after {tries} attempts ({last}): {url}")
