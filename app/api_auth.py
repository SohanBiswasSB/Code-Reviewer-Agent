"""Who is calling /v1, and are they allowed to (G3/G13) -- plus how often (G12).

`authenticated_caller` is a router-level dependency of every /v1 route in
app/main.py, so a route added later is authenticated without anyone remembering
to. `/healthz` stays outside /v1 and open: a load balancer's probe has no key.

Status codes, each in the house envelope:

  * 401 -- no `Authorization: Bearer <key>`, an unknown key, or NO keys at all
    (fail closed; the message says how to create one). `WWW-Authenticate: Bearer`.
  * 403 -- a valid caller asking for a tenant its key does not allow
    (`forbid_unless`).
  * 429 -- this caller has made more than `CRA_API_RATE_PER_MIN` requests in the
    last 60 s (default 30), with Retry-After. In-process sliding window: right for
    the ONE uvicorn worker this service runs as (T29/T31); several workers would
    each allow the rate.
  * 500 -- the key file will not parse; everyone is refused until it is fixed.

The caller's NAME is put on `request.state.caller` for the request's activity
record; the key itself is never logged, stored or echoed.
"""
from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field

from fastapi import HTTPException, Request

from app import activity
from app.api_keys import HOW_TO_ADD, Caller, authenticate, load_entries
from errors import ConfigError

RATE_ENV = "CRA_API_RATE_PER_MIN"
DEFAULT_RATE_PER_MIN = 30
WINDOW_S = 60.0
BEARER = {"WWW-Authenticate": "Bearer"}


@dataclass
class SlidingWindow:
    """Request times per caller over the last `window_s` seconds; thread-safe."""

    window_s: float = WINDOW_S
    hits: dict[str, deque] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def admit(self, caller: str, limit: int, now: float | None = None) -> int:
        """0 when admitted (and counted); otherwise seconds until a slot frees.

        A refused request is not counted, so a caller that keeps retrying is
        let back in as soon as its window has room -- not punished forever.
        """
        now = time.monotonic() if now is None else now
        with self.lock:
            q = self.hits.setdefault(caller, deque())
            while q and q[0] <= now - self.window_s:
                q.popleft()
            if len(q) >= limit:
                return max(1, math.ceil(q[0] + self.window_s - now))
            q.append(now)
            return 0


LIMITER = SlidingWindow()


def rate_per_min() -> int:
    """`CRA_API_RATE_PER_MIN` (default 30). Must be a whole number >= 1.

    There is no "unlimited": 0 or garbage is a ConfigError (a 500), not a
    silently disabled limit.
    """
    raw = os.getenv(RATE_ENV, str(DEFAULT_RATE_PER_MIN))
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{RATE_ENV} must be a whole number, got {raw!r}") from None
    if value < 1:
        raise ConfigError(f"{RATE_ENV} must be >= 1, got {value}")
    return value


def bearer_key(header: str | None) -> str | None:
    """The key from `Authorization: Bearer <key>`, or None for anything else."""
    scheme, _, key = (header or "").strip().partition(" ")
    key = key.strip()
    return key if scheme.lower() == "bearer" and key else None


def _entries() -> list[dict]:
    """The key store's entries; a corrupt store is a 500 that refuses everyone."""
    try:
        return load_entries()
    except ConfigError as e:
        activity.log_event("auth", "api_keys.unreadable", severity=activity.ERROR,
                           exception=e, failure_source="config")
        raise HTTPException(500, "the API key store is unreadable; every call is refused "
                                 "until an operator fixes it") from None


def authenticated_caller(request: Request) -> Caller:
    """The caller behind this request's bearer key -- or a 401 / 429 / 500 (see module)."""
    entries = _entries()
    if not entries:
        raise HTTPException(401, f"no API keys are configured on this server; {HOW_TO_ADD}",
                            headers=BEARER)
    key = bearer_key(request.headers.get("Authorization"))
    if key is None:
        raise HTTPException(401, "missing 'Authorization: Bearer <key>' header",
                            headers=BEARER)
    caller = authenticate(key, entries)
    if caller is None:
        raise HTTPException(401, "unknown API key", headers=BEARER)
    request.state.caller = caller.name
    wait = LIMITER.admit(caller.name, rate_per_min())
    if wait:
        raise HTTPException(429, f"caller '{caller.name}' is over {rate_per_min()} "
                                 f"requests/minute; retry in {wait}s",
                            headers={"Retry-After": str(wait)})
    return caller


def forbid_unless(allowed: bool, caller: Caller, verb: str, tenant: str | None) -> None:
    """403 naming the caller, the verb and the tenant, unless `allowed`."""
    if not allowed:
        raise HTTPException(403, f"caller '{caller.name}' may not {verb} tenant '{tenant}'")
