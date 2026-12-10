"""Link an approver's own GitHub identity to a paused run, so the review posts as them.

    POST /v1/auth/github/start      {thread_id}   (bearer key with APPROVE on the run's tenant)
      -> data.authorize_url: open it in a browser, consent on GitHub
    GET  /v1/auth/github/callback?code&state      (no bearer: the browser comes from GitHub)
      -> the token is stored on the paused thread as `github_token`; then POST /v1/approve

## Why (invariant 8, G3)

Writes run as the approver's own identity, so GitHub's permission model does the
real enforcement and GitHub's own audit log says who posted. Without this flow
the only identity was the tenant's declared credential (`codebase.credentials`)
-- a service account, so "the approver posted this" was only our word.

## The state token IS the proof on the callback

The callback cannot carry our bearer key: the browser arrives from GitHub. So the
OAuth `state` binds everything the start call established -- the thread, the
caller who may approve it, an expiry (STATE_TTL_S, 10 min) and a random nonce --
and is HMAC-SHA256-signed with `CRA_OAUTH_STATE_SECRET`. The callback accepts it
only if the signature verifies (constant-time), it has not expired, and its nonce
was never used before (`UsedStates`, a small file under CRA_DATA_DIR, so a
restart does not reopen the 10-minute replay window). The nonce is consumed
BEFORE the code is exchanged: a failure after that means starting again, never
a second use.

**Fails closed.** No state secret (or one shorter than MIN_SECRET_CHARS), no
client id or no client secret: start refuses (HTTP 503), and so does the
callback. There is no unsigned mode.

## Configuration

    CRA_OAUTH_STATE_SECRET       >= 32 chars of random; signs the state
    GITHUB_OAUTH_CLIENT_ID       the OAuth/GitHub App's client id
    GITHUB_OAUTH_CLIENT_SECRET   its client secret
    GITHUB_OAUTH_REDIRECT_URI    optional; must equal the app's callback URL
    GITHUB_OAUTH_SCOPE           default `public_repo` (see below)

Scope: a classic OAuth App has no scope narrower than `public_repo` (comment and
label on PUBLIC repos) / `repo` (also private repos -- and much more). The
minimum is therefore a GitHub App (user-to-server token; the same authorize and
token endpoints, `scope` ignored) with repository permissions Issues: write,
Pull requests: write, Checks: read, Metadata: read -- exactly comment, label and
the reads a review makes.

## The token never leaves the thread

It is returned by `github_client.exchange_oauth_code` inside an `OAuthGrant`
whose repr hides it, written to the paused thread's state, and read back only
by `execute` (as `identity`). It is not in this module's responses, the
activity log, the audit record (`approver_identity_present` is a boolean), the
trace or the live snapshots -- tests/test_github_oauth.py greps a full run's
outputs for a planted token. The checkpoint holds it, as it holds every state
channel, so the checkpoint store stays sensitive (docs/DATA_STORAGE.md).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from filelock import FileLock

from datadir import data_dir
from errors import ConfigError

STATE_SECRET_ENV = "CRA_OAUTH_STATE_SECRET"
CLIENT_ID_ENV = "GITHUB_OAUTH_CLIENT_ID"
CLIENT_SECRET_ENV = "GITHUB_OAUTH_CLIENT_SECRET"
REDIRECT_URI_ENV = "GITHUB_OAUTH_REDIRECT_URI"
SCOPE_ENV = "GITHUB_OAUTH_SCOPE"
DEFAULT_SCOPE = "public_repo"
STATE_TTL_S = 600
MIN_SECRET_CHARS = 32
STATE_VERSION = 1
USED_STATES_FILE = "used_states.json"


class OAuthNotConfigured(ConfigError):
    """The flow's settings are missing: refuse, never run unsigned (fail closed)."""


class StateRejected(ValueError):
    """The callback's `state` is not acceptable.

    `reason` is invalid | expired | used | unavailable (the used-state ledger
    cannot be read, so no nonce can be proven unused).
    """

    def __init__(self, message: str, reason: str = "invalid"):
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class OAuthSettings:
    """Everything the flow needs from the environment. Secrets are hidden from repr."""

    state_secret: str = field(repr=False)
    client_id: str
    client_secret: str = field(repr=False)
    redirect_uri: str | None
    scope: str


def settings() -> OAuthSettings:
    """The configured flow, or OAuthNotConfigured naming every missing variable."""
    secret = os.getenv(STATE_SECRET_ENV) or ""
    client_id = (os.getenv(CLIENT_ID_ENV) or "").strip()
    client_secret = os.getenv(CLIENT_SECRET_ENV) or ""
    missing = [name for name, value in ((STATE_SECRET_ENV, secret), (CLIENT_ID_ENV, client_id),
                                        (CLIENT_SECRET_ENV, client_secret)) if not value]
    if missing:
        raise OAuthNotConfigured(f"GitHub OAuth is not configured on this server: set "
                                 f"{', '.join(missing)}")
    if len(secret) < MIN_SECRET_CHARS:
        raise OAuthNotConfigured(f"{STATE_SECRET_ENV} must be at least {MIN_SECRET_CHARS} "
                                 f"characters of random (e.g. python -c \"import secrets; "
                                 f"print(secrets.token_urlsafe(48))\")")
    return OAuthSettings(state_secret=secret, client_id=client_id,
                         client_secret=client_secret,
                         redirect_uri=(os.getenv(REDIRECT_URI_ENV) or "").strip() or None,
                         scope=(os.getenv(SCOPE_ENV) or "").strip() or DEFAULT_SCOPE)


# ── the signed state ─────────────────────────────────────────────────────────
@dataclass(frozen=True)
class StateClaims:
    """What a state token binds: the thread, the approving caller, its nonce and expiry."""

    thread_id: str
    caller: str
    nonce: str
    expires_at: int


def _b64(raw: bytes) -> str:
    """URL-safe base64 without padding: the state rides in a query string."""
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    """The inverse of `_b64`; a malformed value raises ValueError."""
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(payload: str, secret: str) -> str:
    """HMAC-SHA256 of the encoded payload, base64url."""
    return _b64(hmac.new(secret.encode("utf-8"), payload.encode("ascii"),
                         hashlib.sha256).digest())


def sign_state(thread_id: str, caller: str, secret: str, now: float | None = None
               ) -> tuple[str, StateClaims]:
    """A fresh signed state for (thread, caller), valid for STATE_TTL_S seconds."""
    issued = int(time.time() if now is None else now)
    claims = StateClaims(thread_id=thread_id, caller=caller,
                         nonce=secrets.token_urlsafe(16), expires_at=issued + STATE_TTL_S)
    body = json.dumps({"v": STATE_VERSION, "t": claims.thread_id, "c": claims.caller,
                       "n": claims.nonce, "e": claims.expires_at},
                      separators=(",", ":"), sort_keys=True)
    payload = _b64(body.encode("utf-8"))
    return f"{payload}.{_sign(payload, secret)}", claims


def _claims(payload: str) -> StateClaims:
    """Decode a VERIFIED payload into claims; any shape problem is `invalid`."""
    try:
        data = json.loads(_unb64(payload))
    except (ValueError, UnicodeError):
        raise StateRejected("the state is malformed") from None
    fields = (data.get("t"), data.get("c"), data.get("n"), data.get("e")) \
        if isinstance(data, dict) else ()
    if (len(fields) != 4 or data.get("v") != STATE_VERSION
            or not all(isinstance(v, str) and v for v in fields[:3])
            or not isinstance(fields[3], int)):
        raise StateRejected("the state is malformed")
    return StateClaims(*fields)


def verify_state(state: str, secret: str, now: float | None = None) -> StateClaims:
    """The claims of a state this server signed and that has not expired.

    The signature is checked FIRST and in constant time; nothing in an unsigned
    payload is even decoded. Single use is the caller's next step
    (`UsedStates.consume`), because it needs durable storage.
    """
    payload, dot, signature = (state or "").partition(".")
    if not dot or not payload or not signature:
        raise StateRejected("the state is malformed")
    if not hmac.compare_digest(_sign(payload, secret), signature):
        raise StateRejected("the state's signature does not verify")
    claims = _claims(payload)
    if claims.expires_at <= int(time.time() if now is None else now):
        raise StateRejected("the link expired; start again with POST /v1/auth/github/start",
                            reason="expired")
    return claims


# ── single use ───────────────────────────────────────────────────────────────
@dataclass
class UsedStates:
    """The nonces already used, until they expire: what makes a state single-use.

    A JSON file (`<CRA_DATA_DIR>/oauth/used_states.json`) rewritten atomically
    under a file lock, holding sha256(nonce) -> expiry; expired entries are
    dropped on every write, so it stays as small as the number of links made
    in the last ten minutes. On disk rather than in memory so a restart does
    not let a captured callback URL be replayed inside its window.
    """

    root: Path | None = None

    @property
    def path(self) -> Path:
        """Where the used nonces live (resolved at call time, like every data path)."""
        return (self.root or data_dir()) / "oauth" / USED_STATES_FILE

    def _read(self) -> dict[str, int]:
        """The stored map; an unreadable file counts as EMPTY only if it is absent."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            # A corrupt ledger cannot prove a nonce unused: refuse, do not reset.
            raise StateRejected(f"the used-state ledger is unreadable ({type(e).__name__}); "
                                f"refusing every link until it is fixed",
                                reason="unavailable") from None
        return {k: v for k, v in data.items() if isinstance(v, int)} \
            if isinstance(data, dict) else {}

    def _write(self, used: dict[str, int]) -> None:
        """Replace the file atomically (temp file, fsync, rename), mode 0600."""
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".used.", suffix=".tmp")
        replaced = False
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(used, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
            replaced = True
        finally:
            if not replaced:
                os.unlink(tmp)

    def consume(self, claims: StateClaims, now: float | None = None) -> None:
        """Mark `claims`' nonce used; StateRejected(reason="used") if it already was."""
        stamp = int(time.time() if now is None else now)
        digest = hashlib.sha256(claims.nonce.encode("utf-8")).hexdigest()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.path) + ".lock"):
            used = {k: v for k, v in self._read().items() if v > stamp}
            if digest in used:
                raise StateRejected("this link was already used; start again with "
                                    "POST /v1/auth/github/start", reason="used")
            used[digest] = claims.expires_at
            self._write(used)
