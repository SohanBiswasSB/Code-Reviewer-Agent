"""GitHub REST v3 client: the reads a review needs, and the two writes an approval allows.

    GITHUB_API_URL          default https://api.github.com   (GHE: https://HOST/api/v3)
    GITHUB_OAUTH_URL        default https://github.com       (GHE: https://HOST)
    CRA_GITHUB_TIMEOUT_S    default 20   (per request: connect, read, write)
    CRA_GITHUB_RETRIES      default 2    (extra attempts for a READ; a write never retries)

The four network calls were stubs that raised NotImplementedError until 2026-12-10,
so `code_review` could only review local changes (adapters/source_git_local.py).
They are real now, and the signatures did not change: `fetch_issue(url, token)`,
`get_check_runs(url, token)`, `post_comment(url, body, token)`, `add_label(url,
label, token)` -- the graph tests replace exactly these four.

## Reads retry, writes never do

A GET that times out, cannot connect, gets a 5xx, a 429 or a rate-limit 403 is
retried (`CRA_GITHUB_RETRIES`, honouring Retry-After up to MAX_RETRY_WAIT_S),
then raises `GitHubUnavailable` -- a ProviderError, so the G9 failure edge hands
the change to a human instead of crashing the run.

A POST is never retried. Once the request may have reached GitHub, a timeout or a
5xx says nothing about whether the comment exists -- and posting is the one
irreversible step. That case raises `PostInDoubt`, an `ActionInDoubt`: `execute`
leaves the G7 idempotency key PENDING, so the next attempt refuses and a human
checks the PR before releasing it (`python -m tools.idempotency --release`).
A POST that provably never left (connect failure) or that GitHub provably refused
(4xx, 429) is an ordinary error: nothing was posted, the key is released.

## Errors by meaning (errors.py families)

  * 401/403 (not a rate limit)  -> `GitHubAccessError` (ConfigError): the
    credential is missing, expired or lacks access. Retrying will not help.
  * 404                         -> `GitHubNotFound` (EvidenceError): no such
    PR/issue, or one this identity cannot see (GitHub hides private repos as 404).
  * other 4xx                   -> `GitHubRequestError` (ProviderError).
  * transient                   -> `GitHubUnavailable` (ProviderError).

A message names the method, the `owner/repo#n` and GitHub's own reason -- never
the token: the token travels only in the Authorization header, never in a URL,
and every echoed text is scrubbed of it anyway (`_scrub`).

## Whose credential (G3, invariant 8)

`acting_token` decides that: the approver's own OAuth token (linked through
`/v1/auth/github/*`, app/github_oauth.py) wins, else the tenant's declared
`codebase.credentials.github`. Nothing here stores a token.

## Untrusted output

Whatever GitHub returns (titles, bodies, patches) is evidence. This module only
reshapes it; `fetch_evidence` redacts it (T25) before it enters state, the same
path every other source takes.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from urllib.parse import urlencode, urlsplit

import httpx

from errors import ConfigError, EvidenceError, ProviderError, ReviewerError
from registry import provider
from tools.idempotency import ActionInDoubt

CREDENTIAL_KIND = "github"

API_URL_ENV = "GITHUB_API_URL"
DEFAULT_API_URL = "https://api.github.com"
OAUTH_URL_ENV = "GITHUB_OAUTH_URL"
DEFAULT_OAUTH_URL = "https://github.com"
TIMEOUT_ENV = "CRA_GITHUB_TIMEOUT_S"
DEFAULT_TIMEOUT_S = 20.0
RETRIES_ENV = "CRA_GITHUB_RETRIES"
DEFAULT_RETRIES = 2
API_VERSION = "2022-11-28"
ACCEPT_JSON = "application/vnd.github+json"
USER_AGENT = "code-reviewer-agent"

# Waits between READ attempts when GitHub gives no Retry-After.
BACKOFF_S = (1.0, 4.0, 10.0)
# A Retry-After longer than this is not waited out inside a request: the read
# fails now (GitHubUnavailable, naming the wait) and G9 escalates the run.
MAX_RETRY_WAIT_S = 60.0
PER_PAGE = 100
# GitHub itself stops listing a PR's files at 3,000 (30 pages of 100). A next
# link past this many pages is refused rather than followed forever.
MAX_PAGES = 30

# Test seams. `TRANSPORT` = None is the real network; tests put an
# httpx.MockTransport here so no test can reach GitHub. `sleep` is how a read
# waits between attempts; tests replace it so a Retry-After costs no time.
TRANSPORT: httpx.BaseTransport | None = None
sleep = time.sleep

_OWNER = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})"
_REPO = r"[A-Za-z0-9._-]{1,100}"
_WEB_PATH = re.compile(rf"^/(?P<owner>{_OWNER})/(?P<repo>{_REPO})/"
                       rf"(?P<kind>pull|pulls|issues)/(?P<number>[1-9][0-9]{{0,9}})(?:/.*)?$")
_SHORT_REF = re.compile(rf"^(?P<owner>{_OWNER})/(?P<repo>{_REPO})#(?P<number>[1-9][0-9]{{0,9}})$")
_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})


# ── errors ───────────────────────────────────────────────────────────────────
class GitHubAccessError(ConfigError):
    """GitHub refused the credential (401) or its access (403, not a rate limit).

    A ConfigError: the fix is a different or re-linked token, or repo access for
    it -- a retry cannot help. Not a PermissionError on purpose: that type means
    "a human did not approve" to `execute` and the API.
    """


class GitHubNotFound(EvidenceError):
    """404: the PR/issue does not exist, or this identity cannot see it."""


class GitHubRequestError(ProviderError):
    """GitHub answered with something this client cannot use (another 4xx, a bad shape)."""


class GitHubUnavailable(ProviderError):
    """A transient failure: unreachable, timed out, 5xx, 429 or a rate-limit 403.

    `retry_after_s` is GitHub's own wait when it gave one.
    """

    def __init__(self, message: str, retry_after_s: float | None = None):
        super().__init__(message)
        self.retry_after_s = retry_after_s


class PostInDoubt(ActionInDoubt):
    """A write reached (or may have reached) GitHub and its outcome is unknown.

    An ActionInDoubt, so `execute` leaves the idempotency key pending (G7): the
    comment may exist, and the only safe next step is a human looking at the PR.
    """


# ── configuration ────────────────────────────────────────────────────────────
def _base_url(env: str, default: str) -> str:
    """A base URL from `env`; https only, except a loopback host (a local mock).

    A bearer token sent over plain http is readable by anything on the path, so
    a misconfigured `http://` GHE URL is refused rather than used.
    """
    url = (os.getenv(env) or default).strip().rstrip("/")
    parts = urlsplit(url)
    if parts.scheme != "https" and not (parts.scheme == "http"
                                        and parts.hostname in _LOOPBACK):
        raise ConfigError(f"{env} must be an https:// URL, got {url!r}")
    if not parts.hostname:
        raise ConfigError(f"{env} has no host: {url!r}")
    return url


def api_url() -> str:
    """`GITHUB_API_URL` (default https://api.github.com), without a trailing slash."""
    return _base_url(API_URL_ENV, DEFAULT_API_URL)


def oauth_url() -> str:
    """`GITHUB_OAUTH_URL` (default https://github.com): where users authorize."""
    return _base_url(OAUTH_URL_ENV, DEFAULT_OAUTH_URL)


def web_host() -> str:
    """The host PR URLs must name: github.com for the public API, else the GHE host."""
    host = urlsplit(api_url()).hostname or ""
    return "github.com" if host == "api.github.com" else host


def _number_env(env: str, default: float, minimum: float) -> float:
    """A numeric env value >= `minimum`; garbage is a ConfigError, not a silent default."""
    raw = os.getenv(env)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ConfigError(f"{env} must be a number, got {raw!r}") from None
    if value < minimum:
        raise ConfigError(f"{env} must be >= {minimum}, got {value}")
    return value


def timeout_s() -> float:
    """`CRA_GITHUB_TIMEOUT_S` (default 20): every phase of one request."""
    return _number_env(TIMEOUT_ENV, DEFAULT_TIMEOUT_S, 1.0)


def read_retries() -> int:
    """`CRA_GITHUB_RETRIES` (default 2): extra attempts for a READ only."""
    return int(_number_env(RETRIES_ENV, DEFAULT_RETRIES, 0))


# ── whose credential ─────────────────────────────────────────────────────────
def acting_token(token: str | None, *, tenant: str | None = None,
                 codebase: dict | None = None) -> str | None:
    """Whose credential a GitHub call carries: the approver's, else the tenant's own.

    1. `token` -- the approver's own identity -- wins whenever it is given
       (invariant 8: writes run as the approver, so GitHub's permission model
       does the real enforcement).
    2. Otherwise the tenant's declared `codebase.credentials.github`, resolved by
       the configured CredentialProvider. This replaces the one shared token
       every tenant used to fall back to (G3): each tenant's blast radius is its
       own credential. A declared reference that does not resolve RAISES
       (ConfigError) -- the tenant asked for that identity.
    3. Neither: None, exactly as before G3.

    `codebase` is the run's pinned binding when the caller has it (the source
    does); a sink knows only the tenant, and the provider reads the store.
    """
    if token:
        return token
    if not tenant and codebase is None:
        return None
    creds = provider("credentials")
    if creds.ref_for(tenant, CREDENTIAL_KIND, codebase=codebase) is None:
        return None
    return creds.token_for(tenant, CREDENTIAL_KIND, codebase=codebase)


# ── targets ──────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Target:
    """A PR or issue: `owner/repo#number`, and which kind the caller named.

    `kind` is "pull" or "issue". An issue number that turns out to be a PR is
    treated as the PR (GitHub numbers both from one sequence), so `issue` here
    means only "the caller did not say".
    """

    owner: str
    repo: str
    number: int
    kind: str

    @property
    def repo_path(self) -> str:
        """`/repos/OWNER/REPO`, the prefix of every endpoint for this target."""
        return f"/repos/{self.owner}/{self.repo}"

    @property
    def ref(self) -> str:
        """`owner/repo#n`: what error messages name (never a URL with a query)."""
        return f"{self.owner}/{self.repo}#{self.number}"


def parse_target(target: str) -> Target:
    """`https://HOST/OWNER/REPO/pull/N` (or `/issues/N`, `/pull/N/files`, ...) or `OWNER/REPO#N`.

    The target is caller input, so it is matched in full, never interpolated
    raw: owner and repo are GitHub's own name grammars, the number a positive
    integer. A URL must name this deployment's GitHub host (`web_host`) --
    otherwise a github.com URL would be read and POSTED TO on a GHE server that
    happens to hold a repo of the same name. Anything else is an EvidenceError.
    """
    text = (target or "").strip()
    short = _SHORT_REF.match(text)
    if short:
        return Target(short["owner"], short["repo"], int(short["number"]), "issue")
    parts = urlsplit(text)
    if parts.scheme not in ("https", "http") or not parts.hostname:
        raise EvidenceError(f"not a GitHub PR or issue: {text[:200]!r} (expected "
                            f"https://{web_host()}/OWNER/REPO/pull/N or OWNER/REPO#N)")
    if parts.hostname.lower() != web_host().lower():
        raise EvidenceError(f"{parts.hostname} is not this deployment's GitHub host "
                            f"({web_host()}; set {API_URL_ENV} for GitHub Enterprise)")
    match = _WEB_PATH.match(parts.path.rstrip("/") or "/")
    if not match or match["repo"] in (".", ".."):
        raise EvidenceError(f"not a GitHub PR or issue URL: {text[:200]!r}")
    kind = "issue" if match["kind"] == "issues" else "pull"
    return Target(match["owner"], match["repo"], int(match["number"]), kind)


# ── HTTP ─────────────────────────────────────────────────────────────────────
def _scrub(text: str, token: str | None) -> str:
    """`text` with `token` removed -- defence in depth for anything echoed back."""
    return text.replace(token, "[REDACTED]") if token else text


@dataclass
class _Session:
    """One authenticated httpx client plus the token it carries, for scrubbing."""

    client: httpx.Client
    token: str | None = field(default=None, repr=False)

    def close(self) -> None:
        """Close the underlying client."""
        self.client.close()


def _session(token: str | None, base: str | None = None) -> _Session:
    """A client for `base` (default the API) with GitHub's headers and our timeout.

    Redirects are followed: GitHub answers a renamed repo with 301/307, and
    httpx drops the Authorization header when a redirect leaves the origin.
    """
    headers = {"Accept": ACCEPT_JSON, "X-GitHub-Api-Version": API_VERSION,
               "User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    client = httpx.Client(base_url=base or api_url(), headers=headers,
                          timeout=httpx.Timeout(timeout_s()), transport=TRANSPORT,
                          follow_redirects=True)
    return _Session(client, token)


def _github_message(resp: httpx.Response) -> str:
    """GitHub's own `message` from an error body, or the bare status text."""
    try:
        data = resp.json()
    except ValueError:
        return resp.reason_phrase or ""
    message = data.get("message") if isinstance(data, dict) else None
    return str(message)[:200] if message else (resp.reason_phrase or "")


def _retry_after(resp: httpx.Response) -> float | None:
    """GitHub's wait, in seconds: Retry-After, else the primary limit's reset time."""
    header = resp.headers.get("retry-after")
    if header and header.strip().isdigit():
        return float(header.strip())
    if resp.headers.get("x-ratelimit-remaining") == "0":
        reset = resp.headers.get("x-ratelimit-reset", "")
        if reset.isdigit():
            return max(0.0, float(reset) - time.time())
    return None


def _is_rate_limited(resp: httpx.Response) -> bool:
    """429, or a 403 that is GitHub's primary or secondary rate limit, not a permission."""
    if resp.status_code == 429:
        return True
    if resp.status_code != 403:
        return False
    return (resp.headers.get("x-ratelimit-remaining") == "0"
            or "retry-after" in resp.headers
            or "rate limit" in _github_message(resp).lower())


def _transient(resp: httpx.Response, what: str, token: str | None) -> GitHubUnavailable | None:
    """A GitHubUnavailable for a 5xx / rate limit, else None (the caller classifies)."""
    if resp.status_code >= 500 or _is_rate_limited(resp):
        wait = _retry_after(resp)
        hint = f"; GitHub asks to retry after {wait:.0f}s" if wait is not None else ""
        return GitHubUnavailable(
            _scrub(f"{what}: GitHub answered HTTP {resp.status_code} "
                   f"({_github_message(resp)}){hint}", token), retry_after_s=wait)
    return None


def _refusal(resp: httpx.Response, what: str, token: str | None) -> ReviewerError:
    """The permanent error for a non-2xx, non-transient response (module docstring).

    Returned, not raised, so each caller's `raise` is visible where it happens.
    """
    reason = _scrub(_github_message(resp), token)
    status = resp.status_code
    if status == 401:
        return GitHubAccessError(
            f"{what}: GitHub refused the credential (HTTP 401: {reason}). The token is "
            f"missing, expired or revoked -- link the approver again "
            f"(POST /v1/auth/github/start) or fix the tenant's codebase.credentials.github")
    if status == 403:
        return GitHubAccessError(f"{what}: this GitHub identity is not allowed to do this "
                                f"(HTTP 403: {reason})")
    if status == 404:
        return GitHubNotFound(f"{what}: not found (HTTP 404: {reason}) -- it does not exist, "
                             f"or this identity cannot see it (private repos answer 404)")
    return GitHubRequestError(f"{what}: GitHub refused the request (HTTP {status}: {reason})")


def _wait_before_retry(failure: GitHubUnavailable, attempt: int) -> float | None:
    """How long to wait before READ attempt `attempt + 1`; None means do not retry."""
    if failure.retry_after_s is not None:
        return failure.retry_after_s if failure.retry_after_s <= MAX_RETRY_WAIT_S else None
    return BACKOFF_S[min(attempt, len(BACKOFF_S) - 1)]


def _attempt_get(session: _Session, url: str, params: dict | None,
                 what: str) -> httpx.Response | GitHubUnavailable:
    """One GET: the response when it succeeded, the transient failure to retry, or a raise."""
    try:
        resp = session.client.get(url, params=params)
    except httpx.TimeoutException as e:
        return GitHubUnavailable(f"{what}: GitHub timed out ({type(e).__name__})")
    except httpx.TransportError as e:
        return GitHubUnavailable(_scrub(f"{what}: could not reach GitHub "
                                        f"({type(e).__name__}: {e})", session.token))
    if resp.is_success:
        return resp
    failure = _transient(resp, what, session.token)
    if failure is None:
        raise _refusal(resp, what, session.token)
    return failure


def _get(session: _Session, url: str, what: str, params: dict | None = None) -> httpx.Response:
    """GET with retries for transient failures (reads are safe to repeat).

    `read_retries()` attempts that may wait and retry, then one last attempt
    whose transient failure is raised as it is.
    """
    for attempt in range(read_retries()):
        outcome = _attempt_get(session, url, params, what)
        if isinstance(outcome, httpx.Response):
            return outcome
        wait = _wait_before_retry(outcome, attempt)
        if wait is None:
            raise outcome
        sleep(wait)
    outcome = _attempt_get(session, url, params, what)
    if isinstance(outcome, httpx.Response):
        return outcome
    raise outcome


def _post(session: _Session, url: str, what: str, **body) -> httpx.Response:
    """ONE POST, never retried; an unknown outcome raises PostInDoubt (module docstring).

    `body` is `json=` or `data=`, passed through untouched. The except order
    matters: ConnectTimeout and PoolTimeout are TimeoutExceptions, but neither
    sent a byte, so they are "not posted" -- caught before the in-doubt family.
    """
    try:
        resp = session.client.post(url, **body)
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as e:
        raise GitHubUnavailable(f"{what}: could not reach GitHub ({type(e).__name__}); "
                                f"nothing was sent") from None
    except (httpx.TimeoutException, httpx.TransportError) as e:
        raise PostInDoubt(f"{what}: the request was sent and no answer came back "
                          f"({type(e).__name__}), so it MAY have been applied. Not retrying. "
                          f"Check the target, then release the idempotency key only if "
                          f"nothing was posted (python -m tools.idempotency --list)") from None
    if resp.is_success:
        return resp
    if resp.status_code >= 500:
        raise PostInDoubt(_scrub(f"{what}: GitHub answered HTTP {resp.status_code} "
                                 f"({_github_message(resp)}) after receiving the request, so "
                                 f"it MAY have been applied. Not retrying. Check the target "
                                 f"before releasing the idempotency key", session.token))
    # Rate limited: refused before processing, so nothing was posted.
    raise _transient(resp, what, session.token) or _refusal(resp, what, session.token)


def _json(resp: httpx.Response, what: str):
    """The body of a successful READ as JSON; a body that is not JSON is a provider fault."""
    try:
        return resp.json()
    except ValueError:
        raise GitHubRequestError(f"{what}: GitHub's answer was not JSON") from None


def _posted_json(resp: httpx.Response) -> dict:
    """The body of a successful WRITE, or {} -- never a raise.

    The write already happened. Raising here would make `execute` release the
    idempotency key for a comment that exists, and the next run would post it
    again.
    """
    try:
        data = resp.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {"items": data}


def _next_link(resp: httpx.Response, what: str) -> str | None:
    """The `rel="next"` page, refused if it points anywhere but the API's own origin.

    The client sends the token with every request, so following a Link header
    to another host would hand the token to it.
    """
    nxt = (resp.links.get("next") or {}).get("url")
    if not nxt:
        return None
    base, link = urlsplit(api_url()), urlsplit(nxt)
    if (link.scheme, link.netloc) != (base.scheme, base.netloc):
        raise GitHubRequestError(f"{what}: refusing a pagination link to another origin "
                                 f"({link.netloc})")
    return nxt


def _paged(session: _Session, path: str, what: str, item_key: str | None = None) -> list:
    """Every item of a paginated list (`per_page=100`, following Link headers).

    `item_key` names the list inside an object body (check-runs answer
    `{"total_count", "check_runs": [...]}`); None means the body is the list.
    """
    items: list = []
    url: str | None = path
    params: dict | None = {"per_page": PER_PAGE}
    for _ in range(MAX_PAGES):
        resp = _get(session, url, what, params=params)
        data = _json(resp, what)
        batch = data.get(item_key) if item_key and isinstance(data, dict) else data
        if not isinstance(batch, list):
            raise GitHubRequestError(f"{what}: expected a list from GitHub")
        items.extend(batch)
        url, params = _next_link(resp, what), None    # the next link carries its query
        if url is None:
            return items
    raise GitHubRequestError(f"{what}: more than {MAX_PAGES} pages; refusing to keep "
                             f"listing (GitHub itself caps a PR at 3,000 files)")


# ── reads ────────────────────────────────────────────────────────────────────
def _labels(raw) -> list[dict]:
    """GitHub label objects -> `[{"name"}]`, the shape `normalize_issue` reads."""
    return [{"name": str(lbl["name"])} for lbl in (raw or [])
            if isinstance(lbl, dict) and lbl.get("name")]


def _changed_file(f: dict) -> dict:
    """One `/pulls/N/files` entry, reduced to what a diff needs (no blob URLs, no sha)."""
    return {"filename": str(f.get("filename") or ""), "status": str(f.get("status") or ""),
            "previous_filename": f.get("previous_filename"),
            "additions": f.get("additions"), "deletions": f.get("deletions"),
            # Absent for a binary file or a diff GitHub considers too large.
            "patch": f.get("patch")}


def _pull(session: _Session, t: Target) -> dict:
    """GET /pulls/N as JSON (title, body, labels, head sha, html_url)."""
    data = _json(_get(session, f"{t.repo_path}/pulls/{t.number}", f"read PR {t.ref}"),
                 f"read PR {t.ref}")
    if not isinstance(data, dict):
        raise GitHubRequestError(f"read PR {t.ref}: expected an object from GitHub")
    return data


def _issue(session: _Session, t: Target) -> dict:
    """GET /issues/N as JSON; a PR has a `pull_request` key here."""
    data = _json(_get(session, f"{t.repo_path}/issues/{t.number}", f"read issue {t.ref}"),
                 f"read issue {t.ref}")
    if not isinstance(data, dict):
        raise GitHubRequestError(f"read issue {t.ref}: expected an object from GitHub")
    return data


def _pull_evidence(session: _Session, t: Target, url: str) -> dict:
    """A PR's description plus every changed file with its patch."""
    pr = _pull(session, t)
    files = _paged(session, f"{t.repo_path}/pulls/{t.number}/files", f"list files of {t.ref}")
    return {"html_url": pr.get("html_url") or url, "title": pr.get("title") or "",
            "body": pr.get("body") or "", "labels": _labels(pr.get("labels")),
            "state": pr.get("state"), "is_pull_request": True,
            "head_sha": (pr.get("head") or {}).get("sha"),
            "files": [_changed_file(f) for f in files if isinstance(f, dict)]}


def fetch_issue(url: str, token: str | None = None) -> dict:
    """The PR or issue at `url`: its description and, for a PR, every changed file.

    Returns `{html_url, title, body, labels: [{name}], state, is_pull_request}`
    and, for a PR, `head_sha` and `files: [{filename, status, previous_filename,
    additions, deletions, patch}]`. `adapters/source_github.py` turns the files
    into the same `diff` + `files` evidence the git_local source produces. An
    `/issues/N` URL whose issue is really a PR is read as the PR.
    """
    t = parse_target(url)
    session = _session(token)
    try:
        if t.kind == "pull":
            return _pull_evidence(session, t, url)
        issue = _issue(session, t)
        if issue.get("pull_request"):
            return _pull_evidence(session, Target(t.owner, t.repo, t.number, "pull"), url)
        return {"html_url": issue.get("html_url") or url, "title": issue.get("title") or "",
                "body": issue.get("body") or "", "labels": _labels(issue.get("labels")),
                "state": issue.get("state"), "is_pull_request": False}
    finally:
        session.close()


def _head_sha(session: _Session, t: Target) -> str | None:
    """The commit a PR's CI ran on; None for a plain issue (it has no commit)."""
    if t.kind == "issue" and not _issue(session, t).get("pull_request"):
        return None
    sha = (_pull(session, t).get("head") or {}).get("sha")
    if not sha:
        raise GitHubRequestError(f"read PR {t.ref}: GitHub gave no head commit")
    return str(sha)


def get_check_runs(url: str, token: str | None = None) -> list[dict]:
    """Every CI check run on the PR's head commit, as `[{name, conclusion, status}]`.

    #5: real runs, never a hardcoded [] -- `classify` routes failing CI to
    `deterministic`, so an empty list would hide every red build. A plain issue
    has no commit and so, honestly, no runs. A run still in progress has no
    conclusion yet; its `status` (`queued`, `in_progress`) stands in, so it can
    never read as a failure.
    """
    t = parse_target(url)
    session = _session(token)
    try:
        sha = _head_sha(session, t)
        if sha is None:
            return []
        runs = _paged(session, f"{t.repo_path}/commits/{sha}/check-runs",
                      f"list check runs of {t.ref}", item_key="check_runs")
    finally:
        session.close()
    return [{"name": str(r.get("name") or "unnamed"),
             "conclusion": str(r.get("conclusion") or r.get("status") or "unknown"),
             "status": r.get("status")} for r in runs if isinstance(r, dict)]


# ── writes: reached only through PRCommentSink, from execute, after approval ─
def post_comment(url: str, body: str, token: str | None = None) -> dict:
    """Post `body` -- exactly as given -- as a comment, as `token`'s owner.

    Invariant 4: `body` is the approved action's text and is sent byte for byte;
    nothing here trims, wraps or appends. One POST, never retried (module
    docstring): a lost answer raises PostInDoubt. Returns the comment's id, URL,
    author login and creation time -- what the audit record needs, and nothing
    of the response it does not.
    """
    t = parse_target(url)
    session = _session(token)
    try:
        resp = _post(session, f"{t.repo_path}/issues/{t.number}/comments",
                     f"post a comment on {t.ref}", json={"body": body})
    finally:
        session.close()
    data = _posted_json(resp)
    return {"id": data.get("id"), "html_url": data.get("html_url"),
            "author": (data.get("user") or {}).get("login"),
            "created_at": data.get("created_at")}


def add_label(url: str, label: str, token: str | None = None) -> dict:
    """Add `label` to the PR/issue, as `token`'s owner; returns the labels it now has.

    Labelling needs triage/write access where commenting does not, so a 403 here
    after a posted comment is a partial success for `PRCommentSink` to report,
    not a crash: every error below is in its LABEL_ERRORS family.
    """
    t = parse_target(url)
    session = _session(token)
    try:
        resp = _post(session, f"{t.repo_path}/issues/{t.number}/labels",
                     f"add label to {t.ref}", json={"labels": [label]})
    finally:
        session.close()
    items = _posted_json(resp).get("items") or []
    return {"labels": [lbl.get("name") for lbl in items if isinstance(lbl, dict)]}


# ── OAuth: the approver's own token (app/github_oauth.py drives the flow) ────
@dataclass(frozen=True)
class OAuthGrant:
    """What a code exchange returns. `repr` hides the token, so logging one is safe."""

    token: str = field(repr=False)
    scope: str = ""


def authorize_url(client_id: str, state: str, scope: str, redirect_uri: str | None = None
                  ) -> str:
    """The page GitHub shows the approver to consent; `state` comes back on the callback."""
    query = {"client_id": client_id, "scope": scope, "state": state, "allow_signup": "false"}
    if redirect_uri:
        query["redirect_uri"] = redirect_uri
    return f"{oauth_url()}/login/oauth/authorize?{urlencode(query)}"


def exchange_oauth_code(code: str, client_id: str, client_secret: str,
                        redirect_uri: str | None = None) -> OAuthGrant:
    """Trade a callback `code` for the approver's token (one POST, never retried).

    A code is single-use at GitHub, so a retry could only fail. GitHub reports
    a bad or expired code as HTTP 200 with an `error` field, so the body is
    checked, not just the status. No message echoes the code, the client
    secret or the token.
    """
    form = {"client_id": client_id, "client_secret": client_secret, "code": code}
    if redirect_uri:
        form["redirect_uri"] = redirect_uri
    session = _session(None, base=oauth_url())
    try:
        resp = _post(session, "/login/oauth/access_token", "exchange the GitHub OAuth code",
                     data=form, headers={"Accept": "application/json"})
    finally:
        session.close()
    data = _posted_json(resp)
    if data.get("error") or not data.get("access_token"):
        reason = _scrub(_scrub(str(data.get("error") or "no access_token in the answer"),
                               code), client_secret)
        raise GitHubAccessError(f"GitHub refused the authorization code ({reason[:100]}); "
                                f"start the link again")
    return OAuthGrant(token=str(data["access_token"]), scope=str(data.get("scope") or ""))
