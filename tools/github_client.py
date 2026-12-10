"""GitHub REST client. Reads filter out PRs; writes are the ONLY side effects.

All network calls are STUBS (raise NotImplementedError) — wire httpx + the real
endpoints. #5: get_check_runs is defined so fetch_evidence can populate real CI
results (the reference hardcodes these to []).

`acting_token` is NOT a stub: it decides WHOSE credential a call carries (G3).
"""
from __future__ import annotations

from registry import provider

CREDENTIAL_KIND = "github"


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


def fetch_issue(url: str, token: str | None = None) -> dict:
    """The issue at `url` as GitHub's JSON. STUB: raises NotImplementedError.

    Called by `adapters/source_github.py` with the approver's token when there is
    one. A stub that raises rather than returning fake data, so nothing can run
    on evidence that was never fetched.
    """
    raise NotImplementedError("wire GitHub REST GET /repos/{o}/{r}/issues/{n}")


def get_check_runs(url: str, token: str | None = None) -> list[dict]:
    """The CI check runs for the target's commit. STUB: raises NotImplementedError.

    `classify` routes failing CI to `deterministic`, so a client that returned []
    instead of the real runs would hide every red build from routing.
    """
    # #5: fetch GET /repos/{o}/{r}/commits/{sha}/check-runs — do NOT hardcode [].
    raise NotImplementedError("wire GitHub Actions check-runs")


def post_comment(url: str, body: str, token: str | None = None) -> dict:
    """Post `body` as a comment, as `token`'s owner. STUB: raises NotImplementedError.

    A write, so reached only through `PRCommentSink` from `execute`, after
    approval (invariant 3).
    """
    raise NotImplementedError("wire POST /repos/{o}/{r}/issues/{n}/comments")


def add_label(url: str, label: str, token: str | None = None) -> dict:
    """Add `label`, as `token`'s owner. STUB: raises NotImplementedError.

    Labelling needs triage/write access where commenting does not, so a 403 here
    after a posted comment is a partial success for `PRCommentSink` to report,
    not a crash.
    """
    raise NotImplementedError("wire POST .../labels (403 => partial success, don't crash)")
