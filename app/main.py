"""FastAPI surface: surface-agnostic, plugin-driven, versioned.

`POST /v1/run/{surface}` drives any registered surface up to the approval gate
and returns what a human needs in order to decide. `POST /v1/approve` resumes
that exact run on its `thread_id`. The request and response models, and the
reasons each is strict, are in app/api_models.py.

Every response, success or error, is the `{success, message, data}` envelope:
the exception handlers below wrap FastAPI's own errors too, so a client parses
one shape. An undeclared or mistyped field is a 400 (the house rule), not
FastAPI's default 422. Only `/healthz` sits outside /v1: a load balancer's probe
must not move when the API version does.

Every /v1 route needs `Authorization: Bearer <key>` (G3; app/api_auth.py, keys
managed by `python -m app.api_keys`): 401 without a valid key, 403 for a tenant
the key does not allow, 429 over the per-caller rate. `/v1/run` checks the
caller may RUN the body's tenant; `/v1/approve` that it may APPROVE the paused
run's tenant, read from the checkpoint (G13); `/v1/runs/{id}` that it may run or
approve that run's tenant. The caller's name is written into the run's state
(`requested_by`, `decided_by`) and so into its audit record. A tenant over its
run quota (G12, enforced in resolve_tenant) is a 429 with Retry-After too.

The review posts as the APPROVER's own GitHub identity (invariant 8) once they
link it: `POST /v1/auth/github/start` (bearer key with APPROVE on the paused
run's tenant) returns GitHub's authorize URL; GitHub redirects the browser to
`GET /v1/auth/github/callback`, the one /v1 route without a bearer key -- its
signed, expiring, single-use `state` is the proof (app/github_oauth.py) -- which
stores the token on the paused thread. Only the caller who linked it may then
approve the post (`_refuse_borrowed_identity`); the token is never returned.

Endpoints are async and use `ainvoke` on purpose: `AsyncPostgresSaver` -- the
only checkpointer that makes a paused approval durable -- requires the async
path, so writing these synchronously would have quietly locked the service to
the in-memory saver.
"""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from langgraph.types import Command
from starlette.exceptions import HTTPException as StarletteHTTPException

import config
from app import activity, github_oauth
from app.api_auth import authenticated_caller, forbid_unless
from app.api_keys import Caller, approvers_for
from app.api_models import (
    ApproveRequestV1,
    ApproveResultV1,
    DoctorReportV1,
    EnvelopeV1,
    GitHubLinkedV1,
    GitHubLinkRequestV1,
    GitHubLinkStartV1,
    HealthV1,
    RegisteredV1,
    RunRequestV1,
    RunResultV1,
    RunStatusV1,
)
from app.approval_notice import notify_awaiting
from app.deps import get_graph, open_checkpointer, set_graph
from app.doctor import run_checks
from app.graph import build_graph
from app.run_lock import run_lock
from errors import ConfigError, ProviderError, QuotaExceeded, RunLockBusy, StorageError
from tools import github_client

CORRELATION_HEADER = "X-Correlation-Id"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Own the checkpointer's lifecycle for the life of the process.

    `AsyncPostgresSaver` is an async context manager; entering it here is what
    makes the durable-approval path actually work, and closing it on shutdown is
    what returns the connections. Building the graph lazily per request could
    not do either -- see app/deps.py.
    """
    activity.capture_library_logs()
    async with open_checkpointer() as saver:
        set_graph(build_graph(checkpointer=saver))
        try:
            yield
        finally:
            set_graph(None)


app = FastAPI(title="Code Reviewer Agent (plug-and-play)", lifespan=lifespan)
# Router-level, so every /v1 route -- including one added later -- is
# authenticated without anyone remembering to. FastAPI resolves a dependency once
# per request, so a route that also declares `CallerDep` reuses this result.
v1 = APIRouter(prefix="/v1", dependencies=[Depends(authenticated_caller)])
# The ONE /v1 route without a bearer key: GitHub's OAuth callback. The browser
# arrives from GitHub and cannot carry our key; the HMAC-signed, expiring,
# single-use `state` it brings back is the proof instead (app/github_oauth.py).
# Nothing else may be added to this router.
oauth_callback_v1 = APIRouter(prefix="/v1")
CallerDep = Annotated[Caller, Depends(authenticated_caller)]
# Seconds a 503 "the machine is busy" (T29) tells the caller to wait before retrying.
RETRY_AFTER_S = 30


def envelope(data=None, message: str = "") -> dict:
    """A successful body: the route's data inside the house envelope."""
    return {"success": True, "message": message, "data": data}


def _error(status: int, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    """A failed body, in the same envelope as a successful one."""
    return JSONResponse(status_code=status, headers=headers,
                        content={"success": False, "message": message, "data": None})


@app.exception_handler(RunLockBusy)
async def run_lock_busy(_request: Request, exc: RunLockBusy) -> JSONResponse:
    """Another run holds this machine (T29): 503, naming the holder, retry later.

    Nothing failed and nothing changed, so the same request succeeds once the
    holder finishes; Retry-After says when to try.
    """
    return _error(503, str(exc), headers={"Retry-After": str(RETRY_AFTER_S)})


@app.exception_handler(QuotaExceeded)
async def quota_exceeded(_request: Request, exc: QuotaExceeded) -> JSONResponse:
    """A tenant's run quota is spent (G12): 429, with when the next run fits.

    Raised by resolve_tenant -- where the work happens -- before any evidence or
    model call, so nothing ran and the same request succeeds after Retry-After.
    """
    return _error(429, str(exc), headers={"Retry-After": str(exc.retry_after_s)})


@app.exception_handler(StarletteHTTPException)
async def http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Our own HTTPExceptions and Starlette's (404 route, 405 method), enveloped.

    Their headers are kept: a 401 carries WWW-Authenticate, a 429 Retry-After.
    """
    return _error(exc.status_code, str(exc.detail), headers=getattr(exc, "headers", None))


@app.exception_handler(RequestValidationError)
async def validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """A body that breaks its model: undeclared, missing or mistyped fields.

    400, not FastAPI's 422, per the house rule. The message names every field and
    why, so a caller can fix the request without reading this code.
    """
    problems = "; ".join(f"{'.'.join(str(p) for p in e['loc'][1:]) or 'body'}: {e['msg']}"
                         for e in exc.errors())
    return _error(400, f"invalid request: {problems}")


@app.middleware("http")
async def activity_middleware(request: Request, call_next):
    """One `request` record per call, correlated; the id is echoed on the response.

    The Masterclass CorrelationIdMiddleware's contract: accept an inbound
    X-Correlation-Id or mint one, bind it for everything logged downstream, and
    echo it so a caller can quote it when reporting a problem.
    """
    cid = request.headers.get(CORRELATION_HEADER) or str(uuid.uuid4())
    with activity.correlation(cid), activity.ActivityLogger(
            "request", f"{request.method} {request.url.path}",
            metadata={"client": request.client.host if request.client else None}) as alog:
        response = await call_next(request)
        alog.set_response(response.status_code)
        # The authenticated caller's NAME (app/api_auth.py sets it); never the key.
        caller = getattr(request.state, "caller", None)
        if caller:
            alog.add_metadata("caller", caller)
        if response.status_code >= 500:
            alog.record_error(message=f"HTTP {response.status_code}", failure_source="internal")
    response.headers[CORRELATION_HEADER] = cid
    return response


@app.get("/healthz", name="healthz", response_model=EnvelopeV1[HealthV1])
def healthz():
    """Liveness only: the process answers. Model server and tenants are `/v1/doctor`'s job."""
    return envelope({"ok": True})


@v1.get("/registered", name="registered-v1", response_model=EnvelopeV1[RegisteredV1])
def registered_v1():
    """What is plugged into THIS deployment: adapters, surfaces, platform, models."""
    return envelope(config.registered())


@v1.get("/doctor", name="doctor-v1", response_model=EnvelopeV1[DoctorReportV1])
def doctor_v1():
    """The same checks as `python -m app.doctor`, minus the gate suite, over HTTP."""
    report = run_checks(gates=False).as_dict()
    return envelope(report, "" if not report["failed"] else
                    f"{report['failed']} check(s) failed: the agent cannot run as configured")


def _run_result(thread_id: str, state: dict) -> dict:
    """Where a run stopped: paused at the gate, escalated on an error, or ended on its own.

    `escalated_on_error` (G9): a node before the gate failed, and the graph's
    failure edge handed the change to a human instead of crashing. Reported as
    its own status with the `{node, family, error}` the graph recorded (already
    passed through the InputGuard), because as a plain "ended" it read like the
    gate had judged the change -- a crash laundered into a verdict.
    """
    interrupts = state.get("__interrupt__") or ()
    if not interrupts and state.get("_error"):
        return {"thread_id": thread_id, "status": "escalated_on_error",
                "route": state.get("route"), "policy_version": state.get("_policy_version"),
                "error": state["_error"]}
    if not interrupts:
        # Ended without needing a human -- for `human_review` and
        # `escalate_to_human` that is the whole point of the route.
        return {"thread_id": thread_id, "status": "ended", "route": state.get("route"),
                "review": getattr(state.get("review"), "decision", None),
                "policy_version": state.get("_policy_version")}
    payload = interrupts[0].value
    return {"thread_id": thread_id, "status": "awaiting_approval",
            "route": state.get("route"), "proposed_action": payload["proposed_action"],
            "reasoning": payload["reasoning"], "policy_version": payload["policy_version"]}


@v1.post("/run/{surface}", name="run-surface-v1", response_model=EnvelopeV1[RunResultV1])
async def run_surface_v1(surface: str, body: RunRequestV1, caller: CallerDep):
    """Drive a surface to the approval gate, for a tenant this caller may run (G3).

    `data.status` is "awaiting_approval" (suspended at the gate: answer it with
    POST /v1/approve and the thread_id; the configured Notifier is told, G13) or
    "ended" (finished without a human).
    """
    if surface not in config.enabled_surfaces():
        raise HTTPException(404, f"surface '{surface}' is not served by this deployment")
    forbid_unless(caller.may_run(body.tenant), caller, "run", body.tenant)
    thread_id = body.thread_id or str(uuid.uuid4())
    try:
        # wait_s=0: busy is a 503 naming the holder, at once (see app/run_lock.py).
        with run_lock(f"api run {surface} {body.tenant} ({thread_id})", wait_s=0):
            state = await get_graph().ainvoke(
                {"tenant": body.tenant, "surface": surface, "target": body.target,
                 # Mirrored into state so the audit record can name its thread;
                 # the graph itself keys on config, not on this.
                 "thread_id": thread_id, "github_token": body.github_token,
                 "requested_by": caller.name},
                config={"configurable": {"thread_id": thread_id}})
    except PermissionError as e:
        if isinstance(e, QuotaExceeded):
            raise          # the tenant's quota: 429 + Retry-After (quota_exceeded)
        # resolve_tenant refusing a surface the tenant has not enabled
        raise HTTPException(403, str(e)) from None
    result = _run_result(thread_id, state)
    if result["status"] == "escalated_on_error":
        err = result["error"]
        return envelope(result, f"the AI review stopped at {err.get('node')} "
                                f"({err.get('family')} failure); nothing was posted -- "
                                f"a human must review this change")
    if result["status"] != "awaiting_approval":
        return envelope(result, "the run ended without needing approval")
    notify_awaiting(body.tenant, thread_id, state["__interrupt__"][0].value,
                    requested_by=caller.name, via="api")
    return envelope(result, "waiting for approval")


@v1.post("/approve", name="approve-v1", response_model=EnvelopeV1[ApproveResultV1])
async def approve_v1(body: ApproveRequestV1, caller: CallerDep):
    """Resume a paused run with a human's answer -- if this caller may approve its tenant.

    `approved` is a strict boolean (see ApproveRequestV1), and `execute`
    re-checks `is True` independently, so nothing but a real `true` can post.

    G13: the tenant is read from the paused run's own checkpoint, not from the
    request, so a caller cannot name a tenant it may approve to answer a run of
    another. The check comes BEFORE "is it waiting?", so a caller with no right
    to the tenant learns nothing about the run's state, and a refused caller
    resumes nothing. The caller's name travels into the run as `decided_by`
    (via Command.update, applied before await_approval resumes), so the denial
    record await_approval writes and the completed record both name who
    answered. `approved` itself still comes only from the resume value
    (invariant 5).
    """
    cfg = {"configurable": {"thread_id": body.thread_id}}
    graph = get_graph()
    # The "still waiting?" check and the resume happen under ONE hold of the run
    # lock (T29). As two separate steps, two approvals arriving together could
    # both see the thread waiting and both resume it: the review posted twice.
    # Now the second gets a 503 while the first runs, and a 409 after it.
    with run_lock(f"api approve {body.thread_id}", wait_s=0):
        snapshot = await graph.aget_state(cfg)
        tenant = (snapshot.values or {}).get("tenant")
        if tenant is None:          # no such run: nothing to authorise against
            raise HTTPException(409, f"thread '{body.thread_id}' is not awaiting approval")
        forbid_unless(caller.may_approve(tenant), caller, "approve runs of", tenant)
        if not snapshot.next:
            raise HTTPException(409, f"thread '{body.thread_id}' is not awaiting approval")
        _refuse_borrowed_identity(snapshot.values, body, caller)
        activity.log_event("approval",
                           "approval.granted" if body.approved else "approval.denied",
                           severity=activity.INFO if body.approved else activity.WARNING,
                           tenant=tenant,
                           metadata={"thread_id": body.thread_id, "via": "api",
                                     "caller": caller.name})
        try:
            state = await graph.ainvoke(
                Command(resume=body.approved, update={"decided_by": caller.name}),
                config=cfg)
        except PermissionError as e:
            # The expected path for a denial: execute refuses rather than posting.
            return envelope({"thread_id": body.thread_id, "approved": False,
                             "status": "refused", "detail": str(e)},
                            "declined: nothing was posted")
    return _approve_result(body.thread_id, state)


def _refuse_borrowed_identity(values: dict | None, body: ApproveRequestV1,
                              caller: Caller) -> None:
    """409 when an APPROVAL would post with another approver's linked GitHub token.

    Invariant 8: the write runs as the approver's own identity. A token linked
    through /v1/auth/github belongs to the caller who linked it; if a different
    approver said yes, the comment would appear on GitHub under the linker's
    name for a decision they did not make. A denial posts nothing, so anyone
    allowed may still deny. Re-linking (POST /v1/auth/github/start) replaces
    the token with the new approver's own.
    """
    linked_by = (values or {}).get("github_token_linked_by")
    if body.approved and linked_by and linked_by != caller.name:
        raise HTTPException(409, f"thread '{body.thread_id}' will post as {linked_by}'s GitHub "
                                 f"identity; only {linked_by} may approve it, or link your "
                                 f"own first (POST /v1/auth/github/start)")


def _approve_result(thread_id: str, state: dict) -> dict:
    """What resuming did: executed, a DUPLICATE of an earlier post (G7), or ended.

    A duplicate is `execute` finding this exact approved action already posted
    to this target: it returns the earlier result and sends nothing. Reported
    as "executed / the review was written" it would tell the approver a second
    post happened when none did, and hide which run actually posted it.
    """
    result = state.get("result")
    data = {"thread_id": thread_id, "approved": state.get("approved"), "result": result}
    if (state.get("_idempotency") or {}).get("status") == "duplicate":
        dup = (result or {}).get("duplicate_of") or {}
        return envelope({**data, "status": "duplicate", "duplicate_of": dup},
                        f"already posted by run {dup.get('run_id')} at {dup.get('posted_at')}; "
                        f"nothing was posted again")
    if result:
        return envelope({**data, "status": "executed"}, "the review was written")
    return envelope({**data, "status": "ended"}, "the run ended")


@v1.get("/runs/{thread_id}", name="run-status-v1", response_model=EnvelopeV1[RunStatusV1])
async def run_status_v1(thread_id: str, caller: CallerDep):
    """What is this run waiting on? Useful after a restart, to find pending gates.

    Only for a caller that may run or approve the run's tenant (G3): a pending
    run's proposed action is not for every key holder to read.
    """
    snapshot = await get_graph().aget_state({"configurable": {"thread_id": thread_id}})
    if snapshot.created_at is None:
        raise HTTPException(404, f"no such thread '{thread_id}'")
    tenant = (snapshot.values or {}).get("tenant")
    forbid_unless(caller.may_view(tenant), caller, "read runs of", tenant)
    return envelope({"thread_id": thread_id, "next": list(snapshot.next),
                     # Only a run suspended IN await_approval is waiting for a human:
                     # a denied run, or an approved one whose post failed, stops in
                     # `execute` with a non-empty `next` too (see _at_the_gate).
                     "awaiting_approval": _at_the_gate(snapshot),
                     "policy_version": snapshot.values.get("_policy_version"),
                     "proposed_action": snapshot.values.get("proposed_action")})


# ── GitHub OAuth: the approver's own identity for the post (G3, invariant 8) ──
def _oauth_settings() -> github_oauth.OAuthSettings:
    """The flow's settings, or a 503 naming what is missing (fail closed)."""
    try:
        return github_oauth.settings()
    except github_oauth.OAuthNotConfigured as e:
        raise HTTPException(503, str(e)) from None


def _at_the_gate(snapshot) -> bool:
    """True only for a run suspended IN `await_approval`.

    Stricter than /approve's `snapshot.next` on purpose: a DENIED run stops in
    `execute` (its guard raises), so its `next` is still non-empty, and linking
    an identity to a run that can never post is a confusing success.

    /approve stays on `snapshot.next` deliberately: an APPROVED run whose post
    failed (GitHub down -- the G7 ledger released the key) also stops in
    `execute`, and approving again is how that post is retried. A denied run
    approved again is still refused, by execute's own guard: `approved` is
    written only by await_approval from the original answer (invariant 5).
    """
    return "await_approval" in (snapshot.next or ())


async def _paused_tenant(thread_id: str) -> tuple[str, Any]:
    """(tenant, snapshot) of a run; 409 when there is no such run."""
    snapshot = await get_graph().aget_state({"configurable": {"thread_id": thread_id}})
    tenant = (snapshot.values or {}).get("tenant")
    if tenant is None:
        raise HTTPException(409, f"thread '{thread_id}' is not awaiting approval")
    return tenant, snapshot


@v1.post("/auth/github/start", name="github-link-start-v1",
         response_model=EnvelopeV1[GitHubLinkStartV1])
async def github_link_start_v1(body: GitHubLinkRequestV1, caller: CallerDep):
    """Begin linking the caller's GitHub identity to a paused run it may approve.

    Same order as /approve (G13): the tenant comes from the run's checkpoint,
    the APPROVE check precedes "is it waiting?", so a caller with no right to
    the tenant learns nothing about the run. Returns GitHub's authorize URL with
    a signed state binding this thread and this caller for STATE_TTL_S seconds.
    No run lock: nothing here changes the run.
    """
    oauth = _oauth_settings()
    tenant, snapshot = await _paused_tenant(body.thread_id)
    forbid_unless(caller.may_approve(tenant), caller, "approve runs of", tenant)
    if not _at_the_gate(snapshot):
        raise HTTPException(409, f"thread '{body.thread_id}' is not awaiting approval")
    state, claims = github_oauth.sign_state(body.thread_id, caller.name, oauth.state_secret)
    url = github_client.authorize_url(oauth.client_id, state, oauth.scope, oauth.redirect_uri)
    activity.log_event("auth", "github_link.start", tenant=tenant,
                       metadata={"thread_id": body.thread_id, "caller": caller.name})
    expires = datetime.fromtimestamp(claims.expires_at, UTC).isoformat()
    return envelope({"thread_id": body.thread_id, "authorize_url": url, "expires_at": expires,
                     "scope": oauth.scope},
                    "open authorize_url in a browser and approve access on GitHub")


def _verified_claims(state: str, oauth: github_oauth.OAuthSettings
                     ) -> github_oauth.StateClaims:
    """The state's claims, verified and CONSUMED; 400 invalid/expired, 409 reused."""
    try:
        claims = github_oauth.verify_state(state, oauth.state_secret)
        github_oauth.UsedStates().consume(claims)
    except github_oauth.StateRejected as e:
        status = {"used": 409, "unavailable": 503}.get(e.reason, 400)
        raise HTTPException(status, str(e)) from None
    return claims


def _exchange(code: str, oauth: github_oauth.OAuthSettings) -> github_client.OAuthGrant:
    """Trade the code for the approver's token: 400 if GitHub refuses it, 502 if unreachable."""
    try:
        return github_client.exchange_oauth_code(code, oauth.client_id, oauth.client_secret,
                                                 oauth.redirect_uri)
    except ConfigError as e:
        raise HTTPException(400, str(e)) from None
    except (ProviderError, StorageError) as e:
        raise HTTPException(502, str(e)) from None


async def _store_token(claims: github_oauth.StateClaims,
                       grant: github_client.OAuthGrant) -> str:
    """Write the token onto the paused thread -- only if it is still waiting. The tenant.

    Under ONE hold of the run lock (wait_s=0), the same reasoning as /approve
    (T29): "still waiting?" and the update cannot be split by an approval
    landing in between, which would leave the token on a run that already
    posted as someone else -- or race the resume itself. The caller's right to
    approve is re-read from the key store, so a key revoked since /start no
    longer links anything. The update is applied as the node that ran last
    (LangGraph's default), never as `await_approval`: that would mark the gate
    passed. The run stays paused at the gate; only `github_token` and
    `github_token_linked_by` change.
    """
    cfg = {"configurable": {"thread_id": claims.thread_id}}
    graph = get_graph()
    with run_lock(f"api github-link {claims.thread_id}", wait_s=0):
        tenant, snapshot = await _paused_tenant(claims.thread_id)
        if claims.caller not in approvers_for(tenant):
            raise HTTPException(403, f"caller '{claims.caller}' may not approve runs of "
                                     f"tenant '{tenant}'")
        if not _at_the_gate(snapshot):
            raise HTTPException(409, f"thread '{claims.thread_id}' is not awaiting approval")
        await graph.aupdate_state(cfg, {"github_token": grant.token,
                                        "github_token_linked_by": claims.caller})
    return tenant


@oauth_callback_v1.get("/auth/github/callback", name="github-link-callback-v1",
                       response_model=EnvelopeV1[GitHubLinkedV1])
async def github_link_callback_v1(state: Annotated[str, Query(min_length=1, max_length=4096)],
                                  code: Annotated[str | None, Query(max_length=512)] = None,
                                  error: Annotated[str | None, Query(max_length=200)] = None):
    """GitHub's redirect after consent: verify the state, exchange the code, link the token.

    No bearer key (see `oauth_callback_v1`). Order: configured? -> GitHub said
    no? -> signature, expiry, single use (the nonce is consumed here, before the
    code is exchanged) -> exchange -> under the run lock, still waiting and
    caller still an approver -> store. The response says the run is linked and
    to whom; it never contains the token, the code or the GitHub login.
    """
    oauth = _oauth_settings()
    if error:
        raise HTTPException(400, "GitHub authorization was not granted ("
                                 f"{''.join(c for c in error if c.isalnum() or c in '_-')}); "
                                 "nothing was linked")
    if not code:
        raise HTTPException(400, "the callback carries no authorization code")
    claims = _verified_claims(state, oauth)
    grant = _exchange(code, oauth)
    tenant = await _store_token(claims, grant)
    activity.log_event("auth", "github_link.linked", tenant=tenant,
                       metadata={"thread_id": claims.thread_id, "caller": claims.caller})
    return envelope({"thread_id": claims.thread_id, "linked": True, "linked_by": claims.caller,
                     "scope": grant.scope},
                    f"linked: when {claims.caller} approves thread '{claims.thread_id}', "
                    f"the review posts as their own GitHub identity")


app.include_router(v1)
app.include_router(oauth_callback_v1)
