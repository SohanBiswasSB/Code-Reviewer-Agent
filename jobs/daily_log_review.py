"""Scheduled entrypoint: one day of logs through the log_review surface, per tenant.

    python -m jobs.daily_log_review                          # yesterday (UTC), every tenant
    python -m jobs.daily_log_review --date 2026-09-01        # that day, every tenant
    python -m jobs.daily_log_review --date 2026-09-01 --tenant milesone

A one-shot job (G16: cron or an ECS scheduled task runs `docker compose --profile
jobs run --rm daily-log-review`), never the web worker. It drives the REAL graph
-- resolve_tenant, the S3 source (adapters/source_s3logs.py), the four booleans
-- exactly as POST /v1/run/log_review would. Until 2026-12-10 it raised
NotImplementedError on purpose; a scheduled job that "succeeded" without
running the surface would have been the fake success this repo refuses.

## What happens to a run

- **It reaches the approval gate** -> it is LEFT PAUSED (invariant 10: a human
  approves; nothing here ever approves, denies or expires a run) and the
  configured Notifier is told (G13, `app.approval_notice.notify_awaiting`, with
  `approve_via="api"`: there is no terminal, so the answer comes through
  POST /v1/approve, from a key that may approve the tenant).
- **It ends without a gate** (a quiet day -> human_review, or the gate escalated)
  -> its audit record is written by the graph, as on every terminal path (G6).
- **A node before the gate fails** with a classified error (S3 unreadable, no
  export for the day, model server down) -> G9's failure edge records it as
  `escalated_on_error`, and the job exits non-zero so the scheduler notices.

## A durable checkpointer is required, not preferred

A paused run lives in the checkpointer until a human answers it, which is long
after this process has exited. With MemorySaver the pause would evaporate the
moment the job ends -- the approval gate deleted by the exit. So the job uses
`app.deps.open_checkpointer` and REFUSES to start without DATABASE_URL
(invariant 11); there is no in-memory fallback to drift into. Tests inject a
checkpointer.

## Idempotent per (tenant, date)

The thread id is deterministic: `daily-<tenant>-<date>`. Before starting, the
job looks for that thread in the checkpointer and in the audit store (which
still knows the thread after `prune_checkpoints` evicted it):

- paused at the gate -> "already pending", nothing new is started, nobody is
  re-notified: running the job twice never makes two pending approvals;
- finished (any terminal record other than a failure) -> "already reviewed";
- failed (`escalated_on_error`, `failed`, `interrupted`, or a checkpoint left
  mid-run by a killed process) -> retried as a NEW thread `...-r2`, `...-r3`,
  so a transient S3 or model-server failure is recovered by simply rerunning,
  and each attempt keeps its own audit record. After MAX_ATTEMPTS the job stops
  and says so: something needs a human.

The check and the start happen under ONE hold of the T29 run lock -- the same
reasoning as /approve's "still waiting?" check -- so two job processes on one
machine cannot both see "absent" and both start. (Two machines sharing one
Postgres are not coordinated by a file lock; schedule the job on one host.)

The lock is held around each tenant's model work and released between tenants;
a busy machine waits CRA_RUN_LOCK_WAIT_S, then exits 75 (`run_cli`). A rerun
after that picks up where it stopped, by the rule above.

## Dates

`--date` is a finished UTC day: today or later is refused, because a partial
day reviewed now would be recorded as THE review of that day and the rerun
tomorrow would say "already reviewed". The default is yesterday, UTC.

## Exit codes

    0   every selected tenant is now awaiting approval, ended on its own, or was
        already pending/reviewed for that day
    1   at least one tenant escalated on an error (G9), was refused (quota,
        policy, surface not enabled, ambiguous shared bucket) or ran out of
        attempts; the others still ran
    2   usage: a bad or unfinished --date, an unknown --tenant, log_review not
        served by this deployment (SURFACES), or no DATABASE_URL
    75  the run lock stayed busy past CRA_RUN_LOCK_WAIT_S (EX_TEMPFAIL: try later)
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import os
import re
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass

import config
from adapters.source_s3logs import declared_bucket
from app import activity
from app.approval_notice import notify_awaiting
from app.deps import open_checkpointer
from app.graph import build_graph
from app.run_lock import run_cli, run_lock
from errors import ConfigError

SURFACE = "log_review"
REQUESTED_BY = "schedule:daily_log_review"
MAX_ATTEMPTS = 5
EXIT_OK, EXIT_FAILED, EXIT_USAGE = 0, 1, 2
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Audit outcomes after which a rerun should TRY AGAIN: nothing was judged.
# Every other terminal outcome (executed, denied, escalated, human_review,
# ended, duplicate) is a review of that day, and a rerun leaves it alone.
RETRYABLE_OUTCOMES = frozenset({"failed", "interrupted", "escalated_on_error"})

# What an existing attempt (one thread) amounts to.
ABSENT, PENDING, REVIEWED, FAILED = "absent", "pending", "reviewed", "failed"
# Per-tenant results that make the job exit EXIT_FAILED.
FAILED_STATUSES = frozenset({"escalated_on_error", "refused", "gave_up"})


@dataclass(frozen=True)
class TenantResult:
    """How one tenant's day ended in this invocation, for the report and the exit code."""

    tenant: str
    status: str            # awaiting_approval | ended | already_pending | already_reviewed
    #                        | escalated_on_error | refused | gave_up
    thread_id: str | None
    detail: str = ""


def default_day() -> str:
    """Yesterday in UTC: the newest day whose export is complete."""
    return (dt.datetime.now(dt.UTC).date() - dt.timedelta(days=1)).isoformat()


def thread_id_for(tenant: str, day: str, attempt: int = 1) -> str:
    """`daily-<tenant>-<date>`, then `-r2`, `-r3` for retries of a failed attempt."""
    base = f"daily-{tenant}-{day}"
    return base if attempt == 1 else f"{base}-r{attempt}"


# ── what already exists for (tenant, day) ────────────────────────────────────
def _audit_outcomes(thread_ids: set[str]) -> dict[str, set[str]]:
    """Every recorded outcome per thread, for these threads only (one pass over the store)."""
    seen: dict[str, set[str]] = {}
    for record in config.audit_records():
        tid = record.get("thread_id")
        if tid in thread_ids:
            seen.setdefault(tid, set()).add(str(record.get("outcome")))
    return seen


async def _attempt_status(graph, thread_id: str, outcomes: dict[str, set[str]]) -> str:
    """ABSENT, PENDING, REVIEWED or FAILED for one thread.

    Paused at the gate wins over everything (it is a live human decision). Then
    the audit store, which survives checkpoint pruning: a denial, for example,
    leaves its thread stopped before `execute` with a `denied` record -- a
    review, not a failure. A checkpoint with no record is a run that never
    reached a terminal: it was killed mid-run unless it simply ended unrecorded.
    """
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    if snapshot.interrupts:
        return PENDING
    recorded = outcomes.get(thread_id, set())
    if recorded - RETRYABLE_OUTCOMES:
        return REVIEWED
    if recorded:
        return FAILED
    if not snapshot.values:
        return ABSENT
    if snapshot.next or snapshot.values.get("_error"):
        return FAILED
    return REVIEWED


async def prior_attempts(graph, tenant: str, day: str) -> tuple[str, str | None, int]:
    """(status, its thread id, the attempt number a new run would take).

    Attempts are contiguous, so the scan stops at the first absent one. A
    pending or reviewed attempt ends it: the day needs nothing new.
    """
    ids = [thread_id_for(tenant, day, n) for n in range(1, MAX_ATTEMPTS + 1)]
    outcomes = _audit_outcomes(set(ids))
    last_failed = None
    for attempt, tid in enumerate(ids, start=1):
        status = await _attempt_status(graph, tid, outcomes)
        if status == ABSENT:
            return ABSENT if last_failed is None else FAILED, last_failed, attempt
        if status in (PENDING, REVIEWED):
            return status, tid, attempt
        last_failed = tid
    return FAILED, last_failed, MAX_ATTEMPTS + 1


# ── one tenant ───────────────────────────────────────────────────────────────
def _settle(tenant: str, thread_id: str, state: dict) -> TenantResult:
    """Read where the run stopped; tell the Notifier when it stopped at the gate.

    The notice is built by app/approval_notice.py (ids and an action summary,
    never the report text) and never raises into the job: the pause is the
    durable fact.
    """
    interrupts = state.get("__interrupt__") or ()
    if interrupts:
        notify_awaiting(tenant, thread_id, interrupts[0].value,
                        requested_by=REQUESTED_BY, via="api")
        return TenantResult(tenant, "awaiting_approval", thread_id,
                            "paused for a human: answer with POST /v1/approve")
    if state.get("_error"):
        err = state["_error"]
        return TenantResult(tenant, "escalated_on_error", thread_id,
                            f"failed at {err.get('node')} ({err.get('family')}): "
                            f"{err.get('error')}")
    decision = getattr(state.get("review"), "decision", None)
    return TenantResult(tenant, "ended", thread_id,
                        f"route={state.get('route')}" + (f", gate={decision}" if decision else ""))


async def review_tenant(graph, tenant: str, day: str) -> TenantResult:
    """Run (tenant, day) unless it is already pending or reviewed. See the module docstring.

    The idempotency check and the start share one hold of the run lock (T29);
    the lock is released before the Notifier is called.
    """
    with run_lock(f"daily log review {tenant} {day}"):
        status, prior_id, attempt = await prior_attempts(graph, tenant, day)
        if status == PENDING:
            return TenantResult(tenant, "already_pending", prior_id,
                                "already waiting at the approval gate; nothing new started")
        if status == REVIEWED:
            return TenantResult(tenant, "already_reviewed", prior_id,
                                "this day was already reviewed; nothing new started")
        if attempt > MAX_ATTEMPTS:
            return TenantResult(tenant, "gave_up", prior_id,
                                f"{MAX_ATTEMPTS} attempts failed; read their audit records")
        thread_id = thread_id_for(tenant, day, attempt)
        with activity.correlation(thread_id):
            state = await graph.ainvoke(
                {"tenant": tenant, "surface": SURFACE, "target": day,
                 "thread_id": thread_id, "requested_by": REQUESTED_BY},
                config={"configurable": {"thread_id": thread_id}})
    return _settle(tenant, thread_id, state)


# ── which tenants, and may they run ──────────────────────────────────────────
def selected_tenants(only: str | None) -> list[str]:
    """`only`, or every tenant whose policy enables log_review (`_default` etc. excluded)."""
    store = config.get_tenant_store()
    if only is not None:
        return [only]
    return [t for t in store.tenants()
            if SURFACE in (store.policy(t, SURFACE).get("enabled_surfaces") or [])]


def shared_bucket_refusals(tenants: list[str]) -> dict[str, str]:
    """Tenants that would all fall back to the one CRA_LOG_BUCKET -> why each is refused.

    The env var is a single value for the whole deployment. One tenant relying
    on it is a single-tenant deployment; two relying on it would review the
    SAME logs under two tenants' policies -- one tenant's log lines in another's
    report. Each must declare `codebase.logs.bucket` instead. A policy whose
    logs block is malformed is left to the run, which refuses it by name.
    """
    if not os.getenv("CRA_LOG_BUCKET", "").strip() or len(tenants) < 2:
        return {}
    store = config.get_tenant_store()
    fallback = []
    for tenant in tenants:
        try:
            if declared_bucket(store.policy(tenant, SURFACE).get("codebase")) is None:
                fallback.append(tenant)
        except ConfigError:
            continue
    if len(fallback) < 2:
        return {}
    why = (f"CRA_LOG_BUCKET would be shared by {', '.join(fallback)}: declare "
           f"codebase.logs.bucket in each tenant's policy")
    return dict.fromkeys(fallback, why)


def usage_problem(day: str, tenant: str | None, injected_checkpointer: bool) -> str | None:
    """Why this invocation cannot start (exit 2), or None."""
    try:
        parsed = dt.date.fromisoformat(day) if _DATE.match(day) else None
    except ValueError:
        parsed = None
    if parsed is None:
        return f"--date must be a real date YYYY-MM-DD, got {day!r}"
    if parsed >= dt.datetime.now(dt.UTC).date():
        return (f"--date {day} is not a finished UTC day; a partial day would be recorded "
                f"as that day's review")
    if SURFACE not in config.enabled_surfaces():
        return f"this deployment does not serve {SURFACE} (SURFACES={config.enabled_surfaces()})"
    if tenant is not None and tenant not in config.get_tenant_store().tenants():
        return f"unknown tenant {tenant!r}; known: {config.get_tenant_store().tenants()}"
    if not injected_checkpointer and not os.getenv("DATABASE_URL"):
        return ("DATABASE_URL is not set: a run paused for approval must outlive this "
                "process, and an in-memory checkpointer would lose it on exit (invariant 11)")
    return None


@asynccontextmanager
async def _saver(injected):
    """The injected checkpointer (tests), else `open_checkpointer()`'s, closed on exit."""
    if injected is not None:
        yield injected
        return
    async with open_checkpointer() as saver:
        yield saver


async def review_all(day: str, tenants: list[str], checkpointer=None) -> list[TenantResult]:
    """Every tenant in turn, on one graph and one checkpointer.

    A tenant refused by its own policy (quota, surface not enabled, a bad
    policy -- raised by resolve_tenant) is reported and the next one runs.
    RunLockBusy is NOT caught: a busy machine stops the job (exit 75), and the
    rerun resumes by the idempotency rule.
    """
    refusals = shared_bucket_refusals(tenants)
    results = []
    async with _saver(checkpointer) as saver:
        graph = build_graph(checkpointer=saver)
        for tenant in tenants:
            if tenant in refusals:
                results.append(TenantResult(tenant, "refused", None, refusals[tenant]))
                continue
            try:
                results.append(await review_tenant(graph, tenant, day))
            except (PermissionError, ConfigError) as e:
                results.append(TenantResult(tenant, "refused", None, f"{type(e).__name__}: {e}"))
    return results


def _print_report(day: str, results: list[TenantResult]) -> None:
    """One line per tenant: status, thread, and what a human should do about it."""
    print(f"daily log review for {day}: {len(results)} tenant(s)")
    for r in results:
        print(f"  {r.tenant:<16} {r.status:<19} {r.thread_id or '-'}  {r.detail}")


def run(day: str | None = None, tenant: str | None = None, *, checkpointer=None) -> int:
    """Review `day` (default yesterday, UTC) for `tenant` or every enabled tenant.

    Returns the exit code (module docstring). `checkpointer` is for tests; in
    production the job opens the configured one and refuses to run without
    DATABASE_URL.
    """
    day = day or default_day()
    problem = usage_problem(day, tenant, checkpointer is not None)
    if problem:
        print(f"not started -- {problem}", file=sys.stderr)
        return EXIT_USAGE
    tenants = selected_tenants(tenant)
    if not tenants:
        print(f"no tenant enables {SURFACE}; nothing to review for {day}")
        return EXIT_OK
    with activity.ActivityLogger("job", "daily_log_review",
                                 metadata={"date": day, "tenants": tenants}) as alog:
        results = asyncio.run(review_all(day, tenants, checkpointer))
        alog.add_metadata("results", {r.tenant: r.status for r in results})
    _print_report(day, results)
    return EXIT_FAILED if any(r.status in FAILED_STATUSES for r in results) else EXIT_OK


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; see the module docstring for behaviour and exit codes."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--date", default=None,
                    help="a finished UTC day, YYYY-MM-DD (default: yesterday, UTC)")
    ap.add_argument("--tenant", default=None,
                    help="one tenant (default: every tenant whose policy enables log_review)")
    args = ap.parse_args(argv)
    activity.capture_library_logs()
    return run_cli(run, args.date, args.tenant)


if __name__ == "__main__":
    raise SystemExit(main())
