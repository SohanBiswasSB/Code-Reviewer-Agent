"""Build the LangGraph StateGraph. Imports langgraph and every node at module level
(the project rule); the gate suite imports nodes directly and never loads this.

    request {tenant, surface, target}
      -> resolve_tenant     (tenant policy + surface pinned into state, ONCE)
      -> fetch_evidence -> normalize_evidence -> prepush_checks -> classify  (no LLM)
           deterministic     -> await_approval -> execute -> audit -> END
           human_review      -> audit -> END                 (no LLM touches it)
           ai_investigation  -> generate_diagnosis            (RAG-grounded)
                             -> independent_review            (SEPARATE llm; explains only)
                                  approve           -> await_approval -> execute -> audit -> END
                                  escalate_to_human -> audit -> END

Every terminal path passes through `audit`, which writes one immutable run record
(G6). A DENIAL is the exception and is recorded by `await_approval` itself -- see
the note on that edge below, and docs/DATA_STORAGE.md. A CRASH is the other:
`_traced` records the run as `failed` or `interrupted` as the exception
propagates (G9).

## Failure edges: escalate, never approve (G9, 2026-12-10)

A node BEFORE the approval gate that fails with an error the service raised on
purpose -- the model server down after its retries (or its breaker open), the
change or log window unreadable, a config/index problem -- no longer kills the
run. `_traced` captures it as `_error` ({node, family, guarded message}) and the
node's outgoing edge sends the run to `audit`, which records it as
`escalated_on_error`: a human now owns the change, and the record says why. One
record, on the normal terminal path (invariant 9).

The edge can only ever lead to `audit`. It cannot reach `await_approval` or
`execute`, so an error can only escalate -- it can never approve or post
(invariant 12, fail in the safe direction). Which errors take it, and which still
raise, is `ESCALATE_ERRORS` / `ESCALATE_NODES` below, with the reasons.

## One approval gate, not two (T4)

This used to compile with `interrupt_before=["execute"]` *and* route through
`await_approval`. Two mechanisms for one gate is worse than either alone: it was
ambiguous which actually held, and a change to one could silently leave the other
as the only protection.

`await_approval` now owns it, by calling `interrupt()` itself. That is the right
half to keep, because the payload matters: `interrupt(payload)` hands the human
the exact proposed action and the judge's reasoning, whereas `interrupt_before`
suspends with no explanation of what is about to happen. A gate the approver
cannot see the contents of is a rubber stamp.

`execute`'s in-node `PermissionError` is unchanged and is NOT the second
mechanism being removed — it is defence in depth at a different layer. Graph
routing decides *whether* execute is reached; the guard inside it re-checks the
precondition regardless of how it was reached.

## The checkpointer is required, not optional

`interrupt()` suspends by persisting state. With no checkpointer there is nowhere
to persist to, so the pause cannot survive anything. `build_graph` therefore
refuses rather than silently compiling a graph whose approval gate evaporates on
restart.
"""
from __future__ import annotations

import sys
import time

from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph

import config
from app import activity, live
from app.state import TriageState
from errors import WRITE_ERRORS, ConfigError, EvidenceError, ProviderError, StorageError
from nodes import _audit
from nodes.audit import audit
from nodes.await_approval import await_approval
from nodes.classify import classify
from nodes.execute import execute
from nodes.fetch_evidence import fetch_evidence
from nodes.generate_diagnosis import generate_diagnosis
from nodes.independent_review import independent_review
from nodes.normalize_evidence import normalize_evidence
from nodes.prepush_checks import prepush_checks
from nodes.resolve_tenant import resolve_tenant

# ── G9: which failures take the failure edge, and where ──────────────────────
# Only errors an adapter or node raised ON PURPOSE, already classified with a
# message written for a human (errors.py): the model server failed after its
# retries or its breaker is open (ProviderError), the change or log window could
# not be read (EvidenceError), configuration that cannot work for this run -- a
# missing index namespace, a refused API key (ConfigError, ProviderAuthError
# included), a corrupt or mismatched index (StorageError). For each, a human
# reviewing the change is the right fallback, and the reason travels with it.
#
# Everything else still RAISES, deliberately:
#   * a bug -- TypeError, AttributeError, KeyError, a bare ValueError. Routing it
#     to a quiet escalation would launder a defect into "a human will look", and
#     every run would escalate while the suite stayed green (the T5 shape). It
#     propagates with its traceback, and `_traced` writes its `failed` record.
#   * an unclassified builtin from a library (a raw ConnectionError, OSError):
#     classifying it is the adapter's job (with_retry does it for the model
#     server). Catching the builtin here would catch bugs that share its type.
#   * KeyboardInterrupt / SystemExit: an operator stopping the process.
#   * PermissionError (incl. QuotaExceeded): a refusal with its own answer at the
#     boundary (HTTP 403/429), and execute's denial mechanism.
ESCALATE_ERRORS: tuple[type[Exception], ...] = (ProviderError, EvidenceError, ConfigError,
                                                StorageError)

# The nodes whose failure edge exists: everything between resolving the tenant
# and the gate. NOT `resolve_tenant` -- an invalid policy fails fast and loud at
# run start (G11), the surface/quota refusals are the API's 403/429, and with no
# pinned policy there is nothing a human could be handed. NOT `await_approval`
# (the gate itself; its interrupt is not an error), and NOT `execute` or `audit`:
# a failure there comes after a human approved, so it must be loud, never folded
# into an escalation that reads as "nothing happened".
ESCALATE_NODES = frozenset({"fetch_evidence", "normalize_evidence", "prepush_checks",
                            "classify", "generate_diagnosis", "independent_review"})

# The path-map key every failure edge uses. Never a route or a decision name.
FAILED = "failed"


def _traced(name, fn, tracer):
    """Wrap a node in a span (T23), and give it its failure edge (G9).

    Wrapping HERE rather than inside each node is deliberate: it is one insertion
    point, no node learns about tracing, and a node added later is covered without
    anyone remembering to instrument it. `nodes/` stays free of observability
    concerns the same way it is free of provider concerns.

    The run's identity comes off state, so every span joins to the audit record
    on `run_id`. The same wrapper writes the node's live status (app/live.py) and
    its activity-log span. On an exception:

      * an `ESCALATE_ERRORS` error in an `ESCALATE_NODES` node is CAUGHT and
        returned as `_error`; the node's edge then routes the run to `audit`
        (`_escalate`). The span still ends as an error, so the step shows red.
      * anything else records the run's failure audit record (G9) while it
        propagates unchanged (`_record_raise`).

    `except routable` with an empty tuple catches nothing, which is how a node
    outside ESCALATE_NODES keeps raising every error.
    """
    routable = ESCALATE_ERRORS if name in ESCALATE_NODES else ()

    def wrapped(state, *args, **kwargs):
        """Run the node inside its span; an interrupt() pause is `waiting`, not an error."""
        # Live status (app/live.py) is the START half the trace lacks: a span row
        # is written when a node ENDS, so a 3-minute diagnosis was invisible
        # until it was over. Same single insertion point, same reason.
        _live(state, name, "running")
        started = time.perf_counter()
        alog = activity.ActivityLogger(
            "node", name, tenant=state.get("tenant"), run_id=state.get("_run_id"),
            correlation_id=state.get("thread_id") or activity.current_correlation()).start()
        settled = False
        try:
            with tracer.span(f"node.{name}",
                             run_id=state.get("_run_id"),
                             tenant=state.get("tenant"),
                             surface=state.get("surface") or state.get("_surface_name"),
                             target=state.get("target"),
                             route=state.get("route")):
                out = fn(state, *args, **kwargs)
            settled = True
        except routable as exc:
            # A NAMED family only (errors.py), never a broad catch: the error is
            # handled by routing, not swallowed -- it is in the returned state,
            # the activity log and, at `audit`, the run record.
            settled = True
            return _escalate(state, name, alog, started, exc)
        finally:
            # For everything not routed, nothing is caught, so nothing can be
            # swallowed: inside `finally`, sys.exception() is the exception in
            # flight, and it propagates unchanged afterwards. `settled` guards the
            # success and routed paths, where sys.exception() would instead
            # report whatever exception a CALLER happens to be handling.
            if not settled:
                _record_raise(state, name, alog, started, sys.exception())
        ms = (time.perf_counter() - started) * 1000
        detail = live.summarize(out)
        _live(state, name, "ok", duration_ms=ms, detail=detail)
        for key in ("route", "decision", "severity", "findings", "files"):
            if key in detail:
                alog.add_metadata(key, detail[key])
        alog.complete()
        return out
    wrapped.__name__ = name
    return wrapped


def _escalate(state: dict, name: str, alog: activity.ActivityLogger, started: float,
              exc: Exception) -> dict:
    """Take the failure edge: mark the stage failed and return `_error` (G9).

    No audit record is written here -- the edge leads to `audit`, which writes
    the run's ONE record as `escalated_on_error` (invariant 9). The message is
    guarded (`_audit.error_entry`) before it reaches state, because state is
    checkpointed and the exception may quote evidence.
    """
    ms = (time.perf_counter() - started) * 1000
    family = _failure_source(exc)
    _live(state, name, "error", duration_ms=ms, error=f"{type(exc).__name__}: {exc}")
    alog.record_error(exc, failure_source=family)
    alog.add_metadata("escalated_on_error", True)
    alog.complete()
    return {"_error": _audit.error_entry(state, name, exc, family)}


def _record_raise(state: dict, name: str, alog: activity.ActivityLogger, started: float,
                  exc: BaseException | None) -> None:
    """Record a node that raised `exc`: live status, activity span, failure record.

    Called from `_traced`'s `finally` with the exception in flight; it never
    raises `exc` itself -- the caller's `finally` lets it propagate unchanged.
    Three outcomes, by what was raised:

      * GraphBubbleUp -- interrupt() suspends by raising: the approval gate, not
        a failure. The node is `waiting` and NO failure record is written.
      * KeyboardInterrupt -- the run is recorded as `interrupted` (Ctrl-C).
      * any other Exception -- recorded as `failed`, with its traceback in the
        activity log. These are the errors that deliberately do NOT take the
        failure edge (see ESCALATE_ERRORS), so this record is how such a
        crashed run stays explainable.

    Anything else outside Exception (SystemExit, a cancelled task) is not
    recorded, exactly as before this was a `finally`.
    """
    ms = (time.perf_counter() - started) * 1000
    if isinstance(exc, GraphBubbleUp):
        _live(state, name, "waiting", duration_ms=ms)
        alog.complete("waiting")
    elif isinstance(exc, KeyboardInterrupt):
        _live(state, name, "error", duration_ms=ms, error="interrupted (Ctrl-C)")
        alog.record_error(exc, "interrupted (Ctrl-C)")
        alog.complete()
        _record_failure(state, name, exc, "interrupted")
    elif isinstance(exc, Exception):
        _live(state, name, "error", duration_ms=ms, error=f"{type(exc).__name__}: {exc}")
        alog.record_error(exc, failure_source=_failure_source(exc))
        alog.complete()
        _record_failure(state, name, exc, "failed")


def _record_failure(state: dict, name: str, exc: BaseException, outcome: str) -> None:
    """Write the crashed run's audit record (G9).

    Skipped when the run ALREADY has its terminal record: a denial is recorded
    by await_approval and then stopped by execute's PermissionError on purpose
    (invariant 9's note), and that raise is the mechanism, not a crash. Also
    skipped when the AUDIT node is what failed -- writing again from there would
    fail the same way.
    """
    if name == "audit" or (state.get("_audit") or {}).get("written"):
        return
    error = _audit.error_entry(state, name, exc, _failure_source(exc))
    _audit.write_failure(state, error, outcome)


def _failure_source(exc: BaseException) -> str:
    """Which side failed, by the error family -- the Masterclass categories."""
    if isinstance(exc, ProviderError | ConnectionError | TimeoutError):
        return "external"
    if isinstance(exc, StorageError | OSError):
        return "storage"
    if isinstance(exc, ConfigError | EvidenceError | LookupError):
        return "config"
    return "internal"


def _live(state, name, status, **kw):
    """Live status, which must never be the reason a run fails. See app/live.py."""
    try:
        live.stage(state, name, status, **kw)
    except WRITE_ERRORS:
        # Disk or serialisation: costs the progress view, never the run. Any
        # other error is a bug in app/live.py and propagates.
        pass


def _unless_failed(then):
    """An edge function: FAILED when a node captured `_error`, else `then`.

    `then` is the next node's name, or a function of state (a route or a
    decision). The `_error` check comes FIRST, so a failed `independent_review`
    is never asked for the `review.decision` it did not produce -- and so no
    path from an error can reach `await_approval` (invariant 12).
    """
    def route(state: dict) -> str:
        """FAILED if this run captured an error, else where it was going."""
        if state.get("_error"):
            return FAILED
        return then(state) if callable(then) else then
    return route


# The stages a run passes through, by route -- and, for an AI run, by decision.
# The monitor draws its step list from THIS, served in /api/status; it used to
# keep two hand-copied plans in its JavaScript, which is the kind of copy that is
# right until the graph changes. tests/test_monitor.py walks the compiled graph
# and fails if a plan here stops matching its edges.
STAGE_PLAN = {
    "base": ["resolve_tenant", "fetch_evidence", "normalize_evidence", "prepush_checks",
             "classify"],
    "deterministic": ["await_approval", "execute", "audit"],
    "human_review": ["audit"],
    "ai_investigation": ["generate_diagnosis", "independent_review", "await_approval",
                         "execute", "audit"],
    "ai_investigation:escalate_to_human": ["generate_diagnosis", "independent_review",
                                           "audit"],
}


def build_graph(checkpointer=None, tracer=None):
    """Compile the agent graph.

    `checkpointer` is mandatory: see the module docstring. Pass MemorySaver() for
    a single-process test, AsyncPostgresSaver in production — never SQLite or a
    file on ephemeral disk, which would lose every pending approval on a restart.
    """
    if checkpointer is None:
        raise ValueError(
            "build_graph requires a checkpointer: interrupt() suspends by "
            "persisting state, so without one the approval gate cannot survive "
            "a restart. Use MemorySaver() for tests, AsyncPostgresSaver in prod."
        )

    # The tracer, unlike the checkpointer, is OPTIONAL by design: losing a span
    # costs a debugging aid, losing a checkpoint costs a pending approval.
    if tracer is None:
        tracer = config.get_tracer()

    g = StateGraph(TriageState)
    for name, fn in [
        ("resolve_tenant", resolve_tenant),
        ("fetch_evidence", fetch_evidence),
        ("normalize_evidence", normalize_evidence),
        ("prepush_checks", prepush_checks),
        ("classify", classify),
        ("generate_diagnosis", generate_diagnosis),
        ("independent_review", independent_review),
        ("await_approval", await_approval),
        ("execute", execute),
        ("audit", audit),
    ]:
        g.add_node(name, _traced(name, fn, tracer))

    g.add_edge(START, "resolve_tenant")
    g.add_edge("resolve_tenant", "fetch_evidence")
    # G9: every node in ESCALATE_NODES has a second way out, to `audit`, taken
    # only when `_traced` captured an error. No failure edge leads anywhere else.
    for src, dst in (("fetch_evidence", "normalize_evidence"),
                     ("normalize_evidence", "prepush_checks"),
                     ("prepush_checks", "classify"),
                     ("generate_diagnosis", "independent_review")):
        g.add_conditional_edges(src, _unless_failed(dst), {dst: dst, FAILED: "audit"})
    # Every terminal path goes through `audit` (G6). human_review and
    # escalate_to_human are OUTCOMES, not absences of one -- a run that routed
    # straight to a human is exactly as worth recording as one that posted.
    g.add_conditional_edges("classify", _unless_failed(lambda s: s["route"]), {
        "deterministic": "await_approval",
        "ai_investigation": "generate_diagnosis",
        "human_review": "audit",
        FAILED: "audit",
    })
    g.add_conditional_edges("independent_review",
                            _unless_failed(lambda s: s["review"].decision),
                            {"approve": "await_approval", "escalate_to_human": "audit",
                             FAILED: "audit"})
    # await_approval suspends via interrupt(); the resume continues into execute
    # only when the human approved, because await_approval writes `approved`.
    #
    # A DENIAL never reaches `audit`: it resumes into execute, which raises. That
    # is deliberate and load-bearing -- the guard, not the routing, is what
    # refuses -- so await_approval records the denial itself. docs/DATA_STORAGE.md.
    g.add_edge("await_approval", "execute")
    g.add_edge("execute", "audit")
    g.add_edge("audit", END)
    return g.compile(checkpointer=checkpointer)
