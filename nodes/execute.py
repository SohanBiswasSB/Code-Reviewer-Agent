"""The ONLY node allowed to write. Refuses without approval — checked IN THE NODE.

Writes now go through the active Surface's `ActionSink` rather than a hardcoded
GitHub client (T5), so the destination is a config choice and this node knows
nothing about any provider.

What did NOT change is the guard. Routing decides whether this node is reached;
the check below re-establishes the precondition regardless of how it was reached.
That redundancy is the point — a future refactor adding a shortcut edge straight
here still cannot bypass approval.

## Each approved action is posted once (G7, 2026-12-10)

Re-running a review of the same PR, or the daily job twice, used to post again.
Now, AFTER the guard and BEFORE the sink, the action's idempotency key --
(tenant, surface, target, sha256 of the exact action) -- is checked against the
ledger in `tools/idempotency.py`:

  * already posted -> nothing is sent; the earlier result comes back marked
    `duplicate_of`, and `_idempotency.status = "duplicate"` makes the audit
    record's outcome `duplicate`.
  * never posted -> `pending` is recorded durably, the sink posts, then `posted`
    (or `released` if the sink raised).
  * `pending` from an attempt that never finished -> `ActionInDoubt`, raised
    loudly. Never a second post on a guess.

The ORDER is load-bearing. Guard first, always: a ledger hit returned before the
guard would hand back a "result" for a run nobody approved. And the ledger
never changes WHAT is posted -- the action still goes to the sink verbatim
(invariant 4); the ledger only decides WHETHER. `tools/idempotency.py` explains
each crash window and why every one of them errs toward "a human is told",
never toward a double post.

A failure here RAISES (it is after the gate; app/graph.py gives execute no
failure edge): a failure after a human approved must be loud.
"""
from __future__ import annotations

import sys

import config
from nodes._surface import active_surface
from tools import idempotency


def execute(state: dict, sink=None, ledger=None) -> dict:
    """Post the approved action verbatim through the surface's sink, at most once.

    Reads `approved`, `proposed_action`, `target`, `github_token` and run
    metadata; writes `result` and `_idempotency`. Raises PermissionError unless
    `approved is True` (invariant 3), ValueError with no active surface, and
    `ActionInDoubt` for an action an unfinished attempt may have posted. `sink`
    and `ledger` are injectable for tests; otherwise resolved from the surface
    and CRA_DATA_DIR.
    """
    # `is not True` is exact on purpose: a truthy string, a 1, or a populated
    # dict is NOT an approval. Only a human's explicit True is.
    if state.get("approved") is not True:
        raise PermissionError("execute() refused: state['approved'] is not True")

    action = state["proposed_action"]     # posted VERBATIM, never recomputed
    target = state["target"]

    # G7: AFTER the guard, BEFORE the sink.
    key = idempotency.key_for(state, action)
    if ledger is None:
        ledger = idempotency.default_ledger()
    prior = ledger.check(key)             # raises ActionInDoubt for a pending key
    if prior is not None:
        return _duplicate(key, prior)

    if sink is None:
        surface = active_surface(state)
        if surface is None:
            raise ValueError("execute: no active surface, so no sink to write through")
        sink = config.get_sink(config.sink_name_for(surface))

    # identity = the approver's own token, so GitHub's permission model does the
    # real enforcement, and "the approver posted this" is verifiable from its
    # audit log rather than only from our UI.
    return _post_once(ledger, key, state.get("_run_id"),
                      lambda: sink.emit(action, target=target,
                                        identity=state.get("github_token"),
                                        context=_context(state)))


def _context(state: dict) -> dict:
    """Run METADATA for the sink, never content.

    The action itself is posted verbatim and is not touched here; `context` only
    tells a per-tenant sink (the daily report) which tenant and run it belongs
    to. Folding any of this into `action` would mean mutating the payload a
    human approved -- and would change its idempotency key on every run.
    """
    diag = state.get("diagnosis")
    return {
        "tenant": state.get("tenant"),
        "surface": state.get("surface") or state.get("_surface_name"),
        "run_id": state.get("_run_id"),
        "policy_version": state.get("_policy_version"),
        "prompt_version": state.get("_prompt_version"),
        "severity": getattr(diag, "severity", None),
        "citations": [c.model_dump() for c in getattr(diag, "citations", [])],
    }


def _post_once(ledger, key: idempotency.ActionKey, run_id: str | None, emit) -> dict:
    """pending -> post -> posted (or released), in that order; see tools/idempotency.py.

    `begin` raises if the intent cannot be recorded, before anything is sent.
    If the sink raises, the key is released while its exception propagates
    unchanged (the try/finally done-flag pattern: nothing is caught) -- unless
    the sink raised ActionInDoubt, which leaves it pending. If the
    post succeeded but `posted` could not be written, the result is still
    returned -- it happened -- and `_idempotency` says the record is missing,
    so the audit record does too.
    """
    ledger.begin(key, run_id)
    posted, result = False, None
    try:
        result = emit()
        posted = True
    finally:
        if not posted:
            exc = sys.exception()
            # A sink that cannot say whether its post landed raises ActionInDoubt
            # (github_client.PostInDoubt: a timeout or 5xx after the request was
            # sent). Releasing the key then would let the next run post a second
            # copy, so it stays PENDING and the next attempt refuses until a
            # human checks the target -- the G7 in-doubt case.
            if not isinstance(exc, idempotency.ActionInDoubt):
                ledger.release(key, run_id, f"the sink raised {type(exc).__name__}"
                               if exc is not None else "the post did not complete")
    error = ledger.complete(key, run_id, result)
    info = {"key": key.digest, "status": "posted", "recorded": error is None}
    if error is not None:
        info["error"] = (f"posted, but the idempotency record failed ({error}); the key "
                         f"stays pending, so a re-run will refuse rather than post twice")
    return {"result": result, "_idempotency": info}


def _duplicate(key: idempotency.ActionKey, prior: dict) -> dict:
    """The earlier post's result, marked as a duplicate; nothing is sent."""
    result = prior.get("result")
    result = dict(result) if isinstance(result, dict) else {"previous": result}
    result["duplicate_of"] = {"run_id": prior.get("run_id"), "posted_at": prior.get("at")}
    return {"result": result,
            "_idempotency": {"key": key.digest, "status": "duplicate",
                             "first_run_id": prior.get("run_id"),
                             "first_posted_at": prior.get("at")}}
