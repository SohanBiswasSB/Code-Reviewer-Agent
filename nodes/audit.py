"""Terminal node: write the run record, then END.

In the graph rather than in `app/main.py`, for the reason `resolve_tenant` and
`execute` give for their own checks: a record that only exists when the run came
through HTTP is missing for the scheduled job and for every future caller. Put it
where the work happens.

The outcome is DERIVED from state rather than passed per edge, so a future edge
into this node cannot mislabel what happened.
"""
from __future__ import annotations

from nodes._audit import write


def _outcome(state: dict) -> str:
    """Which terminal this run reached, read from what earlier nodes wrote.

    In order:

      * `escalated_on_error` -- a node before the gate failed and the failure
        edge (G9, app/graph.py) sent the run here with `_error` set. Checked
        FIRST and named apart from `escalated` on purpose: the monitor and
        `tools.calibrate` read outcomes, and a model-server outage recorded as
        an ordinary escalation would read as "the gate judged this change and
        said no" -- a crash laundered into a verdict. Nothing can have executed
        on this path: the edge goes straight here, never through the gate.
      * `duplicate` -- execute found this exact approved action already posted
        to this target (G7) and returned the earlier result without posting.
      * `executed` if a sink returned a result, `escalated` if the gate said so,
        `human_review` if classify routed there, else `ended`.

    A run that executed is never labelled by an earlier step.
    """
    if state.get("_error"):
        return "escalated_on_error"
    if state.get("result") is not None:
        dup = (state.get("_idempotency") or {}).get("status") == "duplicate"
        return "duplicate" if dup else "executed"
    review = state.get("review")
    if review is not None and getattr(review, "decision", None) == "escalate_to_human":
        return "escalated"
    if state.get("route") == "human_review":
        return "human_review"
    return "ended"


def audit(state: dict, sink=None) -> dict:
    """Write the run record for a normal terminal edge (invariant 9, G6).

    Reads the whole state; writes only `_audit` (whether the record persisted,
    and its run id). A failed write is reported there, not raised -- see
    `nodes._audit.write`. `sink` is injectable for tests.
    """
    return write(state, _outcome(state), sink=sink)
