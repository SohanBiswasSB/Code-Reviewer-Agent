"""What a human is told when a run pauses at the approval gate (G13), from API or CLI.

One builder for both entry points, so the API's notification and the CLI's carry
the same fields and the same omissions. The payload names the run (tenant,
thread, surface, target, policy version), who started it, who may approve it,
and a SUMMARY of the proposed action -- its type, label and length. Never the
comment itself: it is model output over evidence, and a notification channel
(a chat room, a pager) is a far wider audience than the audit store. Never a
token. The approver reads the action where they answer it.

Sending never raises into the caller: the run is already paused, which is the
durable fact, and losing the thread id to a broken notifier would be worse
than a missed message. Config failures (an unknown CRA_NOTIFIER, an unreadable
key store) are logged at ERROR by name; the adapters handle their own I/O.
"""
from __future__ import annotations

import config
from app import activity
from app.api_keys import approvers_for
from errors import CONFIG_ERRORS


def action_summary(action: dict | None) -> dict:
    """The proposed action without its text: type, label, comment length."""
    action = action or {}
    return {"type": action.get("type"), "label": action.get("label"),
            "comment_chars": len(action.get("comment") or "")}


def build_notice(tenant: str, thread_id: str, pause: dict, *, requested_by: str | None = None,
                 via: str = "api") -> dict:
    """The notifier payload for a run paused with interrupt payload `pause`.

    `via` is where the gate is answered: `api` (POST /v1/approve, by a caller
    whose key may approve this tenant) or `cli` (the terminal that started it).
    """
    if via == "cli":
        approvers = ["the terminal that started the run"]
    else:
        try:
            approvers = approvers_for(tenant)
        except CONFIG_ERRORS as e:
            activity.log_event("approval", "approval.approvers_unknown",
                               severity=activity.WARNING, tenant=tenant,
                               message=f"{type(e).__name__}: approvers could not be listed")
            approvers = []
    return {"thread_id": thread_id, "surface": pause.get("surface"),
            "target": pause.get("target"), "policy_version": pause.get("policy_version"),
            "requested_by": requested_by, "approvers": approvers, "approve_via": via,
            "action": action_summary(pause.get("proposed_action"))}


def notify_awaiting(tenant: str, thread_id: str, pause: dict, *,
                    requested_by: str | None = None, via: str = "api") -> None:
    """Build the notice and hand it to the configured Notifier; never raise for config."""
    notice = build_notice(tenant, thread_id, pause, requested_by=requested_by, via=via)
    try:
        notifier = config.get_notifier()
    except CONFIG_ERRORS as e:
        activity.log_event("approval", "notify.unconfigured", severity=activity.ERROR,
                           tenant=tenant, exception=e, failure_source="config",
                           message="no approval notification sent: CRA_NOTIFIER is invalid")
        return
    notifier.notify(tenant, notice)
