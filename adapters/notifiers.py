"""Tell a human a run is waiting at the approval gate (G13). `CRA_NOTIFIER` picks one.

    CRA_NOTIFIER=log      (default) an `approval.requested` event in the activity
                          log, which the monitor's Activity log panel shows
    CRA_NOTIFIER=webhook  POST the same payload as JSON to CRA_NOTIFY_WEBHOOK_URL
                          (Slack/Teams incoming webhook, a chat bridge, a pager)

Before this, a run that paused at the gate told nobody: the API returned a
thread id to whoever called it, and an approval waited until someone thought to
poll `/v1/runs/{id}`. A suspended thread never expires (invariant 10), so a gate
nobody hears about is a review that silently never happens.

**A notification never fails the run.** It is sent after the run has already
paused, and the pause is the durable fact; a refused webhook must not turn a
paused run into an error that loses its thread id. Every failure of the
expected family (`NOTIFY_ERRORS`) is logged at ERROR and swallowed by NAME --
anything else is a bug and propagates, as everywhere in this repo.

**The payload is built by `app/approval_notice.py`, not here**, and carries ids,
names and a summary of the proposed action -- never evidence text, never the
comment itself (model output over evidence), never a token. The webhook URL is
itself a secret for most chat services (the path IS the credential), so only its
host is ever logged.
"""
from __future__ import annotations

import http.client
import json
import os
import urllib.error
import urllib.parse
import urllib.request

from app.activity import ERROR, INFO, log_event
from ports.interfaces import Notifier
from registry import adapter

DEFAULT_TIMEOUT_S = 5.0
# What a POST can fail with: the network and HTTP errors (URLError and
# HTTPError are OSErrors), a malformed response (HTTPException), and a URL or
# timeout setting that will not parse (ValueError).
NOTIFY_ERRORS: tuple[type[BaseException], ...] = (OSError, http.client.HTTPException,
                                                   ValueError)


def _event_metadata(payload: dict) -> dict:
    """The payload's fields for the activity log: ids, names and the action summary."""
    keys = ("thread_id", "run_id", "surface", "target", "requested_by", "approvers",
            "approve_via", "action")
    return {k: payload.get(k) for k in keys if k in payload}


@adapter("notifier", "log")
class LogNotifier(Notifier):
    """Record the request in the activity log; the monitor shows it. The default.

    A real channel, not a no-op: the activity log is what the monitor reads, so a
    person watching it sees "approval requested" with the thread id to answer.
    """

    def notify(self, tenant: str, payload: dict) -> None:
        """Write one `approval.requested` event for `tenant`."""
        log_event("approval", "approval.requested", tenant=tenant,
                  correlation_id=payload.get("thread_id"),
                  message=f"run {payload.get('thread_id')} awaits approval "
                          f"(may approve: {', '.join(payload.get('approvers') or []) or '-'})",
                  metadata=_event_metadata(payload))


def _webhook_url() -> str:
    """CRA_NOTIFY_WEBHOOK_URL, refused unless http(s).

    urllib also opens `file://` and `ftp://`; a notifier that could be pointed
    at a local file is a read primitive nobody asked for.
    """
    url = os.getenv("CRA_NOTIFY_WEBHOOK_URL", "").strip()
    if not url:
        raise ValueError("CRA_NOTIFY_WEBHOOK_URL is not set")
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        raise ValueError("CRA_NOTIFY_WEBHOOK_URL must be an http(s) URL")
    return url


def _host(url: str) -> str | None:
    """Only the host of a webhook URL: its path is often the credential."""
    return urllib.parse.urlsplit(url).hostname


@adapter("notifier", "webhook")
class WebhookNotifier(Notifier):
    """POST the payload as JSON to CRA_NOTIFY_WEBHOOK_URL (stdlib only, with a timeout).

    Also writes the activity event, so the monitor shows the request whether or
    not the webhook answered.
    """

    def notify(self, tenant: str, payload: dict) -> None:
        """Send `{"event": "approval_requested", "tenant": ..., **payload}`; never raise.

        Failures in `NOTIFY_ERRORS` are logged at ERROR (with the host, not the
        URL) and swallowed: the run is already paused, which is what matters.
        """
        LogNotifier().notify(tenant, payload)
        body = json.dumps({"event": "approval_requested", "tenant": tenant, **payload},
                          default=str).encode("utf-8")
        host = None
        try:
            url = _webhook_url()
            host = _host(url)
            timeout = float(os.getenv("CRA_NOTIFY_TIMEOUT_S", str(DEFAULT_TIMEOUT_S)))
            req = urllib.request.Request(url, data=body, method="POST",
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = resp.status
        except NOTIFY_ERRORS as e:
            log_event("external_api", "notify.webhook", severity=ERROR, tenant=tenant,
                      exception=e, failure_source="external",
                      message=f"approval notification not delivered: {type(e).__name__}",
                      metadata={"host": host, "thread_id": payload.get("thread_id")})
            return
        log_event("external_api", "notify.webhook", severity=INFO, tenant=tenant,
                  metadata={"host": host, "status": status,
                            "thread_id": payload.get("thread_id")})
