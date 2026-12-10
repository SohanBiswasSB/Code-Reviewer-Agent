"""G13: the approval-gate Notifier -- the log default, the webhook, and what a notice holds."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import config
from adapters.notifiers import LogNotifier, WebhookNotifier
from app import activity
from app.api_keys import add_key
from app.approval_notice import build_notice, notify_awaiting

PAUSE = {"proposed_action": {"type": "comment+label", "comment": "uses `api_secret()`",
                             "label": "bug"},
         "surface": "code_review", "target": "main...HEAD", "policy_version": "p1"}


def _activity_rows() -> list[dict]:
    """Every activity record written so far in this test's data dir."""
    rows = []
    for path in activity.log_dir().glob("*.jsonl"):
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return rows


@pytest.fixture(name="hook")
def fixture_hook(monkeypatch):
    """A local HTTP server standing in for a chat webhook; yields the bodies it got."""
    got: list = []

    class Handler(BaseHTTPRequestHandler):
        """Accept a POST and remember its JSON."""

        def serve_post(self):
            """Record the body; answer 200."""
            got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

        do_POST = serve_post          # the name BaseHTTPRequestHandler dispatches to

        def log_message(self, *_args):   # keep pytest output clean
            """Silence the default stderr access log."""

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("CRA_NOTIFY_WEBHOOK_URL",
                       f"http://127.0.0.1:{server.server_port}/hooks/SECRETPATH")
    yield got
    server.shutdown()


def test_the_notice_summarises_the_action_and_names_approvers():
    """Ids, names, a summary -- never the comment (model output over evidence)."""
    add_key("lead", [], ["merger_app"])
    notice = build_notice("merger_app", "t1", PAUSE, requested_by="ci")
    assert notice["approvers"] == ["lead"] and notice["requested_by"] == "ci"
    assert notice["action"] == {"type": "comment+label", "label": "bug", "comment_chars": 19}
    assert "api_secret" not in json.dumps(notice)


def test_a_cli_notice_says_the_terminal_answers():
    """The CLI's gate is answered where it was started, not by an API caller."""
    assert build_notice("t", "cli-1", PAUSE, via="cli")["approvers"] == [
        "the terminal that started the run"]


def test_the_log_notifier_is_the_default_and_writes_an_activity_event():
    """The monitor's Activity log panel is the default channel."""
    notify_awaiting("merger_app", "t1", PAUSE, requested_by="ci")
    rows = [r for r in _activity_rows() if r["operation_name"] == "approval.requested"]
    assert len(rows) == 1 and rows[0]["tenant"] == "merger_app"
    assert rows[0]["correlation_id"] == "t1"
    assert "api_secret" not in json.dumps(rows)
    assert isinstance(config.get_notifier(), LogNotifier)


def test_the_webhook_posts_json_and_logs_only_the_host(hook, monkeypatch):
    """One JSON POST with the event and tenant; the URL's secret path is never logged."""
    monkeypatch.setenv("CRA_NOTIFIER", "webhook")
    notify_awaiting("merger_app", "t1", PAUSE, requested_by="ci")
    assert len(hook) == 1
    assert hook[0]["event"] == "approval_requested" and hook[0]["tenant"] == "merger_app"
    assert hook[0]["thread_id"] == "t1" and "api_secret" not in json.dumps(hook[0])
    text = json.dumps(_activity_rows())
    assert "SECRETPATH" not in text and "127.0.0.1" in text


@pytest.mark.parametrize("url", ["", "file:///etc/passwd", "http://127.0.0.1:9/closed"])
def test_a_failing_webhook_is_logged_and_never_raises(monkeypatch, url):
    """Unset, a non-http scheme, or a refused connection: ERROR in the log, run unharmed."""
    monkeypatch.setenv("CRA_NOTIFY_WEBHOOK_URL", url)
    monkeypatch.setenv("CRA_NOTIFY_TIMEOUT_S", "1")
    WebhookNotifier().notify("t", build_notice("t", "t1", PAUSE))
    failed = [r for r in _activity_rows() if r["operation_name"] == "notify.webhook"]
    assert failed and failed[0]["severity"] == "ERROR"
    assert "passwd" not in json.dumps(failed) or url.startswith("file")


def test_an_unknown_notifier_is_logged_not_raised(monkeypatch):
    """A misconfigured CRA_NOTIFIER must not turn a paused run into an error."""
    monkeypatch.setenv("CRA_NOTIFIER", "carrier_pigeon")
    notify_awaiting("t", "t1", PAUSE)
    assert any(r["operation_name"] == "notify.unconfigured" for r in _activity_rows())
