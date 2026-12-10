"""G7: an approved action is posted once per (tenant, surface, target, action).

What these pin: a repeat returns the earlier result marked as a duplicate and
posts nothing; the ledger is consulted only AFTER the approval guard; each
crash window errs toward "a human is told", never toward a second post; and
on the real graph, a second approved run of the same change records `duplicate`.
"""
from __future__ import annotations

import json

import pytest
from langgraph.types import Command

from adapters.audit_jsonl import iter_records
from errors import StorageError
from nodes.execute import execute
from ports.interfaces import ActionSink
from tests._graph_fakes import fresh_graph, issue_surface_registered, stub_github
from tools import idempotency
from tools.idempotency import ActionInDoubt, JsonlRows

STATE = {"approved": True, "tenant": "acme", "surface": "code_review", "_run_id": "run-1",
         "target": "https://x/pull/1", "proposed_action": {"comment": "LGTM", "label": None}}


class Sink(ActionSink):
    """Records each post; optionally fails it. An `ActionSink`, so `emit` is the port's."""

    def __init__(self, fail: BaseException | None = None):
        self.calls: list[dict] = []
        self.fail = fail

    def emit(self, action, *, target, identity=None, context=None):
        """Post (record) the action, or raise the configured failure."""
        if self.fail is not None:
            raise self.fail
        self.calls.append({"action": action, "target": target, "context": context})
        return {"comment": {"body": action["comment"]}, "label": None}


class BrokenStore(JsonlRows):
    """A JSONL store whose appends fail from the `fail_from`-th call on."""

    def __init__(self, root, fail_from: int):
        super().__init__(root)
        self.n, self.fail_from = 0, fail_from

    def append(self, row: dict) -> None:
        """Append, unless this is a call that must fail like a full disk."""
        self.n += 1
        if self.n >= self.fail_from:
            raise OSError("disk full")
        super().append(row)


def test_the_same_action_twice_posts_once_and_says_so():
    """The second run sends nothing and gets the first result, marked."""
    sink = Sink()
    first = execute(dict(STATE), sink=sink)
    second = execute({**STATE, "_run_id": "run-2"}, sink=sink)
    assert len(sink.calls) == 1
    assert first["_idempotency"]["status"] == "posted" and first["_idempotency"]["recorded"]
    assert second["_idempotency"]["status"] == "duplicate"
    assert second["_idempotency"]["first_run_id"] == "run-1"
    assert second["result"]["comment"] == first["result"]["comment"]
    assert second["result"]["duplicate_of"]["run_id"] == "run-1"


@pytest.mark.parametrize("change", [
    {"target": "https://x/pull/2"},
    {"proposed_action": {"comment": "LGTM, edited", "label": None}},
    {"tenant": "other"},
    {"surface": "log_review"},
])
def test_any_part_of_the_key_changing_posts_again(change):
    """Tenant, surface, target and the action's content are ALL in the key."""
    sink = Sink()
    execute(dict(STATE), sink=sink)
    execute({**STATE, **change}, sink=sink)
    assert len(sink.calls) == 2


def test_the_action_is_still_posted_verbatim():
    """Invariant 4: the ledger decides WHETHER, never WHAT. Metadata stays in context."""
    sink = Sink()
    execute(dict(STATE), sink=sink)
    assert len(sink.calls) == 1
    call = sink.calls[0]
    assert call["action"] is STATE["proposed_action"]
    assert call["context"]["run_id"] == "run-1"


def test_the_guard_comes_before_the_ledger():
    """An unapproved run whose action WAS posted still raises: no result without approval."""
    execute(dict(STATE), sink=Sink())
    with pytest.raises(PermissionError):
        execute({**STATE, "approved": False}, sink=Sink())


def test_a_failed_post_releases_the_key_so_a_retry_posts():
    """The sink raised: nothing was posted, so the key is free and the error propagates."""
    with pytest.raises(ConnectionError, match="github down"):
        execute(dict(STATE), sink=Sink(fail=ConnectionError("github down")))
    sink = Sink()
    execute(dict(STATE), sink=sink)
    assert len(sink.calls) == 1


def test_no_intent_record_means_no_post(tmp_path):
    """Can't record, don't post: the pending write fails BEFORE the sink is called."""
    sink = Sink()
    ledger = idempotency.ActionLedger(BrokenStore(tmp_path, fail_from=1))
    with pytest.raises(OSError, match="disk full"):
        execute(dict(STATE), sink=sink, ledger=ledger)
    assert not sink.calls


def test_a_post_whose_record_failed_is_reported_and_never_repeated(tmp_path):
    """Posted, then the `posted` write failed: the result survives, the failure is in
    state for the audit record, and the next run REFUSES rather than posting twice."""
    sink = Sink()
    ledger = idempotency.ActionLedger(BrokenStore(tmp_path, fail_from=2))
    out = execute(dict(STATE), sink=sink, ledger=ledger)
    assert out["result"]["comment"]["body"] == "LGTM" and len(sink.calls) == 1
    assert out["_idempotency"]["recorded"] is False
    assert "disk full" in out["_idempotency"]["error"]
    with pytest.raises(ActionInDoubt, match="release it") as info:
        execute({**STATE, "_run_id": "run-2"}, sink=sink,
                ledger=idempotency.ActionLedger(JsonlRows(tmp_path)))
    assert isinstance(info.value, StorageError) and len(sink.calls) == 1


def test_an_in_doubt_key_is_released_only_by_a_human(capsys):
    """A pending key is refused until an operator says it was not posted."""
    ledger = idempotency.default_ledger()
    key = idempotency.key_for(STATE, STATE["proposed_action"])
    ledger.begin(key, "run-crashed")           # the process died mid-post
    with pytest.raises(ActionInDoubt):
        execute(dict(STATE), sink=Sink())
    assert idempotency.main(["--tenant", "acme", "--release", key.digest]) == 1, \
        "a release needs a reason"
    assert idempotency.main(["--tenant", "acme", "--release", key.digest,
                             "--reason", "checked the PR: no comment"]) == 0
    sink = Sink()
    execute(dict(STATE), sink=sink)
    assert len(sink.calls) == 1
    assert idempotency.main(["--tenant", "acme", "--release", key.digest,
                             "--reason", "again"]) == 1, "a posted key cannot be released"
    assert key.digest in capsys.readouterr().out


def test_the_ledger_is_append_only_jsonl_under_the_data_dir(tmp_path):
    """One line per step, under CRA_DATA_DIR, never rewritten."""
    execute(dict(STATE), sink=Sink())
    lines = (tmp_path / "var" / "idempotency" / "acme.jsonl").read_text().splitlines()
    assert [json.loads(line)["state"] for line in lines] == ["pending", "posted"]


def test_a_truncated_line_errs_toward_in_doubt(tmp_path):
    """A killed process can leave half a `posted` line: the earlier `pending` wins."""
    ledger = idempotency.default_ledger()
    key = idempotency.key_for(STATE, STATE["proposed_action"])
    ledger.begin(key, "run-1")
    path = tmp_path / "var" / "idempotency" / "acme.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write('{"key": "' + key.digest + '", "state": "pos')
    with pytest.raises(ActionInDoubt):
        ledger.check(key)


# ── on the real graph ────────────────────────────────────────────────────────
@pytest.fixture(name="posted")
def fixture_posted(monkeypatch):
    """GitHub stubbed; the comment bodies that would have been posted."""
    return stub_github(monkeypatch)


@pytest.mark.usefixtures("posted")
def test_a_second_approved_run_of_the_same_change_is_recorded_as_duplicate(posted):
    """The G7 incident: re-reviewing the same PR re-posted. Now once, and the record says."""
    with issue_surface_registered():
        for thread in ("t-first", "t-second"):
            graph, cfg = fresh_graph(), {"configurable": {"thread_id": thread}}
            graph.invoke({"tenant": "_default", "surface": "code_review",
                          "target": "https://x/issues/1"}, config=cfg)
            graph.invoke(Command(resume=True), config=cfg)
    assert len(posted) == 1
    outcomes = [r["outcome"] for r in iter_records()]
    assert outcomes == ["executed", "duplicate"]
    dup = [r for r in iter_records() if r["outcome"] == "duplicate"][0]
    assert dup["idempotency"]["status"] == "duplicate" and dup["result"]["duplicate_of"]
