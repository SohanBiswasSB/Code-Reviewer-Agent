"""The scheduled log review (jobs/daily_log_review.py), on the REAL graph, offline.

Stood in: the S3 read (an injected reader, or a botocore Stubber for the
failure path), the retriever (one runbook passage, so the stub diagnosis is
grounded and the gate can approve), and the Notifier (a recorder). Everything
else -- resolve_tenant, the reducer, the four booleans, the approval gate, the
audit store -- is the real thing, on a checkpointer shared across "runs" the
way Postgres is shared across job containers.

What these pin: a run that reaches the gate is LEFT PAUSED and the Notifier is
told once (invariant 10, G13); a second run for the same day starts nothing
(idempotency); a failed day is retried as a new attempt; a busy machine is
exit 75 (T29); and the job refuses to start where a pause could not survive.
"""
from __future__ import annotations

import io
import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import boto3
import pytest
from botocore.response import StreamingBody
from botocore.stub import Stubber
from langgraph.checkpoint.memory import MemorySaver

import config
from adapters import source_s3logs
from adapters.source_s3logs import S3LogSource
from app.run_lock import BUSY_EXIT, run_cli, run_lock
from app.state import checkpoint_serde
from jobs import daily_log_review as daily
from ports.interfaces import Notifier, Retriever

ROOT = Path(__file__).resolve().parent.parent
DAY = "2026-09-10"
TENANT = "acme"
RUNBOOK = ("database connection refused: check the RDS proxy connection pool "
           "before restarting the workers")


class Runbooks(Retriever):
    """A retriever with one relevant passage, scored by the retriever (never the model)."""

    def retrieve(self, query, k=5, namespace=None):
        """The runbook passage, whatever was asked: the gate reads its score."""
        return [{"id": "runbook-db-1", "text": RUNBOOK, "score": 0.9}][:k]


class Recorder(Notifier):
    """A Notifier that remembers every notice it was handed."""

    def __init__(self):
        """Start with nothing sent."""
        self.sent: list[tuple[str, dict]] = []

    def notify(self, tenant, payload):
        """Record one notice."""
        self.sent.append((tenant, payload))


def _noisy_day(_self, _target, **_opts):
    """An injected S3 read: a day with a burst of database errors among healthy lines."""
    ref = f"s3://acme-cw-exports/daily/{DAY}/task/ecs/backend/1/000000.gz"
    for i in range(2_000):
        line = ("ERROR OperationalError: could not connect to server" if i % 40 == 0
                else "INFO request handled in 12ms")
        yield "backend", ref, line


@pytest.fixture(name="tenants_dir", autouse=True)
def fixture_tenants_dir(tmp_path, monkeypatch):
    """A tenants/ with the real org contract and one tenant, `acme`, running log_review."""
    root = tmp_path / "tenants"
    shutil.copytree(ROOT / "tenants" / "_default", root / "_default")
    (root / TENANT).mkdir()
    (root / TENANT / "policy.json").write_text(json.dumps({
        "enabled_surfaces": ["log_review"],
        "log_review": {"allowed_actions": ["report"]}}), encoding="utf-8")
    monkeypatch.setenv("TENANTS_DIR", str(root))
    monkeypatch.setenv("CRA_LOG_BUCKET", "acme-cw-exports")
    monkeypatch.delenv("CRA_LOG_PREFIX", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("CRA_RUN_LOCK_WAIT_S", "0")
    return root


@pytest.fixture(name="notices")
def fixture_notices(monkeypatch):
    """Grounded retrieval and a recording Notifier; returns the notices sent."""
    recorder = Recorder()
    monkeypatch.setattr(config, "get_retriever", Runbooks)
    monkeypatch.setattr(config, "get_notifier", lambda: recorder)
    return recorder.sent


@pytest.fixture(name="saver")
def fixture_saver():
    """One checkpointer shared by every run in a test, as Postgres is in production."""
    return MemorySaver(serde=checkpoint_serde())


def _threads(saver) -> set[str]:
    """Every thread the checkpointer holds."""
    return {c.config["configurable"]["thread_id"] for c in saver.list(None)}


def _job(saver) -> int:
    """One invocation of the job for `acme`, through run_cli like the CLI."""
    return run_cli(daily.run, DAY, TENANT, checkpointer=saver)


def test_a_noisy_day_is_left_paused_at_the_gate_and_a_human_is_told(
        monkeypatch, saver, notices, capsys):
    """End to end: the run reaches the approval gate and STAYS there (invariant 10);
    the Notifier gets one notice that points at the API, without the report text."""
    monkeypatch.setattr(S3LogSource, "_read", _noisy_day)
    assert _job(saver) == 0

    thread = daily.thread_id_for(TENANT, DAY)
    snapshot = saver.get_tuple({"configurable": {"thread_id": thread}})
    assert snapshot is not None
    assert [(t, n["thread_id"], n["approve_via"]) for t, n in notices] \
        == [(TENANT, thread, "api")]
    assert notices[0][1]["action"]["type"] == "report"
    assert "comment" not in notices[0][1]["action"], "a notice never carries the text"
    out = capsys.readouterr().out
    assert "awaiting_approval" in out and thread in out


def test_running_the_same_day_twice_creates_no_second_pending_approval(
        monkeypatch, saver, notices, capsys):
    """The idempotency the schedule depends on: the rerun finds the paused thread,
    says so, starts nothing, and does not notify again."""
    monkeypatch.setattr(S3LogSource, "_read", _noisy_day)
    assert _job(saver) == 0
    before = _threads(saver)
    capsys.readouterr()

    assert _job(saver) == 0
    assert _threads(saver) == before == {daily.thread_id_for(TENANT, DAY)}
    assert len(notices) == 1
    assert "already_pending" in capsys.readouterr().out


def test_a_quiet_day_ends_on_its_own_and_a_rerun_says_already_reviewed(
        monkeypatch, saver, notices, capsys):
    """No signal -> human_review -> audit; no gate, so nobody is notified. The audit
    record is what the rerun recognises."""
    def quiet(_self, _target, **_opts):
        yield from (("backend", "s3://b/k", "INFO fine") for _ in range(100))

    monkeypatch.setattr(S3LogSource, "_read", quiet)
    assert _job(saver) == 0
    assert "route=human_review" in capsys.readouterr().out
    assert _job(saver) == 0
    assert "already_reviewed" in capsys.readouterr().out
    assert notices == []


def test_a_day_with_no_export_escalates_on_error_and_a_rerun_retries(
        monkeypatch, saver, notices, capsys):
    """The real S3 read over a stubbed client finds nothing: EvidenceError -> G9's
    failure edge -> escalated_on_error, exit 1. The rerun is a NEW attempt, so a
    late export is picked up by simply running the job again."""
    client = boto3.client("s3", region_name="us-east-1", aws_access_key_id="testing",
                          aws_secret_access_key="testing")
    monkeypatch.setattr(source_s3logs, "s3_client", lambda: client)
    data = b"ERROR OperationalError: could not connect to server\n" * 40
    with Stubber(client) as stub:
        stub.add_response("list_objects_v2", {"KeyCount": 0, "IsTruncated": False},
                          {"Bucket": "acme-cw-exports", "Prefix": f"daily/{DAY}/"})
        key = f"daily/{DAY}/task/ecs/backend/1/000000"
        stub.add_response("list_objects_v2",
                          {"Contents": [{"Key": key, "Size": len(data)}],
                           "KeyCount": 1, "IsTruncated": False},
                          {"Bucket": "acme-cw-exports", "Prefix": f"daily/{DAY}/"})
        stub.add_response("get_object", {"Body": StreamingBody(io.BytesIO(data), len(data))},
                          {"Bucket": "acme-cw-exports", "Key": key})

        assert _job(saver) == 1
        first = capsys.readouterr().out
        assert "escalated_on_error" in first and "NOT a quiet day" in first

        assert _job(saver) == 0
        stub.assert_no_pending_responses()
    assert _threads(saver) == {daily.thread_id_for(TENANT, DAY),
                               daily.thread_id_for(TENANT, DAY, 2)}
    assert [n["thread_id"] for _, n in notices] == [daily.thread_id_for(TENANT, DAY, 2)]


def test_a_busy_machine_is_exit_75_and_starts_nothing(monkeypatch, saver, notices, capsys):
    """T29: another run holds the lock; the job waits CRA_RUN_LOCK_WAIT_S (0 here)
    and exits EX_TEMPFAIL naming the holder. The rerun later finds nothing started."""
    monkeypatch.setattr(S3LogSource, "_read", _noisy_day)
    with run_lock("review merger_app (a long one)", wait_s=0):
        assert _job(saver) == BUSY_EXIT
    assert "review merger_app (a long one)" in capsys.readouterr().err
    assert _threads(saver) == set() and notices == []


def test_without_a_database_the_job_refuses_to_start(capsys):
    """A pause in MemorySaver would vanish when the job exits: the gate deleted by
    the exit. So no DATABASE_URL (and nothing injected) is a usage error."""
    assert daily.run(DAY, TENANT) == daily.EXIT_USAGE
    assert "DATABASE_URL" in capsys.readouterr().err


@pytest.mark.parametrize("day,why", [
    ("2026-02-30", "real date"),
    ("10-09-2026", "real date"),
    ((datetime.now(UTC).date()).isoformat(), "not a finished UTC day"),
    ((datetime.now(UTC).date() + timedelta(days=3)).isoformat(), "not a finished UTC day"),
])
def test_only_a_finished_utc_day_is_reviewed(saver, capsys, day, why):
    """Today's partial export would be recorded as THE review of today."""
    assert daily.run(day, TENANT, checkpointer=saver) == daily.EXIT_USAGE
    assert why in capsys.readouterr().err


def test_an_unknown_tenant_is_refused_rather_than_run_on_the_defaults(saver, capsys):
    """The tenant store answers any name with _default's policy; a typo must not run."""
    assert daily.run(DAY, "acmee", checkpointer=saver) == daily.EXIT_USAGE
    assert "unknown tenant" in capsys.readouterr().err


def test_two_tenants_may_not_share_the_env_bucket(tenants_dir):
    """CRA_LOG_BUCKET is one value for the deployment: two tenants on it would each
    review the other's logs. A tenant that declares its own bucket is fine."""
    for name, policy in (("beta", {}), ("gamma", {"codebase": {"logs": {"bucket": "g"}}})):
        (tenants_dir / name).mkdir()
        (tenants_dir / name / "policy.json").write_text(json.dumps(
            {"enabled_surfaces": ["log_review"], **policy}), encoding="utf-8")
    assert daily.selected_tenants(None) == [TENANT, "beta", "gamma"]
    refused = daily.shared_bucket_refusals([TENANT, "beta", "gamma"])
    assert sorted(refused) == [TENANT, "beta"]
    assert not daily.shared_bucket_refusals([TENANT, "gamma"])


def test_the_default_day_is_yesterday_in_utc():
    """Yesterday's export is the newest complete one."""
    assert daily.default_day() == (datetime.now(UTC).date() - timedelta(days=1)).isoformat()
