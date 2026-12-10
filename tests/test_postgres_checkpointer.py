"""T31 / T3's open half: a paused approval survives a REAL restart on a REAL Postgres.

    scripts/pg_proof.sh                                  # throwaway Postgres, then this file
    DATABASE_URL=postgresql://... pytest -m needs_postgres

Deselected by default (conftest.py's LIVE_MARKERS), like needs_server: a bare
machine has no Postgres. Selected WITHOUT a DATABASE_URL it FAILS rather than
skips -- a restart proof that quietly did not run is the unchecked claim T3 was
closed with.

Every phase runs in its own interpreter (`scripts/pg_restart_proof.py`), through
the real `app.deps.open_checkpointer()`, with LANGGRAPH_STRICT_MSGPACK=true. The
process that pauses a run exits before the process that resumes it starts, so
the only thing carrying the approval across is the database -- which is what
invariant 11 says the checkpointer is for.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from adapters.audit_jsonl import JsonlAuditSink, iter_records
from app.deps import open_checkpointer

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.needs_postgres


def _phase(*args: str, expect: int = 0) -> dict:
    """Run one proof phase in a NEW process; its last stdout line is its JSON."""
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.pg_restart_proof", *args], cwd=ROOT,
        env={**os.environ, "LANGGRAPH_STRICT_MSGPACK": "true"},
        capture_output=True, text=True, check=False)
    assert proc.returncode == expect, proc.stdout + proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _job(*args: str) -> str:
    """Run a scheduled job as its own process, exactly as its one-shot container does."""
    proc = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, env=dict(os.environ),
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


async def _delete(thread_ids: list[str]) -> None:
    async with open_checkpointer() as saver:
        for thread_id in thread_ids:
            await saver.adelete_thread(thread_id)


@pytest.fixture(name="threads")
def fixture_threads():
    """Fresh thread ids for one test; their checkpoints are deleted afterwards.

    The database may be a deployment's own: a test must not leave a pending
    approval behind in it for a human to find.
    """
    if not os.getenv("DATABASE_URL"):
        pytest.fail("needs_postgres selected but DATABASE_URL is unset; "
                    "run scripts/pg_proof.sh or export DATABASE_URL")
    made: list[str] = []

    def new() -> str:
        """A unique thread id, remembered for the cleanup below."""
        made.append(f"pgproof-{uuid.uuid4()}")
        return made[-1]

    yield new
    asyncio.run(_delete(made))


@pytest.fixture(name="repo")
def fixture_repo(tmp_path):
    """A real git repository with an approve-eligible staged change."""
    _phase("seed-repo", str(tmp_path / "repo"))
    return tmp_path / "repo"


def test_a_paused_approval_survives_a_restart_and_executes_once(repo, threads, tmp_path):
    """Pause in one process, read and resume in others: one review written, typed state."""
    thread_id = threads()
    started = _phase("start", "--repo", str(repo), "--thread", thread_id)
    assert started["awaiting_approval"] and started["decision"] == "approve"

    seen = _phase("inspect", "--thread", thread_id)
    assert seen["pid"] != started["pid"] and seen["next"] == ["await_approval"]
    assert seen["types"] == {"diagnosis": "Diagnosis", "review": "ReviewResult"}, \
        "a model came back as something else: T15 regressed on the Postgres path"

    done = _phase("resume", "--thread", thread_id)
    assert done["status"] == "executed" and done["approved"] is True
    assert done["types_before_resume"] == {"diagnosis": "Diagnosis", "review": "ReviewResult"}

    again = _phase("resume", "--thread", thread_id, expect=3)
    assert again["status"] == "not_waiting", "an approval must never run twice"

    written = list((tmp_path / "var" / "reviews").rglob("*.md"))
    assert len(written) == 1, "exactly one review for one approval"
    assert started["proposed_comment"].strip() in written[0].read_text(encoding="utf-8"), \
        "what was written must be exactly what was shown (invariant 4)"
    executed = [r for r in iter_records()
                if r.get("thread_id") == thread_id and r.get("outcome") == "executed"]
    assert len(executed) == 1


def test_prune_evicts_a_finished_thread_and_keeps_a_pending_one(repo, threads):
    """jobs.prune_checkpoints on Postgres: invariant 10 holds even at zero retention.

    The pending thread is given a FORGED terminal audit record -- the case the
    live-state re-check exists for -- and still survives `--keep-days 0 --apply`.
    """
    finished, pending = threads(), threads()
    _phase("start", "--repo", str(repo), "--thread", finished)
    _phase("resume", "--thread", finished)
    _phase("start", "--repo", str(repo), "--thread", pending)
    JsonlAuditSink().record({"tenant": "_default", "thread_id": pending, "outcome": "executed"})

    out = _job("jobs.prune_checkpoints", "--keep-days", "0", "--apply")
    assert f"KEPT (still awaiting approval): {pending}" in out
    assert f"DELETED: {finished}" in out

    assert _phase("inspect", "--thread", finished)["exists"] is False
    assert _phase("inspect", "--thread", pending)["next"] == ["await_approval"]
