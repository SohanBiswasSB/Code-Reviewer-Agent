"""T29: one run at a time per machine, and one resume per approval."""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import api_auth, main
from app import run_lock as rl
from app.api_keys import Caller, add_key
from app.api_models import ApproveRequestV1
from app.deps import set_graph
from errors import RunLockBusy


@pytest.fixture(name="fast_poll", autouse=True)
def fixture_fast_poll(monkeypatch):
    """Poll every 50 ms so the waiting tests take fractions of a second."""
    monkeypatch.setattr(rl, "POLL_S", 0.05)


def test_the_holder_note_exists_only_while_the_lock_is_held():
    """The note names the run for waiters, and is gone once the run ends."""
    with rl.run_lock("review merger_app", wait_s=0) as holder:
        assert rl.current_holder() == holder
        assert holder.what == "review merger_app" and holder.pid == os.getpid()
    assert rl.current_holder() is None


def test_a_second_caller_is_refused_with_the_holders_name():
    """Busy past the wait is RunLockBusy, and its message says who is busy."""
    with rl.run_lock("calibrate rerank merger_app", wait_s=0):
        with pytest.raises(RunLockBusy, match="calibrate rerank merger_app"):
            with rl.run_lock("review merger_app", wait_s=0):
                pytest.fail("two holders at once")


def test_a_waiting_caller_gets_the_lock_when_the_holder_finishes(capsys):
    """The CLI tools wait, saying whom for, instead of failing on a busy machine."""
    held = threading.Event()

    def hold():
        """Hold the lock for a moment from another thread."""
        with rl.run_lock("ingest merger_app", wait_s=0):
            held.set()
            time.sleep(0.3)

    holder = threading.Thread(target=hold)
    holder.start()
    held.wait(5)
    with rl.run_lock("review merger_app", wait_s=5):
        pass
    holder.join()
    assert "ingest merger_app" in capsys.readouterr().err


def test_the_lock_is_released_when_the_body_raises():
    """A failed run must not leave the machine locked."""
    with pytest.raises(ValueError):
        with rl.run_lock("review merger_app", wait_s=0):
            raise ValueError("boom")
    with rl.run_lock("next", wait_s=0):
        pass


def test_a_dead_holder_leaves_no_stale_lock():
    """The OS frees the lock when its process dies; no one clears it by hand."""
    code = ("import os; from app.run_lock import run_lock; "
            "run_lock('crashed run', wait_s=0).__enter__(); os._exit(0)")
    subprocess.run([sys.executable, "-c", code], check=True, env=dict(os.environ))
    with rl.run_lock("after the crash", wait_s=0) as holder:
        assert rl.current_holder() == holder


def test_a_cli_reports_a_busy_machine_as_exit_75(capsys):
    """Busy is 'try later', not a crash: a named holder and EX_TEMPFAIL."""
    assert rl.busy_exit(RunLockBusy("held by review merger_app")) == rl.BUSY_EXIT == 75
    assert "review merger_app" in capsys.readouterr().err


class _OnceGraph:
    """A paused thread that resumes slowly, and stops waiting once resumed."""

    def __init__(self):
        self.next = ("execute",)
        self.resumed = 0

    async def aget_state(self, _config):
        """The thread's snapshot: waiting until the first resume finishes."""
        return SimpleNamespace(next=self.next, created_at="t", values={"tenant": "merger_app"})

    async def ainvoke(self, _command, config):
        """Resume: slow enough for a second approval to arrive meanwhile."""
        await asyncio.sleep(0.2)
        self.resumed += 1
        self.next = ()
        return {"result": {"posted": config["configurable"]["thread_id"]}, "approved": True}


# An approver of the run's tenant, as the auth dependency would hand it to the route.
APPROVER = Caller("approver", frozenset(), frozenset({"merger_app"}))


def test_two_concurrent_approvals_resume_the_thread_once():
    """The race T29 closes: both used to see 'waiting' and both resume (posted twice)."""
    graph = _OnceGraph()
    set_graph(graph)
    try:
        body = ApproveRequestV1(thread_id="t1", approved=True)

        async def both():
            """Two approvals for one thread, arriving together."""
            return await asyncio.gather(main.approve_v1(body, APPROVER),
                                        main.approve_v1(body, APPROVER),
                                        return_exceptions=True)

        results = asyncio.run(both())
        assert graph.resumed == 1
        assert sum(isinstance(r, RunLockBusy) for r in results) == 1
        with pytest.raises(HTTPException) as late:        # after the first: not waiting
            asyncio.run(main.approve_v1(body, APPROVER))
        assert late.value.status_code == 409 and graph.resumed == 1
    finally:
        set_graph(None)


def test_a_busy_machine_is_a_503_envelope_naming_the_holder(monkeypatch):
    """The API never hangs on the lock: 503 at once, with Retry-After."""
    monkeypatch.setattr(api_auth, "LIMITER", api_auth.SlidingWindow())
    key = add_key("approver", [], ["merger_app"])
    set_graph(_OnceGraph())
    try:
        with rl.run_lock("review merger_app (cli-1)", wait_s=0):
            resp = TestClient(main.app).post("/v1/approve",
                                             json={"thread_id": "t1", "approved": True},
                                             headers={"Authorization": f"Bearer {key}"})
        assert resp.status_code == 503
        assert resp.headers["Retry-After"] == str(main.RETRY_AFTER_S)
        body = resp.json()
        assert body["success"] is False and "review merger_app (cli-1)" in body["message"]
    finally:
        set_graph(None)
