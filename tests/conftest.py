"""Session-wide test setup: isolation from ./var, offline models, real surfaces.

The project root reaches sys.path through pytest.ini's `pythonpath = .`, so the
imports below are ordinary top-of-file imports.
"""
import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from adapters import llm_lmstudio
from config import enabled_surfaces
from registry import list_registered

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session", autouse=True)
def _surfaces_registered():
    """The real surfaces are registered before any test overrides one.

    Importing `config` imports surfaces/, whose decorators register the real
    classes. If that first happened lazily INSIDE a run, it would re-register the
    real CodeReviewSurface over a test's stub, and the test would exercise the
    real surface while appearing to use the stub (test_graph_resume.py). Every
    test module used to guard this with its own silenced `import config`; doing it
    once here, and asserting it, makes the guarantee explicit.
    """
    missing = set(enabled_surfaces()) - set(list_registered()["surfaces"])
    assert not missing, f"enabled surfaces never registered: {sorted(missing)}"


@pytest.fixture(autouse=True)
def _restore_environ():
    """Every test leaves os.environ exactly as it found it.

    Declared FIRST, so it is set up before and torn down after every other
    autouse fixture. monkeypatch restores only what monkeypatch set, but the code
    under test writes os.environ directly on purpose: `app.review.apply_defaults`
    and precheck's `_prepare` `setdefault` CRA_SOURCE_CODE_REVIEW,
    CRA_CODEBASE_ROOT and friends, exactly as a CLI should. In a test process
    those leaked into every later test, so a graph test passed alone and failed
    after a CLI test -- found twice on 2026-12-10, and the same shape as T28's
    intermittent failure (an env leak was already found there once).
    """
    saved = dict(os.environ)
    yield
    for key in set(os.environ) - set(saved):
        del os.environ[key]
    for key, value in saved.items():
        if os.environ.get(key) != value:
            os.environ[key] = value


@pytest.fixture(autouse=True)
def _isolate_data_dir(tmp_path, monkeypatch):
    """Never let a test write audit records or reports into the real ./var.

    Autouse and unconditional on purpose. The audit sink defaults to a REAL
    writer (silence has to be opted into, see config.get_audit_sink), so any test
    that drives the graph would otherwise leave records in the working tree — and
    the first person to notice would be whoever later tried to analyse them.
    """
    monkeypatch.setenv("CRA_DATA_DIR", str(tmp_path / "var"))


@pytest.fixture(autouse=True)
def _offline_llm(monkeypatch):
    """No test may reach a real model server. Autouse, for the same reason as above.

    Since 2026-09-11 the LLM nodes resolve their model from `config.get_llm(role)`
    like every other provider, so omitting an `llm=` argument no longer means
    "use a stub" -- it means "use whatever LLM_PROVIDER points at". On a laptop
    with LM Studio running, the graph tests happily started making live calls:
    slow, non-deterministic, and dependent on which models happen to be loaded.

    A test that needs the real adapter (to assert its error messages, or its
    per-role temperature) sets LLM_PROVIDER itself; monkeypatch makes that win.
    """
    monkeypatch.setenv("LLM_PROVIDER", "stub")


@pytest.fixture(autouse=True)
def _offline_retriever(monkeypatch):
    """The demo retriever, declared -- for the same reason as `_offline_llm`.

    Since T10 the default retriever is the real namespaced index, which embeds
    every query through LM Studio. A test that wants the indexed retriever builds
    one with a fake embedder and a temporary index (tests/test_index.py).
    """
    monkeypatch.setenv("RETRIEVER", "hybrid")
    # And no cross-encoder: an IndexedRetriever built in a test without an
    # explicit `reranker=` would otherwise load a 2.3 GB model (T13).
    monkeypatch.setenv("RERANKER", "none")


@pytest.fixture(autouse=True)
def _fresh_model_server_breaker(monkeypatch):
    """Every test starts with a CLOSED circuit breaker (G9).

    The breaker is per-process state by design, so without this a test that
    exhausts a few model calls would leave it open, and a later, unrelated test
    would fail fast with "breaker open" -- an order-dependent failure.
    """
    monkeypatch.setattr(llm_lmstudio, "_BREAKER", llm_lmstudio.CircuitBreaker())


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


@pytest.fixture(name="git_repo")
def fixture_git_repo(tmp_path):
    """An empty git repository at `tmp_path/r`, with a committer identity of its own.

    Shared by the modules that test checks against a REAL repository
    (test_change_checks, test_standards): what those checks parse is git's own
    output, so a mocked subprocess would only test our idea of git. The identity
    is set in the repository so a commit never depends on the machine's global
    git config. A module that needs a particular author sets `user.name` again.
    """
    root = tmp_path / "r"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "T")
    return root


# needs_postgres (T31): the checkpointer restart proof, against a real database.
LIVE_MARKERS = ("needs_server", "needs_model", "needs_postgres")


def pytest_collection_modifyitems(config, items):
    """Skip live-model tests unless `-m` asks for them by name.

    pytest.ini has always said needs_server tests are "deselected by default",
    and nothing did the deselecting -- an unchecked claim. Now it is checked:
    `pytest -m needs_model` runs them, a bare `pytest` skips them with a reason.
    """
    selected = config.getoption("-m") or ""
    for item in items:
        for marker in LIVE_MARKERS:
            if marker in item.keywords and marker not in selected:
                item.add_marker(pytest.mark.skip(
                    reason=f"{marker}: run with  pytest -m {marker}"))


# ── T28: an intermittent failure must leave its NAME behind ─────────────────
FAILURE_LOG = ROOT / "var" / "test_failures.jsonl"


def pytest_runtest_logreport(report):
    """Append every failed test to var/test_failures.jsonl, with the load average.

    T28 is a test that failed twice under load and passed on rerun -- and both
    times its name scrolled away. A terminal is not a record. `var/` is never
    committed, and this writes test ids and assertion text only.
    """
    if not report.failed:
        return
    try:
        FAILURE_LOG.parent.mkdir(parents=True, exist_ok=True)
        with FAILURE_LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "test": report.nodeid,
                "phase": report.when, "load": os.getloadavg(),
                "strict_msgpack": os.environ.get("LANGGRAPH_STRICT_MSGPACK"),
                "error": str(report.longrepr)[-2000:]}) + "\n")
    except OSError:
        pass    # the failure itself is still reported by pytest; this is a copy
