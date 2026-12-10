"""G9's failure edges: an error before the gate escalates, with the error recorded.

What these pin, on the REAL graph (only GitHub and the LLM are stubbed):

  * a classified error (ProviderError, EvidenceError, ...) in a node before the
    gate ends the run at `audit` -- no exception, nothing posted, the approval
    gate never reached -- with ONE audit record whose outcome is
    `escalated_on_error` and whose error is guarded;
  * a bug (TypeError) still raises, and still leaves its one `failed` record;
  * after the gate, errors still raise (execute has no failure edge);
  * the callers that relied on the old propagation -- precheck and the CLI
    review -- still say clearly that the AI review failed;
  * the monitor shows such a run as a failure, never as an ordinary escalation.
"""
from __future__ import annotations

import argparse
import json

import pytest
from langgraph.types import Command

import config
from adapters.audit_jsonl import iter_records
from app import monitor_guidance, monitor_runs, precheck, review
from app.findings_ledger import Ledger
from app.graph import ESCALATE_ERRORS, ESCALATE_NODES, FAILED, _unless_failed
from errors import EvidenceError, ProviderError
from tests._graph_fakes import fresh_graph, issue_surface_registered, stub_github
from tools import github_client

SECRET = "ghp_" + "A" * 36
real_get_llm = config.get_llm


@pytest.fixture(name="posted")
def fixture_posted(monkeypatch):
    """GitHub stubbed; the list of comment bodies that would have been posted."""
    return stub_github(monkeypatch)


@pytest.fixture(name="issue_surface")
def fixture_issue_surface():
    """A surface that reaches the AI path and the gate with issue evidence."""
    with issue_surface_registered() as surface:
        yield surface


class Down:
    """An LLM whose server is down: every call fails as an exhausted retry does."""

    def complete(self, *_a, **_k):
        """Fail, quoting a secret the way a provider error can quote a request."""
        raise ProviderError(f"completion: model server unavailable after 3 attempt(s): {SECRET}")


def _llm_failing(monkeypatch, role: str, llm) -> None:
    """`config.get_llm(role)` returns `llm`; every other role gets the offline stub."""
    monkeypatch.setattr(config, "get_llm", lambda r="diagnosis": (
        llm if r == role else real_get_llm(r)))


def _run(thread="t-g9"):
    graph, cfg = fresh_graph(), {"configurable": {"thread_id": thread}}
    out = graph.invoke({"tenant": "_default", "surface": "code_review",
                        "target": "https://x/issues/1"}, config=cfg)
    return graph, cfg, out


@pytest.mark.parametrize("role,node", [("diagnosis", "generate_diagnosis"),
                                       ("judge", "independent_review")])
@pytest.mark.usefixtures("issue_surface")
def test_a_model_outage_escalates_with_the_error_and_one_record(monkeypatch, posted, role, node):
    """The run ENDS at audit instead of raising; nothing posted, gate never reached."""
    _llm_failing(monkeypatch, role, Down())
    graph, cfg, out = _run()
    assert out["_error"]["node"] == node and out["_error"]["family"] == "external"
    assert "ProviderError" in out["_error"]["error"] and SECRET not in out["_error"]["error"]
    assert graph.get_state(cfg).next == (), "ended -- not paused at the approval gate"
    assert "__interrupt__" not in out and out.get("approved") is None
    assert out.get("result") is None and posted == []
    records = list(iter_records())
    assert [r["outcome"] for r in records] == ["escalated_on_error"], "exactly one record"
    assert records[0]["error"]["node"] == node and SECRET not in str(records[0])


@pytest.mark.usefixtures("issue_surface")
def test_unreadable_evidence_escalates(monkeypatch, posted):
    """An EvidenceError in fetch_evidence takes the edge too, family `config`."""
    def unreadable(url, token=None):
        raise EvidenceError(f"cannot read {url}")
    monkeypatch.setattr(github_client, "fetch_issue", unreadable)
    _, _, out = _run("t-evidence")
    assert out["_error"]["node"] == "fetch_evidence" and out["_error"]["family"] == "config"
    assert [r["outcome"] for r in iter_records()] == ["escalated_on_error"] and posted == []


@pytest.mark.usefixtures("issue_surface", "posted")
def test_a_bug_still_raises_and_is_never_laundered_into_an_escalation(monkeypatch):
    """A TypeError is a defect: it propagates, with its one `failed` record."""
    class Buggy:
        """An LLM adapter with a bug in it."""

        def complete(self, *_a, **_k):
            """Fail the way a programming error does."""
            raise TypeError("unsupported operand")
    _llm_failing(monkeypatch, "diagnosis", Buggy())
    with pytest.raises(TypeError):
        _run("t-bug")
    assert [(r["outcome"], r["error"]["node"]) for r in iter_records()] == [
        ("failed", "generate_diagnosis")]


@pytest.mark.usefixtures("issue_surface", "posted")
def test_after_the_gate_an_error_still_raises(monkeypatch):
    """execute has no failure edge: a failure after a human approved must be loud."""
    def down(url, body, token=None):
        raise ProviderError("github down")
    monkeypatch.setattr(github_client, "post_comment", down)
    graph, cfg, _ = _run("t-after-gate")
    assert graph.get_state(cfg).next == ("await_approval",)
    with pytest.raises(ProviderError):
        graph.invoke(Command(resume=True), config=cfg)
    assert [(r["outcome"], r["error"]["node"]) for r in iter_records()] == [
        ("failed", "execute")]


def test_only_the_nodes_before_the_gate_have_a_failure_edge():
    """resolve_tenant (fail fast, G11), the gate, execute and audit all still raise."""
    assert {"resolve_tenant", "await_approval", "execute", "audit"}.isdisjoint(ESCALATE_NODES)
    assert not any(issubclass(t, (TypeError, AttributeError, KeyError, PermissionError))
                   for t in ESCALATE_ERRORS)


def test_a_captured_error_routes_to_audit_whatever_the_route_said():
    """The error check comes first: an `approve` decision can never win over `_error`."""
    route = _unless_failed(lambda s: "approve")
    assert route({"_error": {"node": "independent_review"}}) == FAILED
    assert route({}) == "approve"


# ── the callers that used to rely on the exception ──────────────────────────
class _FinishedGraph:
    """A graph whose run already ended with `state`."""

    def __init__(self, state):
        self.state = state

    def invoke(self, *_a, **_k):
        """The final state, as the failure edge leaves it."""
        return self.state


SIZE = {"check": "size_limits", "status": "flag", "file": "a.py", "line": 9, "message": "big"}


def _state(error_node: str) -> dict:
    return {"evidence": {"files": [{"filename": "a.py"}]}, "route": "ai_investigation",
            "_checks": [SIZE] if error_node != "fetch_evidence" else [],
            "_error": {"node": error_node, "family": "external",
                       "error": "ProviderError: <html>502 Bad Gateway</html>"}}


@pytest.fixture(name="args")
def fixture_args(tmp_path, monkeypatch):
    """precheck CLI args against an explicit target.

    `precheck._prepare` writes os.environ directly, so monkeypatch must own each
    key it touches BEFORE it runs, or this test's root leaks into every later
    graph test (see the `cli` fixture in test_local_review.py).
    """
    for key, value in (("CRA_CODEBASE_ROOT", ""), ("CRA_SOURCE_CODE_REVIEW", "git_local"),
                       ("CRA_SINK_CODE_REVIEW", "review_file")):
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(precheck, "_has_changes", lambda target: True)
    return argparse.Namespace(tenant="t", root=str(tmp_path), base=None, target="x...HEAD",
                              dismiss=None, reason=None, undismiss=None, list=False)


def test_precheck_reads_a_model_failure_from_state_and_keeps_the_checks(args, monkeypatch,
                                                                        capsys):
    """The checks ran before the model node failed: they are reported, the AI is not."""
    monkeypatch.setattr(precheck, "build_graph",
                        lambda **_k: _FinishedGraph(_state("generate_diagnosis")))
    assert precheck.run(args) == 1
    out = capsys.readouterr().out
    assert "AI review stopped: ProviderError: 502 Bad Gateway" in out
    assert "size_limits" in out


def test_precheck_never_calls_an_unchecked_change_clear(args, monkeypatch, capsys):
    """Evidence unreadable: nothing was checked, so no verdict and no ledger update."""
    monkeypatch.setattr(precheck, "build_graph",
                        lambda **_k: _FinishedGraph(_state("prepush_checks")))
    Ledger.load("t").save()
    assert precheck.run(args) == precheck.CANNOT_CHECK_EXIT
    out = capsys.readouterr().out
    assert "could not check" in out and "clear to push" not in out
    assert not Ledger.load("t").data.get("last_run"), "the ledger was not reconciled"


def test_the_cli_review_says_the_ai_review_failed(monkeypatch, capsys):
    """A failure escalated by the graph is reported as a failure, exit 1."""
    monkeypatch.setattr(review, "build_graph",
                        lambda **_k: _FinishedGraph(_state("independent_review")))
    assert review.run("_default", "staged", interactive=False) == 1
    out = capsys.readouterr().out
    assert "AI REVIEW FAILED at independent_review" in out and "nothing was posted" in out


# ── the monitor ──────────────────────────────────────────────────────────────
def test_the_monitor_shows_an_error_escalation_as_a_failure(tmp_path):
    """Not `escalated`: that would claim the gate judged the change."""
    rec = {"run_id": "r1", "tenant": "t", "target": "staged", "outcome": "escalated_on_error",
           "recorded_at": "2026-12-10T10:00:00+00:00",
           "error": {"node": "generate_diagnosis", "family": "external",
                     "error": "ProviderError: model server unavailable: breaker open"}}
    path = tmp_path / "var" / "audit" / "t" / "2026-12.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(rec) + "\n")
    (run,) = monitor_runs.runs([], live=[])
    assert run["status"] == "crashed" and run["outcome"] == "escalated_on_error"
    assert run["error"]["step"] == "generate_diagnosis", "named from the record, no span needed"
    g = monitor_guidance.guidance(run, {})
    assert any("escalated to a human" in w for w in g["why"])
    assert "circuit breaker" in g["steps"][0]["text"]
