"""G12's per-run token budget (`limits.max_tokens_per_run`), unit and on the real graph.

What these pin:

  * the policy schema accepts a positive whole number and nothing else, and the
    run-quota counter ignores the budget key;
  * absent or 0 is unlimited; usage is recorded either way;
  * a call is never started once the budget is spent, and the call that crosses
    it stops the run -- on the REAL graph that is outcome `escalated_on_error`,
    nothing posted, the gate never reached, and the audit record shows the
    tokens used against the budget;
  * a provider that reports no usage fails closed only when a budget is set;
  * the stub reports deterministic usage, so all of this runs offline.
"""
from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

import config
from adapters.audit_jsonl import iter_records
from adapters.llm_stub import StubLLM
from errors import BudgetExceeded, ConfigError
from nodes._budget import after_call, before_call, token_budget
from nodes.generate_diagnosis import generate_diagnosis
from nodes.resolve_tenant import enforce_limits
from schemas.policy import policy_errors
from tests._graph_fakes import fresh_graph, issue_surface_registered, stub_github

HITS = [{"id": "iss-1", "score": 0.9, "text": "OAuth callback returns 500"}]


def _state(budget, used: int = 0) -> dict:
    """A state with this budget pinned (None = no limits block) and `used` spent."""
    policy = {} if budget is None else {"limits": {"max_tokens_per_run": budget}}
    return {"_policy": policy, "_token_usage": {"total_tokens": used} if used else {}}


class Reports:
    """An LLM double that reports `usage` (or none) for each call."""

    model = "double"

    def __init__(self, usage: dict | None):
        """`usage` is what every call reports as `last_usage`."""
        self.last_usage = usage

    def complete(self, *_args, **_kwargs):
        """Unused by the unit tests: they call `after_call` directly."""
        return ""


def _tokens(prompt: int, completion: int) -> dict:
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": prompt + completion}


# ── the schema and the quota counter ─────────────────────────────────────────
def test_a_positive_budget_is_a_valid_limit():
    """Accepted now that something enforces it; refusals are in test_credentials_and_quotas."""
    assert not policy_errors({"limits": {"max_tokens_per_run": 5000, "runs_per_hour": 2}})


def test_the_run_quota_counter_ignores_the_budget_key():
    """`max_tokens_per_run` has no time window; counting runs must not trip over it."""
    enforce_limits("t", "code_review", {"max_tokens_per_run": 10},
                   now=datetime(2026, 12, 10, tzinfo=UTC), records=[])


# ── the rules ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("budget,expected", [(None, None), (0, None), (5000, 5000)])
def test_absent_or_zero_is_unlimited(budget, expected):
    """0 is refused in a policy file but read as "no budget", never "a budget of nothing"."""
    assert token_budget(_state(budget)) == expected


@pytest.mark.parametrize("bad", ["5000", -1, True, 2.5])
def test_a_malformed_budget_in_state_is_a_config_error(bad):
    """A tenant who wrote a budget believes one exists: never silently unlimited."""
    with pytest.raises(ConfigError, match="whole number"):
        token_budget(_state(bad))


def test_usage_accumulates_per_call_and_is_recorded_without_a_budget():
    """Counts and names only; the running total feeds the next call's check."""
    first = after_call(_state(None), "diagnosis", Reports(_tokens(100, 20)))
    second = after_call({"_token_usage": first}, "judge", Reports(_tokens(50, 5)))
    assert second["total_tokens"] == 175 and second["budget"] is None
    assert [c["role"] for c in second["calls"]] == ["diagnosis", "judge"]
    assert second["calls"][1] == {"role": "judge", "model": "double",
                                  "prompt_tokens": 50, "completion_tokens": 5}


def test_a_spent_budget_refuses_to_start_the_call():
    """At or over the budget, the next call is not started."""
    before_call(_state(100, used=99), "judge")
    with pytest.raises(BudgetExceeded, match="was not started") as e:
        before_call(_state(100, used=100), "judge")
    assert (e.value.used, e.value.budget) == (100, 100)


def test_the_call_that_crosses_the_budget_stops_the_run():
    """Landing exactly on the budget is within it; one token over is not."""
    assert after_call(_state(120), "diagnosis", Reports(_tokens(100, 20)))["total_tokens"] == 120
    with pytest.raises(BudgetExceeded, match="crossed by the diagnosis call") as e:
        after_call(_state(119), "diagnosis", Reports(_tokens(100, 20)))
    assert (e.value.used, e.value.budget) == (120, 119)
    assert "120 tokens" in str(e.value) and "max_tokens_per_run=119" in str(e.value)


def test_unreported_usage_fails_closed_only_under_a_budget():
    """No usage + no budget: recorded as unreported. No usage + a budget: unmeterable."""
    usage = after_call(_state(None), "judge", Reports(None))
    assert usage["calls"][0]["usage_reported"] is False and usage["total_tokens"] == 0
    with pytest.raises(BudgetExceeded, match="reported no token usage"):
        after_call(_state(1000), "judge", Reports(None))


def test_the_stub_reports_deterministic_usage():
    """Same prompt, same counts, every time -- the gate suite depends on it."""
    a, b = StubLLM(role="judge"), StubLLM(role="judge")
    a.complete("system", "user prompt")
    b.complete("system", "user prompt")
    assert a.last_usage == b.last_usage and a.last_usage["total_tokens"] > 0


def test_generate_diagnosis_records_its_usage(monkeypatch):
    """The node writes `_token_usage` from the stub's report; no budget, no refusal."""
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    out = generate_diagnosis(
        {"evidence": {"title": "t", "diff": "d"}, "tenant": "_default",
         "_prompts": {"diagnosis": "sys"}},
        retriever=SimpleNamespace(retrieve=lambda _q, **_k: HITS))
    (call,) = out["_token_usage"]["calls"]
    assert call["role"] == "diagnosis" and out["_token_usage"]["total_tokens"] > 0


# ── on the real graph ────────────────────────────────────────────────────────
class BudgetedStore:
    """The real tenant store, with `limits.max_tokens_per_run` set (None = left alone)."""

    def __init__(self, inner, budget: int | None):
        """Wrap `inner`, the configured store."""
        self.inner = inner
        self.budget = budget

    def policy(self, tenant: str, surface: str) -> dict:
        """The tenant's policy with this test's budget added to its limits."""
        pol = self.inner.policy(tenant, surface)
        if self.budget is None:
            return pol
        return {**pol, "limits": {**(pol.get("limits") or {}),
                                  "max_tokens_per_run": self.budget}}

    def prompt(self, tenant: str, surface: str, node: str) -> str:
        """Prompts unchanged."""
        return self.inner.prompt(tenant, surface, node)


@pytest.fixture(name="run")
def fixture_run(monkeypatch):
    """Run the real graph (stub LLM, GitHub stubbed) under a budget; returns a runner.

    `run(budget, thread)` -> (graph, cfg, out, posted).
    """
    posted = stub_github(monkeypatch)
    # GitHub in, a PR comment out: `app.review` / `app.precheck` setdefault the
    # local source and sink into os.environ when an earlier test drives them.
    for name in ("CRA_SOURCE_CODE_REVIEW", "CRA_SINK_CODE_REVIEW", "CRA_CODEBASE_ROOT"):
        monkeypatch.delenv(name, raising=False)
    real_store = config.get_tenant_store

    def runner(budget: int | None, thread: str):
        store = BudgetedStore(real_store(), budget)
        monkeypatch.setattr(config, "get_tenant_store", lambda: store)
        graph, cfg = fresh_graph(), {"configurable": {"thread_id": thread}}
        out = graph.invoke({"tenant": "_default", "surface": "code_review",
                            "target": "https://x/issues/1"}, config=cfg)
        return graph, cfg, out, posted

    with issue_surface_registered():
        yield runner


def _diagnosis_tokens(run) -> int:
    """What the stub's diagnosis call costs on this graph, measured, not hardcoded."""
    _graph, _cfg, out, _posted = run(None, "t-measure")
    return out["_token_usage"]["calls"][0]["prompt_tokens"] + \
        out["_token_usage"]["calls"][0]["completion_tokens"]


def test_an_unbudgeted_run_reaches_the_gate_with_its_usage(run):
    """Absent = unlimited: the run pauses for a human, two calls recorded."""
    graph, cfg, out, posted = run(None, "t-free")
    assert graph.get_state(cfg).next == ("await_approval",) and posted == []
    assert [c["role"] for c in out["_token_usage"]["calls"]] == ["diagnosis", "judge"]
    assert out["_token_usage"]["budget"] is None


def test_a_run_within_its_budget_is_unchanged(run):
    """A generous budget changes nothing about where the run goes."""
    graph, cfg, out, _posted = run(1_000_000, "t-roomy")
    assert graph.get_state(cfg).next == ("await_approval",) and "_error" not in out
    assert out["_token_usage"]["budget"] == 1_000_000


def _assert_escalated(graph, cfg, out, posted, node: str) -> dict:
    """Ended at audit as escalated_on_error, nothing posted, never at the gate."""
    assert out["_error"]["node"] == node and "BudgetExceeded" in out["_error"]["error"]
    assert graph.get_state(cfg).next == (), "ended -- not paused at the approval gate"
    assert out.get("approved") is None and out.get("proposed_action") is None
    assert posted == []
    records = [r for r in iter_records() if r["run_id"] == out["_run_id"]]
    assert [r["outcome"] for r in records] == ["escalated_on_error"], "exactly one record"
    return records[0]


def test_a_diagnosis_call_that_crosses_the_budget_escalates(run):
    """The first call crosses: stopped right after it, the judge never called."""
    graph, cfg, out, posted = run(1, "t-cross-diagnosis")
    record = _assert_escalated(graph, cfg, out, posted, "generate_diagnosis")
    assert "crossed by the diagnosis call" in record["error"]["error"]
    assert "max_tokens_per_run=1" in record["error"]["error"]
    assert out.get("review") is None


def test_a_spent_budget_never_starts_the_judge_and_the_record_shows_used_vs_budget(run):
    """Diagnosis lands exactly on the budget; the judge call is refused, and the
    record's token_usage carries the count and the budget it was held to."""
    spent = _diagnosis_tokens(run)
    graph, cfg, out, posted = run(spent, "t-spent")
    record = _assert_escalated(graph, cfg, out, posted, "independent_review")
    assert "was not started" in record["error"]["error"]
    assert record["token_usage"]["total_tokens"] == spent
    assert record["token_usage"]["budget"] == spent
    assert [c["role"] for c in record["token_usage"]["calls"]] == ["diagnosis"]


def test_a_judge_call_that_crosses_the_budget_escalates_and_never_executes(run):
    """The judge call is made and crosses: no review, no action, a human owns it."""
    graph, cfg, out, posted = run(_diagnosis_tokens(run) + 1, "t-cross-judge")
    record = _assert_escalated(graph, cfg, out, posted, "independent_review")
    assert "crossed by the judge call" in record["error"]["error"]
    assert out.get("review") is None
