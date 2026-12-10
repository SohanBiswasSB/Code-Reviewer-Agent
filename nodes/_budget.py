"""G12's per-run token budget, enforced around every model call of a run.

`limits.max_tokens_per_run` in a tenant's surface block caps the prompt +
completion tokens of ONE run, summed from each call's own `usage` as the
provider reported it (the adapter exposes it as `last_usage`). The run quotas
(`runs_per_hour` / `runs_per_day`) bound how many runs a tenant starts; nothing
bounded what one run could spend, and a hosted provider (adapters/llm_openai.py)
bills per token -- a pathological diff, or a model that loops inside a JSON
string until CRA_MAX_TOKENS (CLAUDE.md: schema-constrained decoding governs
structure, not content), is paid for in full on every call.

Enforced by the two LLM nodes, around their one call each:

  * `before_call` refuses to START a call the budget is already spent for;
  * `after_call` accounts the call just made and stops the run if it CROSSED
    the budget, so no further call is made and the gate is never reached.

Both raise `errors.BudgetExceeded`, a ConfigError, so `app/graph.py`'s G9
failure edge routes the run to `audit` as `escalated_on_error`: a human gets the
change and the record says how many tokens were used against which budget. It
can only escalate (invariant 12). It is deliberately NOT a fifth boolean on the
gate: the decision stays the four booleans (invariant 1), and an over-budget
run never gets as far as being judged.

Two choices worth knowing:

  * **Absent or 0 means unlimited.** `schemas/policy.py` refuses 0 and negative
    values in a policy file; 0 is still read as "no budget" here so a state
    built without validation (a test, the gate suite) cannot turn a missing
    limit into a budget of nothing.
  * **Unreported usage fails closed WHEN a budget is set.** A provider that
    sends no `usage` makes the budget unenforceable; counting the call as zero
    would let a budgeted tenant spend without limit while the record looked
    clean. With no budget the call is recorded as unreported and the run goes on.

The running count lives in state (`_token_usage`, a plain dict: counts, role and
model names, never prompt text), so a resumed run keeps it and the audit record
can show it.
"""
from __future__ import annotations

from errors import BudgetExceeded, ConfigError

BUDGET_KEY = "max_tokens_per_run"


def token_budget(state: dict) -> int | None:
    """This run's token budget from the pinned policy, or None for unlimited.

    A value of the wrong type is a ConfigError (the failure edge escalates it)
    rather than a silent "unlimited": a tenant who wrote a budget believes one
    exists. `resolve_tenant` refuses such a policy first; this covers states
    built without it.
    """
    limits = (state.get("_policy") or {}).get("limits") or {}
    value = limits.get(BUDGET_KEY) if isinstance(limits, dict) else None
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"limits.{BUDGET_KEY} must be a whole number >= 1, got {value!r}")
    return value or None


def tokens_used(state: dict) -> int:
    """Prompt + completion tokens this run's model calls have reported so far."""
    return int((state.get("_token_usage") or {}).get("total_tokens", 0))


def before_call(state: dict, role: str) -> None:
    """Refuse to start the `role` call when the budget is already spent (G12)."""
    budget = token_budget(state)
    used = tokens_used(state)
    if budget is not None and used >= budget:
        raise BudgetExceeded(
            f"token budget spent before the {role} call: this run used {used} tokens "
            f"against limits.{BUDGET_KEY}={budget}; the call was not started",
            used=used, budget=budget)


def _call_entry(role: str, llm, usage: dict | None) -> dict:
    """One call's line in `_token_usage["calls"]`: who, which model, how many tokens."""
    entry = {"role": role, "model": getattr(llm, "model", None)}
    if usage is None:
        entry["usage_reported"] = False
    else:
        entry["prompt_tokens"] = int(usage["prompt_tokens"])
        entry["completion_tokens"] = int(usage["completion_tokens"])
    return entry


def after_call(state: dict, role: str, llm) -> dict:
    """Account the `role` call `llm` just made; return the new `_token_usage`.

    Raises BudgetExceeded when this call crossed the budget, or when a budget is
    set and the provider reported no usage (see the module docstring). A run
    that lands exactly ON its budget is within it; the next call, if any, is
    refused by `before_call`. `last_usage` is read with a default because an
    injected test double need not model it.
    """
    budget = token_budget(state)
    prior = state.get("_token_usage") or {}
    entry = _call_entry(role, llm, getattr(llm, "last_usage", None))
    prompt = int(prior.get("prompt_tokens", 0)) + entry.get("prompt_tokens", 0)
    completion = int(prior.get("completion_tokens", 0)) + entry.get("completion_tokens", 0)
    usage = {"budget": budget, "prompt_tokens": prompt, "completion_tokens": completion,
             "total_tokens": prompt + completion,
             "calls": [*(prior.get("calls") or []), entry]}
    if budget is None:
        return usage
    if entry.get("usage_reported") is False:
        raise BudgetExceeded(
            f"the {role} call's provider reported no token usage, so "
            f"limits.{BUDGET_KEY}={budget} cannot be enforced; stopping rather than "
            f"spending unmetered (this run had used {usage['total_tokens']} reported tokens)",
            used=usage["total_tokens"], budget=budget)
    if usage["total_tokens"] > budget:
        raise BudgetExceeded(
            f"token budget crossed by the {role} call: this run used "
            f"{usage['total_tokens']} tokens (prompt {prompt} + completion {completion} "
            f"over {len(usage['calls'])} call(s)) against limits.{BUDGET_KEY}={budget}; "
            f"no further model call is made",
            used=usage["total_tokens"], budget=budget)
    return usage
