"""G3 per-tenant credentials (secret REFS, approver wins) and G12 per-tenant run quotas."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

import config
from adapters.action_sinks import PRCommentSink
from adapters.audit_jsonl import JsonlAuditSink
from adapters.credentials_env import EnvCredentialProvider
from adapters.source_github import GitHubSource
from errors import ConfigError, QuotaExceeded
from nodes.resolve_tenant import enforce_limits, resolve_tenant
from schemas.policy import policy_errors
from tools import github_client

CODEBASE = {"repo": "org/x", "credentials": {"github": "env:GITHUB_TOKEN_X"}}


class Store:
    """A tenant store with one policy for every tenant/surface."""

    def __init__(self, policy):
        self.pol = policy

    def policy(self, _tenant, _surface):
        """The configured policy."""
        return dict(self.pol)

    def prompt(self, *_args):
        """Prompts always resolve."""
        return "p"


# ── G3: the credential provider ──────────────────────────────────────────────
def test_an_env_reference_resolves_to_the_variable(monkeypatch):
    """`env:NAME` reads NAME -- the policy holds the name, the environment the secret."""
    monkeypatch.setenv("GITHUB_TOKEN_X", "s3cr3t")
    creds = EnvCredentialProvider()
    assert creds.ref_for("x", "github", codebase=CODEBASE) == "env:GITHUB_TOKEN_X"
    assert creds.token_for("x", "github", codebase=CODEBASE) == "s3cr3t"


def test_a_declared_but_unset_variable_fails_loudly_without_a_value(monkeypatch):
    """The tenant asked for that identity: no silent fallback to 'no credential'."""
    monkeypatch.delenv("GITHUB_TOKEN_X", raising=False)
    with pytest.raises(ConfigError, match="GITHUB_TOKEN_X is not set"):
        EnvCredentialProvider().token_for("x", "github", codebase=CODEBASE)


def test_an_undeclared_kind_is_a_config_error():
    """token_for never invents a credential."""
    with pytest.raises(ConfigError, match="declares no 'github'"):
        EnvCredentialProvider().token_for("x", "github", codebase={})


def test_the_provider_reads_the_tenant_store_when_no_binding_is_pinned(monkeypatch):
    """A sink knows only the tenant; the provider reads that tenant's codebase block."""
    monkeypatch.setenv("GITHUB_TOKEN_X", "from-store")
    creds = EnvCredentialProvider(store=Store({"codebase": CODEBASE}))
    assert creds.token_for("x", "github") == "from-store"


def test_config_resolves_the_env_provider_by_default():
    """CRA_CREDENTIALS defaults to `env`."""
    assert isinstance(config.get_credentials(), EnvCredentialProvider)


@pytest.mark.parametrize("ref", ["ghp_abcdef123456", "env:", "env:1BAD", "vault:x", 7])
def test_a_policy_with_anything_but_a_reference_is_refused(ref):
    """A raw token would be committed, checkpointed and hashed -- refused at run start,
    and the error never echoes the value."""
    errors = policy_errors({"codebase": {"credentials": {"github": ref, "_note": "ok"}}})
    assert len(errors) == 1 and "never a raw token" in errors[0]
    assert "ghp_abcdef" not in errors[0], "the value may BE the secret: never echoed"


def test_the_approvers_token_always_wins(monkeypatch):
    """Invariant 8: an approver identity is used as given; the tenant's is never consulted."""
    monkeypatch.setenv("GITHUB_TOKEN_X", "tenant")
    assert github_client.acting_token("approver", codebase=CODEBASE) == "approver"
    assert github_client.acting_token(None, codebase=CODEBASE) == "tenant"
    assert github_client.acting_token(None, codebase={}) is None
    assert github_client.acting_token(None) is None


def test_the_sink_posts_as_the_tenant_only_without_an_approver(monkeypatch):
    """PRCommentSink: approver token first; else the tenant's declared credential."""
    monkeypatch.setenv("GITHUB_TOKEN_X", "tenant-token")
    monkeypatch.setattr(config, "get_tenant_store", lambda: Store({"codebase": CODEBASE}))
    used = []
    monkeypatch.setattr(github_client, "post_comment",
                        lambda url, body, token=None: used.append(token) or {"ok": True})
    sink = PRCommentSink()
    sink.emit({"comment": "c"}, target="u", identity="approver", context={"tenant": "x"})
    sink.emit({"comment": "c"}, target="u", identity=None, context={"tenant": "x"})
    assert used == ["approver", "tenant-token"]


def test_the_source_reads_with_the_pinned_bindings_credential(monkeypatch):
    """GitHubSource uses the run's pinned `codebase` (G8) when no approver token is given."""
    monkeypatch.setenv("GITHUB_TOKEN_X", "tenant-token")
    seen = []
    monkeypatch.setattr(github_client, "fetch_issue",
                        lambda url, token=None: seen.append(token) or {"title": "t"})
    monkeypatch.setattr(github_client, "get_check_runs",
                        lambda url, token=None: seen.append(token) or [])
    GitHubSource().gather("u", token=None, codebase=CODEBASE)
    assert seen == ["tenant-token", "tenant-token"]


# ── G12: run quotas ──────────────────────────────────────────────────────────
NOW = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)


def _rec(minutes_ago, tenant="t", surface="code_review", error=None):
    """An audit record written `minutes_ago` before NOW."""
    return {"tenant": tenant, "surface": surface, "error": error, "outcome": "executed",
            "recorded_at": (NOW - timedelta(minutes=minutes_ago)).isoformat()}


def test_no_limits_means_no_limit():
    """Absent = unlimited; the audit store is not even read."""
    enforce_limits("t", "code_review", None, now=NOW, records=[_rec(1)] * 1000)
    enforce_limits("t", "code_review", {"_comment": "x"}, now=NOW, records=[_rec(1)] * 1000)


def test_under_the_quota_a_run_is_admitted():
    """Two runs in the last hour against a cap of three."""
    enforce_limits("t", "code_review", {"runs_per_hour": 3}, now=NOW,
                   records=[_rec(10), _rec(20), _rec(90)])


def test_at_the_quota_the_run_is_refused_with_when_to_retry():
    """Retry-After is when the oldest counted run leaves the window -- not a guess."""
    with pytest.raises(QuotaExceeded) as e:
        enforce_limits("t", "code_review", {"runs_per_hour": 2}, now=NOW,
                       records=[_rec(10), _rec(40), _rec(90)])
    assert e.value.retry_after_s == 20 * 60 and "runs_per_hour" in str(e.value)
    assert isinstance(e.value, PermissionError)


def test_the_daily_quota_counts_the_whole_day():
    """runs_per_day spans 24 h; the hourly cap alone would have admitted this."""
    records = [_rec(m) for m in (100, 200, 300)]
    limits = {"runs_per_hour": 5, "runs_per_day": 3}
    with pytest.raises(QuotaExceeded, match="runs_per_day"):
        enforce_limits("t", "code_review", limits, now=NOW, records=records)


def test_only_this_tenant_and_surface_are_counted_and_refusals_are_not():
    """Other tenants, other surfaces, and runs refused at resolve_tenant do not count --
    otherwise every refusal would extend the window it was refused for."""
    records = [_rec(5, tenant="other"), _rec(5, surface="log_review"),
               _rec(5, error={"node": "resolve_tenant", "error": "QuotaExceeded"}),
               _rec(5, error={"node": "generate_diagnosis", "error": "boom"})]
    enforce_limits("t", "code_review", {"runs_per_hour": 2}, now=NOW, records=records)
    with pytest.raises(QuotaExceeded):
        enforce_limits("t", "code_review", {"runs_per_hour": 1}, now=NOW, records=records)


@pytest.mark.parametrize("limits, fragment", [
    ({"runs_per_huor": 5}, "not a limit this service enforces"),
    ({"runs_per_hour": 0}, "whole number >= 1"),
    ({"runs_per_hour": True}, "whole number >= 1"),
    # G12's token budget is enforced now (nodes/_budget.py), so it is accepted --
    # but only as a positive whole number; its misspelling is still refused.
    ({"max_tokens_per_runs": 1000}, "not a limit this service enforces"),
    ({"max_tokens_per_run": 0}, "whole number >= 1"),
    ({"max_tokens_per_run": -5}, "whole number >= 1"),
    ({"max_tokens_per_run": "1000"}, "whole number >= 1"),
    ("5/h", "must be an object"),
])
def test_a_malformed_limit_is_refused_not_ignored(limits, fragment):
    """A typo'd limit that silently limits nothing is worse than a refused run."""
    assert any(fragment in e for e in policy_errors({"limits": limits}))


def test_resolve_tenant_enforces_the_quota_from_the_audit_store():
    """Where the work happens: the graph's first node counts real audit records."""
    sink = JsonlAuditSink()
    for _ in range(2):
        sink.record({"tenant": "t", "surface": "code_review", "outcome": "executed"})
    store = Store({"enabled_surfaces": ["code_review"], "limits": {"runs_per_hour": 2}})
    with pytest.raises(QuotaExceeded):
        resolve_tenant({"tenant": "t", "surface": "code_review"}, store=store, surface=object())
    loose = Store({"enabled_surfaces": ["code_review"], "limits": {"runs_per_hour": 3}})
    assert resolve_tenant({"tenant": "t", "surface": "code_review"}, store=loose,
                          surface=object())["_policy"]["limits"] == {"runs_per_hour": 3}
