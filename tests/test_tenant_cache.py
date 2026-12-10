"""G15: the filesystem tenant store caches policy and prompt files, and reloads on edit.

What these pin: a second read of an unchanged file does not re-read it; an
edit (in place, or by rename) is seen on the next request with no restart; an
edit that does not parse raises and does not poison the cache; a semantically
invalid edit is still refused at run start (G11); a caller cannot change the
cached policy by mutating what it was handed; and concurrent readers agree.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from adapters import tenant_fs
from adapters.tenant_fs import FsTenantStore
from errors import ConfigError
from nodes.resolve_tenant import resolve_tenant

POLICY = {"enabled_surfaces": ["code_review"],
          "code_review": {"min_relevance_score": 0.5, "allowed_severities": ["low"],
                          "allowed_actions": ["comment"]}}


@pytest.fixture(name="root")
def fixture_root(tmp_path):
    """A tenants/ tree: `_default` with a policy and two prompts, plus `acme`."""
    root = tmp_path / "tenants"
    (root / "_default" / "prompts" / "code_review").mkdir(parents=True)
    (root / "_default" / "policy.json").write_text(json.dumps(POLICY))
    (root / "_default" / "prompts" / "code_review" / "diagnosis.md").write_text("ORG")
    (root / "_default" / "prompts" / "code_review" / "judge.md").write_text("JUDGE")
    (root / "acme").mkdir()
    tenant_fs.clear_cache()
    yield root
    tenant_fs.clear_cache()


def _edit(path, text):
    """Rewrite `path` and move its mtime forward, as a real later edit would."""
    path.write_text(text)
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))


def test_an_unchanged_file_is_served_from_the_cache(root, monkeypatch):
    """A fresh store per request (as config builds it) still shares the cache."""
    FsTenantStore(str(root)).policy("acme", "code_review")
    calls = {"parse": 0}
    real_loads = tenant_fs.json.loads

    def counting_loads(text):
        calls["parse"] += 1
        return real_loads(text)
    monkeypatch.setattr(tenant_fs.json, "loads", counting_loads)
    for _ in range(5):
        FsTenantStore(str(root)).policy("acme", "code_review")
    assert calls["parse"] == 0, "an unchanged policy must not be re-parsed"


def test_an_edit_is_picked_up_without_a_restart(root):
    """In place, then by an editor's write-new-and-rename: both seen at once."""
    store = FsTenantStore(str(root))
    assert store.policy("acme", "code_review")["min_relevance_score"] == 0.5
    policy = root / "_default" / "policy.json"
    _edit(policy, json.dumps({**POLICY, "code_review": {**POLICY["code_review"],
                                                        "min_relevance_score": 0.75}}))
    assert FsTenantStore(str(root)).policy("acme", "code_review")["min_relevance_score"] == 0.75
    tmp = root / "_default" / "policy.json.new"
    tmp.write_text(json.dumps({**POLICY, "code_review": {**POLICY["code_review"],
                                                         "min_relevance_score": 0.8}}))
    os.replace(tmp, policy)
    assert store.policy("acme", "code_review")["min_relevance_score"] == 0.8
    prompt = root / "_default" / "prompts" / "code_review" / "diagnosis.md"
    assert store.prompt("acme", "code_review", "diagnosis") == "ORG"
    _edit(prompt, "ORG v2")
    assert store.prompt("acme", "code_review", "diagnosis") == "ORG v2"


def test_a_broken_edit_raises_and_does_not_poison_the_cache(root):
    """Half-saved JSON fails loudly, every time, until it is fixed -- then it is read."""
    store = FsTenantStore(str(root))
    store.policy("acme", "code_review")
    policy = root / "_default" / "policy.json"
    _edit(policy, '{"enabled_surfaces": [')
    for _ in range(2):
        with pytest.raises(json.JSONDecodeError):
            store.policy("acme", "code_review")
    _edit(policy, json.dumps({**POLICY, "code_review": {**POLICY["code_review"],
                                                        "min_relevance_score": 0.6}}))
    assert store.policy("acme", "code_review")["min_relevance_score"] == 0.6


def test_an_invalid_but_parseable_edit_is_still_refused_at_run_start(root):
    """Caching the bytes caches no verdict: G11 validation runs on every run."""
    store = FsTenantStore(str(root))
    state = {"tenant": "acme", "surface": "code_review"}
    resolve_tenant(state, store=store)
    _edit(root / "_default" / "policy.json",
          json.dumps({**POLICY, "code_review": {**POLICY["code_review"],
                                                "min_relevance_score": "high"}}))
    with pytest.raises(ConfigError, match="min_relevance_score"):
        resolve_tenant(state, store=store)


def test_a_caller_cannot_change_the_cached_policy(root):
    """Mutating a returned policy must not leak into the next run's policy."""
    store = FsTenantStore(str(root))
    first = store.policy("acme", "code_review")
    first["allowed_actions"].append("merge")
    first["min_relevance_score"] = 0.0
    again = store.policy("acme", "code_review")
    assert again["allowed_actions"] == ["comment"] and again["min_relevance_score"] == 0.5


def test_a_deleted_file_is_read_as_absent(root):
    """A tenant override removed between requests falls back to `_default` at once."""
    store = FsTenantStore(str(root))
    override = root / "acme" / "policy.json"
    override.write_text(json.dumps({"code_review": {"min_relevance_score": 0.9}}))
    assert store.policy("acme", "code_review")["min_relevance_score"] == 0.9
    override.unlink()
    assert store.policy("acme", "code_review")["min_relevance_score"] == 0.5


def test_concurrent_readers_see_one_consistent_policy(root):
    """The API serves runs on several threads; they must all read the same values."""
    store = FsTenantStore(str(root))
    with ThreadPoolExecutor(max_workers=8) as pool:
        got = list(pool.map(lambda _i: store.policy("acme", "code_review")[
            "min_relevance_score"], range(64)))
    assert set(got) == {0.5}
