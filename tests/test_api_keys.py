"""G3: the API key store and its CLI -- hashed at rest, shown once, fail closed, atomic."""
from __future__ import annotations

import json
import stat

import pytest

from app import api_keys
from app.api_keys import (
    add_key,
    approvers_for,
    authenticate,
    hash_key,
    keys_path,
    list_callers,
    load_entries,
    revoke,
)
from errors import ConfigError


def test_only_the_hash_is_stored_and_the_key_authenticates():
    """The file holds sha256(key), never the key; the key maps back to its caller."""
    key = add_key("ci", ["merger_app"], ["merger_app"])
    text = keys_path().read_text(encoding="utf-8")
    assert key not in text and hash_key(key) in text
    caller = authenticate(key, load_entries())
    assert caller.name == "ci" and caller.may_run("merger_app")
    assert caller.may_approve("merger_app") and not caller.may_run("milesone")
    assert authenticate(key + "x", load_entries()) is None


def test_run_and_approve_are_separate_permissions():
    """A runner is not an approver unless its key says so; an approver may read runs."""
    runner = authenticate(add_key("bot", ["a"], []), load_entries())
    approver = authenticate(add_key("human", [], ["a"]), load_entries())
    assert runner.may_run("a") and not runner.may_approve("a")
    assert approver.may_approve("a") and not approver.may_run("a") and approver.may_view("a")
    assert approvers_for("a") == ["human"]


def test_the_file_is_private_and_no_temp_file_is_left_behind():
    """0600 from the first byte (mkstemp), and the atomic rename leaves nothing beside it."""
    add_key("ci", ["t"], [])
    assert stat.S_IMODE(keys_path().stat().st_mode) == 0o600
    leftovers = [p.name for p in keys_path().parent.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_no_file_means_no_callers():
    """Fail closed starts here: a missing store is empty, never 'allow all'."""
    assert not keys_path().exists() and load_entries() == []


@pytest.mark.parametrize("content", ["{nope", "[]", '{"keys": [{"caller": "x"}]}',
                                     '{"keys": [{"caller": "x", "key_sha256": "ab"}]}'])
def test_a_malformed_store_is_an_error_not_a_guess(content):
    """Unparseable or wrongly shaped: ConfigError, so the API refuses everyone."""
    keys_path().parent.mkdir(parents=True, exist_ok=True)
    keys_path().write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_entries()


def test_a_duplicate_caller_is_refused_and_revoke_removes_it():
    """One key per caller, so `revoke --caller X` means exactly one key."""
    key = add_key("ci", ["t"], [])
    with pytest.raises(ConfigError, match="already has a key"):
        add_key("ci", ["t"], [])
    assert revoke("ci") == 1 and revoke("ci") == 0
    assert authenticate(key, load_entries()) is None


@pytest.mark.parametrize("caller, tenants, approve", [
    ("bad name", ["t"], []),            # space
    ("ci", ["../etc"], []),             # path-ish tenant
    ("ci", [], []),                     # allows nothing
])
def test_bad_input_is_refused(caller, tenants, approve):
    """Names are validated before anything is written."""
    with pytest.raises(ConfigError):
        add_key(caller, tenants, approve)
    assert not keys_path().exists()


def test_cli_add_prints_the_key_once_on_stdout(capsys):
    """stdout is ONLY the key (so `KEY=$(...)` works); the explanation is on stderr."""
    assert api_keys.main(["add", "--caller", "ci", "--tenants", "a, b,a",
                          "--approve", "a"]) == 0
    out, err = capsys.readouterr()
    key = out.strip()
    assert key.startswith(api_keys.KEY_PREFIX) and "shown ONCE" in err
    caller = authenticate(key, load_entries())
    assert caller.run_tenants == {"a", "b"} and caller.approve_tenants == {"a"}


def test_cli_list_shows_permissions_and_no_secret(capsys):
    """`list` names callers, tenants and a short key id -- never the key or its digest."""
    key = add_key("ci", ["a"], ["a"])
    assert api_keys.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "ci" in out and hash_key(key)[:8] in out
    assert key not in out and hash_key(key) not in out
    assert [r["caller"] for r in list_callers()] == ["ci"]


def test_cli_list_with_no_keys_says_how_to_add_one(capsys):
    """An empty store is explained, not silent."""
    assert api_keys.main(["list"]) == 0
    assert "python -m app.api_keys add" in capsys.readouterr().out


def test_cli_revoke_and_errors_have_exit_codes(capsys):
    """Revoke of an unknown caller is 1; a refused add is 2 with the reason."""
    add_key("ci", ["a"], [])
    assert api_keys.main(["revoke", "--caller", "ci"]) == 0
    assert api_keys.main(["revoke", "--caller", "ci"]) == 1
    assert api_keys.main(["add", "--caller", "has space", "--tenants", "a"]) == 2
    assert "error:" in capsys.readouterr().err


def test_the_keys_file_can_be_moved(tmp_path, monkeypatch):
    """CRA_API_KEYS_FILE overrides the data-dir default."""
    target = tmp_path / "elsewhere" / "keys.json"
    monkeypatch.setenv("CRA_API_KEYS_FILE", str(target))
    add_key("ci", ["a"], [])
    assert keys_path() == target and json.loads(target.read_text())["keys"][0]["caller"] == "ci"
