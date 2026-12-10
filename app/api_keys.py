"""API keys: who may call /v1, which tenants they may run, which they may approve (G3/G13).

    python -m app.api_keys add --caller ci-bot --tenants merger_app,milesone
    python -m app.api_keys add --caller sohan --tenants merger_app --approve merger_app
    python -m app.api_keys list
    python -m app.api_keys revoke --caller ci-bot

Before this, any process that could reach the port could run any tenant against
its repo and approve any paused run -- the approval gate (invariant 3) held, but
anyone could be "the human". Now every /v1 route needs `Authorization: Bearer
<key>`, and the key names a CALLER with two tenant lists:

  * `tenants` -- may start runs for (and read the runs of) these tenants;
  * `approve` -- may answer the approval gate for these tenants. Separate on
    purpose: the bot that opens a review should not be the one that approves it.

**Only the sha256 of a key is stored.** `add` prints the key ONCE, to stdout (so
`KEY=$(python -m app.api_keys add ...)` works), and nothing else ever prints,
logs or stores it. A key is 256 random bits, so an unsalted fast hash is the
right tool -- salting and slow hashing defend low-entropy passwords, which this
is not. Lookup compares every stored digest with `hmac.compare_digest`.

**Fails CLOSED.** No file, or an empty one, means no caller is authenticated:
every /v1 call is a 401 saying how to create a key. There is no "auth off"
switch -- a boundary you get by remembering to configure it is not one (the
same rule that keeps CRA_AUDIT and CRA_GUARD real by default). A file that
will not parse refuses everyone too, as a 500: it is the server's fault.

File: `CRA_API_KEYS_FILE`, default `<CRA_DATA_DIR>/api_keys.json`, mode 0600,
written atomically (temp file + fsync + rename) under a lock, so a crash
mid-write or two concurrent `add`/`revoke` calls cannot lose an entry -- a
lost revoke would be a key that still works.

    {"schema_version": 1,
     "keys": [{"caller": "sohan", "key_sha256": "<64 hex>", "tenants": ["merger_app"],
               "approve": ["merger_app"], "created_at": "2026-12-10T09:00:00+00:00"}]}
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from filelock import FileLock

from datadir import data_dir
from errors import ConfigError

KEYS_FILE_ENV = "CRA_API_KEYS_FILE"
DEFAULT_KEYS_FILE = "api_keys.json"
SCHEMA_VERSION = 1
KEY_PREFIX = "cra_"
HOW_TO_ADD = ("create one with: python -m app.api_keys add --caller NAME "
              "--tenants TENANT[,TENANT] [--approve TENANT[,TENANT]]")
_CALLER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@-]{0,63}$")
_TENANT = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")
_DIGEST = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Caller:
    """An authenticated caller: its name and the tenants it may run and approve."""

    name: str
    run_tenants: frozenset[str]
    approve_tenants: frozenset[str]

    def may_run(self, tenant: str | None) -> bool:
        """May start runs for `tenant`."""
        return tenant in self.run_tenants

    def may_approve(self, tenant: str | None) -> bool:
        """May answer the approval gate for `tenant`."""
        return tenant in self.approve_tenants

    def may_view(self, tenant: str | None) -> bool:
        """May read a run of `tenant`: whoever may start it, or decide it."""
        return self.may_run(tenant) or self.may_approve(tenant)


def keys_path() -> Path:
    """`$CRA_API_KEYS_FILE`, else `<CRA_DATA_DIR>/api_keys.json`, read at call time."""
    override = os.getenv(KEYS_FILE_ENV)
    return Path(override).expanduser() if override else data_dir() / DEFAULT_KEYS_FILE


def hash_key(key: str) -> str:
    """The stored form of a key: its sha256, hex."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _names(values: object, pattern: re.Pattern, what: str) -> list[str]:
    """A validated list of names; ConfigError naming `what` otherwise."""
    if not isinstance(values, list) or not all(
            isinstance(v, str) and pattern.match(v) for v in values):
        raise ConfigError(f"{what} must be a list of names, got {values!r}")
    return values


def _check_entry(entry: object, index: int) -> dict:
    """One stored entry, validated; ConfigError naming its position otherwise."""
    if not isinstance(entry, dict):
        raise ConfigError(f"key entry {index} is not an object")
    if not isinstance(entry.get("caller"), str) or not _CALLER.match(entry["caller"]):
        raise ConfigError(f"key entry {index} has no valid caller name")
    if not isinstance(entry.get("key_sha256"), str) or not _DIGEST.match(entry["key_sha256"]):
        raise ConfigError(f"key entry {index} ({entry['caller']}) has no valid key_sha256")
    _names(entry.get("tenants", []), _TENANT, f"key entry {index} tenants")
    _names(entry.get("approve", []), _TENANT, f"key entry {index} approve")
    return entry


def load_entries(path: Path | None = None) -> list[dict]:
    """Every stored entry, validated. `[]` when there is no file (fail closed upstream).

    Raises ConfigError for a file that is not the documented shape -- the API
    then refuses everyone rather than guessing which entries still hold.
    """
    path = path or keys_path()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, UnicodeError, json.JSONDecodeError) as e:
        raise ConfigError(f"API key file {path} is unreadable: {type(e).__name__}") from e
    if not isinstance(raw, dict) or not isinstance(raw.get("keys"), list):
        raise ConfigError(f"API key file {path} has no 'keys' list")
    return [_check_entry(e, i) for i, e in enumerate(raw["keys"])]


def _caller(entry: dict) -> Caller:
    """The Caller an entry describes."""
    return Caller(entry["caller"], frozenset(entry.get("tenants", [])),
                  frozenset(entry.get("approve", [])))


def authenticate(key: str, entries: list[dict]) -> Caller | None:
    """The caller `key` belongs to, or None. Every digest is compared, in constant time."""
    digest = hash_key(key)
    found = None
    for entry in entries:
        if hmac.compare_digest(digest, entry["key_sha256"]):
            found = entry
    return _caller(found) if found is not None else None


def approvers_for(tenant: str, path: Path | None = None) -> list[str]:
    """The callers allowed to approve `tenant`'s runs, by name (for the notifier)."""
    return sorted({e["caller"] for e in load_entries(path) if tenant in e.get("approve", [])})


# ── writing ──────────────────────────────────────────────────────────────────
def _write(path: Path, entries: list[dict]) -> None:
    """Replace the file atomically: temp file in the same directory, fsync, rename.

    The temp file is created 0600 by `mkstemp`, so the digests are never
    world-readable, not even for the instant before the rename.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"schema_version": SCHEMA_VERSION, "keys": entries}, indent=2) + "\n"
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    replaced = False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        replaced = True
    finally:
        if not replaced:
            os.unlink(tmp)


def _lock(path: Path) -> FileLock:
    """The lock every read-modify-write of `path` holds, so no update is lost."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(str(path) + ".lock")


def _split(csv: str | None) -> list[str]:
    """`a,b` -> ['a', 'b'], blanks dropped, order kept, duplicates removed."""
    return list(dict.fromkeys(p.strip() for p in (csv or "").split(",") if p.strip()))


def add_key(caller: str, tenants: list[str], approve: list[str],
            path: Path | None = None) -> str:
    """Create a key for `caller`, store its digest, and return the key -- the only copy.

    One key per caller: rotate with `revoke` then `add`. Refusing a duplicate
    name keeps "revoke --caller X" meaning exactly one thing.
    """
    if not _CALLER.match(caller):
        raise ConfigError(f"caller name {caller!r} must match {_CALLER.pattern}")
    _names(tenants, _TENANT, "--tenants")
    _names(approve, _TENANT, "--approve")
    if not tenants and not approve:
        raise ConfigError("a key must allow at least one tenant (--tenants or --approve)")
    path = path or keys_path()
    key = KEY_PREFIX + secrets.token_urlsafe(32)
    with _lock(path):
        entries = load_entries(path)
        if any(e["caller"] == caller for e in entries):
            raise ConfigError(f"caller '{caller}' already has a key; revoke it first to rotate")
        entries.append({"caller": caller, "key_sha256": hash_key(key), "tenants": tenants,
                        "approve": approve, "created_at": datetime.now(UTC).isoformat()})
        _write(path, entries)
    return key


def revoke(caller: str, path: Path | None = None) -> int:
    """Remove `caller`'s key; returns how many entries were removed (0 or 1)."""
    path = path or keys_path()
    with _lock(path):
        entries = load_entries(path)
        kept = [e for e in entries if e["caller"] != caller]
        if len(kept) != len(entries):
            _write(path, kept)
    return len(entries) - len(kept)


def list_callers(path: Path | None = None) -> list[dict]:
    """Every caller and its permissions -- never a key, never a full digest.

    `key_id` is the digest's first 8 hex characters: enough to tell two keys
    apart in a log or a ticket, useless for finding the key.
    """
    return [{"caller": e["caller"], "tenants": e.get("tenants", []),
             "approve": e.get("approve", []), "created_at": e.get("created_at"),
             "key_id": e["key_sha256"][:8]} for e in load_entries(path)]


# ── CLI ──────────────────────────────────────────────────────────────────────
def _cmd_add(args: argparse.Namespace) -> int:
    """`add`: print the new key to stdout once; everything else goes to stderr."""
    tenants, approve = _split(args.tenants), _split(args.approve)
    key = add_key(args.caller, tenants, approve)
    print(f"created a key for caller '{args.caller}' (run: {', '.join(tenants) or '-'}; "
          f"approve: {', '.join(approve) or '-'}). It is shown ONCE; only its sha256 is "
          f"kept in {keys_path()}.", file=sys.stderr)
    print(key)
    return 0


def _cmd_list(_args: argparse.Namespace) -> int:
    """`list`: one line per caller, no secrets."""
    rows = list_callers()
    if not rows:
        print(f"no API keys in {keys_path()}; every /v1 call is refused. {HOW_TO_ADD}")
        return 0
    for r in rows:
        print(f"{r['caller']:24} key {r['key_id']}  run: {','.join(r['tenants']) or '-':30} "
              f"approve: {','.join(r['approve']) or '-':30} created {r['created_at']}")
    return 0


def _cmd_revoke(args: argparse.Namespace) -> int:
    """`revoke`: exit 1 when the caller had no key, so a typo is not mistaken for success."""
    if revoke(args.caller):
        print(f"revoked the key of caller '{args.caller}'")
        return 0
    print(f"no key for caller '{args.caller}'", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; see the module docstring."""
    ap = argparse.ArgumentParser(prog="python -m app.api_keys",
                                 description="Manage the API's caller keys (stored hashed).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add", help="create a key; printed once")
    add.add_argument("--caller", required=True)
    add.add_argument("--tenants", default="", help="tenants it may run, comma-separated")
    add.add_argument("--approve", default="", help="tenants it may approve for")
    add.set_defaults(fn=_cmd_add)
    sub.add_parser("list", help="callers and permissions (no secrets)").set_defaults(
        fn=_cmd_list)
    rev = sub.add_parser("revoke", help="remove a caller's key")
    rev.add_argument("--caller", required=True)
    rev.set_defaults(fn=_cmd_revoke)
    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
