"""Post each approved action once (G7): the ledger `execute` checks before its sink.

    python -m tools.idempotency --tenant merger_app --list
    python -m tools.idempotency --tenant merger_app --release <key> --reason "checked: not posted"

## The gap

Re-running code review on the same PR, or the daily job twice, re-posted: the
same comment on the same PR, the same report again. `execute` posted verbatim
with no "already done" guard, so every re-run was a fresh write.

## The key

(tenant, surface, target, sha256 of the exact approved action). The action is
the payload a human approved and `execute` posts verbatim (invariant 4); run
metadata lives in `context`, never in the action, so the same diagnosis of the
same change hashes the same on every run, while any change to the text -- a new
finding, an edited comment -- is a new action and posts. Same action, different
PR: a different target, so it posts.

## Where it is checked

In `nodes/execute.py`, AFTER the approval guard (invariant 3: the guard is
first, so a ledger hit can never stand in for an approval) and BEFORE the sink.
A posted key returns the earlier result marked `duplicate_of`, and the run's
audit record says `duplicate`.

## The ordering, and why it can never double-post

Three appends per post, each one durable line (fsync) before the next step:

  1. `pending`  -- BEFORE the sink is called. If this write fails, execute
     raises and nothing was posted: can't record, don't post.
  2. the sink posts (irreversible).
  3. `posted` with the result -- or, if the sink RAISED, `released`, which
     frees the key for a retry (nothing was posted).

What each crash window leaves behind:

  * the post fails -> `released`: a re-run posts. If even that write fails, the
    key stays `pending` (below).
  * the post succeeds and the `posted` write fails -> the run still returns its
    result and its audit record says `recorded: false` with the error (the post
    happened; throwing would hide THAT). The key stays `pending`.
  * the process dies between 1 and 3 (kill -9, power) -> `pending`.

A `pending` key is IN DOUBT: the post may or may not have happened. `execute`
refuses it with `ActionInDoubt`, loudly, naming the run and this command --
never posting again on a guess. A human checks the target and, only if nothing
was posted, releases it. That is the direction this picks: a possible missed
post that a human is told about, never a silent double post. (The T29 run lock
means no other run on this machine is mid-post when one is checked.)

## Storage

Append-only JSONL under `CRA_DATA_DIR/idempotency/<tenant>.jsonl`, the same
shape as the audit store and for the same reasons: stdlib only, and a line can
be added but not rewritten. The latest line for a key is its state. A corrupt
line (a truncated write from a killed process) is skipped -- which can only
hide a LATER state, leaving an earlier `pending`, i.e. in doubt: the safe side.
A result is stored as the sink returned it: evidence-derived text, like the
audit record, so `var/` stays sensitive (docs/DATA_STORAGE.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from datadir import data_dir
from errors import WRITE_ERRORS, StorageError

PENDING, POSTED, RELEASED = "pending", "posted", "released"

# One process may run several graph threads; serialise the append like the audit sink.
_LOCK = threading.Lock()


class ActionInDoubt(StorageError):
    """A previous attempt began posting this exact action and never recorded how it ended.

    A StorageError: the ledger cannot say whether the write happened, and
    guessing either way is wrong -- "no" risks a double post, "yes" a lost one.
    """


def action_sha256(action: dict) -> str:
    """The content hash of an action: canonical JSON (sorted keys, no spacing)."""
    canonical = json.dumps(action, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                           default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ActionKey:
    """(tenant, surface, target, action hash): what makes two posts the same post."""

    tenant: str
    surface: str
    target: str
    action_sha256: str

    @property
    def digest(self) -> str:
        """One short id for the whole key, for the ledger line and the release command."""
        parts = json.dumps([self.tenant, self.surface, self.target, self.action_sha256])
        return hashlib.sha256(parts.encode("utf-8")).hexdigest()[:32]


def key_for(state: dict, action: dict) -> ActionKey:
    """The key for posting `action` from this run's state."""
    return ActionKey(tenant=state.get("tenant") or "_unknown",
                     surface=state.get("surface") or state.get("_surface_name") or "_unknown",
                     target=str(state.get("target") or ""),
                     action_sha256=action_sha256(action))


def _safe(tenant: str) -> str:
    """A tenant name as a file name: it reaches here from a request body."""
    return "".join(c for c in tenant if c.isalnum() or c in "-_.").lstrip(".") or "_unknown"


@dataclass
class JsonlRows:
    """The ledger's lines on disk: one append-only file per tenant."""

    root: Path

    def path(self, tenant: str) -> Path:
        """`<root>/idempotency/<tenant>.jsonl`."""
        return self.root / "idempotency" / f"{_safe(tenant)}.jsonl"

    def append(self, row: dict) -> None:
        """One line, flushed and fsynced before returning: the record is durable
        before the caller does the irreversible thing it records."""
        path = self.path(row["tenant"])
        line = json.dumps(row, ensure_ascii=False, default=str) + "\n"
        with _LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())

    def rows(self, tenant: str) -> list[dict]:
        """Every readable line for `tenant`, oldest first; a corrupt line is skipped."""
        path = self.path(tenant)
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                out.append(row)
        return out


@dataclass
class MemoryRows:
    """Process-local lines, for the gate suite and tests: same ledger logic, no disk."""

    by_tenant: dict[str, list[dict]] = field(default_factory=dict)

    def append(self, row: dict) -> None:
        """Keep the line."""
        self.by_tenant.setdefault(row["tenant"], []).append(dict(row))

    def rows(self, tenant: str) -> list[dict]:
        """The lines kept for `tenant`, oldest first."""
        return list(self.by_tenant.get(tenant, []))


@dataclass
class ActionLedger:
    """The pending -> posted | released protocol over a store of lines (module docstring)."""

    store: JsonlRows | MemoryRows

    def last(self, key: ActionKey) -> dict | None:
        """The newest line for `key`, or None if it was never attempted."""
        rows = [r for r in self.store.rows(key.tenant) if r.get("key") == key.digest]
        return rows[-1] if rows else None

    def check(self, key: ActionKey) -> dict | None:
        """The `posted` line if this action was already posted; None if it may be posted.

        Raises ActionInDoubt for a `pending` key (or any state this code does not
        know), naming the run and the command that releases it.
        """
        last = self.last(key)
        if last is None or last.get("state") == RELEASED:
            return None
        if last.get("state") == POSTED:
            return last
        raise ActionInDoubt(
            f"an earlier attempt (run {last.get('run_id')}, {last.get('at')}) began posting "
            f"this exact action to {key.target} and never recorded the outcome, so it may "
            f"already be posted. Not posting it again on a guess. Check {key.target}; only "
            f"if it was NOT posted, release it: python -m tools.idempotency --tenant "
            f"{key.tenant} --release {key.digest} --reason \"<what you checked>\"")

    def line(self, key: ActionKey, state: str, run_id: str | None, **extra) -> dict:
        """One ledger line for `key` in `state`, stamped now."""
        return {"key": key.digest, "state": state, "run_id": run_id,
                "at": datetime.now(UTC).isoformat(), "tenant": key.tenant,
                "surface": key.surface, "target": key.target,
                "action_sha256": key.action_sha256, **extra}

    def begin(self, key: ActionKey, run_id: str | None) -> None:
        """Record the intent to post. A failed write RAISES: nothing has been posted yet."""
        self.store.append(self.line(key, PENDING, run_id))

    def release(self, key: ActionKey, run_id: str | None, reason: str) -> bool:
        """Free the key after a post that did not happen. False if the write failed.

        Never raises for a failed write (WRITE_ERRORS): it runs while the sink's
        own exception propagates, and must not replace it. A key it could not
        release stays `pending` -- in doubt, the safe side.
        """
        try:
            self.store.append(self.line(key, RELEASED, run_id, reason=reason[:300]))
        except WRITE_ERRORS:
            return False
        return True

    def complete(self, key: ActionKey, run_id: str | None, result) -> str | None:
        """Record the post. Returns the write error's text, or None when it persisted.

        Never raises for a failed write: the post already happened, and raising
        would throw away the result that says so. The caller reports the error
        in the run's audit record; the key stays `pending` (in doubt).
        """
        try:
            self.store.append(self.line(key, POSTED, run_id, result=result))
        except WRITE_ERRORS as e:
            return f"{type(e).__name__}: {e}"[:300]
        return None


def default_ledger() -> ActionLedger:
    """The ledger under CRA_DATA_DIR, resolved at call time (tests point it at a temp dir)."""
    return ActionLedger(JsonlRows(data_dir()))


def memory_ledger() -> ActionLedger:
    """A ledger that keeps nothing on disk: the gate suite's and the tests' double."""
    return ActionLedger(MemoryRows())


# ── the operator's side: list keys, release one that is in doubt ─────────────
def _latest_by_key(ledger: ActionLedger, tenant: str) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for row in ledger.store.rows(tenant):
        latest[row.get("key", "?")] = row
    return latest


def release_cmd(ledger: ActionLedger, tenant: str, digest: str, reason: str) -> int:
    """Release a PENDING key a human has checked was not posted. Exit code."""
    row = _latest_by_key(ledger, tenant).get(digest)
    if row is None or row.get("state") != PENDING:
        state = row.get("state") if row else "unknown"
        print(f"{digest} is {state}, not pending: only an in-doubt key can be released.",
              file=sys.stderr)
        return 1
    if not reason.strip():
        print("--reason is required: say what you checked.", file=sys.stderr)
        return 1
    key = ActionKey(row["tenant"], row["surface"], row["target"], row["action_sha256"])
    ledger.store.append(ledger.line(key, RELEASED, None, reason=f"operator: {reason}"[:300]))
    print(f"released {digest}: the next approved run may post it to {key.target}.")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; see the module docstring."""
    ap = argparse.ArgumentParser(description="The posted-action ledger (G7).")
    ap.add_argument("--tenant", required=True)
    ap.add_argument("--list", action="store_true", help="every key's latest state")
    ap.add_argument("--release", metavar="KEY", help="release an in-doubt (pending) key")
    ap.add_argument("--reason", default="", help="what you checked (required to release)")
    args = ap.parse_args(argv)
    ledger = default_ledger()
    if args.release:
        return release_cmd(ledger, args.tenant, args.release, args.reason)
    for digest, row in _latest_by_key(ledger, args.tenant).items():
        print(f"{digest}  {row.get('state'):8}  {row.get('at')}  run={row.get('run_id')}  "
              f"{row.get('surface')}  {row.get('target')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
