"""One run at a time on this machine (T29).

Found 2026-11-17, the hard way: a reranker calibration ran beside a batch of
reviews and LM Studio died with a Metal out-of-memory error, failing every review
in the batch. Nothing coordinated them. The API ran one graph per request with no
cap, and the CLI review, `tools.ingest` and `tools.calibrate` are separate
processes. The same gap let two `/approve` calls for one thread both pass the
"still waiting?" check and both resume -- a review posted twice through a race.

`run_lock(what)` is the coordination: an exclusive lock on `run.lock` under
`CRA_DATA_DIR`, through `filelock` (fcntl on POSIX, msvcrt on Windows, so this
module branches on nothing). Three properties matter:

- **Held while a run COMPUTES, released while it waits for a human.** A paused
  run (invariant 10) can wait for days; holding the lock then would stall every
  other review behind a person's lunch. So callers take it around each stretch
  of model work: the CLI review around its first invoke and again around the
  resume, never around the prompt.
- **The OS releases it when the holder dies.** A crashed run leaves no stale
  lock to clear by hand. The holder note (`run.lock.json`) is only a label: it
  is read when the lock is busy, and a note left by a dead process is never
  read, because its lock is already free.
- **A second caller is told who holds it.** The CLI tools wait, printing the
  holder, for up to `CRA_RUN_LOCK_WAIT_S` seconds (default one hour), then fail
  with RunLockBusy. The API passes `wait_s=0`: an HTTP request must not hang for
  a review's length, and a poll would block the event loop, so it answers 503
  with the holder at once, and the caller retries.
"""
from __future__ import annotations

import contextlib
import json
import os
import socket
import sys
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from filelock import FileLock, Timeout

from app.activity import INFO, WARNING, log_event
from datadir import data_dir
from errors import WRITE_ERRORS, RunLockBusy

LOCK_FILE = "run.lock"
HOLDER_FILE = "run.lock.json"
DEFAULT_WAIT_S = 3600.0
BUSY_EXIT = 75                # EX_TEMPFAIL: nothing failed, try again later
POLL_S = 2.0
# How often a waiting CLI repeats who it is waiting for, so a long wait is not
# mistaken for a hang.
ANNOUNCE_EVERY_S = 60.0


@dataclass(frozen=True)
class Holder:
    """Who holds the lock: what they are running, as which process, since when."""

    what: str
    pid: int
    host: str
    since: str

    def describe(self) -> str:
        """One line for a waiting caller: `review merger_app (pid 4242, since 14:03:11)`."""
        return f"{self.what} (pid {self.pid} on {self.host}, since {self.since[11:19]} UTC)"


def wait_default() -> float:
    """`CRA_RUN_LOCK_WAIT_S`, the CLI tools' longest wait; one hour unless set."""
    return float(os.getenv("CRA_RUN_LOCK_WAIT_S", str(DEFAULT_WAIT_S)))


def busy_exit(error: RunLockBusy) -> int:
    """What a CLI does when the wait runs out: say who is busy, exit BUSY_EXIT."""
    print(f"not started -- {error}. Try again when it finishes, or raise "
          f"CRA_RUN_LOCK_WAIT_S to wait longer.", file=sys.stderr)
    return BUSY_EXIT


def run_cli(action, *args, **kwargs) -> int:
    """Run a CLI's action; a busy machine becomes BUSY_EXIT with the holder named.

    Every CLI entry point that computes (review, precheck, ingest, calibrate)
    ends through here, so "busy" reads the same everywhere and is never a traceback.
    """
    try:
        return action(*args, **kwargs)
    except RunLockBusy as e:
        return busy_exit(e)


def _paths() -> tuple[Path, Path]:
    """The lock file and its holder note, under the data dir (created if absent)."""
    root = data_dir()
    root.mkdir(parents=True, exist_ok=True)
    return root / LOCK_FILE, root / HOLDER_FILE


def current_holder() -> Holder | None:
    """The holder note, if one can be read. A label only: never proof of a hold."""
    _, note = _paths()
    try:
        return Holder(**json.loads(note.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return None


def _write_note(note: Path, holder: Holder) -> None:
    """Replace the holder note atomically, so a reader never sees half of one."""
    tmp = note.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(holder)), encoding="utf-8")
    os.replace(tmp, note)


def _busy_message(what: str) -> str:
    """'<what> is waiting: the run lock is held by <holder>' -- or by an unnamed holder."""
    holder = current_holder()
    by = holder.describe() if holder else "another run (no holder note yet)"
    return f"{what}: another run holds this machine's run lock -- {by}"


def _acquire(lock: FileLock, what: str, wait_s: float) -> None:
    """Take `lock`, waiting up to `wait_s` seconds and saying whom for; else RunLockBusy."""
    started = time.monotonic()
    announced = -ANNOUNCE_EVERY_S
    while True:
        try:
            lock.acquire(timeout=0)
            break
        except Timeout:
            waited = time.monotonic() - started
            if waited >= wait_s:
                message = _busy_message(what)
                log_event("run_lock", "run_lock.busy", severity=WARNING, message=message,
                          metadata={"waited_s": round(waited, 1)})
                raise RunLockBusy(message) from None
            if waited - announced >= ANNOUNCE_EVERY_S:
                print(f"waiting -- {_busy_message(what)}", file=sys.stderr, flush=True)
                announced = waited
            time.sleep(min(POLL_S, max(wait_s - waited, 0.0)))
    if (waited := time.monotonic() - started) >= POLL_S:
        log_event("run_lock", "run_lock.waited", severity=INFO,
                  metadata={"what": what, "waited_s": round(waited, 1)})


@contextlib.contextmanager
def run_lock(what: str, *, wait_s: float | None = None) -> Iterator[Holder]:
    """Hold this machine's run lock for the body. Yields the holder note written.

    `what` names the run for anyone waiting ("review merger_app"). `wait_s` is
    how long to wait for a busy lock: None means `CRA_RUN_LOCK_WAIT_S`, and 0
    means fail at once (the API). Busy past the wait raises RunLockBusy, whose
    message names the holder.
    """
    lock_path, note = _paths()
    lock = FileLock(lock_path)
    _acquire(lock, what, wait_default() if wait_s is None else wait_s)
    holder = Holder(what=what, pid=os.getpid(), host=socket.gethostname(),
                    since=datetime.now(UTC).isoformat(timespec="seconds"))
    try:
        try:
            _write_note(note, holder)
        except WRITE_ERRORS as e:
            # A missing label never blocks a run: the lock is what counts. Waiters
            # then see "no holder note", which is true.
            log_event("run_lock", "run_lock.note_failed", severity=WARNING, exception=e)
        yield holder
    finally:
        # The note goes first: once the lock is free, a new holder may write its own.
        with contextlib.suppress(FileNotFoundError):
            note.unlink()
        lock.release()
