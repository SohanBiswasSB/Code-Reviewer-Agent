"""The reviewer's exceptions, and the error FAMILIES each kind of boundary expects.

## Why named families instead of `except Exception`

A broad `except Exception` catches the failure it was written for AND every bug
that happens to raise nearby -- a `KeyError` from a typo, an `AttributeError` from
a refactor. Those then vanish into a "best-effort" path and the suite stays green.
That is the shape this project keeps finding (T5, T21, the inert log surface).

So every handler names what it expects. The tuples below are the vocabulary:
a boundary that writes to disk expects `WRITE_ERRORS`, one that resolves config
expects `CONFIG_ERRORS`, and so on. Anything outside the family is a bug, and a
bug propagates -- the activity log (app/activity.py) records it with its
traceback, so propagating is loud, not lost.

## Why each class also inherits a builtin

`EvidenceError` is a `ValueError`, `StorageError` an `OSError`, and so on. Callers
written before this module (`except ValueError`, `pytest.raises(ValueError)`)
keep working, and new callers can be precise.
"""
from __future__ import annotations

import csv
import subprocess


class ReviewerError(Exception):
    """Base for every error this service raises on purpose."""


class ConfigError(ReviewerError, ValueError):
    """Configuration that cannot work: a missing namespace, an unknown profile,
    a policy value of the wrong shape. Fix the config; retrying will not help."""


class ProviderAuthError(ConfigError):
    """The model server was reached and refused our key (HTTP 401/403).

    A ConfigError on purpose. A ProviderError is a ConnectionError, which
    `transient_reason` retries, and a wrong key does not improve on a retry. A
    PermissionError already has two meanings in this graph: "the tenant has not
    enabled this surface" (resolve_tenant, which /run turns into an HTTP 403
    naming the tenant) and "a human did not approve" (execute). A refused key is
    neither, so it gets its own name. The fix is LMSTUDIO_API_KEY, or
    OPENAI_API_KEY for a role bound to the hosted OpenAI adapter.
    """


class BudgetExceeded(ConfigError):
    """A run's model calls spent the tenant's token budget (G12, `limits.max_tokens_per_run`).

    Raised by an LLM node BEFORE a call the budget is already spent for, and
    right AFTER the call that crossed it, so an over-budget run makes no further
    model call and never reaches the approval gate.

    A ConfigError, and so in `app/graph.py::ESCALATE_ERRORS`: the run takes the
    failure edge to `audit` as `escalated_on_error` and a human gets the change
    (invariant 12 -- it can only escalate, never approve). Deliberately NOT a
    PermissionError like `QuotaExceeded`: that refusal happens at run start,
    before any evidence is fetched, and is the API's 429. This one happens
    mid-run, when the evidence is already in hand, so the useful answer is "a
    human reviews it", not "try later" -- re-running the same change spends the
    same tokens. The fix, if the budget is wrong, is the tenant's policy.

    `used` and `budget` default so the exception survives a copy or pickle
    (rebuilt from `args` alone), as `QuotaExceeded` does. The message repeats
    both numbers: it is what the audit record's `error` carries.
    """

    def __init__(self, message: str, used: int = 0, budget: int = 0):
        super().__init__(message)
        self.used = used
        self.budget = budget


class EvidenceError(ReviewerError, ValueError):
    """The change or log window could not be read (bad git target, no checkout)."""


class ProviderError(ReviewerError, ConnectionError):
    """A model or embedding server failed, answered wrongly, or is unreachable."""


class StorageError(ReviewerError, OSError):
    """A durable store (index, audit, trace) is unreadable, corrupt or mismatched."""


class RunLockBusy(ReviewerError, TimeoutError):
    """Another run holds this machine's run lock past the caller's wait (T29).

    The message names the holder. A TimeoutError, not a ProviderError: nothing
    failed, the machine is busy, and the same call succeeds once the holder ends.
    """


class QuotaExceeded(ReviewerError, PermissionError):
    """A tenant's run quota (`limits` in its policy) is spent for now (G12).

    A PermissionError because it is the same kind of refusal as a surface the
    tenant has not enabled: the tenant's own policy says no, before any evidence
    is fetched or any model called. Its own class because the answer differs --
    that one is permanent (HTTP 403), this one lapses: `retry_after_s` says when
    the oldest counted run leaves the window, and the API answers 429 with
    Retry-After.
    """

    # A default, so the exception still survives a copy or pickle (which rebuilds
    # it from `args` alone) instead of failing in the middle of reporting it.
    def __init__(self, message: str, retry_after_s: int = 60):
        super().__init__(message)
        self.retry_after_s = retry_after_s


class IndexMismatchError(StorageError, ValueError):
    """An index was built by a different embedder than the one about to query it."""


# ── error families, by boundary ──────────────────────────────────────────────
# Writing a JSON record to disk: the disk fails (OSError) or a value will not
# serialise (TypeError / ValueError).
WRITE_ERRORS: tuple[type[BaseException], ...] = (OSError, TypeError, ValueError)

# Resolving configuration: a registry miss (KeyError -> LookupError), a bad or
# unsupported value (ValueError), a missing or unreadable file (OSError), or a
# platform module that will not import.
CONFIG_ERRORS: tuple[type[BaseException], ...] = (LookupError, ValueError, OSError,
                                                   ImportError)

# Reading and parsing a file from a repo: I/O, decoding, Python that does not
# parse, CSV/JSON that does not parse, a git subprocess failing, or source nested
# deeply enough to exhaust the AST recursion limit.
PARSE_ERRORS: tuple[type[BaseException], ...] = (OSError, UnicodeError, ValueError,
                                                  SyntaxError, csv.Error, LookupError,
                                                  subprocess.SubprocessError, RecursionError)
