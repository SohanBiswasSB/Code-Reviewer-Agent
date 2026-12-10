"""Filesystem tenant store: tenants/<tenant>/{policy.json, prompts/<surface>/<node>.md}.

Policy resolves by deep merge over `_default`. Prompts **compose**: the org
contract is always included, and a tenant file is a delta on top of it.

## Why prompts compose rather than override (T16)

This used to fall back at *file* level — a tenant file was returned instead of
`_default`, never merged. Every tenant override in this repo is a short emphasis
note that says "Org contract applies (grounded-only, untrusted-input,
no-verdict, structured JSON)" as prose, referring to a file the model never saw.

So once prompts were actually loaded, the three overriding tenants would each
have sent a model a short priority list carrying **no grounding rule, no
untrusted-input rule, no no-verdict rule and no output schema**, while
`_default` — which nobody overrides — kept all of them. The tenants with the
strictest requirements would have got the weakest prompt, silently, because the
override *reads* as though it inherits.

The fix makes that structurally impossible rather than merely documented. The
org contract is prepended unless the tenant explicitly places it with
`{{include _default}}`; either way it is always present. This matches the
invariant in docs/MULTI_TENANT.md: **tenants tune values, they never remove the
boundary.**

Swap for a DB/remote adapter later without touching nodes — same TenantStore port.

## Files are cached, and an edit is picked up without a restart (G15, 2026-12-10)

Every run re-read and re-parsed `_default` and the tenant's `policy.json` and
up to four prompt files, through a fresh store `config.get_tenant_store()`
builds per call -- and the monitor's guidance re-reads a policy per run shown.
`_read_cached` now keeps each file's parsed content keyed by
(path, mtime_ns, size, inode), checked with `fstat` on the handle it would read
from, so:

  * an edit -- in place, or by an editor's write-new-and-rename (new inode) --
    changes the key and is read on the very next request: no restart, no bust;
  * an edit that does not PARSE (truncated JSON mid-save) raises, as it always
    did, and is never stored: the cache keeps no entry for the broken version,
    so the fixed file is read as soon as it lands -- the bad edit cannot poison
    anything, and is never papered over with the last good copy either;
  * an edit that parses but is INVALID (a threshold of "high") is cached as the
    raw file it is, and is rejected where it always was: `resolve_tenant`
    validates the merged policy at run start, every run (G11). Caching the bytes
    does not cache a verdict about them.
  * a file that disappears is dropped from the cache and read as absent.

Callers get a deep copy of a cached policy, so a caller that mutates what it
was given cannot change the next run's policy. One lock guards the dict; the
read and parse happen outside it. Per process, at most one entry per path.

The residual: an edit that keeps the same size and inode within one mtime tick
(nanoseconds on APFS and ext4) would be missed until the next change.
"""
from __future__ import annotations

import copy
import json
import os
import threading
from collections.abc import Callable

from registry import adapter

DEFAULT = "_default"
INCLUDE_DIRECTIVE = "{{include _default}}"

# Makes it obvious in a captured prompt (and in a trace) where the org contract
# ends and the tenant's delta begins. Debugging a prompt you cannot attribute is
# guesswork.
_DELTA_HEADER = "\n\n---\n# TENANT OVERLAY (applies on top of the org contract above)\n\n"


def _deep_merge(base: dict, over: dict) -> dict:
    """`over` on top of `base`: nested dicts merge key by key, anything else replaces.

    So a tenant overrides one value (`code_review.min_relevance_score`) without
    restating the rest of `_default`'s surface block. Lists replace rather than
    extend. Neither input is mutated.
    """
    out = dict(base)
    for k, v in (over or {}).items():
        nested = isinstance(v, dict) and isinstance(base.get(k), dict)
        out[k] = _deep_merge(base[k], v) if nested else v
    return out


# path -> ((mtime_ns, size, inode), parsed content). See the module docstring.
_CACHE: dict[str, tuple[tuple[int, int, int], object]] = {}
_CACHE_LOCK = threading.Lock()


def _read_cached(path: str, parse: Callable[[str], object]):
    """`parse(text of path)`, cached by the file's identity; None if there is no file.

    The identity comes from `fstat` on the open handle, the same file the text
    would be read from, so a swap between checking and reading cannot pair one
    version's key with another's content. A `parse` that raises stores nothing.
    """
    try:
        with open(path, encoding="utf-8") as f:
            st = os.fstat(f.fileno())
            ident = (st.st_mtime_ns, st.st_size, st.st_ino)
            with _CACHE_LOCK:
                hit = _CACHE.get(path)
            if hit is not None and hit[0] == ident:
                return hit[1]
            text = f.read()
    except FileNotFoundError:
        with _CACHE_LOCK:
            _CACHE.pop(path, None)
        return None
    value = parse(text)
    with _CACHE_LOCK:
        _CACHE[path] = (ident, value)
    return value


def clear_cache() -> None:
    """Forget every cached file. Never needed for an edit (module docstring); for tests."""
    with _CACHE_LOCK:
        _CACHE.clear()


@adapter("tenant", "fs")
class FsTenantStore:
    """The `TenantStore` port over a `tenants/` directory (module docstring)."""

    def __init__(self, root: str | None = None):
        """`root` overrides TENANTS_DIR (default `tenants`, relative to the cwd)."""
        self.root = root or os.getenv("TENANTS_DIR", "tenants")

    # ── prompts ──────────────────────────────────────────────────────────────
    def _read_prompt(self, tenant: str, surface: str, node: str) -> str | None:
        """One prompt file's text, or None when that tenant has none for this node."""
        path = os.path.join(self.root, tenant, "prompts", surface, f"{node}.md")
        return _read_cached(path, str)       # a str is immutable: no copy needed

    def prompt(self, tenant: str, surface: str, node: str) -> str:
        """The composed prompt: org contract + this tenant's delta.

        A tenant with no override gets the contract verbatim. A tenant with an
        override gets the contract PLUS its delta — never the delta alone.
        """
        org = self._read_prompt(DEFAULT, surface, node)
        delta = self._read_prompt(tenant, surface, node) if tenant != DEFAULT else None

        if org is None and delta is None:
            raise FileNotFoundError(
                f"no prompt for {tenant}/{surface}/{node} (and no {DEFAULT} fallback)"
            )
        if delta is None:
            return org
        if org is None:
            # No org contract for this node at all. Return the tenant's file, but
            # this is a gap worth noticing rather than silently accepting: the
            # guardrail clauses live in _default.
            return delta
        if INCLUDE_DIRECTIVE in delta:
            return delta.replace(INCLUDE_DIRECTIVE, org)
        return org + _DELTA_HEADER + delta

    def prompt_provenance(self, tenant: str, surface: str, node: str) -> dict:
        """Which files contributed, for `doctor` and for audit records."""
        return {
            "org_contract": self._read_prompt(DEFAULT, surface, node) is not None,
            "tenant_delta": (tenant != DEFAULT
                             and self._read_prompt(tenant, surface, node) is not None),
        }

    # ── policy ───────────────────────────────────────────────────────────────
    def _raw_policy(self, tenant: str) -> dict:
        """A tenant's `policy.json` as written, or {} when it has none."""
        path = os.path.join(self.root, tenant, "policy.json")
        raw = _read_cached(path, json.loads)
        # A copy: the cached dict is shared by every later request (module docstring).
        return copy.deepcopy(raw) if raw is not None else {}

    def policy(self, tenant: str, surface: str) -> dict:
        """One surface's policy for `tenant`, deep-merged over `_default`.

        Returns that surface's block plus two tenant-level keys copied in:
        `enabled_surfaces` (which `resolve_tenant` enforces) and `codebase` (the
        repo binding retrieval namespaces on, G1). A tenant with no file gets
        `_default`'s values. Validation is not done here; `schemas/policy.py`
        checks the result at run start (G11).
        """
        merged = _deep_merge(self._raw_policy(DEFAULT), self._raw_policy(tenant))
        pol = dict(merged.get(surface, {}))
        pol["enabled_surfaces"] = merged.get("enabled_surfaces", [])
        pol["codebase"] = merged.get("codebase", {})   # the repo this tenant reviews
        return pol

    def tenants(self) -> list[str]:
        """Real codebases only.

        An underscore prefix marks a directory that is NOT a project: `_default`
        is the org contract, `_template` is the skeleton to copy. Excluding by
        prefix rather than by name means adding another such directory does not
        silently register itself as a tenant that doctor and the tests iterate.
        """
        return [d for d in sorted(os.listdir(self.root))
                if os.path.isdir(os.path.join(self.root, d)) and not d.startswith("_")]
