"""The `env` CredentialProvider: a tenant's secret REF resolved from the environment (G3).

    tenants/<t>/policy.json  ->  "codebase": {"credentials": {"github": "env:GITHUB_TOKEN_T"}}
    deployment environment   ->  GITHUB_TOKEN_T=<the token>

Before this there was one shared GitHub credential for every tenant, so any run
could act on any repo with one blast-radius token. Now each tenant names WHICH
secret it uses, and the policy -- a committed, hashed, checkpointed file --
carries only that name. `schemas/policy.py` refuses anything that is not a
reference at run start, so a pasted token never reaches state.

The approver's own token still wins (invariant 8): callers ask this provider only
when no approver identity was given (`tools/github_client.acting_token`). A
declared reference whose variable is unset is a ConfigError, never a silent
fallback to "no credential" -- a tenant that declared a credential expects writes
to carry it.
"""
from __future__ import annotations

import os

from errors import ConfigError
from ports.interfaces import CredentialProvider
from registry import adapter, provider
from schemas.policy import CREDENTIAL_REF

# The surface whose policy is read when a caller holds no pinned binding. The
# `codebase` block is TENANT-level (the tenant store copies it into every
# surface's policy unchanged), so any surface returns the same refs; this one is
# named rather than guessed because every tenant serves it.
_BINDING_SURFACE = "code_review"


@adapter("credentials", "env")
class EnvCredentialProvider(CredentialProvider):
    """Resolve `env:NAME` references from `codebase.credentials` (module docstring)."""

    def __init__(self, store=None):
        """`store` is a TenantStore; by default the configured one (`config`)."""
        self._store = store

    def _codebase(self, tenant: str | None, codebase: dict | None) -> dict:
        """The binding to read: the caller's pinned copy, else the tenant store's.

        The pinned copy (`_policy["codebase"]`, from resolve_tenant) is preferred
        so a run reads the refs it STARTED with (G8), like every other policy value.
        """
        if codebase is not None:
            return codebase
        if not tenant:
            return {}
        store = self._store or provider("tenant_store")
        return store.policy(tenant, _BINDING_SURFACE).get("codebase") or {}

    def ref_for(self, tenant: str | None, kind: str, *, codebase: dict | None = None
                ) -> str | None:
        """The declared reference for `kind` (e.g. `env:GITHUB_TOKEN_X`), or None.

        A reference is a name, not a secret, so it is safe to show and to log.
        """
        creds = self._codebase(tenant, codebase).get("credentials") or {}
        ref = creds.get(kind) if isinstance(creds, dict) else None
        return ref if isinstance(ref, str) else None

    def token_for(self, tenant: str | None, kind: str, *, codebase: dict | None = None
                  ) -> str:
        """The secret `kind` for `tenant`, read from the variable its reference names.

        Raises ConfigError when nothing is declared, when the reference is
        malformed (a policy that skipped validation), or when the variable is
        unset or empty. The message names the tenant, the kind and the
        VARIABLE -- never the value.
        """
        who = tenant or "this tenant"
        ref = self.ref_for(tenant, kind, codebase=codebase)
        if ref is None:
            raise ConfigError(f"{who} declares no '{kind}' credential "
                              f"(codebase.credentials.{kind} in its policy.json)")
        match = CREDENTIAL_REF.match(ref)
        if match is None:
            raise ConfigError(f"{who}'s codebase.credentials.{kind} is not an env:NAME "
                              f"reference; refusing to use it")
        value = os.getenv(match.group(1), "")
        if not value:
            raise ConfigError(f"{who} declares codebase.credentials.{kind} = {ref}, "
                              f"but {match.group(1)} is not set in this environment")
        return value
