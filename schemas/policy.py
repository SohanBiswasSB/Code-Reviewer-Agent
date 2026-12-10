"""Validation for the gate-relevant part of a tenant policy (G11).

A policy is hand-edited JSON, and before this nothing checked its shape. The
failure that motivates it is quiet rather than loud: `"min_relevance_score":
"0.75"` (a string) compares as a TypeError deep in `independent_review`, but
`"severity_allowlist": "low"` (a string, not a list) makes `"low" in "low"` true
AND `"lo" in "low"` true -- membership on a string is substring, so a typo widens
the allowlist instead of failing. A bar written as 75 instead of 0.75 makes every
run escalate forever, which is the inert-surface shape this project keeps finding.

Only the keys the GATE and the ROUTER read are checked, plus two that guard a
boundary (G3/G12): `codebase.credentials` and `limits`. The rest of a policy
(prepush conventions, the rest of the codebase binding, free-text notes) is owned
by the code that reads it, and a tenant may carry keys this service does not know.

**`codebase.credentials` holds secret REFERENCES, never secrets** (G3). Each value
is `env:NAME` -- the credential provider (adapters/credentials_env.py) reads that
environment variable when a write needs it. A raw token pasted into policy.json
would be committed, pinned into every checkpoint (`_policy` is state) and hashed
into `_policy_version`, so anything that is not a reference is refused here,
before the run starts. The grammar lives in this module so the validator and the
provider cannot disagree about what a reference is.

**`limits` is closed-world** (G12): a key this service does not enforce is an
error, not ignored. `"runs_per_huor": 5` silently not limiting anything is worse
than a run refusing to start -- the tenant believes a budget exists. That is also
why `max_tokens_per_run` is refused rather than accepted: nothing enforces it yet.

Not a Pydantic model on purpose: the policy is a flattened, deep-merged dict
(_default + tenant + surface), and the errors should name the KEY as the tenant
wrote it.
"""
from __future__ import annotations

import re

SEVERITIES = frozenset({"low", "medium", "high", "critical"})
UNIT_INTERVAL = ("min_relevance_score", "min_rerank_score", "min_entailment_score")
STRING_LISTS = ("severity_allowlist", "allowed_actions", "risky_areas", "enabled_surfaces")

# `env:NAME`: the only secret reference there is today. A vault or SSM reference
# would be a second scheme here AND a second credential adapter.
CREDENTIAL_REF = re.compile(r"^env:([A-Za-z_][A-Za-z0-9_]*)$")
# limit key -> the window it counts over, in seconds. `nodes/resolve_tenant.py`
# enforces exactly these, so this table is also what "enforced" means.
LIMIT_WINDOWS_S = {"runs_per_hour": 3600, "runs_per_day": 86400}


def is_comment_key(key: object) -> bool:
    """`_note`-style keys are the policy files' comments (JSON has none)."""
    return isinstance(key, str) and key.startswith("_")


def credential_errors(codebase: object) -> list[str]:
    """Problems with `codebase.credentials`: each value must be an `env:NAME` ref (G3)."""
    if not isinstance(codebase, dict) or "credentials" not in codebase:
        return []
    creds = codebase["credentials"]
    if not isinstance(creds, dict):
        return [f"codebase.credentials must be an object of kind -> secret ref, "
                f"got {type(creds).__name__}"]
    errs = []
    for kind, ref in creds.items():
        if is_comment_key(kind):
            continue
        if not isinstance(ref, str) or not CREDENTIAL_REF.match(ref):
            # Never echo the value: if it is not a reference it may be the secret.
            errs.append(f"codebase.credentials.{kind} must be a secret reference like "
                        f"'env:GITHUB_TOKEN_{str(kind).upper()}', never a raw token")
    return errs


def limit_errors(limits: object) -> list[str]:
    """Problems with `limits`: known keys only, each a positive whole number (G12)."""
    if limits is None:
        return []
    if not isinstance(limits, dict):
        return [f"limits must be an object, got {type(limits).__name__}"]
    errs = []
    for key, value in limits.items():
        if is_comment_key(key):
            continue
        if key not in LIMIT_WINDOWS_S:
            errs.append(f"limits.{key} is not a limit this service enforces; "
                        f"known: {sorted(LIMIT_WINDOWS_S)}")
        elif isinstance(value, bool) or not isinstance(value, int) or value < 1:
            errs.append(f"limits.{key} must be a whole number >= 1, got {value!r}")
    return errs


def policy_errors(pol: dict) -> list[str]:
    """Every problem with the gate-relevant keys, as human-readable strings."""
    errs = []
    for key in UNIT_INTERVAL:
        if key not in pol:
            continue
        v = pol[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            errs.append(f"{key} must be a number, got {type(v).__name__} {v!r}")
        elif not 0.0 <= v <= 1.0:
            errs.append(f"{key} must be between 0 and 1, got {v} (a percentage?)")
    for key in STRING_LISTS:
        if key not in pol:
            continue
        v = pol[key]
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            errs.append(f"{key} must be a list of strings, got {v!r} -- a bare string "
                        f"would match by SUBSTRING and widen the rule")
    unknown = sorted(set(pol.get("severity_allowlist") or []) - SEVERITIES) \
        if isinstance(pol.get("severity_allowlist"), list) else []
    if unknown:
        errs.append(f"severity_allowlist has unknown severities {unknown}; "
                    f"known: {sorted(SEVERITIES)}")
    errs += credential_errors(pol.get("codebase"))
    errs += limit_errors(pol.get("limits"))
    return errs
