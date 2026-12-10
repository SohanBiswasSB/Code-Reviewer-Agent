"""Validation for the gate-relevant part of a tenant policy (G11).

A policy is hand-edited JSON, and before this nothing checked its shape. The
failure that motivates it is quiet rather than loud: `"min_relevance_score":
"0.75"` (a string) compares as a TypeError deep in `independent_review`, but
`"severity_allowlist": "low"` (a string, not a list) makes `"low" in "low"` true
AND `"lo" in "low"` true -- membership on a string is substring, so a typo widens
the allowlist instead of failing. A bar written as 75 instead of 0.75 makes every
run escalate forever, which is the inert-surface shape this project keeps finding.

Only the keys the GATE and the ROUTER read are checked, plus three that guard a
boundary (G3/G12): `codebase.credentials`, `codebase.logs` and `limits`. The rest of a policy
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
than a run refusing to start -- the tenant believes a budget exists. Two kinds of
limit exist, each enforced where its work happens: the run QUOTAS
(`LIMIT_WINDOWS_S`, counted at run start by `nodes/resolve_tenant.py`), and the
per-run TOKEN budget `max_tokens_per_run` (`RUN_BUDGETS`, enforced around every
model call by `nodes/_budget.py`). The token budget used to be refused here, on
purpose, because nothing enforced it; it is accepted now that something does.

**`codebase.logs` names WHERE a tenant's log export lives, never how to get in**
(log_review's S3 source, adapters/source_s3logs.py). Closed-world: only `bucket`
and `prefix`, each optional (the deployment's CRA_LOG_BUCKET / CRA_LOG_PREFIX
fill in) and, when present, a non-empty string. The bucket must be a bare S3
bucket name -- `s3://bucket` or a URL is a different string the source would
splice into a key -- and neither value may carry anything credential-shaped (an
access key id, a secret-shaped token, `user:pass@`, a presigned query): access
comes from the standard AWS credential chain, so a credential here is a leak
into git, every checkpoint and `_policy_version`, never a configuration. The
source still checks the shape at read time, as defence in depth.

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
# `codebase.logs` (log_review's S3 export). A bare S3 bucket name, per AWS's
# naming rules: lowercase letters, digits, dots and hyphens, 3-63 characters --
# which by construction admits no scheme, no slash and no uppercase key id.
LOGS_KEYS = frozenset({"bucket", "prefix"})
S3_BUCKET = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")
# What a credential looks like inside a prefix: a URL scheme, `user:pass@`, a
# presigned-URL query, or an AWS access key id...
CREDENTIAL_SHAPES = re.compile(r"://|@|\?|X-Amz-|(?:AKIA|ASIA|AGPA|AIDA|AROA)[A-Z0-9]{16}")
# ...or a secret-shaped run: 40+ base64 characters mixing upper case, lower case
# and digits (an AWS secret access key is 40 of them). The mix is required so a
# long lowercase path like `aws/logs/exports/cloudwatch/service/daily` passes.
SECRET_RUN = re.compile(r"[A-Za-z0-9/+=]{40,}")


def _looks_secret(value: str) -> bool:
    """A credential shape, or a mixed-case-and-digit run as long as a secret key."""
    if CREDENTIAL_SHAPES.search(value):
        return True
    return any(re.search(r"[A-Z]", run) and re.search(r"[a-z]", run) and re.search(r"\d", run)
               for run in SECRET_RUN.findall(value))
# limit key -> the window it counts over, in seconds. `nodes/resolve_tenant.py`
# enforces exactly these, so this table is also what "enforced" means.
LIMIT_WINDOWS_S = {"runs_per_hour": 3600, "runs_per_day": 86400}
# Limits that cap ONE run rather than count runs. `max_tokens_per_run`: prompt +
# completion tokens across every model call of the run, from each call's own
# `usage` (G12). `nodes/_budget.py` enforces it; a run that spends it escalates.
RUN_BUDGETS = frozenset({"max_tokens_per_run"})
KNOWN_LIMITS = frozenset(LIMIT_WINDOWS_S) | RUN_BUDGETS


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


def _logs_value_errors(key: str, value: object) -> list[str]:
    """Problems with one `codebase.logs` value. Never echoes it: it may be a secret."""
    if not isinstance(value, str) or not value.strip():
        return [f"codebase.logs.{key} must be a non-empty string, got "
                f"{type(value).__name__ if not isinstance(value, str) else 'an empty one'}"]
    if _looks_secret(value):
        return [f"codebase.logs.{key} looks like a URL or carries a credential; name the "
                f"location only -- access comes from the AWS credential chain"]
    if key == "bucket" and not S3_BUCKET.match(value):
        return ["codebase.logs.bucket must be a bare S3 bucket name (lowercase letters, "
                "digits, '.' and '-', 3-63 characters), not an s3:// URI or a path"]
    return []


def logs_errors(codebase: object) -> list[str]:
    """Problems with `codebase.logs`: optional; `bucket`/`prefix` only, each a
    non-empty string with nothing credential-like (see the module docstring)."""
    if not isinstance(codebase, dict) or codebase.get("logs") is None:
        return []
    logs = codebase["logs"]
    if not isinstance(logs, dict):
        return [f"codebase.logs must be an object with `bucket` and/or `prefix`, "
                f"got {type(logs).__name__}"]
    errs = []
    for key, value in logs.items():
        if is_comment_key(key):
            continue
        if key not in LOGS_KEYS:
            errs.append(f"codebase.logs.{key} is not a key this service reads; "
                        f"known: {sorted(LOGS_KEYS)} (credentials never go here)")
        else:
            errs += _logs_value_errors(key, value)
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
        if key not in KNOWN_LIMITS:
            errs.append(f"limits.{key} is not a limit this service enforces; "
                        f"known: {sorted(KNOWN_LIMITS)}")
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
    errs += logs_errors(pol.get("codebase"))
    errs += limit_errors(pol.get("limits"))
    return errs
