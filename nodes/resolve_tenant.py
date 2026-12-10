"""Resolve the tenant's policy and surface ONCE, at the head of the run.

Before this node existed, `build_graph()` took neither tenant nor surface, so
nothing between START and the gate ever called the `TenantStore`. A real run
returned state carrying `tenant` and `surface` but **no `_policy`** — which meant
`independent_review` fell back to its module constants and **every codebase was
gated by `_default`'s thresholds regardless of its own policy.json**. The
multi-tenant design was void at runtime while looking wired, because
`eval/demo_multitenant.py` passes `_policy` in by hand. (T14.)

Three deliberate choices here:

**It is a node, not a `build_graph(tenant, surface)` argument.** Running inside
the graph means the resolved policy lands in the checkpoint automatically, so a
run that pauses at the approval gate and resumes hours later is judged against
the policy it *started* with. If the tenant edits `policy.json` in between, the
resumed run does not silently mix versions. That is the substance of G8, and
binding at compile time would have thrown it away.

**Only serialisable values go into state.** `_policy` is a plain dict and
`_surface_name` is a string; the Surface *object* is resolved lazily by the nodes
that need it. Putting a class instance in a graph channel would add one more
unregistered type to the checkpoint-serialisation problem (T15), and a paused run
that cannot be deserialised destroys the durability the approval gate rests on.

**A surface the tenant has not enabled raises here, in the graph.** `app/main.py`
checks it too, but a check that lives only at the HTTP boundary is bypassed by
the scheduled job and by any future caller. Same reasoning as `execute`'s
in-node permission guard: put the check where the work happens.

**So is a tenant's run quota (G12).** `limits.runs_per_hour` / `runs_per_day` in
the surface's policy block are counted here, from the audit store, before any
evidence is fetched or any model called -- so the scheduled job, the CLI and the
API are all held to it, and a refused run costs nothing. Over quota raises
`QuotaExceeded` (the API answers 429 with Retry-After). What counts as a run is a
terminal audit record for this tenant and surface; a run REFUSED here (its
`failed` record names this node) did no work and is not counted, or every
refusal would extend the window it was refused for. Known blind spot: a run
paused at the approval gate has no terminal record yet, so it is counted once a
human answers it -- the per-caller API rate limit bounds how many can pile up.
"""
from __future__ import annotations

import hashlib
import json
import math
import uuid
from datetime import UTC, datetime, timedelta

import config
from errors import ConfigError, QuotaExceeded
from schemas.policy import LIMIT_WINDOWS_S, policy_errors

DEFAULT_TENANT = "_default"


def _content_version(obj: dict) -> str:
    """A short, order-independent content hash.

    Pinned into state for the policy AND the composed prompts, so an audit record
    (G6) or a run resumed hours later can state exactly which guardrail values and
    which prompt text it was judged by -- "the tenant's policy" is not an answer
    when the file is editable mid-run. A prompt is production configuration too.
    """
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


_policy_version = _prompt_version = _content_version


def _recorded_at(record: dict) -> datetime | None:
    """When an audit record was written, or None when it says nothing parseable."""
    try:
        when = datetime.fromisoformat(str(record.get("recorded_at")))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=UTC)


def _counts(record: dict, tenant: str, surface: str) -> bool:
    """Is this record a run of `tenant` on `surface` that got past this node?"""
    if record.get("tenant") != tenant:
        return False
    if (record.get("surface") or surface) != surface:
        return False
    error = record.get("error")
    return not (isinstance(error, dict) and error.get("node") == "resolve_tenant")


def recent_runs(tenant: str, surface: str, since: datetime, records=None) -> list[datetime]:
    """When each counted run of `tenant`/`surface` since `since` was recorded, oldest first.

    `records` is injectable for tests; by default the audit store (`config`).
    """
    out = []
    for record in config.audit_records() if records is None else records:
        if not _counts(record, tenant, surface):
            continue
        when = _recorded_at(record)
        if when is not None and when >= since:
            out.append(when)
    return sorted(out)


def enforce_limits(tenant: str, surface: str, limits: dict | None, *, now: datetime | None = None,
                   records=None) -> None:
    """Raise QuotaExceeded when a declared run quota is spent (G12). Absent = no limit.

    Retry-After is when enough of the oldest counted runs leave the window for
    one more to fit -- the soonest the same request can succeed, not a guess.
    """
    # Only the run QUOTAS are counted here; `max_tokens_per_run` caps one run's
    # model calls and is enforced around each call (nodes/_budget.py). Comment keys
    # and unknown keys never reach this point (policy_errors refused the latter).
    limits = {k: v for k, v in (limits or {}).items() if k in LIMIT_WINDOWS_S}
    if not limits:
        return
    now = now or datetime.now(UTC)
    history = recent_runs(tenant, surface,
                          now - timedelta(seconds=max(LIMIT_WINDOWS_S[k] for k in limits)),
                          records)
    for key, cap in sorted(limits.items()):
        window = timedelta(seconds=LIMIT_WINDOWS_S[key])
        inside = [t for t in history if t >= now - window]
        if len(inside) >= cap:
            retry = _retry_after(inside, cap, window, now)
            raise QuotaExceeded(f"tenant '{tenant}' has used its {key} quota for "
                                f"'{surface}' ({len(inside)}/{cap}); retry in {retry}s",
                                retry_after_s=retry)


def _retry_after(inside: list[datetime], cap: int, window: timedelta, now: datetime) -> int:
    """Seconds until enough of the oldest runs in `inside` leave `window` for one more."""
    frees_at = inside[len(inside) - cap] + window
    return max(1, math.ceil((frees_at - now).total_seconds()))


def resolve_tenant(state: dict, store=None, surface=None) -> dict:
    """Resolve policy AND prompts once, and pin both into state.

    Prompts are resolved here rather than in the LLM nodes so that they land in
    the checkpoint alongside the policy. That is what stops a resumed run from
    mixing versions — the substance of G8, and the reason this is a node.
    """
    surface_name = state.get("surface")
    if not surface_name:
        raise ValueError("resolve_tenant: state['surface'] is required")

    tenant = state.get("tenant") or DEFAULT_TENANT

    if store is None:                      # injectable for tests
        store = config.get_tenant_store()

    policy = store.policy(tenant, surface_name)
    # G11: a malformed bar or allowlist fails HERE, before any evidence is
    # fetched -- not as a TypeError in the gate, and not (worse) as a string
    # allowlist that matches by substring. See schemas/policy.py.
    problems = policy_errors(policy)
    if problems:
        raise ConfigError(f"tenant '{tenant}' policy for '{surface_name}' is invalid: "
                          + "; ".join(problems))

    enabled = policy.get("enabled_surfaces", [])
    if surface_name not in enabled:
        raise PermissionError(
            f"tenant '{tenant}' has not enabled surface '{surface_name}' "
            f"(enabled: {enabled})"
        )
    enforce_limits(tenant, surface_name, policy.get("limits"))

    # Which prompt node keys this surface needs. Resolved from the surface so a
    # new surface with different nodes needs no change here.
    if surface is None:
        surface = state.get("_surface")
        if surface is None:
            surface = config.get_surface(surface_name)

    node_keys = {
        "diagnosis": getattr(surface, "diagnosis_prompt", "diagnosis"),
        "judge": getattr(surface, "judge_prompt", "judge"),
    }
    prompts = {}
    for role, node in node_keys.items():
        # Missing prompts must fail HERE, before any model call and before the
        # human sees a gate — not deep inside generate_diagnosis.
        prompts[role] = store.prompt(tenant, surface_name, node)

    return {
        # Minted here, not in the audit sink, so every record written for this
        # run carries the same id -- a denial recorded by await_approval and a
        # completion recorded by the audit node are the same run (G6).
        "_run_id": state.get("_run_id") or str(uuid.uuid4()),
        "_policy": policy,
        "_surface_name": surface_name,
        "_policy_version": _policy_version(policy),
        "_prompts": prompts,
        "_prompt_version": _prompt_version(prompts),
    }
