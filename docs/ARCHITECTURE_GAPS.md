# Architecture review — gaps found (v1 recheck)

Honest audit of the current design/skeleton. P0 = would bite in production or breaks the
multi-tenant promise; P1 = needed before real use; P2 = hardening. Each: gap → risk → fix.

## P0 — must close

### G1. Retrieval is not tenant-scoped  → cross-codebase leakage
`Retriever.retrieve(query, k)` has no namespace. With many codebases sharing one index,
Project A's diagnosis could retrieve and **cite Project B's code**. Grounding is the whole
safety story, so this is critical.
**Fix:** add `namespace` (per-codebase, from `policy.codebase`) to the port + every adapter;
ingest writes per-codebase namespaces/collections. *(port signature updated in this pass.)*

### G2. Surfaces don't actually drive the graph  → plug-and-play is half-wired
The graph calls `nodes.classify` directly; the active `Surface`'s own
`classify`/`build_query`/`source`/`sink` are never invoked. Surfaces are currently
decorative.
**Fix:** inject the resolved surface into state; nodes delegate to it (source, query,
classify, prompt keys, sink). *(delegation hook added to `classify` in this pass; the
diagnose/fetch/execute nodes still need the same treatment.)*

### G3. Per-tenant credentials + API authN/Z are missing
One shared `GITHUB_TOKEN`; `/run/{surface}` has no caller authentication and doesn't check
the tenant. Any caller could run any tenant against any repo, with one blast-radius token.
**Fix:** a `CredentialProvider` port that resolves a **secret ref** from `policy.codebase`
(never a raw token in config); authenticate the caller and authorize caller→tenant on `/run`.
*(port added; `/run` now enforces `enabled_surfaces`.)*
**DONE 2026-12-10.** Every /v1 route needs `Authorization: Bearer <key>` (`/healthz`
open). Keys are stored as sha256 only in `CRA_API_KEYS_FILE` (default
`<CRA_DATA_DIR>/api_keys.json`), managed with `python -m app.api_keys add|list|revoke`;
no keys = every call 401, with no off switch. Each key names the tenants it may run
and, separately, approve for: `/run` checks the body's tenant, `/approve` and
`/runs/{id}` the paused run's own tenant (403). `requested_by` / `decided_by` reach
the audit record. Credentials: the `env` CredentialProvider resolves
`codebase.credentials.<kind> = "env:NAME"` (the policy schema refuses a raw token);
the approver's token still wins. The GitHub OAuth flow is built (2026-12-10:
`/v1/auth/github/start` + `/callback`, signed single-use state, token stored on the paused
run, only the linker may approve the post). Still: TLS in front (bearer keys and the
OAuth exchange travel over it).

### G4. Log surface can't feed raw logs to an LLM  → detectors not wired
A day of logs is ~2M lines. The `Detector` port exists but nothing uses it. Without a
**detect → aggregate → sample** stage, the log surface is infeasible.
**Fix:** log-review evidence pipeline = rule-based detectors first (cheap), aggregate,
sample only the candidates into `diagnose`. Register detectors like adapters.

### G5. PII / secrets leave the trust boundary to the LLM provider
Logs contain PII (emails, mobiles) and code may contain secrets. Nothing redacts before the
LLM call. Data-governance + injection surface.
**Fix:** a redaction stage (regex + allowlist) on evidence before any provider call; make it
a port so tenants can tune it.

## P1 — before real use

### G6. No audit trail
For an agent that takes actions, there's no immutable record of *what was decided, on what
evidence, cited at what scores, approved by whom, posted where*. Can't debug or prove.
**Fix:** an `AuditSink` port; write one record per run (inputs, route, diagnosis, booleans,
approver identity, action result). *(port added.)*

### G7. No idempotency  → re-runs double-post
Re-running code review on the same PR, or the daily job twice, re-posts comments / re-emits
reports. `execute` posts verbatim with no "already done" guard.
**Fix:** idempotency key = (tenant, surface, target, content-hash); check before `execute`.
**DONE 2026-12-10.** `tools/idempotency.py`: key = (tenant, surface, target, sha256 of
the exact approved action), checked in `execute` AFTER its approval guard and before
the sink. A key already posted returns the earlier result with `duplicate_of` (audit
outcome `duplicate`). The ledger (`CRA_DATA_DIR/idempotency/<tenant>.jsonl`) writes
`pending` before the post, `posted` after, `released` if the sink raised; a key left
`pending` (a crash mid-post) raises `ActionInDoubt` rather than posting on a guess --
at worst a missed post a human is told about, never a silent double post. Operator
CLI: `python -m tools.idempotency --tenant T --list | --release KEY --reason ...`.
Four gate tasks pin it.

### G8. Resume can use a *different* prompt/policy than the run started with
`await_approval` suspends; a human resumes hours later. If the tenant edited prompts/policy
meanwhile, the resumed run mixes versions.
**Fix:** snapshot the resolved prompt+policy (+ a version id) into the checkpointed state at
run start; pin it for the whole run.

### G9. No failure handling / fallback edges  → a node error kills the run
The graph has no error edges. If fetch/retrieval/LLM fails, there's no retry/backoff, no
fallback to `human_review`, no dead-letter.
**Fix:** per-node failure policy; on unrecoverable error route to `human_review` with the
error captured; retry transient calls with backoff + a circuit breaker.
**PARTLY DONE.** Transient model calls retry with backoff (`with_retry`, 2026-09). Since
2026-11-17 a crashed run is no longer invisible: `app/graph.py::_traced` writes an audit
record with outcome `failed` (or `interrupted`), naming the node and the guarded error, then
re-raises -- invariant 9 now holds for crashes. A CLI review left at the gate with no
terminal is recorded as `abandoned`.
**DONE 2026-12-10.** Failure edges: a classified error (`ProviderError`, `EvidenceError`,
`ConfigError`, `StorageError`) in fetch_evidence .. independent_review routes the run to
`audit` with `_error {node, family, guarded message}` and outcome `escalated_on_error` --
an error can only escalate, never reach the gate. Bugs (TypeError, AttributeError...),
Ctrl-C, PermissionError (incl. quota), resolve_tenant, and everything from the gate on
still raise and are recorded `failed`/`interrupted`. Circuit breaker in `with_retry`
(`CRA_BREAKER_FAILURES` / `CRA_BREAKER_COOLDOWN_S`): counts failed calls, fails fast
while open, one half-open trial after the cooldown.

### G10. Corrective-RAG loop (#7) has no cap  → infinite-loop / cost risk
`reject_retrieve_more` re-retrieves; without a max-iteration counter it can loop forever.
**Fix:** `max_retrieve_iters` in state + policy; escalate to human when exhausted.

### G11. enabled_surfaces + policy schema not validated
A typo'd `policy.json` key or a surface a tenant hasn't enabled fails silently at runtime.
**Fix:** validate policy against a schema at load/onboarding (fail fast); `/run` rejects a
surface not in the tenant's `enabled_surfaces`. *(enabled_surfaces check added.)*
**DONE for the gate and router keys (2026-11-17)**, `schemas/policy.py`: the thresholds must
be numbers in 0..1, the allowlists and `risky_areas` lists of strings (a bare string matches
by SUBSTRING, so a typo would widen the rule), severities known. `resolve_tenant` raises
`ConfigError` before any evidence is fetched; `doctor` reports it as FAIL. Keys owned by
other code (prepush, codebase) are validated by that code.

## P2 — hardening
- **G12.** No cost/token budget or per-tenant rate limiting → runaway cost; add budgets + limits.
  **PARTLY DONE 2026-12-10:** per-tenant `limits.runs_per_hour/day` (in the surface block)
  enforced in resolve_tenant (`QuotaExceeded` -> 429 + Retry-After), and a per-caller API
  rate limit (`CRA_API_RATE_PER_MIN`, default 30, per process). **DONE** with
  `limits.max_tokens_per_run` (a spent budget never starts a call; the crossing call
  escalates; `token_usage` in the audit record). Remaining caveat: a run paused at the
  gate counts toward the run quota only once answered.
- **G13.** No human-notification channel (Slack/email) + no approver authZ (who may approve
  for tenant A?) → add a `Notifier` port + approval authorization. *(Notifier port added.)*
  **DONE 2026-12-10:** a separate approve permission per key, checked against the paused
  run's tenant; `Notifier` adapters `log` (default, an `approval.requested` activity
  event) and `webhook` (`CRA_NOTIFY_WEBHOOK_URL`), called at the gate from the API and the
  CLI; the payload carries no comment text, evidence or tokens.
- **G14.** Tenant prompts fully replace `_default` (no inheritance) → add `{{include _default}}`
  so tenants write only their delta.
- **G15.** No prompt/policy cache + reload strategy (fs read per request; edits need a bust).
  **DONE 2026-12-10:** cached per path by (mtime_ns, size, inode), so an edit is picked up on
  the next request; unparseable JSON is never cached; an invalid policy is still rejected at
  run start (G11). Gap: an edit with the same size and inode within one mtime tick.
- **G16.** (**DONE 2026-12-10**: one-shot compose services under the `jobs` profile, docs/DEPLOY.md)
  Scheduled log job shares web workers → run it as its own RunTask/queue (already the
  intended run mode; keep them isolated).
- **G17.** Capability eval (diagnosis quality) still absent — safety-gate suite only.

## Closed in this pass
Retriever `namespace` param (G1 port), `Surface` delegation hook in `classify` (G2 start),
`CredentialProvider`/`AuditSink`/`Notifier`/`InputGuard` ports (G3/G5/G6/G13), and
`enabled_surfaces` enforcement on `/run` (G11). The rest are tracked in ROADMAP.md.
