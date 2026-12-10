# Deploying the Code Reviewer Agent

How to run the agent as a service on one host (T31, G16). Read `CLAUDE.md`'s
invariants first. Two of them shape everything on this page:

- **Invariant 11: the checkpointer is required, and in production it is Postgres.**
  A paused run is persisted state. Never use SQLite or a file on ephemeral disk.
- **Invariant 10: a suspended thread is a pending human approval and never expires.**
  Retention jobs may only evict finished threads.

## The target

```
                tailnet only (no public ingress until the gaps below are closed)
   ┌──────────────────────────────────────────────────────────────────────┐
   │  GPU host                               app host (can be the same box)│
   │  model server (LM Studio / vLLM)  <──  app: ONE uvicorn worker       │
   │  bound to its tailnet IP                  127.0.0.1:8000 <- tailscale serve (TLS)
   │                                          postgres:17 (checkpoints)    │
   │                                          volume /data (var/)          │
   │                                          monitor 127.0.0.1:8765 <- tailscale serve
   │                                          jobs: one-shot containers    │
   └──────────────────────────────────────────────────────────────────────┘
```

- **The model server runs privately on the GPU host** and is reached over a
  tailnet, never a public IP. LM Studio has no authentication. It is **not** in
  `compose.yaml`. Point the app at it with `LMSTUDIO_BASE_URL`. If the server sits
  behind an authenticating OpenAI-compatible gateway, use the gateway's `https://`
  URL and set `LMSTUDIO_API_KEY` too.
- **The app runs as one uvicorn worker** (`Dockerfile` `CMD`). Every request must
  share one checkpointer and one T29 run lock. `/v1/approve` checks that a run is
  still waiting and resumes it under a single hold of that lock, which is the
  only reason an approval cannot run twice. To scale, add a machine with its own
  model server. Never add workers.
- **Postgres is required.** It is the `postgres` service, pinned to major version
  17, with a named volume and no published port.
- **`var/` is a persistent volume** (`cra-data` mounted at `/data`, with
  `CRA_DATA_DIR=/data`). It holds audit records, traces, the activity log, the
  retrieval index, written reviews, API keys (sha256 only) and the run lock.
  Treat it as sensitive: it holds evidence-derived text.
- **Scheduled jobs run as one-shot containers** under the `jobs` profile and
  never share the web worker (G16).
- **The monitor is reachable only over the tailnet.** It binds the host's
  loopback, and `tailscale serve` exposes it to the tailnet.
- **TLS comes from `tailscale serve`** on the host, which provides tailnet-only
  HTTPS with automatic certificates. Compose contains no TLS terminator. The API
  is published on the host's `127.0.0.1` only, so nothing is reachable from
  outside the tailnet.

## Files

| File | What it is |
|---|---|
| `Dockerfile` | One image for the API, the monitor and the jobs. Python 3.14.7 slim (pinned by digest), `requirements.txt` with `requirements-lock.txt` as constraints, CPU-only torch, git, non-root user `cra` (uid 10001), `/data` volume, healthcheck on `/healthz`, one worker. |
| `compose.yaml` | `postgres` and `app` by default. The `monitor` profile adds `monitor`. The `jobs` profile adds `prune-checkpoints`, `prune-activity` and `daily-log-review`. |
| `.dockerignore` | Keeps `var/`, `.env*`, keys, chat archives, `.git`, caches, tests and docs out of the image. |
| `scripts/compose_restart_proof.sh` | The end-to-end restart proof on the real compose stack. |
| `scripts/pg_proof.sh` | Runs `pytest -m needs_postgres` against a throwaway Postgres. |

**Image size:** about **2.25 GB** unpacked (measured on linux/arm64, 2026-12-10).
torch alone is 659 MB, and the dependency layer is 1.49 GB. torch and
sentence-transformers are in `requirements.txt` because `import config` imports
every adapter, and the reranker and NLI adapters import them at module level
(CLAUDE.md, imports-at-top). The default PyPI torch on x86_64 bundles the CUDA
runtime, adding several GB that nothing here uses. The in-process models are off
by default (`RERANKER=none`, `ENTAILER=lexical`), so the image installs the CPU
wheel. To get a CUDA build, rebuild with
`--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128` (or whichever
CUDA wheel index applies).

## First deployment

On the app host, with Docker Engine and the compose plugin installed and the
host already on the tailnet:

```bash
git clone <repo> && cd Code_Reviewer_Agent
cp .env.example .env && chmod 600 .env      # then edit it; see "Environment" below
openssl rand -hex 24                         # paste as POSTGRES_PASSWORD in .env

docker compose build
docker compose up -d --wait                  # postgres healthy, then app healthy
curl -s http://127.0.0.1:8000/healthz        # {"success":true,...,"data":{"ok":true}}

# Can the app reach the model server and resolve its tenants?
docker compose exec app python -m app.doctor
```

### API keys

Every `/v1` call needs an API key (G3). `/healthz` does not. Keys live in
`/data/api_keys.json` on the volume. Only each key's sha256 is stored, and the
key itself is printed **once**:

```bash
docker compose exec app python -m app.api_keys add --caller ci-bot --tenants merger_app
docker compose exec app python -m app.api_keys add --caller sohan \
    --tenants merger_app,milesone --approve merger_app,milesone
docker compose exec app python -m app.api_keys list
docker compose exec app python -m app.api_keys revoke --caller ci-bot
```

Callers send `Authorization: Bearer <key>`. `--tenants` controls which tenants a
caller may run. `--approve` controls which tenants it may answer the approval
gate for. Keep these separate: the bot that opens a review should not be the one
that approves it. With no keys configured, every `/v1` call returns 401. There
is no "auth off" switch.

```bash
curl -s -X POST https://<app-host>.<tailnet>.ts.net/v1/run/code_review \
  -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"tenant": "merger_app", "target": "main...HEAD"}'
```

### TLS and tailnet exposure

```bash
# API: HTTPS on the tailnet name, proxied to the loopback-published port.
sudo tailscale serve --bg --https=443 http://127.0.0.1:8000
# Monitor (optional): run it, then expose it to the tailnet on its own port.
docker compose --profile monitor up -d monitor
sudo tailscale serve --bg --https=8765 http://127.0.0.1:8765
tailscale serve status
```

Do **not** use `tailscale funnel`, and do not add a public reverse proxy. Public
ingress, for example GitHub webhooks, has to wait until the API's authorisation
story has been reviewed for internet exposure (see "Not production-ready").

The monitor uses `network_mode: host` because `app/monitor.py` binds `127.0.0.1`
and refuses anything else. In a container, that loopback must be the host's own.
This is Linux behaviour. On Docker Desktop you must enable host networking before
the page is reachable from the Mac. The monitor mounts the volume read-only.

## Environment

The operator's `.env` (gitignored and dockerignored, mode 600) is the only place
secrets live. Compose reads it twice: as the containers' `env_file`, and for
`${...}` interpolation in `compose.yaml`. Compose **fixes** two values, and these
override anything in `.env`:

| Fixed by compose | Value | Why |
|---|---|---|
| `DATABASE_URL` | `postgresql://cra:${POSTGRES_PASSWORD}@postgres:5432/cra` | Invariant 11. A placeholder copied from `.env.example` must never win. |
| `CRA_DATA_DIR` | `/data` | The persistent volume, never the container's ephemeral layer. |

Values you set in `.env`:

| Variable | Notes |
|---|---|
| `POSTGRES_PASSWORD` | **Required.** Use a URL-safe value (`openssl rand -hex 24`), because it is spliced into `DATABASE_URL` as-is. Postgres stores it in its volume on first start; changing it later needs `ALTER USER` as well. |
| `LMSTUDIO_BASE_URL` | The model server's `/v1` URL. Use its tailnet IP (MagicDNS names may not resolve inside a container) or the gateway's `https://` URL. |
| `LMSTUDIO_API_KEY` | Only for an authenticating gateway. Sent as a Bearer token, so use https only. |
| `CRA_PLATFORM`, `CRA_PROFILE` | Which platform and model profile the server runs. The GPU host's profile is **still to be decided** (see below). |
| `LLM_PROVIDER` | `lmstudio`. The `openai` adapter is stubbed. |
| `RETRIEVER`, `EMBEDDER`, `VECTOR_INDEX` | `indexed` / `lmstudio` / `local`. The index lives in `/data/index/` (see "Tenants and indexes"). |
| `RERANKER`, `ENTAILER` | `none` and `lexical` (the defaults). `cross_encoder` loads a model from the HF cache, and the image ships no models. |
| `GITHUB_TOKEN_<T>` | Per-tenant credentials, referenced from `tenants/<t>/policy.json` as `env:GITHUB_TOKEN_<T>` (G3). The approver's own token still wins (invariant 8). |
| `CRA_NOTIFIER`, `CRA_NOTIFY_WEBHOOK_URL` | Approval notifications (G13). The webhook URL is a secret. |
| `CRA_LOG_BUCKET`, `CRA_LOG_PREFIX` | log_review's export bucket and key prefix (default `daily`), used only by a tenant whose policy declares no `codebase.logs`. See "`daily-log-review`". |
| `AWS_REGION`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | Only where no instance/task role is available; boto3's standard chain reads them. Read-only S3 access, nothing else. |
| `CRA_API_RATE_PER_MIN` | Per-caller rate limit (default 30). |
| `CRA_ENV` | `prod`. It is recorded on every activity entry. |
| `CRA_AUDIT`, `CRA_TRACE`, `CRA_GUARD`, `CRA_ACTIVITY` | Leave them at their real defaults (`jsonl`, `jsonl`, `regex`, `jsonl`). The `null` variants are for tests only. |

Compose-only knobs: `CRA_HTTP_PORT` (host loopback port, default 8000),
`CRA_MONITOR_PORT` (default 8765) and `CRA_ENV_FILE` (default `.env`; the proof
script points it elsewhere).

## The model server

The model server is not part of this deployment, and it has two open decisions:

- **Which host profile.** It is either an RTX 5090 box or a DGX Spark. The Mac
  Studio `studio` profile (LM Studio + MLX, CLAUDE.md) is the only one measured.
  A profile for the chosen GPU host still has to be written in
  `adapters/platforms/` and measured the same way, including context budget,
  residency, and whether the diagnosis model can terminate its JSON at
  temperature 0.
- **vLLM is unverified.** The adapter has only ever talked to LM Studio. vLLM
  serves the same OpenAI-compatible API, but its structured-output path with this
  project's JSON schemas has never been exercised. The LM Studio adapter's
  crash-retry allowlist also matches LM Studio's error text specifically.

Whichever server runs it, bind it to the tailnet interface only, and confirm with
`docker compose exec app python -m app.doctor` that the configured model ids are
loaded.

## Tenants and indexes

Tenant policies and prompts (`tenants/`) are baked into the image. They are
configuration, not secrets, and a policy change ships as a new image. The
retrieval index is run data, so it lives on the volume, in
`/data/index/<namespace>/`. Build it by mounting the tenant's checkout read-only
into a one-shot container:

```bash
docker compose run --rm -v /srv/repos/merger:/repos/merger:ro \
  -e CRA_CODEBASE_ROOT=/repos/merger app \
  sh -c 'git config --global --add safe.directory /repos/merger && \
         python -m tools.ingest --tenant merger_app --root /repos/merger'
```

Ingest calls the embedder on the model server and takes the T29 run lock, which
lives on the shared volume, so it waits for any review that is running.

The **only review path that works end to end today** is the local one: the
`git_local` source with the `review_file` sink, which writes to
`/data/reviews/`. GitHub's network calls are still stubbed. To serve local
reviews over the API, mount the checkout the same way on the `app` service and
set `CRA_SOURCE_CODE_REVIEW=git_local`, `CRA_SINK_CODE_REVIEW=review_file` and
`CRA_CODEBASE_ROOT`.

## Scheduled jobs (G16)

Each job is a one-shot container that runs on the same image and volume and then
exits. The arguments after the service name replace the default, and for the
prune jobs **the default is a dry run**. Deleting has to be asked for with `--apply`.

```bash
docker compose --profile jobs run --rm prune-checkpoints --keep-days 30           # dry run
docker compose --profile jobs run --rm prune-checkpoints --keep-days 30 --apply
docker compose --profile jobs run --rm prune-activity --keep-days 90 --apply
docker compose --profile jobs run --rm daily-log-review                           # yesterday, UTC
docker compose --profile jobs run --rm daily-log-review --date 2026-09-01 --tenant milesone
```

Example host crontab (`crontab -e` as the deploying user, in the repo directory):

```cron
CRON_TZ=UTC
15 3 * * *  cd /srv/Code_Reviewer_Agent && docker compose --profile jobs run --rm prune-checkpoints --keep-days 30 --apply >> /var/log/cra-jobs.log 2>&1
30 3 * * 0  cd /srv/Code_Reviewer_Agent && docker compose --profile jobs run --rm prune-activity --keep-days 90 --apply >> /var/log/cra-jobs.log 2>&1
30 4 * * *  cd /srv/Code_Reviewer_Agent && docker compose --profile jobs run --rm daily-log-review >> /var/log/cra-jobs.log 2>&1
```

`prune-checkpoints` keeps invariant 10 on Postgres: the needs_postgres test
proves it. It finds candidates in the audit store, re-checks live state, and
**keeps** any thread still parked at the gate, even one that has a terminal audit
record and zero retention.

### `daily-log-review`

Runs yesterday's (UTC) CloudWatch->S3 log export through the `log_review` surface
for every tenant whose policy enables it (`--tenant` for one, `--date` for
another finished day; today and later are refused, since a partial day would be
recorded as that day's review). Schedule it **after** the CloudWatch export task
for the day has finished -- the 04:30 UTC line above assumes an export that lands
shortly after midnight; move it if yours runs later.

- **A run that reaches the approval gate is left paused** in Postgres
  (invariant 10) and the configured Notifier is told (`CRA_NOTIFIER`, G13).
  Answer it with `POST /v1/approve` and the thread id `daily-<tenant>-<date>`.
  Nothing is ever approved by the job. An approved run writes the report to
  `/data/reports/<tenant>/<date>.{json,md}`.
- **Safe to rerun.** A day that is pending or reviewed starts nothing ("already
  pending" / "already reviewed", no second notice). A day that failed
  (`escalated_on_error`, e.g. the export had not landed yet) is retried as a new
  thread `daily-<tenant>-<date>-r2`, up to 5 attempts.
- **Requires `DATABASE_URL`** (compose sets it): without a durable checkpointer
  the paused run would vanish when the container exits, so the job refuses to start.
- **Exit codes:** 0 ok (paused, ended, or already done), 1 at least one tenant
  escalated on an error / was refused / ran out of attempts, 2 usage (bad date,
  unknown tenant, no `DATABASE_URL`, `log_review` not in `SURFACES`), 75 the run
  lock stayed busy (T29; rerun later).

**Where the logs are read from.** Per tenant, `codebase.logs.bucket` and
`codebase.logs.prefix` in its `policy.json`; otherwise `CRA_LOG_BUCKET` and
`CRA_LOG_PREFIX` (default `daily`) from `.env`. The day is
`s3://<bucket>/<prefix>/<YYYY-MM-DD>/`, or put `{date}` in the prefix for
another layout (`exports/{date}/backend`). Two tenants may not both fall back
to `CRA_LOG_BUCKET`: they would review each other's logs, so the job refuses
them until each declares its own bucket. Objects may be gzip (CloudWatch's
`.gz`) or plain text; the service name is taken from the key
(`<task-id>/ecs/<container>/<task-id>/000000.gz` -> `<container>`).

**AWS credentials** come from boto3's standard chain and never from the policy,
the image or `compose.yaml`: on EC2, the instance role (set the IMDSv2 hop limit
to 2 so a container can reach it); otherwise `AWS_ACCESS_KEY_ID` /
`AWS_SECRET_ACCESS_KEY` / `AWS_REGION` in `.env`. The role needs read-only access
and nothing more:

```json
{"Version": "2012-10-17", "Statement": [
  {"Effect": "Allow", "Action": "s3:ListBucket",
   "Resource": "arn:aws:s3:::<bucket>",
   "Condition": {"StringLike": {"s3:prefix": ["<prefix>/*"]}}},
  {"Effect": "Allow", "Action": "s3:GetObject",
   "Resource": "arn:aws:s3:::<bucket>/<prefix>/*"}
]}
```

Add `kms:Decrypt` on the bucket's key if it uses SSE-KMS. A refused or missing
bucket fails the run as a configuration error, throttling or an S3 outage as a
provider error, and a day with no export objects as an evidence error -- all
three are recorded as `escalated_on_error` and make the job exit 1, never a
quiet day.

## Backup and restore

Back up **both** stores together. Postgres holds the paused approvals. The volume
holds the audit store, which is the index the prune job trusts, plus the API keys
and the written reviews.

```bash
mkdir -p backups && TS=$(date -u +%Y%m%dT%H%M%SZ)
docker compose exec -T postgres pg_dump -U cra -d cra -Fc > "backups/pg-$TS.dump"
# Streamed through stdout, as the service user that owns /data (api_keys.json is 0600).
docker compose run --rm --no-deps -T --entrypoint tar app czf - -C /data . > "backups/var-$TS.tgz"
```

Both backups are as sensitive as `var/`. Encrypt them before they leave the host.

Restore into a stopped app:

```bash
docker compose stop app
docker compose exec -T postgres pg_restore -U cra -d cra --clean --if-exists < backups/pg-<TS>.dump
docker compose run --rm --no-deps -T --entrypoint tar app xzf - -C /data < backups/var-<TS>.tgz
docker compose up -d --wait app
```

**Restoring an older Postgres can resurrect approvals that were already
answered.** A thread that was paused at backup time and executed afterwards is
paused again after the restore, and `/v1/approve` would run it a second time.
Before accepting approvals after a restore, list the paused threads
(`GET /v1/runs/<id>`) and compare them with the audit records written after the
backup.

## Upgrading

1. On a development machine, run `python check.py` on the new revision. It is
   the gate: GitHub Actions is disabled on purpose, so nothing else runs the
   suite. If `requirements.txt` changed anything under langgraph, its checkpoint
   serialiser or psycopg, also run `scripts/pg_proof.sh`.
2. Take a backup (above).
3. On the host: `git pull && docker compose build && docker compose up -d --wait`.
   One worker means a few seconds of 503 or connection refused while the
   container is replaced. Paused approvals survive this, because the restart
   proof replaces the app container and restarts Postgres.
4. **Postgres minor versions** are picked up with `docker compose pull postgres &&
   docker compose up -d --wait postgres`. The app's connection pool reconnects
   without a restart (the restart proof covers this). A **major** version bump (a
   different `postgres:NN` tag) needs a dump and restore into a fresh volume.
   Never point a new major at the old data directory.
5. **The Python base image** is pinned by digest in the `Dockerfile`. Bump it on
   purpose, together with the conda environment that `check.py` passes on.

## The restart proof (T31, T3's open half)

Before this, the Postgres checkpointer had never met a real Postgres. Two
repeatable proofs now exist, and both run offline: stub LLM, demo retriever, a
real git repository through the real `git_local` source, and the real graph.

```bash
scripts/pg_proof.sh   # throwaway postgres:17, then pytest -m needs_postgres, then removed
```

`tests/test_postgres_checkpointer.py` (deselected by default, like needs_server)
runs each phase in a **separate process** through `app.deps.open_checkpointer()`
with `LANGGRAPH_STRICT_MSGPACK=true`. One process starts a run and leaves it
paused at the gate. A second process reads it back and gets `Diagnosis` and
`ReviewResult`, not `dict` (T15). A third resumes it, and the approval executes,
writing one review. A fourth resume finds nothing waiting. Exactly one review
file and one `executed` audit record exist at the end. A second test runs
`jobs.prune_checkpoints --keep-days 0 --apply`. It evicts the finished thread
and keeps the pending one, even though that one was given a forged terminal
audit record.

```bash
docker compose build && scripts/compose_restart_proof.sh
```

This runs the whole stack as compose project `cra-proof` (its own volumes, a
random password, torn down on exit). It creates an API key, then
`POST /v1/run/code_review` pauses a run. It replaces the app container
(`--force-recreate`) and restarts Postgres under the running app. After that,
`GET /v1/runs/<id>` still shows the run awaiting approval, `POST /v1/approve`
returns `executed`, and a second approve returns 409. Exactly one review exists
on the volume. Finally the three jobs run as one-shot containers.

## Not production-ready yet

- **G3 / G13 (caller authN/Z, approver authZ):** API keys, tenant scoping, a rate
  limit and approval notifications are landing now. Until that work is reviewed
  and closed in the trackers, keep the API tailnet-only.
- **GitHub mode does not work.** The four network calls in
  `tools/github_client.py` are stubbed, so PR-comment reviews cannot run. Local
  review (`git_local` with `review_file`) works.
- **log_review has not met a real bucket yet.** The S3 read and the daily job
  are implemented and tested offline (botocore's Stubber); the first run needs
  the export bucket, the read-only role above, and an ingested index for the
  tenant's retrieval namespace.
- **No model-server profile for the chosen GPU host, and vLLM is unverified**
  (see "The model server").
- **G17: there is no capability eval.** The gate suite proves the guardrails
  hold. Nothing yet measures whether the diagnoses are good. T32 (the entailment
  bar) is also unmeasured.
- **There is no review queue.** T31's target includes a Postgres-backed queue
  with one consumer. Today a second run while one is in progress gets an
  immediate 503 with `Retry-After` (T29), and the caller has to retry.
- **G7 (idempotency), G12 (budgets), G15 (cache)** are still open
  (`docs/ARCHITECTURE_GAPS.md`).
- **The audit store is JSONL on the volume, not Postgres.** It is append-only and
  covered by the volume backup, but it is not queryable and has no replica.
- **TLS and remote access depend on Tailscale on the host.** Compose has no
  terminator, and nothing here is meant for the public internet.
- **No log shipping and no metrics.** The activity log and traces stay on the
  volume. Do not ship them to an aggregator: they are evidence-derived.
- **CI:** `python check.py` is the gate. GitHub Actions is disabled on purpose,
  and nothing in this deployment adds workflows.
