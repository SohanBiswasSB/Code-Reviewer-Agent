#!/usr/bin/env bash
# T31 end to end on the REAL compose stack: pause a run behind the real API,
# replace the app container AND restart Postgres, then approve exactly once.
#
#   scripts/compose_restart_proof.sh        # needs the image: docker compose build
#
# Offline (scripts/compose-proof.env: stub LLM, demo retriever, local git source),
# in its own compose project `cra-proof` with a random password, and torn down
# with its volumes on exit -- it never touches a real deployment's data.
set -euo pipefail
cd "$(dirname "$0")/.."

export COMPOSE_PROJECT_NAME=cra-proof
export CRA_ENV_FILE=scripts/compose-proof.env
POSTGRES_PASSWORD="proof$(od -An -N12 -tx1 /dev/urandom | tr -d ' \n')"
export POSTGRES_PASSWORD
export CRA_HTTP_PORT="${CRA_HTTP_PORT:-18000}"
BASE="http://127.0.0.1:${CRA_HTTP_PORT}"
THREAD="compose-proof-$(date +%s)"

dc() { docker compose -p "$COMPOSE_PROJECT_NAME" "$@"; }
cleanup() { dc --profile jobs --profile monitor down -v --remove-orphans >/dev/null 2>&1 || true; }
trap cleanup EXIT
step() { printf '\n== %s\n' "$*"; }
fail() { printf 'PROOF FAILED: %s\n' "$*" >&2; exit 1; }
# call METHOD PATH [JSON] -> prints "<status> <body>"
call() {
  local out code
  out=$(mktemp)
  code=$(curl -sS -o "$out" -w '%{http_code}' -X "$1" "$BASE$2" \
         -H 'content-type: application/json' -H "Authorization: Bearer ${KEY:-}" \
         ${3:+-d "$3"})
  printf '%s %s\n' "$code" "$(cat "$out")"
  rm -f "$out"
}

step "1. app + postgres up (healthy), seed a repository, create an API key (G3)"
dc up -d --wait app
dc exec -T app python -m scripts.pg_restart_proof seed-repo /data/proof-repo
# The key file lives on the data volume, so it survives the container replacement.
KEY=$(dc exec -T app python -m app.api_keys add --caller proof --tenants _default \
      --approve _default | tail -n 1 | tr -d '\r')
[[ -n $KEY ]] || fail "no API key was created"
call GET /healthz

step "2. POST /v1/run/code_review -> paused at the approval gate"
r=$(call POST /v1/run/code_review "{\"tenant\":\"_default\",\"target\":\"staged\",\"thread_id\":\"$THREAD\"}")
echo "${r:0:200}..."
[[ $r == 200* && $r == *'"status":"awaiting_approval"'* ]] || fail "run did not pause"

step "3. replace the app container (a new process, a fresh filesystem layer)"
old=$(dc ps -q app)
dc up -d --force-recreate --wait app
new=$(dc ps -q app)
echo "container ${old:0:12} -> ${new:0:12}"
[[ $old != "$new" ]] || fail "the container was not replaced"

step "4. restart Postgres under the running app (the pool must reconnect)"
dc restart postgres >/dev/null
dc up -d --wait postgres

step "5. GET /v1/runs/$THREAD -> still awaiting approval"
r=$(call GET "/v1/runs/$THREAD")
echo "${r:0:200}..."
[[ $r == 200* && $r == *'"awaiting_approval":true'* ]] || fail "the pause did not survive"

step "6. POST /v1/approve -> executed"
r=$(call POST /v1/approve "{\"thread_id\":\"$THREAD\",\"approved\":true}")
echo "$r"
[[ $r == 200* && $r == *'"status":"executed"'* ]] || fail "approval did not execute"

step "7. POST /v1/approve again -> 409, nothing runs twice"
r=$(call POST /v1/approve "{\"thread_id\":\"$THREAD\",\"approved\":true}")
echo "$r"
[[ $r == 409* ]] || fail "a second approval was not refused"

step "8. exactly one review written"
n=$(dc exec -T app sh -c 'find /data/reviews -name "*.md" | wc -l' | tr -d ' \r')
echo "reviews: $n"
[[ $n == 1 ]] || fail "expected 1 review, found $n"

step "9. scheduled jobs as one-shot containers (G16)"
dc --profile jobs run --rm prune-checkpoints --keep-days 0
dc --profile jobs run --rm prune-activity --keep-days 90
if dc --profile jobs run --rm daily-log-review >/dev/null 2>&1; then
  fail "daily-log-review is a stub and must not report success"
fi
echo "daily-log-review: exits non-zero (NotImplementedError), as documented"

printf '\nPROOF PASSED: paused run survived an app-container replacement and a Postgres restart, executed once.\n'
