#!/usr/bin/env bash
# Run the needs_postgres tests (tests/test_postgres_checkpointer.py) against a
# THROWAWAY Postgres, then remove it with its volume.
#
#   scripts/pg_proof.sh                       # uses `python` on PATH (the conda env)
#   PYTHON="conda run -n CodeReviewerAgent python" scripts/pg_proof.sh
#
# Against an existing database instead (e.g. a deployment's own, published to
# this machine): DATABASE_URL=postgresql://... python -m pytest -m needs_postgres
# The tests delete every thread they create.
set -euo pipefail
cd "$(dirname "$0")/.."

NAME="cra-pgproof-$$"
PORT="${PG_PROOF_PORT:-55433}"
PASSWORD="proof$(od -An -N12 -tx1 /dev/urandom | tr -d ' \n')"
# An array, so PYTHON may be a multi-word command ("conda run -n ... python").
read -r -a PY <<< "${PYTHON:-python}"

cleanup() { docker rm -f -v "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT

docker run -d --name "$NAME" -e POSTGRES_USER=cra -e POSTGRES_DB=cra \
  -e POSTGRES_PASSWORD="$PASSWORD" -p "127.0.0.1:${PORT}:5432" postgres:17 >/dev/null
until docker exec "$NAME" pg_isready -U cra -d cra -h 127.0.0.1 >/dev/null 2>&1; do sleep 1; done

export DATABASE_URL="postgresql://cra:${PASSWORD}@127.0.0.1:${PORT}/cra"
"${PY[@]}" -m pytest -m needs_postgres -p no:cacheprovider tests/test_postgres_checkpointer.py "$@"
