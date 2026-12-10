"""Prove a paused approval survives a process restart on Postgres (T31 / T3's open half).

    export DATABASE_URL=postgresql://...      # required: the proof is meaningless in memory
    python -m scripts.pg_restart_proof seed-repo /tmp/proof-repo
    python -m scripts.pg_restart_proof start   --repo /tmp/proof-repo --thread t1
    python -m scripts.pg_restart_proof inspect --thread t1      # a NEW process
    python -m scripts.pg_restart_proof resume  --thread t1      # another NEW process

Each phase is its own process and prints one JSON object. That is the whole
point: `start` drives the REAL graph to `await_approval` through the REAL
`app.deps.open_checkpointer()` and exits, so the only thing linking it to
`resume` is what Postgres holds. T3 closed with this half unproven -- only
MemorySaver had ever been exercised, and a MemorySaver "pause" is gone with its
process (invariant 11).

## Offline, and nothing faked but the model

The settings are the gate suite's (`LLM_PROVIDER=stub`, `RETRIEVER=hybrid`,
`RERANKER=none`), applied with `setdefault` like `eval.harness`. Evidence comes
from a real git repository through the real `git_local` source, the real
`code_review` surface classifies it, the four booleans approve it, and the
approved review is written by the real `review_file` sink to
`$CRA_DATA_DIR/reviews/` -- a durable side effect, so "executed exactly once" is
countable from outside any one process. The seeded change quotes the demo
corpus's `iss-101` on purpose: the demo retriever scores by word overlap, so a
change that shares its words is approve-ELIGIBLE, and a proof that escalated
before the gate would prove nothing about the gate.

## resume does what `POST /v1/approve` does

"Still waiting?" and the resume happen under ONE hold of the run lock (T29), so
a second resume of the same thread finds nothing pending and reports
`not_waiting` (exit 3, the CLI's 409) instead of writing the review twice. Before
resuming it records the TYPES the checkpoint returned: an unregistered model
comes back as a plain `dict` (T15), so `Diagnosis` / `ReviewResult` here is the
strict-msgpack round trip, observed across processes.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import subprocess
import sys
import uuid

from langgraph.types import Command

from app.deps import open_checkpointer
from app.graph import build_graph
from app.review import apply_defaults
from app.run_lock import run_lock

# The gate suite's offline settings (eval/harness.py::offline_defaults).
OFFLINE = {"LLM_PROVIDER": "stub", "RETRIEVER": "hybrid", "RERANKER": "none"}
TENANT = "_default"
# Words shared with the demo corpus's iss-101, so the run is approve-eligible.
SEEDED_LINE = "# OAuth callback returns 500 when state param missing; fix in auth middleware\n"
NOT_WAITING = 3          # exit code: nothing pending on that thread (the API's 409)


def _git(repo: pathlib.Path, *args: str) -> None:
    """Run git in `repo` with a throwaway identity (a container has no global config)."""
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=proof@localhost",
                    "-c", "user.name=proof", *args], check=True, capture_output=True)


def seed_repo(repo: pathlib.Path) -> dict:
    """A repository with one commit and one STAGED change under `auth/` (routes to the AI path)."""
    target = repo / "app" / "auth" / "oauth.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    target.write_text("def callback(request):\n    return 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "first")
    target.write_text(SEEDED_LINE + "def callback(request):\n    return 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    return {"repo": str(repo), "staged": [str(target.relative_to(repo))]}


def _types(values: dict) -> dict:
    """The class each model channel came back as -- `dict` means T15 has regressed."""
    return {key: type(values.get(key)).__name__ for key in ("diagnosis", "review")}


async def start(repo: str, thread_id: str) -> dict:
    """Drive a run to the approval gate and stop there; the process then exits."""
    apply_defaults(repo)
    with run_lock(f"pg proof start ({thread_id})", wait_s=0):
        async with open_checkpointer() as saver:
            state = await build_graph(checkpointer=saver).ainvoke(
                {"tenant": TENANT, "surface": "code_review", "target": "staged",
                 "thread_id": thread_id},
                config={"configurable": {"thread_id": thread_id}})
    paused = state.get("__interrupt__") or ()
    return {"phase": "start", "pid": os.getpid(), "thread_id": thread_id,
            "route": state.get("route"),
            "decision": getattr(state.get("review"), "decision", None),
            "awaiting_approval": bool(paused),
            "proposed_comment": paused[0].value["proposed_action"]["comment"] if paused else None}


async def inspect(thread_id: str) -> dict:
    """What the checkpoint holds for `thread_id`, read by a process that never ran it."""
    async with open_checkpointer() as saver:
        snapshot = await build_graph(checkpointer=saver).aget_state(
            {"configurable": {"thread_id": thread_id}})
    return {"phase": "inspect", "pid": os.getpid(), "thread_id": thread_id,
            "exists": snapshot.created_at is not None, "next": list(snapshot.next),
            "types": _types(snapshot.values)}


async def resume(thread_id: str) -> dict:
    """Approve a paused thread from a process that never ran it -- at most once."""
    apply_defaults(None)
    cfg = {"configurable": {"thread_id": thread_id}}
    with run_lock(f"pg proof resume ({thread_id})", wait_s=0):
        async with open_checkpointer() as saver:
            graph = build_graph(checkpointer=saver)
            snapshot = await graph.aget_state(cfg)
            if not snapshot.next:
                return {"phase": "resume", "pid": os.getpid(), "thread_id": thread_id,
                        "status": "not_waiting"}
            types = _types(snapshot.values)
            state = await graph.ainvoke(Command(resume=True), config=cfg)
    return {"phase": "resume", "pid": os.getpid(), "thread_id": thread_id,
            "types_before_resume": types, "approved": state.get("approved"),
            "status": "executed" if state.get("result") else "ended",
            "result": state.get("result")}


def _args() -> argparse.Namespace:
    """The command line; see the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="phase", required=True)
    sub.add_parser("seed-repo").add_argument("repo")
    p_start = sub.add_parser("start")
    p_start.add_argument("--repo", required=True)
    p_start.add_argument("--thread", default=None)
    for name in ("inspect", "resume"):
        sub.add_parser(name).add_argument("--thread", required=True)
    return ap.parse_args()


def main() -> int:
    """Run one phase, print its JSON, exit 0 (or NOT_WAITING / 2 as documented)."""
    args = _args()
    if args.phase == "seed-repo":
        print(json.dumps(seed_repo(pathlib.Path(args.repo))))
        return 0
    if not os.getenv("DATABASE_URL"):
        print("DATABASE_URL is not set: a restart proof on MemorySaver proves nothing.",
              file=sys.stderr)
        return 2
    for key, value in OFFLINE.items():
        os.environ.setdefault(key, value)
    if args.phase == "start":
        out = asyncio.run(start(args.repo, args.thread or str(uuid.uuid4())))
    elif args.phase == "inspect":
        out = asyncio.run(inspect(args.thread))
    else:
        out = asyncio.run(resume(args.thread))
    print(json.dumps(out, default=str))
    return NOT_WAITING if out.get("status") == "not_waiting" else 0


if __name__ == "__main__":
    sys.exit(main())
