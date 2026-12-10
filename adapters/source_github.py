"""The `github` EvidenceSource: a PR (or issue), plus its CI check runs.

Real since 2026-12-10: tools/github_client.py's four calls used to raise
NotImplementedError, which made `git_local` the only way to review a change.

## The same evidence shape as git_local

A PR comes back as `{html_url, title, body, labels, diff, files: [{filename}],
check_runs}` -- exactly what adapters/source_git_local.py produces and
`CodeReviewSurface.normalize` reads. A second shape would need a second
`normalize`, and a second set of ways for routing to go quietly inert (the T5
shape). The diff is built from GitHub's per-file patches and spent by the SAME
budget (`pack_diff`: code, then config, then prose; data files named, never
shown), so a PR and a local branch with the same change hand the model the same
text. `revision` is absent: there is no local checkout to re-read, so the
pre-push checks say "skip" rather than read the wrong tree.

A plain issue keeps the issue shape (`labels`, `check_runs` = [] -- an issue has
no commit), which `normalize_issue` reads.

## Untrusted

Titles, bodies and patches are written by whoever opened the PR. Nothing here
interprets them; `fetch_evidence` redacts the whole payload before it enters
state (T25), and `nodes/_render.py` fences it before any model sees it.
"""
from adapters.source_git_local import pack_diff
from registry import adapter
from tools import github_client


def _file_diff(f: dict) -> str:
    """One changed file as a git-style diff chunk, from GitHub's `patch`.

    The header matches `git diff` so `tools.change_checks.split_diff` and a human
    read it the same way. A file with no patch (binary, or too large for GitHub
    to render) is still NAMED, with why its content is absent -- a review must
    never approve a change it was silently not shown.
    """
    name = f.get("filename") or ""
    old = f.get("previous_filename") or name
    status = f.get("status") or ""
    head = (f"diff --git a/{old} b/{name}\n"
            f"--- {'/dev/null' if status == 'added' else 'a/' + old}\n"
            f"+++ {'/dev/null' if status == 'removed' else 'b/' + name}\n")
    patch = f.get("patch")
    if not patch:
        return (f"{head}[no textual diff from GitHub for {name}: binary or too large "
                f"(status {status or 'unknown'}, +{f.get('additions')} "
                f"-{f.get('deletions')})]\n")
    return f"{head}{patch}\n"


def pull_evidence(raw: dict) -> dict:
    """github_client's PR payload -> the git_local evidence shape (module docstring)."""
    chunks = {f["filename"]: _file_diff(f) for f in raw.get("files") or []
              if isinstance(f, dict) and f.get("filename")}
    names = list(chunks)
    diff, note = pack_diff(names, chunks.__getitem__)
    body = raw.get("body") or ""
    if note:
        diff = f"{diff}\n\n{note}"
        body = f"{body}\n\n{note}".strip()
    return {"html_url": raw.get("html_url") or "", "title": raw.get("title") or "",
            "body": body, "labels": raw.get("labels") or [], "diff": diff,
            "files": [{"filename": n} for n in names],
            "check_runs": raw.get("check_runs") or []}


@adapter("source", "github")
class GitHubSource:
    """Gather evidence from GitHub. The ONLY module that talks to the API for reads.

    Thin on purpose: the HTTP details live in tools/github_client.py, and this
    adapter's job is to satisfy the EvidenceSource port so no node has to know
    which provider is in play. Swapping to GitLab is then a new adapter and an
    env change, with no node touched.
    """

    def gather(self, target: str, **opts) -> dict:
        """The `EvidenceSource` port: the PR/issue at `target`, with `check_runs` filled.

        `opts["token"]` is the approver's credential and wins when given; without
        it the tenant's own declared credential is used (G3), found through
        `opts["codebase"]` -- the run's pinned binding. The token is used for
        these reads and never returned or stored. Raises github_client's errors:
        GitHubUnavailable (ProviderError) for a transient failure, GitHubNotFound
        (EvidenceError), GitHubAccessError (ConfigError) -- each takes the G9
        failure edge to a human.
        """
        token = github_client.acting_token(opts.get("token"), tenant=opts.get("tenant"),
                                           codebase=opts.get("codebase"))
        raw = github_client.fetch_issue(target, token)
        # Populate check runs for REAL rather than hardcoding [] -- classify's
        # `deterministic` branch is only reachable from a live CI result, so a
        # hardcoded empty list makes that whole route unreachable in production.
        raw["check_runs"] = github_client.get_check_runs(target, token)
        if raw.get("is_pull_request"):
            return pull_evidence(raw)
        return raw

# @adapter("source", "gitlab") -> same port, GitLab REST. Nodes unchanged.
