"""The real GitHub client (2026-12-10), against a fake GitHub on httpx.MockTransport.

No test here can reach the network: every request goes to `FakeGitHub`, which
answers by (method, path) and records what it was sent. What is pinned:

  * each call's request (headers, path, exact body) and the shape it returns;
  * pagination, and that a next link to another origin is refused (the token
    would go with it);
  * errors by meaning -- 401/403 ConfigError, 404 EvidenceError, transient
    ProviderError -- with reads retried and honouring Retry-After;
  * a WRITE is never retried, and a lost answer is PostInDoubt, which leaves
    the G7 idempotency key pending instead of releasing it;
  * the token never appears in an error message or a log line, even when the
    server echoes it back.
"""
from __future__ import annotations

import json
import logging

import httpx
import pytest

from adapters.action_sinks import PRCommentSink
from adapters.source_github import GitHubSource
from errors import ConfigError, EvidenceError, ProviderError
from nodes.execute import execute
from schemas.evidence import CodeChange
from surfaces.code_review import CodeReviewSurface
from tests._github_fakes import FakeGitHub, ok
from tools import github_client, idempotency
from tools.github_client import (
    GitHubAccessError,
    GitHubNotFound,
    GitHubUnavailable,
    PostInDoubt,
    parse_target,
)

TOKEN = "ghp_FAKEtokenFAKEtokenFAKEtoken0123"
PR = "https://github.com/acme/widgets/pull/7"
ISSUE = "https://github.com/acme/widgets/issues/9"
REPO = "/repos/acme/widgets"


@pytest.fixture(name="gh")
def fixture_gh(monkeypatch):
    """The fake GitHub installed as the client's transport; waits recorded, never slept."""
    fake = FakeGitHub()
    monkeypatch.setattr(github_client, "TRANSPORT", httpx.MockTransport(fake))
    monkeypatch.setattr(github_client, "sleep", fake.waits.append)
    monkeypatch.delenv("GITHUB_API_URL", raising=False)
    monkeypatch.delenv("CRA_GITHUB_RETRIES", raising=False)
    return fake


def pr_json(**extra) -> dict:
    """GitHub's /pulls/N, trimmed to what the client reads."""
    return {"html_url": PR, "title": "Add retry", "body": "Adds a retry loop.",
            "labels": [{"name": "backend", "color": "fff"}], "state": "open",
            "head": {"sha": "abc123"}, **extra}


def route_pr(gh: FakeGitHub, files_pages=None) -> None:
    """A PR with files over two pages (Link header) and no check runs."""
    pages = files_pages or [
        [{"filename": "app/retry.py", "status": "modified", "additions": 3, "deletions": 1,
          "patch": "@@ -1 +1,3 @@\n-x\n+y\n+z"}],
        [{"filename": "data/export.csv", "status": "added", "additions": 9, "deletions": 0,
          "patch": "@@ +1 @@\n+a,b"},
         {"filename": "logo.png", "status": "added", "additions": 0, "deletions": 0}],
    ]
    nxt = f'<https://api.github.com{REPO}/pulls/7/files?per_page=100&page=2>; rel="next"'
    gh.on("GET", f"{REPO}/pulls/7", ok(pr_json()))
    gh.on("GET", f"{REPO}/pulls/7/files", ok(pages[0], headers={"Link": nxt}), ok(pages[1]))
    gh.on("GET", f"{REPO}/commits/abc123/check-runs", ok({"total_count": 0, "check_runs": []}))


# ── targets ──────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("url, kind", [
    ("https://github.com/acme/widgets/pull/7", "pull"),
    ("https://github.com/acme/widgets/pull/7/files", "pull"),
    ("https://github.com/acme/widgets/pull/7/", "pull"),
    ("https://github.com/acme/widgets/pull/7?w=1#discussion", "pull"),
    ("https://github.com/acme/widgets/issues/7", "issue"),
    ("acme/widgets#7", "issue"),
])
def test_pr_and_issue_urls_parse_to_owner_repo_number(url, kind):
    """The shapes a person pastes all name the same target."""
    t = parse_target(url)
    assert (t.owner, t.repo, t.number, t.kind) == ("acme", "widgets", 7, kind)


@pytest.mark.parametrize("bad", [
    "", "HEAD", "--output=/etc/passwd", "https://github.com/acme/widgets",
    "https://github.com/acme/widgets/pull/0", "https://github.com/acme/../pull/1",
    "https://github.com/acme/widgets/pull/7x", "ftp://github.com/acme/widgets/pull/7",
    "https://evil.example/acme/widgets/pull/7", "acme/widgets#-1",
])
def test_anything_else_is_refused_as_evidence_error(bad):
    """Caller input is matched in full, and a URL on another host is never acted on."""
    with pytest.raises(EvidenceError):
        parse_target(bad)


def test_github_enterprise_is_one_env_var(monkeypatch):
    """GITHUB_API_URL moves the API and the host PR URLs must name, together."""
    monkeypatch.setenv("GITHUB_API_URL", "https://ghe.corp/api/v3")
    assert parse_target("https://ghe.corp/acme/widgets/pull/7").number == 7
    with pytest.raises(EvidenceError, match="not this deployment's GitHub host"):
        parse_target(PR)


def test_a_plain_http_api_url_is_refused(monkeypatch):
    """A bearer token over plain http is readable on the wire: refused, not used."""
    monkeypatch.setenv("GITHUB_API_URL", "http://ghe.corp/api/v3")
    with pytest.raises(ConfigError, match="https"):
        github_client.api_url()


# ── reads ────────────────────────────────────────────────────────────────────
def test_a_pr_read_sends_githubs_headers_and_pages_through_every_file(gh):
    """Bearer token, the v3 media type and API version; both pages of files."""
    route_pr(gh)
    raw = github_client.fetch_issue(PR, TOKEN)
    first = gh.requests[0]
    assert first.headers["Authorization"] == f"Bearer {TOKEN}"
    assert first.headers["Accept"] == "application/vnd.github+json"
    assert first.headers["X-GitHub-Api-Version"] == github_client.API_VERSION
    assert len(gh.sent("GET", f"{REPO}/pulls/7/files")) == 2
    assert [f["filename"] for f in raw["files"]] == ["app/retry.py", "data/export.csv",
                                                       "logo.png"]
    assert raw["is_pull_request"] is True and raw["head_sha"] == "abc123"
    assert raw["labels"] == [{"name": "backend"}] and raw["title"] == "Add retry"


def test_without_a_token_no_authorization_header_is_sent(gh):
    """A tenant with no credential reads anonymously rather than sending `Bearer None`."""
    gh.on("GET", f"{REPO}/issues/9", ok({"html_url": ISSUE, "title": "t", "body": None}))
    github_client.fetch_issue(ISSUE)
    assert "Authorization" not in gh.requests[0].headers


def test_a_plain_issue_reads_as_an_issue_with_no_check_runs(gh):
    """An issue has no commit, so no CI -- and no check-runs request is made for it."""
    gh.on("GET", f"{REPO}/issues/9", ok({"html_url": ISSUE, "title": "Crash", "body": "b",
                                         "labels": [{"name": "bug"}]}))
    raw = github_client.fetch_issue(ISSUE, TOKEN)
    assert raw == {"html_url": ISSUE, "title": "Crash", "body": "b",
                   "labels": [{"name": "bug"}], "state": None, "is_pull_request": False}
    assert github_client.get_check_runs(ISSUE, TOKEN) == []
    assert not [r for r in gh.requests if "check-runs" in r.url.path]


def test_an_issue_url_that_is_really_a_pr_is_read_as_the_pr(gh):
    """GitHub numbers issues and PRs from one sequence; the issue endpoint says which."""
    gh.on("GET", f"{REPO}/issues/7", ok({"pull_request": {"url": "x"}, "title": "t"}))
    route_pr(gh)
    raw = github_client.fetch_issue("https://github.com/acme/widgets/issues/7", TOKEN)
    assert raw["is_pull_request"] is True and len(raw["files"]) == 3


def test_check_runs_page_through_and_an_unfinished_run_never_reads_as_failed(gh):
    """Every page of runs; a run with no conclusion yet carries its status instead."""
    nxt = f'<https://api.github.com{REPO}/commits/abc123/check-runs?page=2>; rel="next"'
    gh.on("GET", f"{REPO}/pulls/7", ok(pr_json()))
    gh.on("GET", f"{REPO}/commits/abc123/check-runs",
          ok({"total_count": 2, "check_runs": [{"name": "lint", "conclusion": "failure",
                                                "status": "completed"}]},
             headers={"Link": nxt}),
          ok({"total_count": 2, "check_runs": [{"name": "tests", "conclusion": None,
                                                "status": "in_progress"}]}))
    runs = github_client.get_check_runs(PR, TOKEN)
    assert runs == [{"name": "lint", "conclusion": "failure", "status": "completed"},
                    {"name": "tests", "conclusion": "in_progress", "status": "in_progress"}]


def test_a_next_link_to_another_origin_is_refused_and_never_requested(gh):
    """The token rides on every request, so a Link header must not redirect it elsewhere."""
    gh.on("GET", f"{REPO}/pulls/7", ok(pr_json()))
    gh.on("GET", f"{REPO}/pulls/7/files",
          ok([], headers={"Link": '<https://evil.example/steal?page=2>; rel="next"'}))
    with pytest.raises(ProviderError, match="another origin"):
        github_client.fetch_issue(PR, TOKEN)
    assert all(r.url.host == "api.github.com" for r in gh.requests)


# ── the source: the same evidence shape as git_local ─────────────────────────
def test_the_source_builds_git_locals_evidence_shape_from_a_pr(gh):
    """diff + files + check_runs, budgeted by pack_diff: code shown, data named only,
    a binary file named with why it has no diff. The code_review surface reads it
    and the result validates against CodeChange."""
    route_pr(gh)
    ev = GitHubSource().gather(PR, token=TOKEN, codebase={})
    assert set(ev) == {"html_url", "title", "body", "labels", "diff", "files", "check_runs"}
    assert ev["files"] == [{"filename": "app/retry.py"}, {"filename": "data/export.csv"},
                           {"filename": "logo.png"}]
    assert "diff --git a/app/retry.py b/app/retry.py" in ev["diff"] and "+z" in ev["diff"]
    assert "+a,b" not in ev["diff"] and "DATA FILES, content never shown: data/export.csv" \
        in ev["diff"]
    assert "no textual diff from GitHub for logo.png" in ev["diff"]
    normalized = CodeReviewSurface().normalize(ev, policy={})
    CodeChange(**normalized)
    assert normalized["url"] == PR and normalized["revision"] == {}


# ── errors by meaning; reads retry, and never echo the token ─────────────────
@pytest.mark.parametrize("status, family", [(401, GitHubAccessError), (403, GitHubAccessError),
                                            (404, GitHubNotFound)])
def test_permanent_read_errors_are_classified_and_not_retried(gh, caplog, status, family):
    """401/403 are ConfigErrors, 404 an EvidenceError; one request, and even a server
    that echoes the token back does not get it into the message or the log."""
    gh.on("GET", f"{REPO}/pulls/7", ok({"message": f"Bad credentials {TOKEN}"}, status))
    with caplog.at_level(logging.DEBUG), pytest.raises(family) as info:
        github_client.fetch_issue(PR, TOKEN)
    assert len(gh.requests) == 1 and not gh.waits
    assert TOKEN not in str(info.value) and TOKEN not in caplog.text
    assert f"HTTP {status}" in str(info.value) and "acme/widgets#7" in str(info.value)
    assert isinstance(info.value, ConfigError if status != 404 else EvidenceError)


def test_a_429_is_retried_after_githubs_retry_after(gh):
    """Rate limited: wait what GitHub asked, then the read succeeds."""
    gh.on("GET", f"{REPO}/issues/9",
          ok({"message": "slow down"}, 429, {"Retry-After": "7"}),
          ok({"html_url": ISSUE, "title": "t"}))
    assert github_client.fetch_issue(ISSUE, TOKEN)["title"] == "t"
    assert gh.waits == [7.0] and len(gh.requests) == 2


def test_a_secondary_rate_limit_403_is_transient_not_a_permission_error(gh):
    """GitHub signals its secondary limit as a 403; that is a wait, not a missing grant."""
    limited = ok({"message": "You have exceeded a secondary rate limit"}, 403)
    gh.on("GET", f"{REPO}/issues/9", limited, ok({"html_url": ISSUE, "title": "t"}))
    assert github_client.fetch_issue(ISSUE, TOKEN)["title"] == "t"
    assert len(gh.requests) == 2


def test_a_retry_after_longer_than_the_cap_fails_now_as_provider_error(gh):
    """An hour's wait is not served inside a request: G9 escalates the run instead."""
    gh.on("GET", f"{REPO}/issues/9", ok({"message": "limit"}, 429, {"Retry-After": "3600"}))
    with pytest.raises(GitHubUnavailable, match="retry after 3600s"):
        github_client.fetch_issue(ISSUE, TOKEN)
    assert len(gh.requests) == 1


def test_persistent_5xx_is_retried_then_raised_as_provider_error(gh, monkeypatch):
    """Retries + 1 attempts with backoff, then a ProviderError the failure edge routes."""
    monkeypatch.setenv("CRA_GITHUB_RETRIES", "2")
    gh.on("GET", f"{REPO}/issues/9", ok({"message": "boom"}, 502))
    with pytest.raises(ProviderError, match="HTTP 502"):
        github_client.fetch_issue(ISSUE, TOKEN)
    assert len(gh.requests) == 3 and gh.waits == list(github_client.BACKOFF_S[:2])


@pytest.mark.parametrize("exc", [httpx.ReadTimeout("slow"), httpx.ConnectError("refused")])
def test_a_read_that_times_out_or_cannot_connect_is_retried(gh, exc):
    """Reads are safe to repeat: a transport failure, then success."""
    gh.on("GET", f"{REPO}/issues/9", exc, ok({"html_url": ISSUE, "title": "t"}))
    assert github_client.fetch_issue(ISSUE, TOKEN)["title"] == "t"
    assert len(gh.requests) == 2


def test_a_retry_count_that_is_not_a_number_is_a_config_error(gh, monkeypatch):
    """Garbage is refused, never silently replaced by the default."""
    monkeypatch.setenv("CRA_GITHUB_RETRIES", "lots")
    gh.on("GET", f"{REPO}/issues/9", ok({"html_url": ISSUE}))
    with pytest.raises(ConfigError, match="CRA_GITHUB_RETRIES"):
        github_client.fetch_issue(ISSUE, TOKEN)


# ── writes: verbatim, once, and in doubt when the answer is lost ─────────────
def test_a_comment_is_posted_verbatim_once_as_the_token_owner(gh):
    """Invariant 4: the exact text, whitespace and all; one POST; a trimmed result."""
    text = "  Review:\n- **risk**: retry has no cap\n\nunicode ✓ trailing  \n"
    gh.on("POST", f"{REPO}/issues/7/comments",
          ok({"id": 11, "html_url": f"{PR}#issuecomment-11", "user": {"login": "sohan"},
              "created_at": "2026-12-10T10:00:00Z", "body": text, "node_id": "x"}, 201))
    out = github_client.post_comment(PR, text, TOKEN)
    (req,) = gh.requests
    assert json.loads(req.content) == {"body": text}
    assert req.headers["Authorization"] == f"Bearer {TOKEN}"
    assert out == {"id": 11, "html_url": f"{PR}#issuecomment-11", "author": "sohan",
                   "created_at": "2026-12-10T10:00:00Z"}


def test_a_label_is_added_with_githubs_payload(gh):
    """POST .../labels {"labels": [name]}; the labels GitHub now reports come back."""
    gh.on("POST", f"{REPO}/issues/7/labels", ok([{"name": "needs-triage"}]))
    assert github_client.add_label(PR, "needs-triage", TOKEN) == {"labels": ["needs-triage"]}
    assert json.loads(gh.requests[0].content) == {"labels": ["needs-triage"]}


@pytest.mark.parametrize("answer", [httpx.ReadTimeout("no answer"),
                                    httpx.RemoteProtocolError("dropped"),
                                    ok({"message": "Bad gateway"}, 502)])
def test_a_post_whose_answer_is_lost_is_in_doubt_and_never_retried(gh, answer):
    """Sent, outcome unknown: PostInDoubt (an ActionInDoubt), exactly one request."""
    gh.on("POST", f"{REPO}/issues/7/comments", answer, ok({"id": 1}, 201))
    with pytest.raises(PostInDoubt) as info:
        github_client.post_comment(PR, "text", TOKEN)
    assert isinstance(info.value, idempotency.ActionInDoubt)
    assert len(gh.requests) == 1 and not gh.waits and TOKEN not in str(info.value)


@pytest.mark.parametrize("answer, family", [
    (httpx.ConnectError("refused"), GitHubUnavailable),
    (ok({"message": "slow down"}, 429, {"Retry-After": "5"}), GitHubUnavailable),
    (ok({"message": "Must have push access"}, 403), GitHubAccessError),
    (ok({"message": "Not Found"}, 404), GitHubNotFound),
])
def test_a_post_that_provably_did_not_happen_is_an_ordinary_error(gh, answer, family):
    """Never sent, or refused before processing: not in doubt, and still not retried."""
    gh.on("POST", f"{REPO}/issues/7/comments", answer)
    with pytest.raises(family) as info:
        github_client.post_comment(PR, "text", TOKEN)
    assert not isinstance(info.value, idempotency.ActionInDoubt)
    assert len(gh.requests) == 1


def test_a_posted_comment_with_an_unreadable_answer_still_counts_as_posted(gh):
    """201 with a body that is not JSON: the write happened, so no raise -- a raise would
    release the idempotency key for a comment that exists."""
    gh.on("POST", f"{REPO}/issues/7/comments", httpx.Response(201, text="<html>"))
    assert github_client.post_comment(PR, "text", TOKEN)["id"] is None


def test_an_in_doubt_post_leaves_the_idempotency_key_pending(gh):
    """G7 end to end through execute: the timeout raises, the key is NOT released, and
    the next approved attempt refuses instead of posting a second copy."""
    gh.on("POST", f"{REPO}/issues/7/comments", httpx.ReadTimeout("no answer"))
    ledger = idempotency.memory_ledger()
    state = {"approved": True, "proposed_action": {"type": "comment", "comment": "c"},
             "target": PR, "tenant": "t", "surface": "code_review", "github_token": TOKEN}
    with pytest.raises(PostInDoubt):
        execute(state, sink=PRCommentSink(), ledger=ledger)
    key = idempotency.key_for(state, state["proposed_action"])
    assert ledger.last(key)["state"] == idempotency.PENDING
    with pytest.raises(idempotency.ActionInDoubt, match="release it"):
        execute(state, sink=PRCommentSink(), ledger=ledger)
    assert len(gh.requests) == 1


def test_a_refused_post_releases_the_key_so_a_retry_may_post(gh):
    """The other side of G7: a definite failure (403) frees the key."""
    gh.on("POST", f"{REPO}/issues/7/comments", ok({"message": "no"}, 403))
    ledger = idempotency.memory_ledger()
    state = {"approved": True, "proposed_action": {"type": "comment", "comment": "c"},
             "target": PR, "tenant": "t", "surface": "code_review"}
    with pytest.raises(GitHubAccessError):
        execute(state, sink=PRCommentSink(), ledger=ledger)
    key = idempotency.key_for(state, state["proposed_action"])
    assert ledger.last(key)["state"] == idempotency.RELEASED


def test_a_label_403_after_the_comment_is_a_partial_success(gh):
    """Commenting is open to any user, labelling needs triage: the post stands."""
    gh.on("POST", f"{REPO}/issues/7/comments", ok({"id": 5}, 201))
    gh.on("POST", f"{REPO}/issues/7/labels", ok({"message": "Must have triage access"}, 403))
    out = PRCommentSink().emit({"comment": "c", "label": "bug"}, target=PR, identity=TOKEN)
    assert out["comment"] == {"id": 5, "html_url": None, "author": None, "created_at": None}
    assert "GitHubAccessError" in json.dumps(out["label"])
    assert TOKEN not in json.dumps(out)


# ── the OAuth code exchange ──────────────────────────────────────────────────
def test_a_code_exchange_returns_a_grant_whose_repr_hides_the_token(monkeypatch):
    """Form-encoded to github.com, JSON back; logging the grant cannot leak it."""
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return ok({"access_token": TOKEN, "token_type": "bearer", "scope": "public_repo"})

    monkeypatch.setattr(github_client, "TRANSPORT", httpx.MockTransport(handler))
    grant = github_client.exchange_oauth_code("the-code", "cid", "csecret")
    assert grant.token == TOKEN and grant.scope == "public_repo"
    assert TOKEN not in repr(grant)
    assert len(seen) == 1
    req = seen[0]
    assert str(req.url) == "https://github.com/login/oauth/access_token"
    assert req.headers["Accept"] == "application/json" and b"code=the-code" in req.content


def test_a_refused_code_never_echoes_the_code_or_the_client_secret(monkeypatch):
    """GitHub answers a bad code with HTTP 200 and an `error` field."""
    monkeypatch.setattr(github_client, "TRANSPORT", httpx.MockTransport(
        lambda r: ok({"error": "bad_verification_code the-code csecret"})))
    with pytest.raises(GitHubAccessError) as info:
        github_client.exchange_oauth_code("the-code", "cid", "csecret")
    assert "the-code" not in str(info.value) and "csecret" not in str(info.value)
