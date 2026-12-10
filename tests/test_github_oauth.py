"""Linking the approver's own GitHub identity to a paused run (G3, invariant 8).

    POST /v1/auth/github/start  -> authorize URL with a signed, expiring, single-use state
    GET  /v1/auth/github/callback?code&state -> the token stored on the paused thread

Three layers are pinned here:

  * the state token itself: signature, expiry, single use, malformed input;
  * the two routes on the REAL graph (only GitHub is fake, on httpx.MockTransport):
    who may start, what the callback refuses, that a stored token leaves the run
    paused at the gate, and that only the linker may approve the post;
  * end to end: run -> link -> approve posts exactly once, the approved text
    verbatim, as the approver's token -- and that token appears in none of the
    run's outputs (var/: audit, activity, trace, live, ledger; every response).
"""
from __future__ import annotations

import json
import logging
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

from adapters.audit_jsonl import iter_records
from app import api_auth, github_oauth, main
from app.api_keys import add_key, revoke
from app.deps import set_graph
from app.graph import build_graph
from app.run_lock import run_lock
from app.state import checkpoint_serde
from datadir import data_dir
from tests._github_fakes import FakeGitHub, ok
from tests._graph_fakes import ISSUE_TITLE, issue_surface_registered
from tools import github_client

SECRET = "state-secret-" + "x" * 40
TOKEN = "gho_FAKEoauthTOKENfakeOAUTHtoken0123456"
TARGET = "https://github.com/acme/widgets/issues/1"
REPO = "/repos/acme/widgets"
OAUTH_VARS = ("CRA_OAUTH_STATE_SECRET", "GITHUB_OAUTH_CLIENT_ID", "GITHUB_OAUTH_CLIENT_SECRET")


@pytest.fixture(name="oauth_env", autouse=True)
def fixture_oauth_env(monkeypatch):
    """The flow configured; no GHE, no redirect URI, the default scope."""
    monkeypatch.setenv("CRA_OAUTH_STATE_SECRET", SECRET)
    monkeypatch.setenv("GITHUB_OAUTH_CLIENT_ID", "cid-123")
    monkeypatch.setenv("GITHUB_OAUTH_CLIENT_SECRET", "csecret-456")
    for var in ("GITHUB_OAUTH_REDIRECT_URI", "GITHUB_OAUTH_SCOPE", "GITHUB_API_URL",
                "GITHUB_OAUTH_URL"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(name="gh")
def fixture_gh(monkeypatch):
    """A fake GitHub: the issue, the token exchange, the comment and the label."""
    fake = FakeGitHub()
    fake.on("GET", f"{REPO}/issues/1", ok({"html_url": TARGET, "title": ISSUE_TITLE,
                                           "body": "help", "labels": [{"name": "bug"}]}))
    fake.on("POST", "/login/oauth/access_token",
            ok({"access_token": TOKEN, "token_type": "bearer", "scope": "public_repo"}))
    fake.on("POST", f"{REPO}/issues/1/comments",
            ok({"id": 42, "html_url": f"{TARGET}#issuecomment-42",
                "user": {"login": "approver-gh"}, "created_at": "2026-12-10T10:00:00Z"}, 201))
    fake.on("POST", f"{REPO}/issues/1/labels", ok([{"name": "needs-triage"}]))
    monkeypatch.setattr(github_client, "TRANSPORT", httpx.MockTransport(fake))
    monkeypatch.setattr(github_client, "sleep", fake.waits.append)
    return fake


@pytest.fixture(name="keys")
def fixture_keys(monkeypatch):
    """A runner, two approvers of _default, and an outsider; a fresh rate limiter."""
    monkeypatch.setattr(api_auth, "LIMITER", api_auth.SlidingWindow())
    return {"runner": add_key("runner", ["_default"], []),
            "approver": add_key("approver", ["_default"], ["_default"]),
            "approver2": add_key("approver2", [], ["_default"]),
            "outsider": add_key("outsider", ["milesone"], ["milesone"])}


@pytest.fixture(name="api")
def fixture_api(gh, monkeypatch):
    """The real app on the real graph; an issue-shaped surface that reaches the gate.

    The checkpointer carries the production serde (app/deps.py does the same):
    linking re-evaluates the paused run's last routing edge over its
    checkpointed state, and under LANGGRAPH_STRICT_MSGPACK an unregistered model
    would come back as a dict (T15).
    """
    monkeypatch.setattr("config.get_notifier", lambda: SimpleNamespace(
        notify=lambda tenant, payload: None))
    with issue_surface_registered():
        graph = build_graph(checkpointer=MemorySaver(serde=checkpoint_serde()))
        set_graph(graph)
        yield SimpleNamespace(client=TestClient(main.app), graph=graph, gh=gh, bodies=[])
    set_graph(None)


def auth(key: str) -> dict:
    """The header a caller sends."""
    return {"Authorization": f"Bearer {key}"}


def call(api, method: str, url: str, **kw) -> httpx.Response:
    """One request, its body kept so the end-to-end test can grep every response."""
    r = api.client.request(method, url, **kw)
    api.bodies.append(r.text)
    return r


def start_run(api, key: str, thread: str) -> dict:
    """POST a run that pauses at the gate; its data."""
    r = call(api, "POST", "/v1/run/code_review", headers=auth(key),
             json={"target": TARGET, "thread_id": thread})
    assert r.status_code == 200, r.text
    assert r.json()["data"]["status"] == "awaiting_approval"
    return r.json()["data"]


def start_link(api, key: str, thread: str) -> str:
    """POST /v1/auth/github/start; the state from the authorize URL."""
    r = call(api, "POST", "/v1/auth/github/start", headers=auth(key), json={"thread_id": thread})
    assert r.status_code == 200, r.text
    return parse_qs(urlsplit(r.json()["data"]["authorize_url"]).query)["state"][0]


def callback(api, state: str, code: str = "the-code") -> httpx.Response:
    """GitHub's redirect, as the browser makes it: no bearer key."""
    return call(api, "GET", "/v1/auth/github/callback", params={"code": code, "state": state})


def values(api, thread: str) -> dict:
    """The thread's current state values."""
    return api.graph.get_state({"configurable": {"thread_id": thread}}).values


def nxt(api, thread: str) -> tuple:
    """Where the thread is paused."""
    return api.graph.get_state({"configurable": {"thread_id": thread}}).next


# ── the state token ──────────────────────────────────────────────────────────
def test_a_signed_state_round_trips_to_its_thread_and_caller():
    """What start binds is exactly what the callback gets back."""
    state, claims = github_oauth.sign_state("t-1", "approver", SECRET)
    got = github_oauth.verify_state(state, SECRET)
    assert got == claims and (got.thread_id, got.caller) == ("t-1", "approver")
    assert got.expires_at - time.time() == pytest.approx(github_oauth.STATE_TTL_S, abs=5)


@pytest.mark.parametrize("mangle", [
    lambda s: s[:-2] + ("AA" if not s.endswith("AA") else "BB"),       # signature
    lambda s: "e30" + s[3:],                                           # payload
    lambda s: s.split(".")[0],                                         # no signature
    lambda s: "not-a-state",
    lambda s: "",
])
def test_a_tampered_or_malformed_state_is_invalid(mangle):
    """Nothing in an unsigned payload is trusted, or even decoded."""
    state, _ = github_oauth.sign_state("t-1", "approver", SECRET)
    with pytest.raises(github_oauth.StateRejected) as info:
        github_oauth.verify_state(mangle(state), SECRET)
    assert info.value.reason == "invalid"


def test_a_state_signed_with_another_secret_is_invalid():
    """Rotating the secret invalidates every outstanding link."""
    state, _ = github_oauth.sign_state("t-1", "approver", "another-secret-" + "y" * 40)
    with pytest.raises(github_oauth.StateRejected, match="signature"):
        github_oauth.verify_state(state, SECRET)


def test_an_old_state_has_expired():
    """Ten minutes, then the link is dead."""
    state, _ = github_oauth.sign_state("t-1", "approver", SECRET, now=time.time() - 601)
    with pytest.raises(github_oauth.StateRejected) as info:
        github_oauth.verify_state(state, SECRET)
    assert info.value.reason == "expired"


def test_a_state_is_single_use_across_a_new_ledger_object():
    """Consumed on disk, so a fresh UsedStates (a restart) still refuses the replay."""
    _, claims = github_oauth.sign_state("t-1", "approver", SECRET)
    github_oauth.UsedStates().consume(claims)
    with pytest.raises(github_oauth.StateRejected) as info:
        github_oauth.UsedStates().consume(claims)
    assert info.value.reason == "used"


def test_a_corrupt_used_state_ledger_refuses_rather_than_resets():
    """A ledger that cannot be read cannot prove a nonce unused."""
    ledger = github_oauth.UsedStates()
    ledger.path.parent.mkdir(parents=True, exist_ok=True)
    ledger.path.write_text("{not json", encoding="utf-8")
    _, claims = github_oauth.sign_state("t-1", "approver", SECRET)
    with pytest.raises(github_oauth.StateRejected) as info:
        ledger.consume(claims)
    assert info.value.reason == "unavailable"


@pytest.mark.parametrize("missing", OAUTH_VARS)
def test_each_missing_setting_refuses_the_flow(monkeypatch, missing):
    """Fail closed: no secret, client id or client secret -- no flow, and it says which."""
    monkeypatch.delenv(missing)
    with pytest.raises(github_oauth.OAuthNotConfigured, match=missing):
        github_oauth.settings()


def test_a_short_state_secret_is_refused(monkeypatch):
    """A guessable HMAC key is no proof."""
    monkeypatch.setenv("CRA_OAUTH_STATE_SECRET", "short")
    with pytest.raises(github_oauth.OAuthNotConfigured, match="at least"):
        github_oauth.settings()


def test_settings_hide_their_secrets_from_repr():
    """A settings object in a log line or traceback leaks nothing."""
    text = repr(github_oauth.settings())
    assert SECRET not in text and "csecret-456" not in text


# ── POST /v1/auth/github/start ───────────────────────────────────────────────
def test_start_returns_githubs_authorize_url_bound_to_this_thread_and_caller(api, keys):
    """client id, the documented scope, and a state naming the thread and the caller."""
    start_run(api, keys["runner"], "s-1")
    r = call(api, "POST", "/v1/auth/github/start", headers=auth(keys["approver"]),
             json={"thread_id": "s-1"})
    data = r.json()["data"]
    url = urlsplit(data["authorize_url"])
    query = parse_qs(url.query)
    assert (url.scheme, url.netloc, url.path) == ("https", "github.com", "/login/oauth/authorize")
    assert query["client_id"] == ["cid-123"] and query["scope"] == ["public_repo"]
    claims = github_oauth.verify_state(query["state"][0], SECRET)
    assert (claims.thread_id, claims.caller) == ("s-1", "approver")
    assert data["scope"] == "public_repo" and set(data) == set(main.GitHubLinkStartV1.model_fields)


@pytest.mark.parametrize("who", ["runner", "outsider"])
def test_start_needs_approve_permission_for_the_runs_tenant(api, keys, who):
    """A caller that may only run, or approves another tenant, cannot link."""
    start_run(api, keys["runner"], "s-2")
    r = call(api, "POST", "/v1/auth/github/start", headers=auth(keys[who]),
             json={"thread_id": "s-2"})
    assert r.status_code == 403 and "approve runs of" in r.json()["message"]


def test_start_needs_a_bearer_key(api):
    """The router-level G3 check covers it like every other /v1 route."""
    r = call(api, "POST", "/v1/auth/github/start", json={"thread_id": "x"})
    assert r.status_code == 401


def test_start_refuses_an_unknown_or_finished_thread(api, keys):
    """Only a run paused at the gate can be linked."""
    r = call(api, "POST", "/v1/auth/github/start", headers=auth(keys["approver"]),
             json={"thread_id": "nope"})
    assert r.status_code == 409
    start_run(api, keys["runner"], "s-3")
    call(api, "POST", "/v1/approve", headers=auth(keys["approver"]),
         json={"thread_id": "s-3", "approved": False})
    r = call(api, "POST", "/v1/auth/github/start", headers=auth(keys["approver"]),
             json={"thread_id": "s-3"})
    assert r.status_code == 409 and "not awaiting approval" in r.json()["message"]


def test_start_rejects_an_undeclared_field(api, keys):
    """Strict input, as everywhere in /v1."""
    r = call(api, "POST", "/v1/auth/github/start", headers=auth(keys["approver"]),
             json={"thread_id": "x", "token": "y"})
    assert r.status_code == 400 and "token" in r.json()["message"]


@pytest.mark.parametrize("missing", OAUTH_VARS)
def test_without_its_settings_both_routes_refuse_with_503(api, keys, monkeypatch, missing):
    """Fail closed at start AND at the callback: there is no unsigned mode."""
    start_run(api, keys["runner"], "s-4")
    state, _ = github_oauth.sign_state("s-4", "approver", SECRET)
    monkeypatch.delenv(missing)
    r = call(api, "POST", "/v1/auth/github/start", headers=auth(keys["approver"]),
             json={"thread_id": "s-4"})
    assert r.status_code == 503 and missing in r.json()["message"]
    assert callback(api, state).status_code == 503
    assert not api.gh.sent("POST", "/login/oauth/access_token")


# ── GET /v1/auth/github/callback ─────────────────────────────────────────────
def test_the_callback_links_the_token_and_the_run_stays_paused(api, keys):
    """No bearer key; the token lands on the thread, the gate is still the gate."""
    start_run(api, keys["runner"], "c-1")
    r = callback(api, start_link(api, keys["approver"], "c-1"))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["data"] == {"thread_id": "c-1", "linked": True, "linked_by": "approver",
                            "scope": "public_repo"}
    assert TOKEN not in r.text and "the-code" not in r.text
    assert values(api, "c-1")["github_token"] == TOKEN
    assert values(api, "c-1")["github_token_linked_by"] == "approver"
    assert nxt(api, "c-1") == ("await_approval",) and values(api, "c-1").get("approved") is None
    (exchange,) = api.gh.sent("POST", "/login/oauth/access_token")
    form = parse_qs(exchange.content.decode())
    assert form["client_id"] == ["cid-123"] and form["code"] == ["the-code"]


def test_a_bad_signature_is_400_and_nothing_is_exchanged(api, keys):
    """A forged state never reaches GitHub, let alone the thread."""
    start_run(api, keys["runner"], "c-2")
    forged, _ = github_oauth.sign_state("c-2", "approver", "attacker-secret-" + "z" * 40)
    r = callback(api, forged)
    assert r.status_code == 400 and "signature" in r.json()["message"]
    assert not api.gh.sent("POST", "/login/oauth/access_token")
    assert not values(api, "c-2").get("github_token")


def test_an_expired_state_is_400(api, keys):
    """A link opened too late is refused before any exchange."""
    start_run(api, keys["runner"], "c-3")
    state, _ = github_oauth.sign_state("c-3", "approver", SECRET, now=time.time() - 601)
    r = callback(api, state)
    assert r.status_code == 400 and "expired" in r.json()["message"]
    assert not api.gh.sent("POST", "/login/oauth/access_token")


def test_a_reused_state_is_409_and_exchanged_only_once(api, keys):
    """A replayed callback URL does nothing the second time."""
    start_run(api, keys["runner"], "c-4")
    state = start_link(api, keys["approver"], "c-4")
    assert callback(api, state).status_code == 200
    r = callback(api, state)
    assert r.status_code == 409 and "already used" in r.json()["message"]
    assert len(api.gh.sent("POST", "/login/oauth/access_token")) == 1


def test_a_callback_for_a_thread_no_longer_waiting_stores_nothing(api, keys):
    """Approved (denied here) between start and callback: 409, the token discarded."""
    start_run(api, keys["runner"], "c-5")
    state = start_link(api, keys["approver"], "c-5")
    call(api, "POST", "/v1/approve", headers=auth(keys["approver"]),
         json={"thread_id": "c-5", "approved": False})
    r = callback(api, state)
    assert r.status_code == 409 and "not awaiting approval" in r.json()["message"]
    assert not values(api, "c-5").get("github_token")


def test_a_caller_revoked_since_start_cannot_finish_linking(api, keys):
    """The approver right is re-read at the callback; a revoked key links nothing."""
    start_run(api, keys["runner"], "c-6")
    state = start_link(api, keys["approver"], "c-6")
    revoke("approver")
    r = callback(api, state)
    assert r.status_code == 403
    assert not values(api, "c-6").get("github_token")


def test_github_declining_is_400_and_nothing_is_linked(api, keys):
    """The user clicked Cancel: GitHub sends `error`, no code."""
    start_run(api, keys["runner"], "c-7")
    state = start_link(api, keys["approver"], "c-7")
    r = call(api, "GET", "/v1/auth/github/callback",
             params={"state": state, "error": "access_denied"})
    assert r.status_code == 400 and "access_denied" in r.json()["message"]
    assert not api.gh.sent("POST", "/login/oauth/access_token")


def test_a_code_github_refuses_is_400_and_nothing_is_linked(api, keys):
    """A bad or expired code: GitHub's 200-with-error, reported without the code."""
    api.gh.on("POST", "/login/oauth/access_token", ok({"error": "bad_verification_code"}))
    start_run(api, keys["runner"], "c-8")
    r = callback(api, start_link(api, keys["approver"], "c-8"), code="stale-code")
    assert r.status_code == 400 and "stale-code" not in r.text
    assert not values(api, "c-8").get("github_token")


def test_the_callback_takes_the_run_lock_without_waiting(api, keys):
    """T29: busy is a 503 at once, as for /approve -- the check-and-update never races."""
    start_run(api, keys["runner"], "c-9")
    state = start_link(api, keys["approver"], "c-9")
    with run_lock("another run", wait_s=0):
        r = callback(api, state)
    assert r.status_code == 503 and "Retry-After" in r.headers
    assert not values(api, "c-9").get("github_token")


# ── approving a linked run ───────────────────────────────────────────────────
def test_only_the_linker_may_approve_the_post_but_anyone_allowed_may_deny(api, keys):
    """Invariant 8: another approver's yes would post under the linker's name."""
    start_run(api, keys["runner"], "a-1")
    callback(api, start_link(api, keys["approver"], "a-1"))
    r = call(api, "POST", "/v1/approve", headers=auth(keys["approver2"]),
             json={"thread_id": "a-1", "approved": True})
    assert r.status_code == 409 and "approver's GitHub identity" in r.json()["message"]
    assert not api.gh.sent("POST", f"{REPO}/issues/1/comments")
    assert nxt(api, "a-1") == ("await_approval",)
    r = call(api, "POST", "/v1/approve", headers=auth(keys["approver2"]),
             json={"thread_id": "a-1", "approved": False})
    assert r.json()["data"]["status"] == "refused"


def test_relinking_hands_the_post_to_the_new_approver(api, keys):
    """approver2 links their own identity; now they may approve, as themselves."""
    start_run(api, keys["runner"], "a-2")
    callback(api, start_link(api, keys["approver"], "a-2"))
    api.gh.on("POST", "/login/oauth/access_token",
              ok({"access_token": "gho_SECONDapproverTOKEN0000000000", "scope": "public_repo"}))
    callback(api, start_link(api, keys["approver2"], "a-2"))
    r = call(api, "POST", "/v1/approve", headers=auth(keys["approver2"]),
             json={"thread_id": "a-2", "approved": True})
    assert r.json()["data"]["status"] == "executed"
    (post,) = api.gh.sent("POST", f"{REPO}/issues/1/comments")
    assert post.headers["Authorization"] == "Bearer gho_SECONDapproverTOKEN0000000000"


# ── end to end: posts once, verbatim, as the approver; the token goes nowhere ─
def _every_output_file() -> dict[str, bytes]:
    """Every file the run wrote under CRA_DATA_DIR: audit, activity, trace, live, ledger."""
    root = data_dir()
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_end_to_end_the_review_posts_once_verbatim_as_the_approver(api, keys, caplog):
    """run -> link -> approve: one comment POST, exactly the text the human was shown,
    carrying the approver's token; the reads before linking carried none. Then the
    planted token is searched for in everything the run left behind."""
    with caplog.at_level(logging.DEBUG):
        shown = start_run(api, keys["runner"], "e2e")["proposed_action"]
        callback(api, start_link(api, keys["approver"], "e2e"))
        r = call(api, "POST", "/v1/approve", headers=auth(keys["approver"]),
                 json={"thread_id": "e2e", "approved": True})
        call(api, "GET", "/v1/runs/e2e", headers=auth(keys["approver"]))
    assert r.json()["data"]["status"] == "executed", r.text

    (post,) = api.gh.sent("POST", f"{REPO}/issues/1/comments")
    assert json.loads(post.content) == {"body": shown["comment"]}
    assert post.headers["Authorization"] == f"Bearer {TOKEN}"
    (label,) = api.gh.sent("POST", f"{REPO}/issues/1/labels")
    assert json.loads(label.content) == {"labels": [shown["label"]]}
    assert all("Authorization" not in g.headers for g in api.gh.requests if g.method == "GET")
    assert r.json()["data"]["result"]["comment"]["id"] == 42

    (record,) = [x for x in iter_records() if x.get("thread_id") == "e2e"]
    assert record["outcome"] == "executed" and record["approver_identity_present"] is True
    assert record["action"] == shown

    _assert_the_token_reached_nothing(api, caplog.text)


def _assert_the_token_reached_nothing(api, log_text: str) -> None:
    """The planted token is in no file under CRA_DATA_DIR, no response, no log line."""
    files = _every_output_file()
    kinds = {name.split("/", 1)[0] for name in files}
    assert {"activity", "audit", "traces", "live", "idempotency"} <= kinds, sorted(files)
    leaks = [name for name, blob in files.items() if TOKEN.encode() in blob]
    assert leaks == [], f"the approver's token reached {leaks}"
    assert all(TOKEN not in body for body in api.bodies)
    assert TOKEN not in log_text
