"""The HTTP API's contract: strict typed input, exact output, one envelope, /v1 -- and
since G3, an authenticated caller allowed the tenant it asks for (T30).

A fake graph stands in for the real one in most tests, so these pin the API layer
alone: what it accepts, what it refuses (and with which status), and exactly which
fields it sends back. The last section drives the REAL graph through the API to
prove the caller's name reaches the audit record.

Every caller authenticates with a key created in the test's own tmp data dir
(conftest points CRA_DATA_DIR there), through the same `app.api_keys.add_key`
the CLI uses.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langgraph.types import Command

from adapters.audit_jsonl import iter_records
from app import activity, api_auth, main
from app.api_keys import add_key, keys_path
from app.deps import set_graph
from errors import QuotaExceeded
from tests._graph_fakes import fresh_graph, issue_surface_registered, stub_github

ENVELOPE = {"success", "message", "data"}


class FakeGraph:
    """Records what the API asked of the graph and answers with canned state."""

    def __init__(self, state=None, snapshot_next=("execute",), raise_on_invoke=None,
                 tenant="_default"):
        self.state = state or {}
        self.snapshot_next = snapshot_next
        self.raise_on_invoke = raise_on_invoke
        self.tenant = tenant
        self.invoked: list = []

    async def ainvoke(self, payload, config):
        """Record the call; raise or return the canned state."""
        self.invoked.append((payload, config))
        if self.raise_on_invoke:
            raise self.raise_on_invoke
        return self.state

    async def aget_state(self, _config):
        """A snapshot of a run for `tenant`, paused at `snapshot_next` (empty: not waiting)."""
        values = {"tenant": self.tenant, "_policy_version": "p1",
                  "proposed_action": {"type": "comment"}}
        return SimpleNamespace(next=self.snapshot_next, created_at="t", values=values)


@pytest.fixture(name="keys")
def fixture_keys(monkeypatch):
    """Three callers: one that runs, one that also approves, one for another tenant.

    The rate limiter is process-wide, so each test gets a fresh one -- otherwise
    the 31st request of the module would be refused for a reason no test chose.
    """
    monkeypatch.setattr(api_auth, "LIMITER", api_auth.SlidingWindow())
    return {
        "runner": add_key("runner", ["_default", "merger_app"], []),
        "approver": add_key("approver", ["_default"], ["_default", "merger_app"]),
        "outsider": add_key("outsider", ["milesone"], ["milesone"]),
    }


@pytest.fixture(name="client")
def fixture_client():
    """A test client on the real app; the injected graph is cleared afterwards."""
    yield TestClient(main.app)
    set_graph(None)


@pytest.fixture(name="notices")
def fixture_notices(monkeypatch):
    """Every notification the API sends, captured instead of delivered."""
    sent: list = []

    class Recorder:
        """A Notifier that remembers."""

        def notify(self, tenant, payload):
            """Keep the call."""
            sent.append((tenant, payload))

    monkeypatch.setattr("config.get_notifier", Recorder)
    return sent


def auth(key: str) -> dict:
    """The header a caller sends."""
    return {"Authorization": f"Bearer {key}"}


def use(graph: FakeGraph) -> FakeGraph:
    """Install `graph` as the one the API resolves, and hand it back for assertions."""
    set_graph(graph)
    return graph


# ── the envelope and /v1 ─────────────────────────────────────────────────────
def test_every_body_is_the_envelope_even_errors(client):
    """A client parses one shape: success and framework errors (404) both use the envelope."""
    ok = client.get("/healthz").json()
    assert set(ok) == ENVELOPE and ok["success"] is True and ok["data"] == {"ok": True}
    missing = client.get("/v1/nothing-here")
    assert missing.status_code == 404 and set(missing.json()) == ENVELOPE
    assert missing.json()["success"] is False and missing.json()["data"] is None


def test_the_api_lives_under_v1_and_the_old_paths_are_gone(client, keys):
    """Unversioned paths must 404, or old callers keep working against an unversioned contract."""
    use(FakeGraph(state={"route": "human_review"}))
    h = auth(keys["runner"])
    assert client.post("/run/code_review", json={"target": "HEAD"}, headers=h).status_code == 404
    assert client.post("/v1/run/code_review", json={"target": "HEAD"},
                       headers=h).status_code == 200


def test_an_undeclared_field_is_a_400_naming_it(client, keys):
    """Strict input: a misspelt or unknown field is refused, not silently ignored."""
    graph = use(FakeGraph())
    r = client.post("/v1/run/code_review", json={"target": "HEAD", "tenant_id": "x"},
                    headers=auth(keys["runner"]))
    assert r.status_code == 400 and "tenant_id" in r.json()["message"]
    assert not graph.invoked, "a rejected request must never reach the graph"


def test_a_missing_target_is_a_400(client, keys):
    """A required field missing is a 400 (not FastAPI's 422) and the message names it."""
    r = client.post("/v1/run/code_review", json={"tenant": "merger_app"},
                    headers=auth(keys["runner"]))
    assert r.status_code == 400 and "target" in r.json()["message"]


def test_an_unserved_surface_is_a_404_in_the_envelope(client, keys):
    """An unknown surface is a 404 that still uses the envelope."""
    r = client.post("/v1/run/no_such_surface", json={"target": "HEAD"},
                    headers=auth(keys["runner"]))
    assert r.status_code == 404 and r.json()["success"] is False


# ── G3: authentication ───────────────────────────────────────────────────────
def test_with_no_keys_at_all_every_v1_call_is_refused_with_how_to_fix_it(client):
    """Fail CLOSED: an empty key store authenticates nobody, and says how to add a key."""
    graph = use(FakeGraph())
    for method, path in (("get", "/v1/registered"), ("get", "/v1/doctor"),
                         ("get", "/v1/runs/t1"), ("post", "/v1/run/code_review"),
                         ("post", "/v1/approve")):
        r = getattr(client, method)(path)
        assert r.status_code == 401, path
        assert set(r.json()) == ENVELOPE and "python -m app.api_keys add" in r.json()["message"]
    assert not graph.invoked
    assert client.get("/healthz").status_code == 200, "the probe stays open"


@pytest.mark.parametrize("header", [None, "Bearer", "Bearer nope", "Basic abc",
                                   "bearer-ish key"])
def test_a_missing_or_unknown_key_is_a_401(client, keys, header):
    """No header, no key, a wrong key or another scheme: 401 + WWW-Authenticate, nothing runs."""
    assert keys
    graph = use(FakeGraph())
    headers = {"Authorization": header} if header else {}
    r = client.post("/v1/run/code_review", json={"target": "HEAD"}, headers=headers)
    assert r.status_code == 401 and r.json()["success"] is False
    assert r.headers["WWW-Authenticate"] == "Bearer"
    assert not graph.invoked


def test_an_unauthenticated_body_error_is_still_a_401_not_a_400(client, keys):
    """Authentication comes first: an anonymous caller learns nothing about the schema."""
    assert keys
    r = client.post("/v1/run/code_review", json={"tenant_id": "x"})
    assert r.status_code == 401


def test_a_corrupt_key_store_refuses_everyone(client):
    """A key file that will not parse is the server's fault: 500, and nobody gets in."""
    keys_path().parent.mkdir(parents=True, exist_ok=True)
    keys_path().write_text("{not json", encoding="utf-8")
    r = client.get("/v1/registered", headers=auth("anything"))
    assert r.status_code == 500 and r.json()["success"] is False


def test_a_revoked_key_stops_working_at_once(client, keys):
    """The store is read per request, so a revoke needs no restart."""
    use(FakeGraph())
    assert client.get("/v1/registered", headers=auth(keys["runner"])).status_code == 200
    data = json.loads(keys_path().read_text(encoding="utf-8"))
    data["keys"] = [e for e in data["keys"] if e["caller"] != "runner"]
    keys_path().write_text(json.dumps(data), encoding="utf-8")
    assert client.get("/v1/registered", headers=auth(keys["runner"])).status_code == 401


# ── G3: caller -> tenant ─────────────────────────────────────────────────────
def test_a_caller_cannot_run_a_tenant_its_key_does_not_allow(client, keys):
    """403 naming caller and tenant -- and the graph is never invoked."""
    graph = use(FakeGraph())
    r = client.post("/v1/run/code_review", json={"tenant": "milesone", "target": "HEAD"},
                    headers=auth(keys["runner"]))
    assert r.status_code == 403
    assert "runner" in r.json()["message"] and "milesone" in r.json()["message"]
    assert not graph.invoked


def test_the_run_carries_the_callers_name_into_state(client, keys):
    """`requested_by` is the caller's NAME, which is how it reaches the audit record."""
    graph = use(FakeGraph(state={"route": "human_review"}))
    client.post("/v1/run/code_review", json={"target": "HEAD", "tenant": "merger_app"},
                headers=auth(keys["runner"]))
    payload, _ = graph.invoked[0]
    assert payload["requested_by"] == "runner" and payload["tenant"] == "merger_app"
    assert keys["runner"] not in str(payload), "the key never enters state"


def test_a_surface_the_tenant_has_not_enabled_is_a_403(client, keys):
    """resolve_tenant's PermissionError is still the 403 it was before G3."""
    use(FakeGraph(raise_on_invoke=PermissionError("tenant has not enabled surface")))
    r = client.post("/v1/run/code_review", json={"target": "HEAD"},
                    headers=auth(keys["runner"]))
    assert r.status_code == 403 and "not enabled" in r.json()["message"]


def test_a_tenant_over_its_run_quota_is_a_429_with_retry_after(client, keys):
    """G12: resolve_tenant's QuotaExceeded is a 429, not the 403 its PermissionError base
    would otherwise map to -- the same request succeeds later, and Retry-After says when."""
    use(FakeGraph(raise_on_invoke=QuotaExceeded("runs_per_hour spent", retry_after_s=120)))
    r = client.post("/v1/run/code_review", json={"target": "HEAD"},
                    headers=auth(keys["runner"]))
    assert r.status_code == 429 and r.headers["Retry-After"] == "120"
    assert set(r.json()) == ENVELOPE and "runs_per_hour" in r.json()["message"]


# ── G12: per-caller request rate ─────────────────────────────────────────────
def test_a_caller_over_its_request_rate_gets_a_429(client, keys, monkeypatch):
    """CRA_API_RATE_PER_MIN per caller; one caller's burst does not lock out another."""
    monkeypatch.setenv("CRA_API_RATE_PER_MIN", "2")
    use(FakeGraph())
    h = auth(keys["runner"])
    assert [client.get("/v1/registered", headers=h).status_code for _ in range(2)] == [200, 200]
    over = client.get("/v1/registered", headers=h)
    assert over.status_code == 429 and int(over.headers["Retry-After"]) >= 1
    assert set(over.json()) == ENVELOPE
    assert client.get("/v1/registered", headers=auth(keys["approver"])).status_code == 200


def test_the_sliding_window_frees_a_slot_as_the_oldest_request_ages_out():
    """The limiter itself: refused requests are not counted, and the window slides."""
    window = api_auth.SlidingWindow(window_s=60)
    assert window.admit("c", 2, now=0) == 0 and window.admit("c", 2, now=10) == 0
    assert window.admit("c", 2, now=20) == 40        # the request at 0 frees at 60
    assert window.admit("c", 2, now=60.5) == 0


@pytest.mark.parametrize("value", ["0", "-1", "lots"])
def test_the_rate_cannot_be_switched_off(monkeypatch, value):
    """There is no 'unlimited': 0 or garbage is a config error, not a disabled limit."""
    monkeypatch.setenv("CRA_API_RATE_PER_MIN", value)
    with pytest.raises(ValueError):
        api_auth.rate_per_min()


# ── /v1/run results ──────────────────────────────────────────────────────────
def test_a_run_sends_exactly_the_agreed_fields(client, keys):
    """The response is the declared model only; raw state (tokens, evidence) never leaks."""
    use(FakeGraph(state={"route": "ai_investigation", "_policy_version": "p1",
                         "review": SimpleNamespace(decision="escalate_to_human"),
                         "github_token": "SECRET", "evidence": {"files": ["a.py"]}}))
    data = client.post("/v1/run/code_review", json={"target": "HEAD"},
                       headers=auth(keys["runner"])).json()["data"]
    assert set(data) == set(main.RunResultV1.model_fields)
    assert data["status"] == "ended" and data["review"] == "escalate_to_human"
    assert "SECRET" not in str(data), "state fields outside the model must never leak out"


def _paused(comment="the review text, quoting `secret_code()`"):
    """A FakeGraph whose run stops at the approval gate."""
    pause = SimpleNamespace(value={"proposed_action": {"type": "comment", "comment": comment},
                                   "reasoning": "why", "policy_version": "p1",
                                   "surface": "code_review", "target": "HEAD"})
    return FakeGraph(state={"route": "ai_investigation", "__interrupt__": (pause,)})


def test_a_paused_run_returns_what_a_human_needs(client, keys, notices):
    """An interrupted run reports the thread and the exact proposed action to approve."""
    assert notices == []
    use(_paused())
    body = client.post("/v1/run/code_review", json={"target": "HEAD", "thread_id": "t1"},
                       headers=auth(keys["runner"])).json()
    assert body["data"]["status"] == "awaiting_approval" and body["data"]["thread_id"] == "t1"
    assert body["data"]["proposed_action"]["type"] == "comment"


def test_a_paused_run_notifies_its_approvers_without_the_text(client, keys, notices):
    """G13: one notice per pause, naming the run, who started it and who may approve --
    with a SUMMARY of the action, never the comment (model output over evidence)."""
    use(_paused())
    client.post("/v1/run/code_review", json={"target": "HEAD", "thread_id": "t1"},
                headers=auth(keys["runner"]))
    assert len(notices) == 1
    tenant, payload = notices[0]
    assert tenant == "_default" and payload["thread_id"] == "t1"
    assert payload["requested_by"] == "runner" and payload["approvers"] == ["approver"]
    assert payload["action"] == {"type": "comment", "label": None, "comment_chars": 40}
    assert "secret_code" not in json.dumps(payload)
    assert all(k not in json.dumps(payload) for k in keys.values())


def test_a_run_that_ends_notifies_nobody(client, keys, notices):
    """Only a pause at the gate needs a human."""
    use(FakeGraph(state={"route": "human_review"}))
    client.post("/v1/run/code_review", json={"target": "HEAD"}, headers=auth(keys["runner"]))
    assert notices == []


def test_a_broken_notifier_never_costs_the_caller_its_thread_id(client, keys, monkeypatch):
    """The run is paused (the durable fact); an invalid CRA_NOTIFIER is logged, not raised."""
    monkeypatch.setenv("CRA_NOTIFIER", "carrier_pigeon")
    use(_paused())
    r = client.post("/v1/run/code_review", json={"target": "HEAD", "thread_id": "t9"},
                    headers=auth(keys["runner"]))
    assert r.status_code == 200 and r.json()["data"]["thread_id"] == "t9"


# ── /v1/approve ──────────────────────────────────────────────────────────────
@pytest.mark.parametrize("approved", ["yes", 1, "true", None, {"approved": "yes"},
                                      {"approved": True}])
def test_approval_takes_a_real_boolean_only(client, keys, approved):
    """A truthy non-boolean used to be read as a refusal and resumed the run; now it
    is a 400 and the run stays paused for a real answer. A nested dict too, even one
    that await_approval itself would accept: the API's contract is a bare boolean."""
    graph = use(FakeGraph())
    r = client.post("/v1/approve", json={"thread_id": "t1", "approved": approved},
                    headers=auth(keys["approver"]))
    assert r.status_code == 400 and not graph.invoked


def test_approving_a_run_that_is_not_waiting_is_a_409(client, keys):
    """Approving a thread with nothing pending is a conflict, not a silent resume."""
    use(FakeGraph(snapshot_next=()))
    r = client.post("/v1/approve", json={"thread_id": "t1", "approved": True},
                    headers=auth(keys["approver"]))
    assert r.status_code == 409 and r.json()["success"] is False


def test_approving_an_unknown_thread_is_a_409(client, keys):
    """No run, no tenant to authorise against: nothing is waiting."""
    use(FakeGraph(snapshot_next=(), tenant=None))
    r = client.post("/v1/approve", json={"thread_id": "nope", "approved": True},
                    headers=auth(keys["approver"]))
    assert r.status_code == 409


def test_a_caller_who_may_only_run_cannot_approve(client, keys):
    """G13: the bot that opened a review is not its approver. 403, and nothing resumes."""
    graph = use(FakeGraph())
    r = client.post("/v1/approve", json={"thread_id": "t1", "approved": True},
                    headers=auth(keys["runner"]))
    assert r.status_code == 403 and "runner" in r.json()["message"]
    assert not graph.invoked, "a refused approver must resume nothing"


def test_an_approver_for_another_tenant_cannot_approve_this_one(client, keys):
    """The tenant comes from the paused run's checkpoint, so it cannot be claimed."""
    graph = use(FakeGraph(tenant="merger_app"))
    r = client.post("/v1/approve", json={"thread_id": "t1", "approved": True},
                    headers=auth(keys["outsider"]))
    assert r.status_code == 403 and not graph.invoked


def test_the_tenant_check_comes_before_the_state_check(client, keys):
    """A caller with no right to the tenant learns nothing about whether it is waiting."""
    use(FakeGraph(snapshot_next=(), tenant="merger_app"))
    r = client.post("/v1/approve", json={"thread_id": "t1", "approved": True},
                    headers=auth(keys["outsider"]))
    assert r.status_code == 403


def test_a_denial_is_reported_as_refused(client, keys):
    """execute's PermissionError on a denial is the expected outcome, reported as `refused`."""
    use(FakeGraph(raise_on_invoke=PermissionError("execute() refused")))
    data = client.post("/v1/approve", json={"thread_id": "t1", "approved": False},
                       headers=auth(keys["approver"])).json()["data"]
    assert data["status"] == "refused" and data["approved"] is False


def test_an_approved_run_reports_what_was_written(client, keys):
    """An approved resume reports `executed` and what the sink wrote."""
    graph = use(FakeGraph(state={"approved": True, "result": {"review": {"markdown": "r.md"}}}))
    body = client.post("/v1/approve", json={"thread_id": "t1", "approved": True},
                       headers=auth(keys["approver"])).json()
    assert body["data"]["status"] == "executed" and body["message"] == "the review was written"
    command, _ = graph.invoked[0]
    assert isinstance(command, Command) and command.resume is True
    assert command.update == {"decided_by": "approver"}, "who answered travels into the run"


# ── read-only routes ─────────────────────────────────────────────────────────
def test_run_status_and_registered_are_enveloped(client, keys):
    """The read-only endpoints use the envelope too, with the paused step exposed."""
    use(FakeGraph(snapshot_next=("await_approval",)))
    status = client.get("/v1/runs/t1", headers=auth(keys["runner"])).json()["data"]
    assert status["awaiting_approval"] is True and status["next"] == ["await_approval"]
    # A denied run (or an approved one whose post failed) stops in `execute`: it has
    # a next step, but no human is being asked anything.
    use(FakeGraph(snapshot_next=("execute",)))
    stopped = client.get("/v1/runs/t1", headers=auth(keys["runner"])).json()["data"]
    assert stopped["awaiting_approval"] is False and stopped["next"] == ["execute"]
    reg = client.get("/v1/registered", headers=auth(keys["outsider"])).json()
    assert reg["success"] is True and "llm" in reg["data"]["selected"]
    assert reg["data"]["selected"]["notifier"] == "log"


def test_a_run_of_another_tenant_cannot_be_read(client, keys):
    """A pending run's proposed action is for its tenant's callers only."""
    use(FakeGraph(tenant="merger_app"))
    assert client.get("/v1/runs/t1", headers=auth(keys["outsider"])).status_code == 403
    assert client.get("/v1/runs/t1", headers=auth(keys["approver"])).status_code == 200


def test_an_unknown_run_is_a_404(client, keys):
    """A thread the checkpointer has never seen."""

    class Empty(FakeGraph):
        """No such thread."""

        async def aget_state(self, _config):
            """A snapshot with no checkpoint behind it."""
            return SimpleNamespace(next=(), created_at=None, values={})

    use(Empty())
    r = client.get("/v1/runs/nope", headers=auth(keys["runner"]))
    assert r.status_code == 404 and r.json()["success"] is False


def test_doctor_is_any_callers_and_enveloped(client, keys, monkeypatch):
    """/v1/doctor reports its checks to any valid caller; a failed check is named in message."""
    report = {"checks": [{"status": "FAIL", "check": "model server", "detail": "down"}],
              "failed": 1, "warned": 0}
    monkeypatch.setattr(main, "run_checks",
                        lambda gates: SimpleNamespace(as_dict=lambda: report))
    body = client.get("/v1/doctor", headers=auth(keys["outsider"])).json()
    assert body["success"] is True and body["data"]["failed"] == 1
    assert "1 check(s) failed" in body["message"]
    assert client.get("/v1/doctor").status_code == 401


# ── correlation and the activity log ────────────────────────────────────────
def test_an_inbound_correlation_id_is_echoed(client, keys):
    """A caller can quote its own id when reporting a problem."""
    use(FakeGraph())
    r = client.get("/v1/registered", headers={**auth(keys["runner"]),
                                              "X-Correlation-Id": "abc-123"})
    assert r.headers["X-Correlation-Id"] == "abc-123"


def test_a_correlation_id_is_minted_when_absent_even_on_errors(client):
    """Every response carries one, a 401 included -- that is when a caller needs it."""
    r = client.get("/v1/registered")
    assert r.status_code == 401 and len(r.headers["X-Correlation-Id"]) >= 32


def test_the_activity_log_names_the_caller_and_never_holds_a_key(client, keys):
    """The request record carries the caller's NAME; no key appears anywhere in the log."""
    use(FakeGraph())
    client.get("/v1/registered", headers={**auth(keys["runner"]), "X-Correlation-Id": "c-1"})
    text = "".join(p.read_text(encoding="utf-8") for p in activity.log_dir().glob("*.jsonl"))
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    request = [r for r in rows if r["correlation_id"] == "c-1" and
               r["operation_type"] == "request"]
    assert request and request[0]["metadata"]["caller"] == "runner"
    assert all(k not in text for k in keys.values())


# ── the real graph, through the API: who started it, who answered ───────────
@pytest.fixture(name="real_graph")
def fixture_real_graph(monkeypatch):
    """The real graph, GitHub stubbed, an issue-shaped surface that reaches the gate."""
    posted = stub_github(monkeypatch)
    with issue_surface_registered():
        graph = fresh_graph()
        set_graph(graph)
        yield SimpleNamespace(graph=graph, posted=posted)


def _start_real(client, key, thread_id):
    """POST a run that pauses at the gate on the real graph; return its data."""
    r = client.post("/v1/run/code_review", headers=auth(key),
                    json={"target": "https://x/issues/1", "thread_id": thread_id})
    assert r.status_code == 200, r.json()
    assert r.json()["data"]["status"] == "awaiting_approval"
    return r.json()["data"]


@pytest.mark.usefixtures("notices")
def test_the_audit_record_names_who_started_and_who_approved(client, keys, real_graph):
    """G3/G13 end to end: requested_by and decided_by are in the executed run's record."""
    _start_real(client, keys["runner"], "e2e-1")
    r = client.post("/v1/approve", json={"thread_id": "e2e-1", "approved": True},
                    headers=auth(keys["approver"]))
    assert r.json()["data"]["status"] == "executed" and len(real_graph.posted) == 1
    (record,) = [x for x in iter_records() if x.get("thread_id") == "e2e-1"]
    assert record["outcome"] == "executed"
    assert (record["requested_by"], record["decided_by"]) == ("runner", "approver")


@pytest.mark.usefixtures("notices")
def test_a_denial_record_names_who_denied(client, keys, real_graph):
    """await_approval writes the denial record itself; it sees decided_by too."""
    _start_real(client, keys["runner"], "e2e-2")
    r = client.post("/v1/approve", json={"thread_id": "e2e-2", "approved": False},
                    headers=auth(keys["approver"]))
    assert r.json()["data"]["status"] == "refused" and real_graph.posted == []
    (record,) = [x for x in iter_records() if x.get("thread_id") == "e2e-2"]
    assert (record["outcome"], record["decided_by"]) == ("denied", "approver")


@pytest.mark.usefixtures("notices")
def test_a_refused_approver_leaves_the_real_run_waiting(client, keys, real_graph):
    """403 and the run is still paused at the gate for someone who may answer it."""
    _start_real(client, keys["runner"], "e2e-3")
    r = client.post("/v1/approve", json={"thread_id": "e2e-3", "approved": True},
                    headers=auth(keys["runner"]))
    assert r.status_code == 403 and real_graph.posted == []
    cfg = {"configurable": {"thread_id": "e2e-3"}}
    assert real_graph.graph.get_state(cfg).next == ("await_approval",)


# ── G9 / G7 outcomes, reported as what they are ─────────────────────────────
def test_an_error_escalated_run_says_a_human_must_look(client, keys):
    """G9: a node before the gate failed and the graph escalated. Not a plain "ended" --
    that read like the gate had judged the change."""
    error = {"node": "generate_diagnosis", "family": "external",
             "error": "ProviderError: model server unreachable"}
    use(FakeGraph(state={"route": "ai_investigation", "_error": error,
                         "_policy_version": "p1"}))
    body = client.post("/v1/run/code_review", json={"target": "HEAD"},
                       headers=auth(keys["runner"])).json()
    assert body["success"] is True and body["data"]["status"] == "escalated_on_error"
    assert body["data"]["error"] == error
    assert "generate_diagnosis" in body["message"] and "human must review" in body["message"]
    assert set(body["data"]) == set(main.RunResultV1.model_fields)


def test_a_plain_ended_run_carries_no_error(client, keys):
    """The error field is only for the error path."""
    use(FakeGraph(state={"route": "human_review"}))
    data = client.post("/v1/run/code_review", json={"target": "HEAD"},
                       headers=auth(keys["runner"])).json()["data"]
    assert data["status"] == "ended" and data["error"] is None


def test_a_duplicate_post_is_reported_as_one(client, keys):
    """G7: execute found the action already posted and sent nothing; the approver is told
    so, and which run posted it -- not "the review was written"."""
    dup = {"run_id": "run-first", "posted_at": "2026-12-10T09:00:00+00:00"}
    use(FakeGraph(state={"approved": True, "result": {"comment": {"id": 1}, "duplicate_of": dup},
                         "_idempotency": {"status": "duplicate", "key": "k"}}))
    body = client.post("/v1/approve", json={"thread_id": "t1", "approved": True},
                       headers=auth(keys["approver"])).json()
    assert body["data"]["status"] == "duplicate" and body["data"]["duplicate_of"] == dup
    assert "nothing was posted again" in body["message"] and "run-first" in body["message"]


@pytest.mark.usefixtures("notices")
def test_approving_the_same_action_twice_posts_once_through_the_api(client, keys, real_graph):
    """End to end on the real graph: two runs of one change, both approved -- the second
    is reported as a duplicate of the first, and only one comment was posted."""
    _start_real(client, keys["runner"], "dup-1")
    first = client.post("/v1/approve", json={"thread_id": "dup-1", "approved": True},
                        headers=auth(keys["approver"])).json()
    _start_real(client, keys["runner"], "dup-2")
    second = client.post("/v1/approve", json={"thread_id": "dup-2", "approved": True},
                         headers=auth(keys["approver"])).json()
    assert first["data"]["status"] == "executed" and second["data"]["status"] == "duplicate"
    assert second["data"]["duplicate_of"]["run_id"] and len(real_graph.posted) == 1
