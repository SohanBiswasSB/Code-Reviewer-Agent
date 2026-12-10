"""The hosted OpenAI adapter, against a fake client -- no request ever leaves the process.

Pins what `adapters/llm_openai.py` promises: strict structured output that the
caller still sees in its own shape, a refused or missing key as ProviderAuthError
(never retried, never quoting the key), 429/5xx through the SAME `with_retry`
policy and breaker as LM Studio, usage recorded for the G12 budget, and the key
absent from every error, repr, activity record and trace.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import openai
import pytest

import config
from adapters import llm_lmstudio, llm_openai
from adapters.llm_openai import OpenAILLM, restore_optional, strict_schema
from errors import ConfigError, ProviderAuthError, ProviderError
from nodes.generate_diagnosis import _parse_diagnosis
from schemas.diagnosis import diagnosis_request_schema
from tests._llm_fakes import chat_client, chat_reply

KEY = "sk-proj-test-openai-key-0123456789abcdef"
FRAGMENT = KEY[-4:]                 # what OpenAI's own 401 text quotes of a key
REQ = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
USAGE = SimpleNamespace(prompt_tokens=120, completion_tokens=30)


def _status(cls, code: int, text: str = "boom"):
    """A real openai APIStatusError subclass for HTTP `code`, as the SDK raises it."""
    return cls(text, response=httpx.Response(code, request=REQ), body=None)


@pytest.fixture(autouse=True)
def _no_shell_openai_settings(monkeypatch):
    """A shell configured for the real thing must not leak into these tests."""
    for name in ("OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_MODEL_JUDGE",
                 "OPENAI_MODEL_DIAGNOSIS", "OPENAI_MODEL_UTILITY", "LLM_PROVIDER_DIAGNOSIS",
                 "LLM_PROVIDER_UTILITY", "CRA_MAX_TOKENS", "CRA_TEMPERATURE",
                 "CRA_TEMPERATURE_DIAGNOSIS", "CRA_TEMPERATURE_JUDGE", "CRA_LLM_RETRIES",
                 "CRA_TRACE_PROMPTS"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(name="fake_openai")
def fixture_fake_openai(monkeypatch):
    """Route the adapter's `OpenAI(...)` to a fake; yields (sent kwargs, client kwargs, replies).

    `replies` is the queue `create` answers from: an exception is raised, a reply
    returned. The key is set, and the breaker is fresh so no test inherits
    another's failures.
    """
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    monkeypatch.setattr(llm_lmstudio, "_BREAKER", llm_lmstudio.CircuitBreaker())
    monkeypatch.setattr(llm_lmstudio.time, "sleep", lambda _s: None)
    sent: list[dict] = []
    built: list[dict] = []
    replies: list = []

    def create(**kw):
        sent.append(kw)
        nxt = replies.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    def build(**kw):
        built.append(kw)
        return chat_client(create)
    monkeypatch.setattr(llm_openai, "OpenAI", build)
    return sent, built, replies


def _activity_and_traces(tmp_path) -> str:
    """Every activity and trace row this test wrote, as one string to search."""
    var = tmp_path / "var"
    return "\n".join(p.read_text(encoding="utf-8")
                     for sub in ("activity", "traces") for p in (var / sub).glob("*.jsonl"))


# ── structured output ────────────────────────────────────────────────────────
def test_the_schema_goes_out_strict_and_the_reply_comes_back_in_our_shape(fake_openai):
    """OpenAI strict mode needs every property required; our optional fields go out
    nullable, and the nulls that introduced are removed from the reply."""
    sent, built, replies = fake_openai
    reply = {"summary": "s", "severity": "medium", "proposed_comment": "c",
             "proposed_label": None, "citations": [{"snippet_id": "iss-1"}],
             "findings": [{"file": "a.py", "issue": "i", "severity": None, "line": None,
                           "suggestion": None, "grounded": None, "citation_ids": None}]}
    replies.append(chat_reply(json.dumps(reply), finish_reason="stop", usage=USAGE))
    llm = OpenAILLM("gpt-test-model", role="diagnosis")

    text = llm.complete("sys", "user", json_schema=diagnosis_request_schema())

    (kw,) = sent
    assert kw["model"] == "gpt-test-model" and kw["temperature"] == 0.0
    assert kw["max_completion_tokens"] == 2048 and "max_tokens" not in kw
    fmt = kw["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    wire = fmt["json_schema"]["schema"]
    assert set(wire["required"]) == set(wire["properties"])
    finding = wire["properties"]["findings"]["items"]
    assert set(finding["required"]) == set(finding["properties"])
    assert finding["properties"]["severity"]["enum"][-1] is None
    assert built[0]["max_retries"] == 0, "one retry loop: with_retry's"

    data = json.loads(text)
    assert "proposed_label" in data and data["proposed_label"] is None   # null allowed there
    assert data["findings"] == [{"file": "a.py", "issue": "i"}]          # added nulls gone
    diag = _parse_diagnosis(text, [{"id": "iss-1", "score": 0.9}])
    assert diag.severity == "medium" and diag.findings[0].file == "a.py"


def test_strict_schema_leaves_the_callers_schema_untouched():
    """Pure: the schema object a node passes is not rewritten in place."""
    schema = diagnosis_request_schema()
    before = json.dumps(schema, sort_keys=True)
    strict_schema(schema)
    assert json.dumps(schema, sort_keys=True) == before


def test_a_reply_that_is_not_json_is_returned_verbatim():
    """A reply cut off by the token cap must reach `_parse_diagnosis` unchanged,
    which fails it safe -- the adapter never repairs content."""
    cut = '{"summary": "loops loops loops'
    assert restore_optional(cut, diagnosis_request_schema()) == cut


def test_free_text_has_no_response_format(fake_openai):
    """The judge's call is free text: no schema is sent and the text is untouched."""
    sent, _built, replies = fake_openai
    replies.append(chat_reply('{"not": null}'))
    assert OpenAILLM("gpt-test-model", role="judge").complete("s", "u") == '{"not": null}'
    assert "response_format" not in sent[0]


# ── the key ──────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("cls,code", [(openai.AuthenticationError, 401),
                                      (openai.PermissionDeniedError, 403)])
def test_a_refused_key_is_a_provider_auth_error_and_is_not_retried(fake_openai, tmp_path,
                                                                   cls, code):
    """401/403 is a reached server refusing the key: one attempt, a ConfigError (the
    failure edge escalates it), and the SDK's text -- which quotes the key -- dropped."""
    sent, _built, replies = fake_openai
    replies.extend([_status(cls, code, f"Incorrect API key provided: sk-proj-***{FRAGMENT}")]
                   * 3)
    with pytest.raises(ProviderAuthError, match="OPENAI_API_KEY") as e:
        OpenAILLM("gpt-test-model", role="judge").complete("s", "u")
    assert len(sent) == 1, "a wrong key does not improve on a retry"
    assert isinstance(e.value, ConfigError) and not isinstance(e.value, PermissionError)
    assert e.value.__cause__ is None and e.value.__suppress_context__
    assert llm_lmstudio.transient_reason(e.value) is None
    logged = _activity_and_traces(tmp_path)
    assert "ProviderAuthError" in logged, "the failed call is recorded -- without the key"
    for text in (str(e.value), logged):
        assert KEY not in text and FRAGMENT not in text


def test_a_missing_key_fails_before_any_request(fake_openai, monkeypatch):
    """No key, nothing sent: the message says it is not set, not that it was refused."""
    sent, built, _replies = fake_openai
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ProviderAuthError, match="not set") as e:
        OpenAILLM("gpt-test-model", role="judge").complete("s", "u")
    assert "refused" not in str(e.value) and sent == [] and built == []


def test_the_key_reaches_the_client_and_nowhere_else(fake_openai, monkeypatch):
    """The client gets the key and the optional base URL; the repr gets neither key."""
    _sent, built, replies = fake_openai
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example/v1/")
    replies.append(chat_reply("ok"))
    llm = OpenAILLM("gpt-test-model", role="judge")
    llm.complete("s", "u")
    assert built[0]["api_key"] == KEY and built[0]["base_url"] == "https://gateway.example/v1"
    assert KEY not in repr(llm)


# ── retries: the same policy and breaker as LM Studio ────────────────────────
@pytest.mark.parametrize("err", [
    _status(openai.RateLimitError, 429),
    _status(openai.InternalServerError, 500),
    openai.APIConnectionError(request=REQ),
])
def test_rate_limits_and_server_errors_are_retried_by_the_shared_policy(fake_openai, err):
    """429, 5xx and a dropped connection are transient: retried, then the reply wins."""
    sent, _built, replies = fake_openai
    replies.extend([err, chat_reply("ok", usage=USAGE)])
    assert OpenAILLM("gpt-test-model", role="judge").complete("s", "u") == "ok"
    assert len(sent) == 2


def test_an_outage_outlasting_the_retries_is_a_provider_error(fake_openai, monkeypatch):
    """Exhausted retries raise ProviderError, the class the graph's failure edge escalates."""
    monkeypatch.setenv("CRA_LLM_RETRIES", "1")
    sent, _built, replies = fake_openai
    replies.extend([_status(openai.InternalServerError, 503)] * 2)
    with pytest.raises(ProviderError, match="after 2 attempt"):
        OpenAILLM("gpt-test-model", role="judge").complete("s", "u")
    assert len(sent) == 2


def test_the_call_goes_through_with_retry_itself(fake_openai, monkeypatch):
    """Reused, not copied: patching LM Studio's `with_retry` reaches this adapter too."""
    _sent, _built, replies = fake_openai
    seen = {}

    def fake_retry(call, **kw):
        seen.update(kw)
        return call()
    monkeypatch.setattr(llm_lmstudio, "with_retry", fake_retry)
    replies.append(chat_reply("fine"))
    assert OpenAILLM("gpt-test-model", role="judge").complete("s", "u") == "fine"
    assert seen == {"what": "completion", "role": "judge", "model": "gpt-test-model"}


# ── usage, tracing, logging ──────────────────────────────────────────────────
def test_usage_is_kept_for_the_budget_and_logged_without_prompt_text(fake_openai, tmp_path):
    """`last_usage` feeds G12; the activity record has the counts; the trace has the
    prompt hash but not its text (CRA_TRACE_PROMPTS is off)."""
    _sent, _built, replies = fake_openai
    replies.append(chat_reply("ok", finish_reason="stop", usage=USAGE))
    llm = OpenAILLM("gpt-test-model", role="judge")
    llm.complete("SYSTEM-TEXT", "USER-TEXT")
    assert llm.last_usage == {"prompt_tokens": 120, "completion_tokens": 30,
                              "total_tokens": 150}
    logged = _activity_and_traces(tmp_path)
    assert '"prompt_tokens": 120' in logged and '"target_service": "openai"' in logged
    assert "prompt_sha" in logged and "USER-TEXT" not in logged and KEY not in logged


def test_a_reply_without_usage_reports_none_not_zero(fake_openai):
    """Unreported is not free: the budget fails closed on None (nodes/_budget.py)."""
    _sent, _built, replies = fake_openai
    replies.append(chat_reply("ok"))
    llm = OpenAILLM("gpt-test-model", role="judge")
    llm.complete("s", "u")
    assert llm.last_usage is None


# ── which model: from env, never the adapter ─────────────────────────────────
def test_the_openai_model_per_role_comes_from_env(monkeypatch):
    """`OPENAI_MODEL_<ROLE>` wins over `OPENAI_MODEL`; neither set is a ConfigError."""
    monkeypatch.setenv("LLM_PROVIDER", "lmstudio")
    monkeypatch.setenv("LLM_PROVIDER_JUDGE", "openai")
    monkeypatch.setenv("CRA_PLATFORM", "cuda")
    monkeypatch.setenv("CRA_PROFILE", "portable")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-shared")
    assert config.llm_binding("judge") == ("openai", "gpt-shared")
    monkeypatch.setenv("OPENAI_MODEL_JUDGE", "gpt-judge")
    judge = config.get_llm("judge")
    assert isinstance(judge, OpenAILLM) and judge.model == "gpt-judge"
    monkeypatch.delenv("OPENAI_MODEL_JUDGE")
    monkeypatch.delenv("OPENAI_MODEL")
    with pytest.raises(ConfigError, match="OPENAI_MODEL_JUDGE"):
        config.get_llm("judge")
