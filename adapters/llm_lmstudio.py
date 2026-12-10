"""LM Studio — local models over its OpenAI-compatible server.

LM Studio speaks the OpenAI wire format, so the same client shape drives a hosted
provider and a local one; only `base_url` changes. That is why this is a separate
adapter rather than a flag on the OpenAI one: the model ids, the temperature
policy and the reachability failure mode are all different.

Two things worth knowing about this file:

  · `available_models()` uses **urllib from the stdlib, not the openai client**.
    It was written so `doctor` could say "LM Studio is not running" or "that
    model id is not loaded" with nothing from requirements-local.txt installed.
    That no longer holds for this module: under the imports-at-top rule `openai`
    moved to requirements.txt and is imported at the top of this file, and
    `doctor` imports it through the `adapters` package. What the urllib path
    still buys is a plain `ConnectionError` with an actionable message, which
    `with_retry` classifies as transient when the lookup runs inside a model call.

  · **The model id SENT is the id LM Studio reports, resolved strictly (T26).**
    Profiles name models briefly (`qwen3-4b`); LM Studio's API rejects anything
    but its own identifier (`qwen/qwen3-4b`). The adapter used to send the
    configured id verbatim, so `doctor` (which matched loosely) reported OK while
    every real call failed with "Invalid model identifier". Resolving makes the
    matcher load-bearing for WHICH WEIGHTS RUN -- which is why it is strict: the
    old `w in g` clause would have bound `qwen3-8b` to a DeepSeek-R1 distill and
    then actually called it.

  · **A circuit breaker sits in front of every model-server call (G9,
    2026-12-10)**, in `with_retry`, so the chat client, the embedder and the
    rerank gateway share it. Retries handle a blip; the breaker handles an
    outage: after `CRA_BREAKER_FAILURES` consecutive failed calls it fails fast
    for `CRA_BREAKER_COOLDOWN_S` instead of spending every caller's full retry
    budget against a server that is down. See `CircuitBreaker`.
"""
from __future__ import annotations

import json as _json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field

import openai
from openai import OpenAI

import registry
from adapters.tracer_jsonl import hash_text, prompts_enabled
from app.activity import WARNING, ActivityLogger, log_event
from errors import ProviderAuthError, ProviderError
from registry import adapter

DEFAULT_BASE_URL = "http://localhost:1234/v1"
# LM Studio ignores the key but the OpenAI client requires a non-empty one.
PLACEHOLDER_KEY = "lm-studio"


def base_url() -> str:
    """`LMSTUDIO_BASE_URL` (default localhost:1234/v1), without a trailing slash."""
    return os.getenv("LMSTUDIO_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def api_key() -> str:
    """`LMSTUDIO_API_KEY`, or the placeholder a bare LM Studio ignores.

    A local or tailnet LM Studio has no authentication, so the placeholder was
    enough. A hosted OpenAI-compatible gateway in front of the same models answers
    401 to it. Every caller of the model server reads the key here: the chat
    client, the embedder, `available_models` and the monitor. It is never logged
    and never written to an audit or trace record.
    """
    return os.getenv("LMSTUDIO_API_KEY") or PLACEHOLDER_KEY


def auth_headers() -> dict[str, str]:
    """The `Authorization` header for a stdlib urllib call, or none without a key.

    The openai client adds the header itself. This covers the urllib paths
    (`available_models`, the monitor), which would otherwise fail on a gateway
    with an HTTP 401 that reads like "server down".
    """
    key = os.getenv("LMSTUDIO_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


# ── retry ────────────────────────────────────────────────────────────────────
# A model call is a pure function of its prompt (temperature 0, no side effects),
# so repeating one is safe -- the question is only WHICH failures are worth it.
#
# The OpenAI client already retried transport errors, 429 and 5xx twice, silently.
# What it never retried is the failure that actually killed a real run
# (2026-11-16, 2:59 PM): LM Studio's MLX backend crashed mid-generation and the
# server reported that as **HTTP 400** -- "Error in iterating prediction stream:
# ... fatal exception in the backend generation thread". A 400 means "your request
# is wrong" everywhere else, so nothing retried it, and three minutes of diagnosis
# were thrown away by a one-off crash in the judge call.
#
# So the policy lives here, in one place, with the client's own retries turned
# off (`max_retries=0`) -- two nested retry loops multiply, and the hidden one
# never shows up in a trace.
#
# The 400 case is an ALLOWLIST of observed crash text, like ROLE_PREFIXES: a
# genuinely bad request (unknown model id, schema rejected) must fail on the
# first attempt, because retrying it only triples the time to the same error.
CRASH_SIGNATURES = (
    "Error in iterating prediction stream",
    "backend generation thread",
)
DEFAULT_RETRIES = 2                 # i.e. up to 3 attempts
DEFAULT_BACKOFF_S = (5.0, 15.0)     # long enough for LM Studio to reload a crashed model


def transient_reason(e: BaseException) -> str | None:
    """Why `e` is worth another attempt, or None if it must propagate now."""
    if isinstance(e, ConnectionError):
        # From `available_models()` -- the model-id lookup, which is stdlib
        # urllib (see module docstring), not the openai client.
        return "could not reach the model server to resolve the model id"
    if isinstance(e, openai.APITimeoutError):
        return "the model server timed out"
    if isinstance(e, openai.APIConnectionError):
        return "could not reach the model server"
    if isinstance(e, (openai.InternalServerError, openai.RateLimitError)):
        return f"the model server answered {type(e).__name__}"
    if isinstance(e, openai.BadRequestError) and any(s in str(e) for s in CRASH_SIGNATURES):
        return "LM Studio's backend crashed mid-generation"
    return None


def retry_policy() -> tuple[int, tuple[float, ...]]:
    """(retries, backoff seconds) from CRA_LLM_RETRIES / CRA_LLM_RETRY_BACKOFF."""
    retries = max(0, int(os.getenv("CRA_LLM_RETRIES", str(DEFAULT_RETRIES))))
    raw = os.getenv("CRA_LLM_RETRY_BACKOFF")
    waits = tuple(float(x) for x in raw.split(",") if x.strip()) if raw else ()
    return retries, waits or DEFAULT_BACKOFF_S


@dataclass(frozen=True)
class RetryAttempt:
    """Which call is being retried, and where it stands: the facts every retry
    notice repeats (stderr line, activity record, trace span).

    Grouped so the three notices are built from one value and cannot disagree
    about, say, the attempt number. `next_attempt` is 1-based and counts the
    first try, so the first retry is attempt 2 of `total`.
    """

    what: str
    role: str | None
    model: str | None
    next_attempt: int
    total: int
    why: str


def announce_retry(attempt: RetryAttempt, error: BaseException, wait: float, sleep) -> None:
    """Say so on stderr and in the trace, then wait. A retry nobody can see is how
    a flaky server stays flaky: the run "just took longer"."""
    what, role, model = attempt.what, attempt.role, attempt.model
    # Terminal notice for the person watching, AND a record in the activity log
    # -- before this the retry existed only on a stderr nobody kept.
    print(f"[retry] {what} ({role or '-'}, {model}): {attempt.why}. "
          f"Attempt {attempt.next_attempt} of {attempt.total} in {wait:g}s.",
          file=sys.stderr, flush=True)
    log_event("external_api", f"retry.{what}", severity=WARNING, exception=error,
              failure_source="external", message=attempt.why,
              metadata={"role": role, "model": model, "attempt": attempt.next_attempt,
                        "of": attempt.total, "wait_s": wait})
    try:
        # Through the registry, not `import config`: config imports `adapters`.
        tracer = registry.provider("tracer")
    except (LookupError, ValueError):
        # No tracer configured (registry miss) or config unresolvable: the retry
        # still happens and is still announced on stderr.
        tracer = None
    if tracer is None:
        sleep(wait)
        return
    with tracer.span("llm.retry", what=what, role=role, model=model,
                     attempt=attempt.next_attempt, of=attempt.total, reason=attempt.why,
                     wait_s=wait, error=f"{type(error).__name__}: {error}"[:500]):
        sleep(wait)


# ── circuit breaker (G9) ─────────────────────────────────────────────────────
DEFAULT_BREAKER_FAILURES = 3        # consecutive failed CALLS (each after its retries)
DEFAULT_BREAKER_COOLDOWN_S = 60.0


def breaker_policy() -> tuple[int, float]:
    """(failures to open, cooldown seconds) from CRA_BREAKER_FAILURES / CRA_BREAKER_COOLDOWN_S.

    Read per call, like `retry_policy`, so a changed env applies without a
    restart. `CRA_BREAKER_FAILURES=0` disables the breaker (it never opens).
    """
    failures = max(0, int(os.getenv("CRA_BREAKER_FAILURES", str(DEFAULT_BREAKER_FAILURES))))
    cooldown = max(0.0, float(os.getenv("CRA_BREAKER_COOLDOWN_S",
                                        str(DEFAULT_BREAKER_COOLDOWN_S))))
    return failures, cooldown


@dataclass
class CircuitBreaker:
    """Fail fast while the model server is down; let ONE trial call find out when it is back.

    Why (G9): with retries at their defaults, a call against a dead server costs
    3 attempts and 20 s of backoff before it gives up. A review makes several
    model calls, an ingest thousands of embedding calls, and each paid that in
    full -- minutes of hammering a server that was not going to answer, and a
    gateway that rate-limits us for the trouble.

    States, all per process and guarded by one lock (the API runs graph threads
    concurrently, and they share the server):

      * closed -- calls go through. A call that fails TRANSIENTLY after all its
        retries (or with a ProviderError from below) counts one failure; any
        answer from the server -- success, or a non-transient error such as a
        genuine 400 -- proves it is up and resets the count.
      * open -- reached at `CRA_BREAKER_FAILURES` consecutive failures. Every
        call fails at once with ProviderError("model server unavailable:
        breaker open ..."), no request sent, until `CRA_BREAKER_COOLDOWN_S` has
        passed. ProviderError, so the graph's failure edge escalates the run with
        the reason (app/graph.py) exactly as for an outage seen directly.
      * half-open -- after the cooldown ONE caller is admitted as the trial,
        with a single attempt (no retries: the point is to probe, not to
        hammer). Success closes the breaker; a transient failure re-opens it for
        another cooldown. Others fail fast while the trial is in flight. A trial
        that never reports back (Ctrl-C, a bug) is stale after one cooldown and
        another caller may try, so the breaker cannot wedge itself shut.

    Counted per CALL, not per attempt, so the retry policy is unchanged inside a
    call: a blip that recovers on attempt 2 never reaches the breaker.
    `clock` is injectable for tests.
    """

    clock: Callable[[], float] = time.monotonic
    failures: int = 0
    opened_at: float | None = None
    trial_at: float | None = None
    last_reason: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def admit(self, what: str) -> bool:
        """Let a call through (True if it is the half-open trial), or raise ProviderError."""
        _, cooldown = breaker_policy()
        with self._lock:
            if self.opened_at is None:
                return False
            now = self.clock()
            wait = self.opened_at + cooldown - now
            trial_running = self.trial_at is not None and now - self.trial_at < cooldown
            if wait <= 0 and not trial_running:
                self.trial_at = now
                return True
            why = ("a trial call is in progress" if wait <= 0
                   else f"failing fast for another {wait:.0f}s")
            raise ProviderError(
                f"{what}: model server unavailable: breaker open after {self.failures} "
                f"consecutive failed call(s) ({self.last_reason}); {why}, no request sent. "
                f"It retries by itself after CRA_BREAKER_COOLDOWN_S={cooldown:g}s.")

    def answered(self) -> None:
        """The server answered (a result, or an error that is not an outage): close."""
        with self._lock:
            self.failures, self.opened_at, self.trial_at = 0, None, None

    def failed(self, reason: str, trial: bool) -> None:
        """One call failed as an outage; open at the threshold, or re-open after a trial."""
        threshold, _ = breaker_policy()
        with self._lock:
            self.failures += 1
            self.last_reason = reason
            if trial or (threshold and self.failures >= threshold and self.opened_at is None):
                self.opened_at, self.trial_at = self.clock(), None

    def reset(self) -> None:
        """Back to closed with no history (a fresh process; tests)."""
        self.answered()
        with self._lock:
            self.last_reason = ""


_BREAKER = CircuitBreaker()


def model_server_breaker() -> CircuitBreaker:
    """The process's one breaker for the model server (chat, embeddings, rerank)."""
    return _BREAKER


def _exhausted(what: str, attempts: int, why: str, e: BaseException, trial: bool) -> ProviderError:
    """The ProviderError for a transient failure that will not be tried again."""
    if trial:
        return ProviderError(f"{what}: model server unavailable: the breaker's trial call "
                             f"failed ({why}), open again: {type(e).__name__}: {e}")
    return ProviderError(f"{what}: model server unavailable after {attempts} "
                         f"attempt(s) ({why}): {type(e).__name__}: {e}")


def with_retry(call, *, what: str, role: str | None = None, model: str | None = None,
               sleep=None):
    """Run `call()`; on a TRANSIENT failure wait and try again, up to the policy.

    Anything not in `transient_reason` propagates unchanged on the first attempt:
    a genuine bad request is a bug or a config error, and its own type says so.

    A transient failure that outlasts every attempt is raised as `ProviderError`
    (chained `from` the real error, whose type and text the message repeats so
    the monitor's crash hints still match). It used to propagate as the raw
    `openai` exception, which is not a ConnectionError: on 2026-11-24 a gateway
    502 was labelled an "internal" failure, and nothing above the adapter could
    catch "the model server is down" without importing openai -- so a precheck
    lost its finished pre-push checks to a traceback.

    Every attempt first asks the circuit breaker (`CircuitBreaker`): while it is
    open the call fails fast with ProviderError and nothing is sent, and the
    half-open trial gets one attempt, not the retry budget.
    """
    sleep = sleep or time.sleep           # resolved per call, so it can be patched
    retries, waits = retry_policy()
    breaker = model_server_breaker()
    for attempt in range(retries + 1):
        trial = breaker.admit(what)
        try:
            result = call()
        except (openai.OpenAIError, ConnectionError) as e:
            why = transient_reason(e)
            if why is None:
                breaker.answered()        # the server is up; the request was wrong
                raise
            if isinstance(e, ProviderError):
                breaker.failed(why, trial)
                raise
            if trial or attempt == retries:
                breaker.failed(why, trial)
                raise _exhausted(what, attempt + 1, why, e, trial) from e
            announce_retry(RetryAttempt(what, role, model, attempt + 2, retries + 1, why), e,
                           waits[min(attempt, len(waits) - 1)], sleep)
            continue
        breaker.answered()
        return result
    raise AssertionError("unreachable")   # the loop always returns or raises


def available_models(url: str | None = None, timeout: float = 2.0) -> list[str]:
    """Model ids LM Studio is currently serving, via GET /v1/models.

    Raises ConnectionError with an actionable message when the server is down —
    "start it with `lms server start`" is more useful than a stack trace out of
    urllib. Stdlib only; see the module docstring.

    Raises ProviderAuthError when the server refuses the key (HTTP 401/403). It
    is not a ConnectionError, which `transient_reason` would retry, and not a
    PermissionError, which /run would report as a 403 about the tenant. See
    errors.ProviderAuthError.
    """
    endpoint = f"{url or base_url()}/models"
    request = urllib.request.Request(endpoint, headers=auth_headers())
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            payload = _json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # Caught before URLError, which it subclasses: a 401 means the server
        # was reached, and saying "start it" would send the reader the wrong way.
        if e.code in (401, 403) and not os.getenv("LMSTUDIO_API_KEY"):
            # Nothing was sent, so "refused the key" would point at the wrong
            # thing; the usual cause is a key file that was never loaded.
            raise ProviderAuthError(
                f"the model server at {endpoint} requires an API key (HTTP {e.code}), "
                f"and LMSTUDIO_API_KEY is not set in this process."
            ) from None
        if e.code in (401, 403):
            raise ProviderAuthError(
                f"the model server at {endpoint} refused the API key (HTTP {e.code}). "
                f"Set LMSTUDIO_API_KEY to a valid key."
            ) from None
        raise ConnectionError(
            f"the model server at {endpoint} answered HTTP {e.code} ({e.reason})."
        ) from None
    except (urllib.error.URLError, OSError) as e:
        # OSError too: a server that ACCEPTS and then answers slowly raises a bare
        # TimeoutError while reading, which urlopen does not wrap in URLError -- a
        # busy LM Studio, or the Studio over Tailscale, crashed doctor instead.
        raise ConnectionError(
            f"LM Studio is not reachable at {endpoint} ({getattr(e, 'reason', e)}). "
            f"Start it with `lms server start`."
        ) from None
    return [m.get("id", "") for m in payload.get("data", [])]


# Role prefixes LM Studio puts in front of a model's own name. An ALLOWLIST, not
# a pattern: each entry is a naming convention someone has actually observed.
ROLE_PREFIXES = ("text-embedding-",)


def _core(model_id: str) -> str:
    """A reported id with ONE publisher prefix and any quantisation suffix removed.

    `qwen/qwen3-4b@8bit` -> `qwen3-4b`. Only the outermost of each is stripped, and
    nothing else: what remains must then equal the configured id EXACTLY.
    """
    core = model_id.lower()
    if "/" in core:
        core = core.split("/", 1)[1]
    return core.split("@", 1)[0]


def resolves_to(wanted: str, loaded: list[str]) -> str | None:
    """The one id LM Studio serves for `wanted`, or None. Strict, by design (T26).

    Matches: the exact id; the id behind one publisher prefix (`qwen/qwen3-4b`);
    the id with a quantisation suffix (`qwen3-4b@8bit`); the id behind an
    allowlisted role prefix (`text-embedding-bge-m3`). Never a substring --
    `qwen3-8b` must not resolve to `deepseek/deepseek-r1-0528-qwen3-8b`, a
    different model fine-tuned FROM it.

    Two different candidates is None, not "the first one": choosing between two
    models is a decision, and silently making it is how a profile ends up
    labelling results with weights that never ran.
    """
    if wanted in loaded:
        return wanted
    w = wanted.lower()
    forms = {w} | {prefix + w for prefix in ROLE_PREFIXES}
    matches = sorted({got for got in loaded if got.lower() == w or _core(got) in forms})
    return matches[0] if len(matches) == 1 else None


DEFAULT_TEMPERATURE = {
    # Temperature 0 everywhere, which RESTORES the original decision after briefly
    # reversing it. The story is worth keeping, because the reversal looked
    # justified and was not.
    #
    # The first live run produced unparseable JSON from the diagnosis model, and a
    # temperature sweep "fixed" it -- 0 of 3 parsed at temperature 0, 3 of 3 at
    # 0.1. On that basis the diagnosis default was moved to 0.1.
    #
    # That measurement was taken against a SYNTHETIC two-line prompt rather than
    # the real one. Against the actual 3757-char diagnosis prompt the same model
    # still failed at 0.1 and 0.3, and needed 0.5 before it would terminate. The
    # convenient fixture had produced a convenient answer -- the same mistake this
    # project has now hit six times (T21, T5, T22, log_review, demo_multitenant).
    #
    # The real cause was the MODEL, not the sampling. Swapping the diagnosis model
    # to ministral-3-14b-reasoning gives 3 of 3 parses at temperature 0 with
    # BYTE-IDENTICAL output across runs -- so the original reasoning stands
    # exactly as written: the diagnosis output feeds a schema and then a citation
    # check, and sampling noise there buys nothing.
    #
    # Determinism is worth more here than it looks. `severity` and `citations`
    # feed `risk_ok` and `groundedness_ok`, so a non-deterministic diagnosis means
    # the same PR can be approved on one run and escalated on the next.
    "diagnosis": 0.0,
    "judge": 0.0,
    "utility": 0.0,
}


def _temperature_for(role: str | None) -> float:
    """Per-role temperature: CRA_TEMPERATURE_<ROLE>, else CRA_TEMPERATURE, else the default.

    Per role so the roles CAN differ when a model needs it -- every default is
    0.0 today (see DEFAULT_TEMPERATURE for why the diagnosis role went back to
    greedy decoding), but a diagnosis model that only terminates with sampling
    noise can be given it without touching the judge.
    """
    if role:
        specific = os.getenv(f"CRA_TEMPERATURE_{role.upper()}")
        if specific is not None:
            return float(specific)
    shared = os.getenv("CRA_TEMPERATURE")
    if shared is not None:
        return float(shared)
    return DEFAULT_TEMPERATURE.get(role or "", 0.0)


def usage_of(resp) -> dict[str, int] | None:
    """The reply's token accounting as plain ints, or None when the server sent none.

    `{"prompt_tokens", "completion_tokens", "total_tokens"}`. Read by every
    chat adapter after a call: into the activity record, and onto the adapter as
    `last_usage`, which the LLM nodes add to the run's G12 token budget
    (nodes/_budget.py). A reply without usage (some OpenAI-compatible servers)
    or with non-integer counts is None, never a guessed zero -- the budget
    treats "unreported" differently from "free".
    """
    usage = getattr(resp, "usage", None)
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    if isinstance(prompt, bool) or isinstance(completion, bool) \
            or not isinstance(prompt, int) or not isinstance(completion, int):
        return None
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": prompt + completion}


def chat_kwargs(system: str, user: str, *, temperature: float, max_tokens: dict[str, int],
                json_schema: dict | None) -> dict:
    """The chat-completions arguments both OpenAI-wire adapters send, model excepted.

    `max_tokens` is `{param_name: value}` because the two servers name the cap
    differently (LM Studio `max_tokens`; OpenAI's current `max_completion_tokens`).
    `json_schema` becomes a strict `response_format` -- structure only, never
    content (CLAUDE.md); the caller passes a schema its server accepts in strict
    mode (adapters/llm_openai.py rewrites optional fields for OpenAI's rules).
    """
    kwargs: dict = {
        "messages": [
            {"role": "system", "content": system},
            # The untrusted material (diff, log lines, issue text) arrives in
            # the USER turn, never the system turn. System content is trusted
            # operator instruction; evidence must never carry that authority.
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        **max_tokens,
    }
    if json_schema is not None:
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": json_schema.get("title", "response"),
                "schema": json_schema,
                "strict": True,
            },
        }
    return kwargs


@dataclass(frozen=True)
class ChatCall:
    """Who is calling which model, for the activity record, the trace and the retries.

    One value so the three cannot disagree. `service` is the activity log's
    `target_service` (`lmstudio`, `openai`); `max_tokens` is the reply cap as
    configured, recorded whatever the server calls the parameter.
    """

    service: str
    role: str | None
    model: str
    temperature: float
    max_tokens: int
    structured: bool = False


def logged_chat(call: ChatCall, system: str, user: str, create: Callable[[], object],
                details: Callable[[], dict] | None = None) -> tuple[str, dict[str, int] | None]:
    """Run one chat completion the way every chat adapter must: returns (text, usage).

    Shared by `LMStudioLLM` and `adapters/llm_openai.py::OpenAILLM`, so both
    get exactly one retry policy (`with_retry`: transient failures only, the
    one process-wide circuit breaker), one activity record per call (model,
    duration, token counts, finish reason; the error and traceback when it
    fails) and one `llm.call` trace span with the prompt HASH -- prompt TEXT
    only under CRA_TRACE_PROMPTS=1. Prompt text is never logged: it carries
    evidence. `create` sends the request; `details`, called after it succeeds,
    adds adapter-specific metadata (LM Studio's resolved model id).
    """
    prompt_sha = hash_text(f"{system}\n{user}")
    metadata = {"model": call.model, "temperature": call.temperature,
                "max_tokens": call.max_tokens, "structured": call.structured,
                "prompt_chars": len(system) + len(user), "prompt_sha": prompt_sha}
    with ActivityLogger("external_api", f"chat.{call.role or 'llm'}",
                        target_service=call.service, metadata=metadata) as alog, \
            _trace_call(call.role, call.model, prompt_sha, system, user):
        resp = with_retry(create, what="completion", role=call.role, model=call.model)
        for key, value in (details() if details is not None else {}).items():
            alog.add_metadata(key, value)
        usage = usage_of(resp)
        if usage is not None:
            alog.add_metadata("prompt_tokens", usage["prompt_tokens"])
            alog.add_metadata("completion_tokens", usage["completion_tokens"])
        alog.add_metadata("finish_reason", getattr(resp.choices[0], "finish_reason", None))
        return resp.choices[0].message.content or "", usage


def _trace_call(role, model, prompt_sha: str, system: str, user: str):
    """A trace span per model call: role, model, prompt HASH -- and the prompt
    text only under CRA_TRACE_PROMPTS=1 (docs/DATA_STORAGE.md, Layer 2).

    The hash alone answers "did the same prompt produce a different result",
    which is most of what a prompt trace is for. The text is sanitised already
    (T12) but stays opt-in: a durable verbatim copy of every prompt is a larger
    surface than a hash.
    """
    attrs = {"role": role, "model": model, "prompt_sha": prompt_sha}
    if prompts_enabled():
        attrs.update(system_prompt=system, user_prompt=user)
    # Through the registry, not `import config`: config imports the adapters.
    return registry.provider("tracer").span("llm.call", **attrs)


class BoundChatModel:
    """One model bound to one role, the way every OpenAI-wire chat adapter holds it.

    The base of `LMStudioLLM` and `adapters/llm_openai.py::OpenAILLM`, so the two
    cannot drift on what invariant 2 and G12 rest on: the model is fixed at
    construction (one instance can never serve two roles), temperature is per
    role (`_temperature_for`), `CRA_MAX_TOKENS` (default 2048) caps the reply, and
    the last call's usage is kept as `last_usage` for the token budget
    (nodes/_budget.py; None before a call or when the server reported none).
    Nothing here touches the network; `client()` is each adapter's own.
    """

    def __init__(self, model: str, role: str | None, url: str):
        """Bind `model` to `role` against the server at `url`."""
        self.model = model
        self.role = role
        self.base_url = url
        self.temperature = _temperature_for(role)
        # Leave room for the response inside the platform's context budget.
        self.max_tokens = int(os.getenv("CRA_MAX_TOKENS", "2048"))
        self._client = None
        self.last_usage: dict[str, int] | None = None

    def chat_call(self, service: str, structured: bool) -> ChatCall:
        """This binding as the `ChatCall` `logged_chat` records and retries under."""
        return ChatCall(service, self.role, self.model, self.temperature, self.max_tokens,
                        structured=structured)


@adapter("llm", "lmstudio")
class LMStudioLLM(BoundChatModel):
    """One bound local model.

    Temperature is PER ROLE and 0.0 for every role by default; see
    DEFAULT_TEMPERATURE for the measurement that settled it.
    """

    # Invariant 2: LM Studio serves models of MANY families, so the provider says
    # nothing about independence -- the bound model id does
    # (adapters/platforms/base.py::model_family). Contrast OpenAILLM.
    PROVIDER_FAMILY: str | None = None

    def __init__(self, model: str, role: str | None = None):
        """Bind one model id to one role; nothing touches the network yet.

        `model` is the profile's id, resolved to LM Studio's own identifier on the
        first call (`resolved_model`). `role` picks the temperature and labels every
        trace, activity record and retry notice. (A `runtime` argument used to be
        passed and stored here, and nothing ever read it; the context budget is
        LM Studio's load setting, not this client's.) `CRA_MAX_TOKENS` (default
        2048) caps the reply.
        """
        super().__init__(model, role, base_url())
        self._resolved: str | None = None

    def client(self):
        """The OpenAI-compatible client, built on first use with its retries OFF."""
        if self._client is None:
            # max_retries=0: the retry policy is `with_retry`, in one visible place.
            self._client = OpenAI(base_url=self.base_url, api_key=api_key(),
                                  max_retries=0)
        return self._client

    def resolved_model(self) -> str:
        """The identifier LM Studio actually serves for `self.model`. Cached per instance.

        Raises rather than guessing when the configured id matches nothing, or more
        than one thing, and names the near misses so the fix is obvious.
        """
        if self._resolved is None:
            loaded = available_models(self.base_url)
            got = resolves_to(self.model, loaded)
            if got is None:
                near = [m for m in loaded if self.model.lower() in m.lower()]
                raise LookupError(
                    f"model {self.model!r} (role {self.role}) does not resolve to exactly "
                    f"one model served at {self.base_url}. Near misses: {near or 'none'}. "
                    f"Matching is strict on purpose (T26): load it with `lms load`, or "
                    f"name the exact identifier in the profile.")
            self._resolved = got
        return self._resolved

    def complete(self, system: str, user: str, *, json_schema: dict | None = None) -> str:
        """Return raw text. Parsing and validation belong to the caller.

        This adapter never interprets the response — `generate_diagnosis` owns
        turning it into a Diagnosis, and `independent_review` treats the judge's
        reply as opaque human-readable text. Keeping interpretation out of here
        is what stops a provider adapter from quietly becoming a decision-maker.

        The `LLM` port. `json_schema` becomes a strict `response_format`, which
        fixes the reply's structure and nothing about what goes inside a string.
        Transient failures are retried by `with_retry`; an id that resolves to no
        single served model raises `LookupError` on the first attempt. Returns ""
        when the server sends no content. The call itself -- retries, breaker,
        activity record, trace span, usage -- is `logged_chat`, shared with the
        OpenAI adapter; the reply's usage is kept as `last_usage` (G12).
        """
        kwargs = chat_kwargs(system, user, temperature=self.temperature,
                             max_tokens={"max_tokens": self.max_tokens},
                             json_schema=json_schema)
        # The model-id lookup is INSIDE the retried call. It is a network round
        # trip too, and for the judge it happens minutes into a run, right after
        # the diagnosis: outside the retry, one busy moment of LM Studio there
        # threw the whole run away (and, with no failure edges, its record).
        text, self.last_usage = logged_chat(
            self.chat_call("lmstudio", structured=json_schema is not None), system, user,
            lambda: self.client().chat.completions.create(model=self.resolved_model(), **kwargs),
            details=lambda: {"resolved_model": self._resolved})
        return text

    def __repr__(self) -> str:  # shows up in doctor output and tracebacks
        return f"LMStudioLLM(model={self.model!r}, base_url={self.base_url!r})"
