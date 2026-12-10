"""Hosted OpenAI behind the `LLM` port -- one bound model per role, like LM Studio.

Was a deliberate `NotImplementedError` stub (a stub that faked a reply would have
let a misconfigured provider run the whole graph on invented output). Now real,
with the same contract as `adapters/llm_lmstudio.py` and, on purpose, the same
machinery rather than a copy of it:

  * **Role-bound.** The model is fixed at construction (`config.get_llm(role)`),
    so one instance can never serve both diagnosis and judge. WHICH model comes
    from the environment -- `OPENAI_MODEL_<ROLE>`, else `OPENAI_MODEL` (config.py,
    `HOSTED_MODEL_ENV`) -- never from this file: the profiles name LM Studio
    catalog ids, and a hosted model is a cost decision the operator makes.
  * **One provider, one family (invariant 2).** `PROVIDER_FAMILY = "openai"`: every
    model behind this API shares one lineage whatever its name, so
    `config.assert_judge_is_independent` refuses OpenAI for BOTH diagnosis and
    judge. The supported shape is a per-role provider -- e.g. an OpenAI judge
    (`LLM_PROVIDER_JUDGE=openai`) over a Qwen diagnosis on LM Studio.
  * **The same call path.** `logged_chat` (adapters/llm_lmstudio.py): one retry
    policy (`with_retry` -- transient failures only, 429/5xx/timeouts/connection),
    the one process-wide circuit breaker, one activity record and one trace span
    per call with the prompt HASH (text only under CRA_TRACE_PROMPTS=1). The SDK's
    own hidden retries are off (`max_retries=0`), so there is one loop.
  * **The key.** `OPENAI_API_KEY`, read when the client is first built; never
    logged, never in a repr, an error message, a trace or an audit record. A 401 or
    403 becomes `ProviderAuthError` (a ConfigError: not retried, escalated by the
    graph's failure edge) whose message is written here -- the SDK's own text
    quotes a fragment of the key, so it is dropped, not chained. A missing key
    fails the same way before any request is sent. `OPENAI_BASE_URL` is optional.
  * **Usage.** Each reply's token counts are kept as `last_usage`, which the LLM
    nodes add to the run's G12 budget (`limits.max_tokens_per_run`,
    nodes/_budget.py).

## Structured output, and the one place this adapter touches a reply

`json_schema` goes out as the SDK's `json_schema` response_format with
`strict: true`, which OpenAI accepts only when EVERY property of every object is
required. Our schemas have optional fields (`proposed_label`, `findings`, most of
a finding), so `strict_schema` sends the strict form -- every property required,
the optional ones nullable -- and `restore_optional` undoes exactly that on the
reply: a `null` the strict form introduced for an optional field is removed, so
the caller sees the shape it asked for. Nothing else is touched -- no field is
renamed, no value rewritten -- and a reply that is not JSON (cut off by the token
cap, say) is returned verbatim for `_parse_diagnosis` to fail safe on. Without
this, the first real diagnosis call would be an HTTP 400 ("required ... must
include every key in properties").

Known limit: reasoning models that accept only the default temperature reject
temperature 0 with a 400, which fails on the first attempt (a genuine bad request
is never retried). Bind a model that accepts it, or set CRA_TEMPERATURE_<ROLE>.
"""
from __future__ import annotations

import json
import os

import openai
from openai import OpenAI

from adapters.llm_lmstudio import BoundChatModel, chat_kwargs, logged_chat
from errors import ProviderAuthError
from registry import adapter

API_KEY_ENV = "OPENAI_API_KEY"
BASE_URL_ENV = "OPENAI_BASE_URL"
DEFAULT_BASE_URL = "https://api.openai.com/v1"


def base_url() -> str:
    """`OPENAI_BASE_URL` (default the public API), without a trailing slash."""
    return (os.getenv(BASE_URL_ENV) or DEFAULT_BASE_URL).rstrip("/")


# ── strict structured output ─────────────────────────────────────────────────
def _allows_null(sub: dict) -> bool:
    """Does this property schema already accept `null`?"""
    kind = sub.get("type")
    return kind == "null" or (isinstance(kind, list) and "null" in kind)


def _nullable(sub: dict) -> dict:
    """`sub`, also accepting `null` -- strict mode's spelling of "optional"."""
    if _allows_null(sub):
        return sub
    kind = sub.get("type")
    kinds = list(kind) if isinstance(kind, list) else [kind] if kind else []
    out = {**sub, "type": [*kinds, "null"]}
    if "enum" in sub:
        out["enum"] = [*sub["enum"], None]
    return out


def strict_schema(schema: dict) -> dict:
    """The form of `schema` OpenAI's strict mode accepts. Pure: returns a new dict.

    Every object lists ALL its properties as required and forbids others; a
    property the original did not require becomes nullable. Recurses into
    properties and array items -- the only nesting our schemas use.
    """
    out = dict(schema)
    props = schema.get("properties")
    if isinstance(props, dict):
        required = set(schema.get("required") or [])
        out["properties"] = {name: strict_schema(sub) if name in required
                             else _nullable(strict_schema(sub))
                             for name, sub in props.items()}
        out["required"] = list(props)
        out["additionalProperties"] = False
    if isinstance(schema.get("items"), dict):
        out["items"] = strict_schema(schema["items"])
    return out


def drop_added_nulls(value, schema: dict):
    """`value` without the nulls `strict_schema` made possible for optional fields.

    A `null` survives where the ORIGINAL schema allowed one (`proposed_label`) or
    where the field was required -- removing those would change content, which
    this adapter must never do.
    """
    props = schema.get("properties")
    if isinstance(value, dict) and isinstance(props, dict):
        required = set(schema.get("required") or [])
        out = {}
        for key, item in value.items():
            sub = props.get(key)
            if not isinstance(sub, dict):
                out[key] = item
            elif item is None and key not in required and not _allows_null(sub):
                continue
            else:
                out[key] = drop_added_nulls(item, sub)
        return out
    items = schema.get("items")
    if isinstance(value, list) and isinstance(items, dict):
        return [drop_added_nulls(item, items) for item in value]
    return value


def restore_optional(text: str, schema: dict) -> str:
    """The reply in the shape `schema` asked for; a reply that is not JSON, verbatim."""
    try:
        data = json.loads(text)
    except ValueError:
        return text
    return json.dumps(drop_added_nulls(data, schema))


@adapter("llm", "openai")
class OpenAILLM(BoundChatModel):
    """One bound hosted OpenAI model. Same constructor and port as `LMStudioLLM`.

    Temperature is per role and resolved exactly as for LM Studio
    (`CRA_TEMPERATURE_<ROLE>`, else `CRA_TEMPERATURE`, else 0.0); the reply cap is
    `CRA_MAX_TOKENS` (default 2048), sent as `max_completion_tokens`, the
    parameter OpenAI's chat API names it now.
    """

    # Invariant 2: one provider, one family, whatever the model is called.
    PROVIDER_FAMILY: str | None = "openai"

    def __init__(self, model: str, role: str | None = None):
        """Bind one model id to one role; nothing touches the network or the key yet."""
        super().__init__(model, role, base_url())

    def client(self):
        """The OpenAI client, built on first use with its retries OFF.

        Raises ProviderAuthError when OPENAI_API_KEY is unset: nothing could be
        sent, and the SDK's own error for it is not a classified one.
        """
        if self._client is None:
            key = os.getenv(API_KEY_ENV)
            if not key:
                raise ProviderAuthError(
                    f"role {self.role!r} is bound to the hosted OpenAI adapter "
                    f"({self.model}), and {API_KEY_ENV} is not set in this process.")
            # max_retries=0: the retry policy is `with_retry`, in one visible place.
            self._client = OpenAI(api_key=key, base_url=self.base_url, max_retries=0)
        return self._client

    def _create(self, kwargs: dict):
        """Send one request; a refused key becomes ProviderAuthError, never retried.

        Raised from INSIDE the retried call, so `with_retry` (which retries only
        OpenAI/connection errors it classifies as transient) lets it straight
        through, and the activity record carries this message, not the SDK's.
        """
        try:
            return self.client().chat.completions.create(model=self.model, **kwargs)
        except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
            # `from None`: the SDK's message quotes part of the key.
            raise ProviderAuthError(
                f"OpenAI at {self.base_url} refused {API_KEY_ENV} (HTTP {e.status_code}) "
                f"for role {self.role!r}, model {self.model}. Set {API_KEY_ENV} to a "
                f"valid key with access to that model.") from None

    def complete(self, system: str, user: str, *, json_schema: dict | None = None) -> str:
        """Return raw text; the caller parses it and must fail safe. The `LLM` port.

        `json_schema` is sent in strict form and the reply restored to the
        caller's shape (module docstring) -- structure only, never content.
        """
        wire = strict_schema(json_schema) if json_schema is not None else None
        kwargs = chat_kwargs(system, user, temperature=self.temperature,
                             max_tokens={"max_completion_tokens": self.max_tokens},
                             json_schema=wire)
        text, self.last_usage = logged_chat(
            self.chat_call("openai", structured=json_schema is not None), system, user,
            lambda: self._create(kwargs))
        return text if json_schema is None else restore_optional(text, json_schema)

    def __repr__(self) -> str:  # never the key
        return f"OpenAILLM(model={self.model!r}, role={self.role!r}, base_url={self.base_url!r})"

# @adapter("llm", "claude") -> drop in more, no core change. Declare its
# PROVIDER_FAMILY so invariant 2 holds across providers.
