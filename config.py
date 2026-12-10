"""Resolve plugins from env -> the only place providers are chosen.

    LLM_PROVIDER=lmstudio  LLM_PROVIDER_JUDGE=openai  RETRIEVER=indexed  RERANKER=none
    SURFACES=code_review,log_review
    TENANT_STORE=fs
    CRA_PLATFORM=auto    # auto | cuda | mac | cpu | studio -> HOW to run
    CRA_PROFILE=portable # portable | mac_resident | mac_max | studio -> WHICH models

`studio` is never auto-detected; it has to be named. The one provider NOT chosen
here is the checkpointer: `app/deps.py` picks Postgres when DATABASE_URL is set
and MemorySaver (development only, and it warns) otherwise.

Importing this module imports adapters/ and surfaces/ so every @adapter/@surface
decorator has run before anything asks the registry for a plug.
"""
from __future__ import annotations

import os
import platform as _platform
import shutil
import threading

import adapters
import registry
import surfaces
from adapters.audit_jsonl import iter_records as iter_audit_records
from adapters.llm_lmstudio import base_url as lmstudio_base_url
from adapters.llm_openai import base_url as openai_base_url
from adapters.platforms import base as _profiles
from errors import ConfigError
from ports.interfaces import FENCE_MARKERS

# Imported for their side effect: importing each package runs every
# @adapter/@surface decorator in it, which is what fills the registry this module
# resolves from. Naming them here makes that dependency explicit.
PLUGIN_PACKAGES = (adapters, surfaces)

DEFAULT_SURFACES = "code_review,log_review"


# Roles an LLM can be bound to. `diagnosis` and `judge` MUST resolve to
# different models — see ports.LLM and adapters/platforms/base.py.
LLM_ROLES = ("diagnosis", "judge", "utility")
# The two roles invariant 2 is about: binding either checks both first.
INDEPENDENT_ROLES = ("diagnosis", "judge")

DEFAULT_LLM_PROVIDER = "lmstudio"
# `LLM_PROVIDER=stub` declares the process MODEL-FREE (tests, the gate suite,
# check.py, doctor's gate check). That declaration wins over any per-role
# override: a shell configured to run the agent with LLM_PROVIDER_JUDGE=openai
# must not turn the gate suite into calls against a paid API with a real key.
OFFLINE_LLM_PROVIDER = "stub"

# Providers whose model ids are NOT profile ids. The profiles name LM Studio
# catalog models (adapters/platforms/base.py), which mean nothing to a hosted
# API, so a hosted provider's model per role comes from `<PREFIX>_<ROLE>`, else
# `<PREFIX>` -- never from the adapter, never defaulted: which hosted model runs
# (and is billed) is the operator's decision.
HOSTED_MODEL_ENV = {"openai": "OPENAI_MODEL"}

# Where each server-backed provider is reached, for the audit record.
_SERVED_AT = {"lmstudio": lmstudio_base_url, "openai": openai_base_url}


# ── process-wide providers ───────────────────────────────────────────────────
# Providers whose value is a CACHE live once per process. The retriever holds the
# loaded index and the BM25 statistics; the cross-encoder entailer holds a model.
# Built fresh per run, both caches started empty every time: measured on the
# 17.6k-chunk Masterclass index, 1.46 s and ~360 MB of churn per review, against
# ~14 ms with one shared instance. Staleness is already handled inside them
# (index file stamp + fingerprint), and the namespace is still passed on every
# retrieve, so G1 is unchanged.
#
# Keyed on the adapter CLASS plus the env vars its construction reads, so a
# changed setting -- or a test pointing CRA_DATA_DIR somewhere new -- gets a new
# instance rather than a stale one.
_SHARED: dict[tuple, object] = {}
_SHARED_LOCK = threading.Lock()


def _shared(cls, *env_keys: str):
    """The one process-wide instance of `cls` for the current values of `env_keys`.

    `env_keys` must be every env var the class's constructor reads; one left out
    would hand back an instance built for the old setting. Double-checked under
    a lock so two threads starting reviews at once do not both pay the load.
    """
    key = (cls, *(os.getenv(k) for k in env_keys))
    inst = _SHARED.get(key)
    if inst is None:
        with _SHARED_LOCK:
            inst = _SHARED.get(key)
            if inst is None:
                inst = _SHARED[key] = cls()
    return inst


def model_server() -> str | None:
    """Where the LLM roles are served, for the audit record. None when no role
    uses a server (stub) -- a node asking this instead of importing an adapter
    is the T5/G2 rule, and the record stops naming LM Studio for runs that never
    touched it. With per-role providers, every distinct location, comma-joined."""
    served = sorted({_SERVED_AT[p]() for p in (llm_provider(r) for r in LLM_ROLES)
                     if p in _SERVED_AT})
    return ", ".join(served) or None


def llm_provider(role: str) -> str:
    """The LLM adapter name for `role`: `LLM_PROVIDER_<ROLE>`, else `LLM_PROVIDER`.

    Per role because invariant 2 needs it once a hosted provider is in play: a
    provider is one model family (OpenAI), so OpenAI for both diagnosis and
    judge can never be independent -- but an OpenAI judge over a Qwen diagnosis
    on LM Studio is. `LLM_PROVIDER=stub` (the offline declaration) wins over
    every per-role value; see OFFLINE_LLM_PROVIDER.
    """
    shared = os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER)
    if shared == OFFLINE_LLM_PROVIDER:
        return shared
    return os.getenv(f"LLM_PROVIDER_{role.upper()}") or shared


def llm_model(role: str, provider: str) -> str:
    """The model id `provider` should run for `role`: the profile's, or a hosted env var.

    Raises KeyError for a profile with no model for the role (as before), and
    ConfigError for a hosted provider with no model configured -- loud, before
    any request, rather than a guessed default model.
    """
    prefix = HOSTED_MODEL_ENV.get(provider)
    if prefix is None:
        model_id = get_models().get(role)
        if not model_id:
            raise KeyError(f"profile '{get_profile()}' defines no model for role '{role}'")
        return model_id
    model_id = os.getenv(f"{prefix}_{role.upper()}") or os.getenv(prefix)
    if not model_id:
        raise ConfigError(
            f"role '{role}' is bound to the '{provider}' LLM provider, which takes its "
            f"model from {prefix}_{role.upper()} (or {prefix}); neither is set.")
    return model_id


def llm_binding(role: str) -> tuple[str, str]:
    """(provider, model id) actually bound for `role` -- what independence is judged on."""
    if role not in LLM_ROLES:
        raise ValueError(f"unknown LLM role '{role}'. have: {list(LLM_ROLES)}")
    provider = llm_provider(role)
    return provider, llm_model(role, provider)


def llm_family(provider: str, model_id: str) -> str:
    """The model family behind a binding (invariant 2).

    A provider that is ONE family whatever the model is called (OpenAI) says so
    on its adapter (`PROVIDER_FAMILY`); a provider that serves many families
    (LM Studio, and the stub standing in for the profile) leaves it None and the
    model id decides (`adapters/platforms/base.py::model_family`). Read as a
    plain attribute: an LLM adapter that forgot to declare one fails here,
    loudly, rather than being assumed independent.
    """
    declared = registry.get_adapter("llm", provider).PROVIDER_FAMILY
    return declared or _profiles.model_family(model_id)


def get_llm(role: str = "diagnosis"):
    """An LLM bound to the model configured for `role`, on that role's provider.

    Takes a role rather than returning one shared client, because the design
    needs two DIFFERENT models: independent_review is only independent if the
    judge never shared a reasoning trace — or a model — with the diagnosis.
    Handing back one client for both would make that impossible to guarantee at
    the call site.

    Binding `diagnosis` or `judge` asserts invariant 2 first, over the models
    actually bound for BOTH roles (`assert_judge_is_independent`). The check
    lives where the binding happens, so every caller -- the graph, the CLI, the
    scheduled job, a future entry point -- is held to it, not only the ones
    that remember to call it at startup (doctor does too).
    """
    if role in INDEPENDENT_ROLES:
        assert_judge_is_independent()
    provider, model_id = llm_binding(role)
    cls = registry.get_adapter("llm", provider)
    # The role is passed so the adapter can apply per-role decoding settings
    # (adapters/llm_lmstudio.py::DEFAULT_TEMPERATURE). Every LLM adapter accepts
    # it. There used to be an `except TypeError` retry without `role`, which also
    # swallowed a TypeError raised INSIDE a constructor and silently dropped the
    # role -- a bug that looked like a working fallback.
    return cls(model=model_id, role=role)


def assert_judge_is_independent() -> None:
    """Fail loudly unless diagnosis and judge are bound to models of different families.

    Judged on what is ACTUALLY bound per role -- provider and model id -- not on
    the profile alone, because with per-role providers the profile no longer
    says which model runs. Two refusals, both ConfigError (a ValueError):

      * the same model id for both roles, whatever the providers;
      * the same family (`llm_family`): Qwen grading Qwen, or OpenAI grading
        OpenAI whatever the two model names are -- a judge from the diagnosis's
        family exhibits self-preference bias (docs/BEST_PRACTICES.md §7).

    Cheap, but it guards the invariant the whole review step rests on, and a
    well-meaning profile or env edit breaks it silently otherwise.
    """
    d_provider, d_model = llm_binding("diagnosis")
    j_provider, j_model = llm_binding("judge")
    if d_model == j_model:
        raise ConfigError(
            f"profile '{get_profile()}' uses the same model ({d_model}) for diagnosis "
            f"({d_provider}) and judge ({j_provider}). independent_review would be "
            f"reviewing its own output.")
    d_family, j_family = llm_family(d_provider, d_model), llm_family(j_provider, j_model)
    if d_family == j_family:
        raise ConfigError(
            f"diagnosis ({d_provider}:{d_model}) and judge ({j_provider}:{j_model}) are "
            f"both the '{d_family}' model family. independent_review needs a judge from "
            f"a different family (invariant 2): bind one role to another provider "
            f"(LLM_PROVIDER_JUDGE / LLM_PROVIDER_DIAGNOSIS) or another model.")


def get_retriever():
    """The Retriever. Defaults to the REAL namespaced index (T10).

    The default used to be `hybrid` -- the four-document demo corpus -- which
    refuses any namespaced request, so every tenant that declares a codebase
    could not retrieve at all under the default configuration. Offline callers
    (the gate suite, the demo, the unit tests) now declare RETRIEVER=hybrid
    themselves, the same way they declare LLM_PROVIDER=stub: offline is a choice
    a caller makes, not a state the system defaults into.
    """
    return _shared(registry.get_adapter("retriever", os.getenv("RETRIEVER", "indexed")),
                   "CRA_DATA_DIR", "LMSTUDIO_BASE_URL", "LMSTUDIO_API_KEY", "EMBEDDER",
                   "VECTOR_INDEX")


@registry.provides("reranker")
def get_reranker():
    """The Reranker (T13), or None when RERANKER=none -- the DEFAULT.

    OFF by default, on measurement (2026-11-17, `tools.calibrate rerank`, 176
    Masterclass queries, both instruments on the same 100-candidate pools):
    same-file vs other-file separation (Youden J) was 0.68 for the cosine and 0.31
    for bge-reranker-v2-m3; a same-file passage reached the top 3 in 98.9% of
    queries by fusion order and 81.8% after reranking; and it cost 13.5 s per
    query. "Same file" is a proxy that favours the cosine (the query IS the file's
    path and diff), but nothing measured shows the reranker earning its cost, so
    it is opt-in: RERANKER=cross_encoder.

    Shared per process like the retriever: the model is ~2.3 GB and takes ~4 s to
    load, which a CLI review would otherwise pay on every run.
    """
    name = os.getenv("RERANKER", "none")
    if name == "none":
        return None
    # LMSTUDIO_BASE_URL too: RERANKER=gateway posts there, and a test or shell
    # that repoints it must get a new instance, not one bound to the old host.
    return _shared(registry.get_adapter("reranker", name), "RERANKER_MODEL",
                   "RERANK_MAX_LENGTH", "CRA_PLATFORM", "CRA_PROFILE", "LMSTUDIO_BASE_URL")


def get_source(name: str):
    """A fresh EvidenceSource registered as `name`.

    Callers pass `source_name_for(surface)`: the surface's own choice, unless
    `CRA_SOURCE_<SURFACE>` overrides it on this machine.
    """
    return registry.get_adapter("source", name)()


def get_sink(name: str):
    """A fresh ActionSink registered as `name`.

    Callers pass `sink_name_for(surface)`: the surface's own choice, unless
    `CRA_SINK_<SURFACE>` overrides it on this machine.
    """
    return registry.get_adapter("sink", name)()


def source_name_for(surface) -> str:
    """The evidence source for a surface: its own choice unless this machine overrides.

    `CRA_SOURCE_<SURFACE>` (e.g. `CRA_SOURCE_CODE_REVIEW=git_local`) swaps WHERE
    evidence comes from without touching the surface, the same split as
    CRA_PLATFORM: the surface says what it needs, the deployment says where to
    get it. Per surface, not global, because one source cannot serve both a PR
    diff and a day of S3 logs -- a global override would break whichever surface
    it was not meant for.
    """
    return os.getenv(f"CRA_SOURCE_{surface.name.upper()}") or surface.source_name


def sink_name_for(surface) -> str:
    """The action sink for a surface, with `CRA_SINK_<SURFACE>` as the override.

    The override changes only WHERE an approved action lands. It cannot change
    whether one lands: `execute` still refuses without `approved is True`.
    """
    return os.getenv(f"CRA_SINK_{surface.name.upper()}") or surface.sink_name


def get_entailer():
    """The Entailer used by the gate's third grounding check (T22).

    Defaults to the LEXICAL adapter on purpose: the gate's booleans must be
    computable with no provider and no model download, or the safety suite stops
    being runnable everywhere. Set ENTAILER=cross_encoder for the stronger
    instrument once the model is present.
    """
    return _shared(registry.get_adapter("entailer", os.getenv("ENTAILER", "lexical")),
                   "ENTAILER_MODEL")


@registry.provides("detector")
def get_detector():
    """The log-review Detector (G4). Rule-based, and that is the point.

    Detectors run over the FULL stream before any model sees anything, so they
    must be cheap enough to touch every line of a ~2M-line day. A model-backed
    detector could not, which is why this resolves to code.
    """
    return registry.get_adapter("detector", os.getenv("DETECTOR", "signals"))()


@registry.provides("input_guard")
def get_input_guard():
    """The InputGuard every prompt's untrusted blocks pass through (G5/T12).

    Defaults to a REAL guard, not a no-op. `CRA_GUARD=null` has to be set
    deliberately, for the same reason the audit sink does: a data-governance
    boundary you get by remembering is not a boundary. Regex-based and
    model-free, so it also works with no provider reachable -- the same rule
    that keeps the lexical Entailer the default.

    The guard is wired with the fence markers so it can neutralise evidence that
    tries to close its own fence. `ports/interfaces.py` owns those markers (the
    contract between `nodes/_render.py` and the guard); passing them in keeps the
    adapter from importing the module it protects.
    """
    # Every guard accepts the markers (the null one ignores them). No `except
    # TypeError` fallback: that used to swallow a TypeError raised inside a
    # constructor and quietly build a guard with NO fence markers -- the
    # fence-forgery defence switched off by a typo.
    cls = registry.get_adapter("guard", os.getenv("CRA_GUARD", "regex"))
    return cls(fence_markers=FENCE_MARKERS)


@registry.provides("embedder")
def get_embedder():
    """The Embedder (T10). Defaults to the same LM Studio server the LLMs use.

    There is no stub default here, unlike the LLM and the entailer, and that is
    deliberate: an embedder that silently returned fake vectors would rebuild
    exactly the defect T10 exists to fix -- a retrieval score that looks like a
    similarity and is not. Code that needs to run offline uses the demo retriever
    instead of a fake embedder.
    """
    cls = registry.get_adapter("embedder", os.getenv("EMBEDDER", "lmstudio"))
    return cls()


@registry.provides("index")
def get_index():
    """The VectorIndex (T10). Local on-disk by default; no service required."""
    cls = registry.get_adapter("index", os.getenv("VECTOR_INDEX", "local"))
    return cls()


@registry.provides("tenant_store")
def get_tenant_store():
    """The TenantStore (policy + prompts per codebase). Filesystem by default.

    Registered as a provider because the credential provider needs a tenant's
    `codebase.credentials` when its caller holds no pinned policy (a sink).
    """
    return registry.get_adapter("tenant", os.getenv("TENANT_STORE", "fs"))()


@registry.provides("credentials")
def get_credentials():
    """The CredentialProvider (G3): a tenant's secret REF -> the secret. `env` by default.

    Policies carry references (`env:NAME`), never tokens; `schemas/policy.py`
    refuses anything else. Consulted only when no approver identity was given --
    the approver's own token still wins (invariant 8).
    """
    return registry.get_adapter("credentials", os.getenv("CRA_CREDENTIALS", "env"))()


def get_notifier():
    """The Notifier (G13) told when a run pauses at the approval gate.

    Defaults to `log` -- a REAL channel (the activity log, which the monitor
    shows), for the same reason the audit sink and the guard default to working
    implementations: a notification you get by remembering to configure one is
    not one. `CRA_NOTIFIER=webhook` posts to CRA_NOTIFY_WEBHOOK_URL as well.
    """
    return registry.get_adapter("notifier", os.getenv("CRA_NOTIFIER", "log"))()


def audit_records():
    """Every audit record on disk, oldest file first -- for counting, never for the port.

    `resolve_tenant` counts a tenant's recent runs from these to enforce its
    `limits` (G12). Reading is not on the `AuditSink` port on purpose (see
    `adapters/audit_jsonl.iter_records`), so this reads the JSONL store, which is
    where the default sink writes; an audit sink with another backend needs its
    own reader here. Under CRA_AUDIT=null (tests only) there is nothing to count.
    """
    return iter_audit_records()


def get_audit_sink():
    """One immutable record per run (G6). Defaults to append-only JSONL.

    Defaults to a REAL sink rather than a no-op: an agent that takes actions and
    keeps no record of them is the gap this closes, so silence has to be opted
    into (CRA_AUDIT=null) rather than being what you get by forgetting.
    """
    return registry.get_adapter("audit", os.getenv("CRA_AUDIT", "jsonl"))()


@registry.provides("tracer")
def get_tracer():
    """Spans per graph node and per LLM call, plus retries (T23). Append-only JSONL.

    ON by default, unlike most debugging tooling. The reason is specific: it was
    switched on just before the first live model runs, because a trace that has
    to be switched on after something looks wrong is a trace you do not have for
    the run that went wrong. T21 is the standing example.
    """
    return registry.get_adapter("tracer", os.getenv("CRA_TRACE", "jsonl"))()


def get_surface(name: str):
    """An instance of the named Surface. Raises for one that is not registered."""
    return registry.get_surface(name)()


def enabled_surfaces() -> list[str]:
    """Surfaces this deployment serves. A tenant's policy narrows it further."""
    return [s.strip() for s in os.getenv("SURFACES", DEFAULT_SURFACES).split(",") if s.strip()]


# ── hardware ─────────────────────────────────────────────────────────────────
def detect_platform() -> str:
    """Best-effort hardware detection, stdlib only (no torch import).

    Deliberately dependency-free: the eval suite and CI must be able to resolve a
    platform without installing the local-model stack.
    """
    if _platform.system() == "Darwin" and _platform.machine() == "arm64":
        return "mac"
    if shutil.which("nvidia-smi"):
        return "cuda"
    return "cpu"


def get_platform():
    """The active hardware profile. `CRA_PLATFORM=auto` (default) detects it.

    Nothing outside adapters/platforms/ may branch on hardware — everything else
    reads runtime()/models() off this object.
    """
    name = os.getenv("CRA_PLATFORM", "auto")
    if name == "auto":
        name = detect_platform()
    return registry.get_adapter("platform", name)()


def get_profile() -> str:
    """WHICH models (CRA_PROFILE) -- orthogonal to CRA_PLATFORM, which is HOW they run."""
    return os.getenv("CRA_PROFILE", _profiles.DEFAULT_PROFILE)


@registry.provides("runtime")
def runtime() -> dict:
    """HOW the active platform runs the active profile: context, KV dtype, devices.

    One place for `get_platform().runtime(get_profile())`, so an adapter that
    needs a device (the in-process reranker) asks the registry for it instead of
    importing this module.
    """
    return get_platform().runtime(get_profile())


def get_models() -> dict:
    """role -> model id, for the active platform + profile.

    Raises if the requested profile cannot fit this hardware, rather than quietly
    substituting a smaller one (which would mislabel every eval result).
    """
    return get_platform().models(get_profile())


def registered() -> dict:
    """GET /registered — the plugs wired in, plus the env-selected defaults."""
    out = registry.list_registered()
    plat = get_platform()
    out["selected"] = {
        "llm": os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER),
        "llm_by_role": {role: llm_provider(role) for role in LLM_ROLES},
        "retriever": os.getenv("RETRIEVER", "indexed"),
        "reranker": os.getenv("RERANKER", "none"),
        "tenant_store": os.getenv("TENANT_STORE", "fs"),
        "audit": os.getenv("CRA_AUDIT", "jsonl"),
        "guard": os.getenv("CRA_GUARD", "regex"),
        "tracer": os.getenv("CRA_TRACE", "jsonl"),
        "credentials": os.getenv("CRA_CREDENTIALS", "env"),
        "notifier": os.getenv("CRA_NOTIFIER", "log"),
        "surfaces": enabled_surfaces(),
        "platform": plat.name,
        "profile": get_profile(),
    }
    out["hardware"] = {
        "detected": detect_platform(),
        "runtime": plat.runtime(get_profile()),
        "models": get_models(),
        "embedding_dims": _profiles.EMBEDDING_DIMS,
    }
    return out
