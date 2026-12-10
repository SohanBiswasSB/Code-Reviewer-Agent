# The Code Reviewer Agent's API image (T31). One image serves the API, the
# monitor and every scheduled job; compose.yaml picks the command.
#
#   docker build -t code-reviewer-agent:local .
#   docker compose up -d --wait            # see docs/DEPLOY.md
#
# What is in it and why:
# - requirements.txt ONLY. `import config` imports every adapter, and adapters
#   import their libraries at module level (the imports-at-top rule), so the API
#   needs torch and sentence-transformers even with the reranker and the NLI
#   entailer off. requirements-local.txt adds nothing installable today and
#   -dev.txt adds test/lint tools, so neither is installed here.
# - torch from the CPU wheel index. The default Linux x86_64 wheel drags in the
#   CUDA runtime (several GB) for in-process models that are OFF by default
#   (RERANKER=none, ENTAILER=lexical); the models themselves run on the model
#   server, not in this container. Override TORCH_INDEX to build a CUDA image.
# - requirements-lock.txt as CONSTRAINTS: the transitive set that last passed
#   `python check.py`, so the image does not quietly resolve newer versions.
# - git: the `git_local` evidence source and the pre-push checks shell out to it,
#   and local review is the one review path that works end to end today.
# - No secrets, no var/: settings arrive as environment at run time, and run
#   data lives on the /data volume (.dockerignore keeps var/ and .env out).

# Python 3.14.7 (the version check.py passes on), pinned by digest so a rebuild
# gets the same interpreter; bump deliberately (docs/DEPLOY.md, "Upgrading").
ARG PYTHON_IMAGE=python:3.14-slim@sha256:51dafde81dbdb6ebde285137a295cf18a47ca95234fe388a343719cb97305b3d
FROM ${PYTHON_IMAGE}

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    CRA_DATA_DIR=/data

RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/* \
 && python -m venv /opt/venv

WORKDIR /app

# Dependencies first, so a code change does not reinstall torch.
COPY requirements.txt requirements-lock.txt ./
RUN pip install --index-url "${TORCH_INDEX}" "$(grep -E '^torch==' requirements.txt | cut -d' ' -f1)" \
 && pip install -r requirements.txt -c requirements-lock.txt

COPY . .
# Bytecode compiled at build time: the code is read-only to the runtime user, so
# nothing would ever cache it, and `import config` is already the slow part.
RUN python -m compileall -q /app

# Non-root. The code stays owned by root (the service cannot rewrite itself);
# only /data -- the volume for audit, traces, activity, index, reviews and the
# T29 run lock -- belongs to the service user. A named volume mounted on /data
# copies this ownership on first use.
RUN useradd --system --uid 10001 --create-home --home-dir /home/cra cra \
 && mkdir -p /data \
 && chown cra:cra /data
USER cra
VOLUME ["/data"]

EXPOSE 8000

# Liveness only, like /healthz itself. The start period covers `import config`
# (torch included) on a cold container.
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"]

# ONE worker, on purpose (CLAUDE.md "One run at a time per machine", T29): every
# request must share one checkpointer and one run lock, and /v1/approve's
# "still waiting? then resume" is atomic only under that lock. Scale by adding a
# machine with its own model server, never by adding workers here.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
