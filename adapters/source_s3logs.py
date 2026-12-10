"""Daily log export -> a BOUNDED window (Layer 0 + G4), read from S3.

## What this reads

CloudWatch's `CreateExportTask` writes one day of a log group to
`s3://<bucket>/<prefix>/<export-task-id>/<log-stream>/000000.gz` (gzip'd text,
one event per line, `<ISO timestamp> <message>`), plus an `aws-logs-write-test`
marker object at the destination root. `S3LogSource._read` lists the day's
prefix with `list_objects_v2` (paginated -- a busy day is far more than the
1,000 keys of one page), streams every object line by line, and yields
`(service, s3://bucket/key, line)` into the same reducer the offline tests drive.

The S3 read was a deliberate `NotImplementedError` stub until 2026-12-10; the
pipeline behind it was already real and measured (200,000 lines -> 2,041 bytes).
`reader=` is still injectable and is still how the reducer is tested offline.

**Where the day lives** (`log_location`): the bucket comes from the tenant's
`codebase.logs.bucket`, else `CRA_LOG_BUCKET`; the key prefix from
`codebase.logs.prefix`, else `CRA_LOG_PREFIX`, else `daily`. The day's prefix
is `<prefix>/<YYYY-MM-DD>/`, or the prefix itself with `{date}` replaced when
it contains one (for layouts where the date is not the last folder). The policy
wins over the environment because the bucket is a fact about the TENANT: an env
var is one value for every tenant on the deployment, so it is a fallback, and
`jobs/daily_log_review.py` refuses to let two tenants share it. `codebase.logs`
is read defensively here because schemas/policy.py does not validate it yet: a
present-but-malformed value is a ConfigError, never silently ignored in favour
of a different bucket. Credentials are NEVER configured here: boto3's standard
chain (env, profile, ECS task role, instance profile) supplies them. Needed:
`s3:ListBucket` on the bucket (scoped to the prefix) and `s3:GetObject` on
`<prefix>/*`, plus `kms:Decrypt` if the bucket uses SSE-KMS. Read-only.

**Errors are named for G9** (`nodes/fetch_evidence` routes them to `audit` as
`escalated_on_error`, so a failed read is a human's job, never a quiet day):
no bucket configured, missing bucket, access denied, bad credentials ->
`ConfigError` (retrying will not help); throttling, 5xx, timeouts, a dropped
connection -> `ProviderError` (after botocore's own standard-mode retries);
no export objects for the day, or a corrupt gzip -> `EvidenceError`. "Nothing
was exported" is not "a quiet day": a quiet day still has lines.

## Why the reduction happens HERE and not in `normalize_evidence`

The lines have to be reduced while they are still a stream. `gather()` returning
2M lines for a later node to summarise would already have put them in memory and,
the moment they landed in `_raw`, in every checkpoint of the run. There is no
later point at which the reduction can still be cheap.

So this adapter never materialises the day: objects are streamed through a
fixed-size buffer and gunzipped incrementally (never `.read()` whole), each line
is cut at MAX_READ_LINE_CHARS while it is read, the detectors run over windows,
and the result is counts plus a capped sample -- kilobytes. Memory is bounded
by MAX_BUFFERED_LINES x MAX_READ_LINE_CHARS, never by the size of an object or
of the day. `normalize_evidence` then validates the result into a `LogWindow`.
"""
from __future__ import annotations

import functools
import gzip
import hashlib
import io
import os
import re
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    CredentialRetrievalError,
    NoCredentialsError,
    NoRegionError,
    ParamValidationError,
    PartialCredentialsError,
    ProfileNotFound,
)

import registry
from errors import ConfigError, EvidenceError, ProviderError
from registry import adapter
from schemas.evidence import MAX_LINE_CHARS

WINDOW_LINES = 5_000          # lines per detector call, per stream
# Lines held across ALL streams before everything is flushed. WINDOW_LINES alone
# bounded one stream, not the day: a stream only flushed at 5,000 lines, so every
# shorter S3 object stayed buffered until EOF. Measured: 400 objects of 4,999
# lines peaked at 252 MB -- the whole day, which is what this module exists to
# never hold. Flushing early is safe: `starts` keeps each stream's offsets right.
MAX_BUFFERED_LINES = 4 * WINDOW_LINES
MAX_SAMPLES_PER_SIGNAL = 5    # what actually reaches the prompt, per signal
MAX_CANDIDATES = 20           # distinct signals carried forward


def _candidates(counts: dict, severity_of: dict, samples: dict) -> tuple[list, list[dict]]:
    """(all signals by count, the capped candidate list). Most frequent first: a
    cap has to drop the least informative signals, not arbitrary ones."""
    ordered = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    return ordered, [
        {"signal": signal,
         "severity": severity_of.get(signal, "medium"),
         "count": count,
         "services": sorted({s["service"] for s in samples.get(signal, [])}),
         "samples": samples.get(signal, [])}
        for signal, count in ordered[:MAX_CANDIDATES]
    ]


@dataclass
class _SignalTally:
    """What the detector found so far: counts, first severity and capped samples per signal."""

    counts: dict[str, int] = field(default_factory=dict)
    severity_of: dict[str, str] = field(default_factory=dict)
    samples: dict[str, list[dict]] = field(default_factory=dict)
    truncated: bool = False

    def fold(self, hit: dict) -> None:
        """Count one detector hit and keep it as a sample while its signal has room."""
        signal = hit["signal"]
        self.counts[signal] = self.counts.get(signal, 0) + 1
        self.severity_of.setdefault(signal, hit.get("severity", "medium"))
        bucket = self.samples.setdefault(signal, [])
        if len(bucket) >= MAX_SAMPLES_PER_SIGNAL:
            self.truncated = True
            return
        bucket.append({
            "service": hit.get("service", ""),
            "line_no": hit.get("line_no", 0),
            "ref": hit.get("ref", ""),
            # Truncated before it can enter state. One pathological line (a
            # serialised payload, a base64 blob) would otherwise be carried
            # through every checkpoint.
            "text": (hit.get("text", "") or "")[:MAX_LINE_CHARS],
        })


@dataclass
class _StreamBuffers:
    """Lines waiting for the detector, per (service, ref) stream.

    `starts` is each stream's line offset for its next window and `seen` its
    running line count, so a window flushed early still numbers its lines right.
    `buffered` is the total across every stream -- the number MAX_BUFFERED_LINES
    bounds.
    """

    lines: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    starts: dict[tuple[str, str], int] = field(default_factory=dict)
    seen: dict[tuple[str, str], int] = field(default_factory=dict)
    buffered: int = 0


class _WindowReducer:
    """The running state of one day's reduction: the stream buffers, and the
    tally of what the detector found so far.

    Buffered per (service, ref) so each detector call sees a contiguous window
    with correct line offsets. Memory is bounded by MAX_BUFFERED_LINES across all
    streams, never by the size of the day.
    """

    def __init__(self, detector):
        """Start empty; `detector` is called once per flushed window."""
        self.detector = detector
        self.digest = hashlib.sha256()
        self.line_count = 0
        self.services: dict[str, None] = {}
        self.tally = _SignalTally()
        self.streams = _StreamBuffers()

    def add(self, service: str, ref: str, line: str) -> None:
        """Take one line: hash it, buffer it, and flush when a cap is reached.

        A stream flushes alone at WINDOW_LINES; when ALL streams together reach
        MAX_BUFFERED_LINES, every stream flushes (see MAX_BUFFERED_LINES).
        """
        self.line_count += 1
        self.services.setdefault(service, None)
        self.digest.update(line.encode("utf-8", "replace"))
        key, s = (service, ref), self.streams
        s.starts.setdefault(key, 0)
        s.seen[key] = s.seen.get(key, 0) + 1
        s.lines.setdefault(key, []).append(line)
        s.buffered += 1
        if len(s.lines[key]) >= WINDOW_LINES:
            self.flush(key)
        elif s.buffered >= MAX_BUFFERED_LINES:
            self.flush_all()

    def flush_all(self) -> None:
        """Flush every stream's buffer, in the order the streams first appeared."""
        for key in list(self.streams.lines):
            self.flush(key)

    def flush(self, key: tuple[str, str]) -> None:
        """Run the detector over one stream's buffer and fold its hits in.

        Empties the buffer and advances that stream's start offset so the next
        window's line numbers continue where this one stopped.
        """
        s = self.streams
        lines = s.lines.get(key)
        if not lines:
            return
        s.buffered -= len(lines)
        service, ref = key
        hits = self.detector.detect({"service": service, "ref": ref,
                                     "start": s.starts[key], "lines": lines})
        for hit in hits:
            self.tally.fold(hit)
        s.lines[key] = []
        s.starts[key] = s.seen[key]


# ── where the day lives ──────────────────────────────────────────────────────
DEFAULT_PREFIX = "daily"
DATE_PLACEHOLDER = "{date}"
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# ── reading one object ───────────────────────────────────────────────────────
READ_CHUNK_BYTES = 1 << 16    # the network read size; also the decompressor's input
# A line is cut here WHILE it is read, so one object with no newlines (a
# serialised blob, a binary file in the prefix) cannot be pulled into memory
# whole. Samples are cut again, harder, at MAX_LINE_CHARS before reaching state.
MAX_READ_LINE_CHARS = 8_192
GZIP_MAGIC = b"\x1f\x8b"
# CloudWatch writes this marker at the export destination to test its access.
WRITE_TEST_MARKER = "aws-logs-write-test"
# botocore's own retry loop (standard mode: throttling, 5xx, timeouts, with
# backoff). One loop, as with the model clients: nothing here retries again.
S3_MAX_ATTEMPTS = 5
S3_CONNECT_TIMEOUT_S = 10
S3_READ_TIMEOUT_S = 60

# A key segment that names an instance, not a service: an export-task or ECS
# task id (uuid or long hex), or a bare number (a date part, a shard).
_ID_SEGMENT = re.compile(
    r"^(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9a-f]{16,}|\d+)$",
    re.IGNORECASE)
# awslogs stream prefixes that say how the stream was shipped, not what it is:
# an ECS stream is `<awslogs-stream-prefix>/<container>/<task-id>`, and the
# prefix is conventionally `ecs`.
_GENERIC_SEGMENTS = frozenset({"ecs", "aws", "logs", "log", "awslogs"})

# ClientError codes whose fix is configuration (the bucket name, the IAM role,
# the credentials, the region), not a retry.
_CONFIG_CODES = frozenset({
    "AccessDenied", "AllAccessDisabled", "NoSuchBucket", "InvalidBucketName",
    "InvalidAccessKeyId", "SignatureDoesNotMatch", "ExpiredToken", "InvalidToken",
    "TokenRefreshRequired", "AccountProblem", "PermanentRedirect",
    "AuthorizationHeaderMalformed", "IllegalLocationConstraintException",
    "RequestTimeTooSkewed", "403", "404", "301"})
# botocore errors raised before any request: no credentials, no region, a
# parameter (the bucket name from the policy) that will not validate.
_CONFIG_BOTO_ERRORS: tuple[type[BaseException], ...] = (
    NoCredentialsError, PartialCredentialsError, CredentialRetrievalError,
    ProfileNotFound, NoRegionError, ParamValidationError)
# What a damaged object raises while it is gunzipped (BadGzipFile is an OSError,
# so it is named, not OSError -- a socket timeout is an OSError too).
_CORRUPT_ERRORS: tuple[type[BaseException], ...] = (gzip.BadGzipFile, EOFError, zlib.error)


@dataclass(frozen=True)
class LogLocation:
    """One day's export: the bucket and the key prefix every object of it starts with."""

    bucket: str
    prefix: str

    @property
    def uri(self) -> str:
        """`s3://bucket/prefix` -- the LogWindow's `ref`, the source of record."""
        return f"s3://{self.bucket}/{self.prefix}"


def _logs_block(codebase: dict | None) -> dict:
    """`codebase.logs`, or {} when absent; a ConfigError when it is not an object.

    Read defensively because schemas/policy.py does not validate it (yet): a
    typo'd shape must stop the run, not fall through to CRA_LOG_BUCKET and read
    some other bucket.
    """
    logs = (codebase or {}).get("logs")
    if logs is None:
        return {}
    if not isinstance(logs, dict):
        raise ConfigError(f"codebase.logs must be an object with `bucket` and `prefix`, "
                          f"got {type(logs).__name__}")
    return logs


def _policy_string(logs: dict, key: str) -> str | None:
    """`codebase.logs.<key>` as a string, None when absent; ConfigError for another type."""
    value = logs.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ConfigError(f"codebase.logs.{key} must be a string, got {type(value).__name__}")
    return value


def declared_bucket(codebase: dict | None) -> str | None:
    """The bucket the TENANT's policy names (`codebase.logs.bucket`), else None.

    Separate from `log_location` so the daily job can tell which tenants would
    fall back to the shared CRA_LOG_BUCKET -- one function, so the job and the
    source cannot disagree about what "declared" means.
    """
    return (_policy_string(_logs_block(codebase), "bucket") or "").strip() or None


def log_location(target: str, codebase: dict | None = None) -> LogLocation:
    """Where the export for day `target` ('YYYY-MM-DD') lives. See the module docstring.

    The date is checked strictly: it is spliced into an S3 key, and a target
    like `2026-09-10/../` or an empty one would list somewhere else entirely.
    """
    if not (isinstance(target, str) and _DATE.match(target)):
        raise EvidenceError(f"log_review target must be a date 'YYYY-MM-DD', got {target!r}")
    logs = _logs_block(codebase)
    bucket = declared_bucket(codebase) or os.getenv("CRA_LOG_BUCKET", "").strip()
    if not bucket:
        raise ConfigError("no log bucket: set codebase.logs.bucket in the tenant's policy "
                          "or CRA_LOG_BUCKET for the deployment")
    prefix = _policy_string(logs, "prefix")
    if prefix is None:
        prefix = os.getenv("CRA_LOG_PREFIX", DEFAULT_PREFIX)
    prefix = prefix.strip().strip("/")
    if DATE_PLACEHOLDER in prefix:
        day = prefix.replace(DATE_PLACEHOLDER, target)
    else:
        day = f"{prefix}/{target}" if prefix else target
    return LogLocation(bucket=bucket, prefix=f"{day}/")


def service_of(relative_key: str) -> str:
    """The service an export object belongs to, from its key below the day's prefix.

    `<export-task-id>/ecs/<container>/<ecs-task-id>/000000.gz` -> `<container>`:
    the first folder that is neither an id (uuid, long hex, a number) nor a
    shipping prefix (`ecs`, `awslogs`, ...). A flat `backend.log.gz` names
    itself. Anything else is `unknown` -- never an id, which would make every
    task of one service look like a different service in `services` and in the
    retrieval query.
    """
    *folders, name = relative_key.split("/")
    for part in folders:
        if part and not _ID_SEGMENT.match(part) and part.lower() not in _GENERIC_SEGMENTS:
            return part
    stem = name.split(".", 1)[0]
    return stem if stem and not _ID_SEGMENT.match(stem) else "unknown"


def _is_export_object(key: str, size: int | None) -> bool:
    """False for folder placeholders, CloudWatch's write-test marker and empty objects."""
    return not key.endswith("/") and key.rsplit("/", 1)[-1] != WRITE_TEST_MARKER \
        and (size is None or size > 0)


def _bounded_lines(text: io.TextIOBase) -> Iterator[str]:
    """Every line of `text`, newline stripped, each cut at MAX_READ_LINE_CHARS.

    `readline(limit)` never holds more than `limit` characters, so the rest of
    an overlong line is read and DISCARDED in limit-sized pieces rather than
    accumulated. Empty lines are yielded too: the reducer numbers lines per
    object, and a sample's `line_no` must be the line a human finds in the export.
    """
    while True:
        line = text.readline(MAX_READ_LINE_CHARS)
        if not line:
            return
        if len(line) == MAX_READ_LINE_CHARS and not line.endswith("\n"):
            rest = line
            while rest and not rest.endswith("\n"):
                rest = text.readline(MAX_READ_LINE_CHARS)
        yield line.rstrip("\r\n")


def object_lines(body) -> Iterator[str]:
    """Stream one S3 object body as text lines, gunzipping when it is gzip.

    Detected by the gzip magic bytes, not the key suffix: CloudWatch's `.gz`
    is reliable, but a hand-copied plain `.log` (or a `.gz` stored with
    Content-Encoding and transparently decoded) must still read. `peek` looks
    at the buffer without consuming it. Undecodable bytes become U+FFFD instead
    of failing the day on one bad byte.
    """
    buffered = io.BufferedReader(body, buffer_size=READ_CHUNK_BYTES)
    stream = gzip.GzipFile(fileobj=buffered, mode="rb") \
        if buffered.peek(len(GZIP_MAGIC))[:len(GZIP_MAGIC)] == GZIP_MAGIC else buffered
    with io.TextIOWrapper(stream, encoding="utf-8", errors="replace") as text:
        yield from _bounded_lines(text)


def _http_status(error: ClientError) -> int:
    """The HTTP status of a ClientError, 0 when botocore did not record one."""
    return int(error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") or 0)


def translate_error(error: BaseException, location: LogLocation) -> Exception:
    """A botocore failure as the domain error G9 routes on (module docstring, "Errors").

    Unknown ClientErrors are a ProviderError (S3 answered something unexpected;
    both families escalate, but only this one says "try again later").
    """
    where = location.uri
    if isinstance(error, ClientError):
        code = str(error.response.get("Error", {}).get("Code") or "")
        status = _http_status(error)
        if code in _CONFIG_CODES or status in (301, 400, 403, 404):
            return ConfigError(f"cannot read {where}: S3 refused with {code or status} -- "
                               f"check the bucket name and the IAM role's s3:ListBucket / "
                               f"s3:GetObject permissions")
        return ProviderError(f"S3 failed reading {where}: {code or 'error'} (HTTP {status}) "
                             f"after {S3_MAX_ATTEMPTS} attempts")
    if isinstance(error, _CONFIG_BOTO_ERRORS):
        return ConfigError(f"cannot read {where}: {type(error).__name__} -- configure AWS "
                           f"credentials/region through the standard boto3 chain")
    return ProviderError(f"S3 unreachable reading {where}: {type(error).__name__}")


def s3_client():
    """A boto3 S3 client on the standard credential chain, with bounded retries/timeouts.

    No credentials or endpoints are passed: they come from the environment, a
    profile, or the ECS task / instance role -- never from code or policy.
    """
    return boto3.client("s3", config=BotoConfig(
        retries={"mode": "standard", "max_attempts": S3_MAX_ATTEMPTS},
        connect_timeout=S3_CONNECT_TIMEOUT_S, read_timeout=S3_READ_TIMEOUT_S))


@adapter("source", "s3logs")
class S3LogSource:
    """Read the day's CloudWatch->S3 exports and reduce them to a LogWindow.

    `target` is 'YYYY-MM-DD'. Returns the dict shape LogWindow validates.
    """

    def __init__(self, detector=None, client=None):
        """`detector` and `client` (a boto3 S3 client) are injectable for tests;
        otherwise resolved on first use."""
        self._detector = detector
        self._client = client

    def detector(self):
        """The injected Detector, else the configured one (`config.get_detector`).

        Through `registry.provider`, not `import config`: config imports
        `adapters`, which imports this module.
        """
        if self._detector is None:
            self._detector = registry.provider("detector")
        return self._detector

    def client(self):
        """The injected S3 client, else one on the standard boto3 chain (`s3_client`)."""
        if self._client is None:
            self._client = s3_client()
        return self._client

    def _objects(self, location: LogLocation) -> Iterator[str]:
        """Every export object key under the day's prefix, page by page.

        A generator over the paginator, so a day of 50,000 objects is never a
        list in memory either.
        """
        pages = self.client().get_paginator("list_objects_v2").paginate(
            Bucket=location.bucket, Prefix=location.prefix)
        for page in pages:
            for obj in page.get("Contents") or ():
                if _is_export_object(obj["Key"], obj.get("Size")):
                    yield obj["Key"]

    def _read(self, target: str, **opts) -> Iterator[tuple[str, str, str]]:
        """Yield (service, ref, line) for every line of the day's export objects.

        `ref` is the object's s3:// URI; the reducer adds the line offset. A
        generator end to end -- list, get, gunzip, split -- so the caller never
        holds the day, an object, or an overlong line. Raises ConfigError,
        ProviderError or EvidenceError as the module docstring describes; an
        export with no objects for the day is an EvidenceError, raised after the
        listing completes.
        """
        location = log_location(target, opts.get("codebase"))
        found = 0
        try:
            for key in self._objects(location):
                found += 1
                ref = f"s3://{location.bucket}/{key}"
                service = service_of(key[len(location.prefix):])
                body = self.client().get_object(Bucket=location.bucket, Key=key)["Body"]
                try:
                    for line in object_lines(body):
                        yield service, ref, line
                finally:
                    body.close()
        except (ClientError, BotoCoreError) as e:
            raise translate_error(e, location) from e
        except _CORRUPT_ERRORS as e:
            raise EvidenceError(f"corrupt export object under {location.uri}: "
                                f"{type(e).__name__}") from e
        if not found:
            raise EvidenceError(f"no CloudWatch export objects under {location.uri} -- "
                                f"the export for {target} has not run or went elsewhere; "
                                f"this is NOT a quiet day")

    def gather(self, target: str, **opts) -> dict:
        """The `EvidenceSource` port: one day of logs reduced to a LogWindow-shaped dict.

        `opts["reader"]` is a zero-argument callable yielding (service, ref, line);
        without it the day is read from S3 (`_read`), at the location
        `log_location` resolves from `opts["codebase"]` and the environment.
        `opts["detector"]` overrides the detector for this call. Returns `date`,
        `ref` (the day's s3:// prefix), a sha256 `digest` of every line read,
        `line_count`, `services`, per-signal `counts`, at most MAX_CANDIDATES
        `candidates` (most frequent first, each with at most
        MAX_SAMPLES_PER_SIGNAL samples), and `truncated`, which is True when any
        cap dropped something. Memory is bounded by MAX_BUFFERED_LINES, never by
        the size of the day.
        """
        reader = opts.get("reader")
        ref = opts.get("ref")
        if reader is None:
            # Resolved before the first request, so a missing bucket fails here,
            # by name, rather than as an S3 error about bucket "".
            ref = ref or log_location(target, opts.get("codebase")).uri
            reader = functools.partial(self._read, target, **opts)
        window = _WindowReducer(opts.get("detector") or self.detector())
        for service, line_ref, line in reader():
            window.add(service, line_ref, line)
        window.flush_all()

        tally = window.tally
        ordered, candidates = _candidates(tally.counts, tally.severity_of, tally.samples)

        return {
            "date": target,
            "ref": ref or f"s3://<log-export-bucket>/daily/{target}/",
            "digest": f"sha256:{window.digest.hexdigest()}",
            "line_count": window.line_count,
            "services": sorted(window.services),
            "counts": dict(ordered),
            "candidates": candidates,
            "truncated": tally.truncated or len(ordered) > MAX_CANDIDATES,
        }
