"""`codebase.logs` is validated at run start (schemas/policy.py), not only at S3 read time.

log_review's S3 source (adapters/source_s3logs.py) reads `bucket` and `prefix`
from the tenant's policy and still checks their shape when it reads -- defence
in depth. These pin the run-start check: optional, closed-world, non-empty
strings, a bare bucket name, and nothing credential-like -- with the value never
echoed back, since a refused value may be the secret.
"""
from __future__ import annotations

import pytest

from errors import ConfigError
from nodes.resolve_tenant import resolve_tenant
from schemas.policy import policy_errors

ACCESS_KEY_ID = "AKIA" + "ABCDEFGHIJKLMNOP"
SECRET_KEY = "wJalrXUtnFEMI/K7MDENG/bPxRfiCY" + "EXAMPLEKEY"


def _errors(logs) -> list[str]:
    return policy_errors({"codebase": {"logs": logs}})


@pytest.mark.parametrize("logs", [
    None,                                                     # absent: the env fills in
    {},
    {"bucket": "acme-prod-logs"},
    {"prefix": "exports/{date}"},
    {"bucket": "acme.prod.logs", "prefix": "aws/logs/exports/cloudwatch/service/daily",
     "_note": "comment keys are allowed"},
])
def test_a_well_formed_logs_block_is_accepted(logs):
    """Each key optional; a bare bucket name and a plain key prefix are fine."""
    assert not _errors(logs)


@pytest.mark.parametrize("logs,fragment", [
    ("acme-prod-logs", "must be an object"),
    ({"bucket": ""}, "non-empty string"),
    ({"prefix": "   "}, "non-empty string"),
    ({"bucket": 42}, "non-empty string"),
    ({"bucket": "s3://acme-prod-logs"}, "looks like a URL"),
    ({"bucket": "acme-prod-logs/daily"}, "bare S3 bucket name"),
    ({"bucket": "Acme_Logs"}, "bare S3 bucket name"),
    ({"prefix": "s3://acme-prod-logs/daily"}, "looks like a URL"),
    ({"prefix": "https://user:pass@host/daily"}, "carries a credential"),
    ({"prefix": f"daily/{ACCESS_KEY_ID}"}, "carries a credential"),
    ({"prefix": f"daily/{SECRET_KEY}"}, "carries a credential"),
    ({"prefix": "daily?X-Amz-Signature=abc"}, "carries a credential"),
    ({"bucket": "acme-prod-logs", "aws_secret_access_key": "x"}, "not a key this service reads"),
    ({"bucket": "acme-prod-logs", "region": "us-east-1"}, "not a key this service reads"),
])
def test_a_malformed_or_credential_bearing_logs_block_is_refused(logs, fragment):
    """Refused before the run starts, naming the key -- never echoing the value."""
    errs = _errors(logs)
    assert any(fragment in e for e in errs), errs
    for secret in (ACCESS_KEY_ID, SECRET_KEY, "user:pass"):
        assert not any(secret in e for e in errs)


class _Store:
    """A tenant store whose policy carries a credential in `codebase.logs`."""

    def policy(self, _tenant, _surface):
        """An otherwise-valid log_review policy with a bad logs block."""
        return {"enabled_surfaces": ["log_review"],
                "codebase": {"logs": {"bucket": "acme-logs", "prefix": f"d/{ACCESS_KEY_ID}"}}}

    def prompt(self, *_args):
        """Never reached: the policy is refused first."""
        raise AssertionError("prompts must not be resolved for an invalid policy")


def test_resolve_tenant_refuses_it_at_run_start():
    """G11: the refusal happens in resolve_tenant, before any evidence or S3 call."""
    with pytest.raises(ConfigError, match="codebase.logs.prefix") as e:
        resolve_tenant({"tenant": "t", "surface": "log_review"}, store=_Store())
    assert ACCESS_KEY_ID not in str(e.value)
