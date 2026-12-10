"""A fake GitHub for the client's tests: an httpx.MockTransport handler, never the network.

Shared by tests/test_github_client.py and tests/test_github_oauth.py, so the
client's unit tests and the end-to-end API run answer from ONE fake -- two
copies is how two suites quietly come to test two different GitHubs
(the same reason tests/_graph_fakes.py exists).
"""
from __future__ import annotations

import httpx


class FakeGitHub:
    """Answers by (method, path); a route is a Response, an exception, or a list of them.

    A list is consumed one answer per request (the last one repeats), which is
    how a test says "fail twice, then succeed".
    """

    def __init__(self):
        self.routes: dict[tuple[str, str], object] = {}
        self.requests: list[httpx.Request] = []
        self.waits: list[float] = []

    def on(self, method: str, path: str, *answers) -> FakeGitHub:
        """Register the answers for `method path`."""
        self.routes[(method, path)] = list(answers)
        return self

    def __call__(self, request: httpx.Request) -> httpx.Response:
        """The MockTransport handler."""
        self.requests.append(request)
        answers = self.routes.get((request.method, request.url.path))
        if not answers:
            return httpx.Response(599, json={"message": f"unrouted {request.url.path}"})
        answer = answers.pop(0) if len(answers) > 1 else answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def sent(self, method: str, path: str) -> list[httpx.Request]:
        """Every request made to `method path`."""
        return [r for r in self.requests if (r.method, r.url.path) == (method, path)]


def ok(body, status=200, headers=None) -> httpx.Response:
    """A JSON answer."""
    return httpx.Response(status, json=body, headers=headers)
