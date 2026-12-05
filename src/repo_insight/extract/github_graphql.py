import time

import requests

GRAPHQL_URL = "https://api.github.com/graphql"
_REQUEST_TIMEOUT = 30  # seconds — without this, a stalled connection hangs forever instead of erroring


def graphql_request(query: str, variables: dict, token: str) -> dict:
    """
    POST a query to GitHub's GraphQL v4 API and return its "data" payload.

    Handles both rate-limit cases GitHub can return on the same 403 status:
    primary budget exhausted (X-RateLimit-Remaining: 0 — sleep until
    X-RateLimit-Reset, same pattern as extract/identity.py's REST calls) and
    secondary/abuse-detection limiting (no such header — back off using
    Retry-After, or a conservative default). One HTTP request per page here
    replaces the dozens of REST calls per PR/issue that used to trigger the
    secondary limit in the first place, so retries should be rare in practice.
    """
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    while True:
        response = requests.post(
            GRAPHQL_URL, json={"query": query, "variables": variables}, headers=headers, timeout=_REQUEST_TIMEOUT
        )

        if response.status_code == 403 and response.headers.get("X-RateLimit-Remaining") == "0":
            reset_at = int(response.headers.get("X-RateLimit-Reset", time.time() + 60))
            wait = max(reset_at - time.time(), 0) + 1
            print(f"   ⏳ GitHub GraphQL rate limit hit, sleeping {wait:.0f}s...")
            time.sleep(wait)
            continue

        if response.status_code == 403:
            wait = int(response.headers.get("Retry-After", 30))
            print(f"   ⏳ GitHub secondary rate limit, sleeping {wait}s...")
            time.sleep(wait)
            continue

        response.raise_for_status()
        payload = response.json()
        if "errors" in payload:
            raise RuntimeError(f"GitHub GraphQL error: {payload['errors']}")
        return payload["data"]
