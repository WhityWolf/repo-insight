import time
from datetime import datetime
from typing import Optional

import requests

GITHUB_API = "https://api.github.com"
_REQUEST_TIMEOUT = 30  # seconds — without this, a stalled connection hangs forever instead of erroring


def build_email_login_map(
    owner: str,
    repo: str,
    token: str,
    since: Optional[datetime] = None,
    to: Optional[datetime] = None,
    max_count: Optional[int] = None,
) -> dict[str, str]:
    """
    Resolve git commit author emails to GitHub logins with a single paginated
    pass over GET /repos/{owner}/{repo}/commits (100 commits/page). GitHub
    already resolves the commit's git-author email to an account login when
    possible, so this gives us an email -> login map at a fixed cost
    (~num_commits / 100 requests) instead of one call per commit/contributor.

    max_count bounds the total commits processed so this pass stays in sync
    with the commit extraction limit and doesn't paginate the full repo history.
    """
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    params = {"per_page": 100}
    if since is not None:
        params["since"] = since.isoformat()
    if to is not None:
        params["until"] = to.isoformat()

    mapping: dict[str, str] = {}
    page = 1
    seen = 0

    while True:
        response = requests.get(
            f"{GITHUB_API}/repos/{owner}/{repo}/commits",
            params={**params, "page": page},
            headers=headers,
            timeout=_REQUEST_TIMEOUT,
        )

        if response.status_code == 403 and response.headers.get("X-RateLimit-Remaining") == "0":
            reset_at = int(response.headers.get("X-RateLimit-Reset", time.time() + 60))
            wait = max(reset_at - time.time(), 0) + 1
            print(f"   ⏳ GitHub rate limit hit, sleeping {wait:.0f}s...")
            time.sleep(wait)
            continue

        response.raise_for_status()
        items = response.json()
        if not items:
            break

        for item in items:
            email = (item.get("commit", {}).get("author") or {}).get("email")
            author = item.get("author")
            if email and author and author.get("login"):
                mapping[email.lower()] = author["login"]
            seen += 1
            if max_count is not None and seen >= max_count:
                return mapping

        if len(items) < 100:
            break
        page += 1

    return mapping
