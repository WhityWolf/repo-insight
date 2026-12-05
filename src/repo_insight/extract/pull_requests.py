import re
from datetime import datetime, timezone
from typing import Iterator, Optional

from extract.github_graphql import graphql_request

# GitHub's own closing-keyword set: https://docs.github.com/en/issues/tracking-your-work-with-issues/linking-a-pull-request-to-an-issue
_CLOSES_RE = re.compile(
    r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s*:?\s*#(\d+)",
    re.IGNORECASE,
)

# GraphQL's PullRequest.state is OPEN|CLOSED|MERGED — REST (what this project used to
# fetch from) only ever produced open/closed, deriving "merged" from merged_at instead.
# Normalizing MERGED -> closed keeps every downstream consumer (documents.py,
# graph_model.py) working against the same two values as before.
_STATE_MAP = {"OPEN": "open", "CLOSED": "closed", "MERGED": "closed"}

_PR_QUERY = """
query($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(first: 50, after: $cursor, orderBy: {field: UPDATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        title
        body
        state
        author { login }
        createdAt
        updatedAt
        closedAt
        mergedAt
        mergedBy { login }
        url
        labels(first: 20) { nodes { name } }
        closingIssuesReferences(first: 20) { nodes { number } }
        comments(first: 30) { nodes { databaseId author { login } body createdAt url } }
        reviews(first: 30) { nodes { databaseId author { login } state submittedAt body } }
      }
    }
  }
}
"""


def _extract_closed_issue_numbers(body: str, linked: list[int] = ()) -> list[int]:
    """'closes #N' parsed from the PR body, plus the issues GitHub itself links
    to the PR (closingIssuesReferences: closing keywords GitHub accepts that the
    regex misses, and issues linked by hand in the PR sidebar)."""
    return sorted({int(n) for n in _CLOSES_RE.findall(body or "")} | set(linked))


_CLOSING_QUERY = """
query($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(first: 100, after: $cursor, orderBy: {field: UPDATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes { number updatedAt closingIssuesReferences(first: 20) { nodes { number } } }
    }
  }
}
"""


def fetch_closing_issue_refs(owner: str, repo: str, token: str, since: Optional[datetime] = None) -> dict[int, list[int]]:
    """{pr_number: [issue numbers GitHub links to it]} for PRs updated since
    `since` — lets an update refresh these links on PRs loaded before they were
    fetched, at one request per 100 PRs."""
    if since is not None and since.tzinfo is None:
        since = since.replace(tzinfo=timezone.utc)
    refs, cursor = {}, None
    while True:
        data = graphql_request(_CLOSING_QUERY, {"owner": owner, "name": repo, "cursor": cursor}, token)
        connection = data["repository"]["pullRequests"]
        for pr in connection["nodes"]:
            if since is not None and datetime.fromisoformat(pr["updatedAt"].replace("Z", "+00:00")) < since:
                return refs
            refs[pr["number"]] = [i["number"] for i in pr["closingIssuesReferences"]["nodes"]]
        if not connection["pageInfo"]["hasNextPage"]:
            return refs
        cursor = connection["pageInfo"]["endCursor"]


def extract_pull_requests(
    owner: str,
    repo: str,
    token: str,
    since: Optional[datetime] = None,
    max_count: Optional[int] = None,
) -> Iterator[dict]:
    """
    Fetch pull requests via GitHub's GraphQL v4 API — one request per page of
    50 PRs (with labels/comments/reviews nested in the same response), instead
    of REST's one-request-per-sub-resource-per-PR (the actual source of the
    rate-limit backoff this project used to hit via Perceval). Newest-first
    (orderBy UPDATED_AT DESC), stopping as soon as a page crosses `since` —
    since there's no PR-level equivalent of the `issues` connection's native
    `filterBy: {since}`, the cutoff is done client-side here.
    """
    if since is not None and since.tzinfo is None:
        since = since.replace(tzinfo=timezone.utc)

    cursor = None
    count = 0

    while True:
        data = graphql_request(_PR_QUERY, {"owner": owner, "name": repo, "cursor": cursor}, token)
        connection = data["repository"]["pullRequests"]

        for pr in connection["nodes"]:
            if since is not None:
                updated_at = datetime.fromisoformat(pr["updatedAt"].replace("Z", "+00:00"))
                if updated_at < since:
                    return  # newest-first — everything after this is even older

            body = pr.get("body") or ""
            yield {
                "number": pr["number"],
                "title": pr.get("title") or "",
                "body": body,
                "closes_issues": _extract_closed_issue_numbers(
                    body, [i["number"] for i in pr["closingIssuesReferences"]["nodes"]]
                ),
                "state": _STATE_MAP.get(pr["state"], pr["state"].lower()),
                "user_login": (pr.get("author") or {}).get("login"),
                "created_at": pr.get("createdAt"),
                "updated_at": pr.get("updatedAt"),
                "closed_at": pr.get("closedAt"),
                "merged_at": pr.get("mergedAt"),
                "merged_by_login": (pr.get("mergedBy") or {}).get("login"),
                "url": pr.get("url"),
                "labels": [label["name"] for label in pr["labels"]["nodes"] if label.get("name")],
                "comments": [
                    {
                        "id": c.get("databaseId"),
                        "author": (c.get("author") or {}).get("login"),
                        "body": c.get("body") or "",
                        "created_at": c.get("createdAt"),
                        "url": c.get("url"),
                    }
                    for c in pr["comments"]["nodes"]
                ],
                "reviews": [
                    {
                        "id": r.get("databaseId"),
                        "author": (r.get("author") or {}).get("login"),
                        "state": r.get("state"),
                        "submitted_at": r.get("submittedAt"),
                        "body": r.get("body") or "",
                    }
                    for r in pr["reviews"]["nodes"]
                ],
            }

            count += 1
            if max_count is not None and count >= max_count:
                return

        if not connection["pageInfo"]["hasNextPage"]:
            return
        cursor = connection["pageInfo"]["endCursor"]
