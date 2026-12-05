from datetime import datetime
from typing import Iterator, Optional

from extract.github_graphql import graphql_request

_ISSUE_QUERY = """
query($owner: String!, $name: String!, $cursor: String, $filterBy: IssueFilters) {
  repository(owner: $owner, name: $name) {
    issues(first: 50, after: $cursor, orderBy: {field: UPDATED_AT, direction: DESC}, filterBy: $filterBy) {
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
        url
        labels(first: 20) { nodes { name } }
        comments(first: 30) { nodes { databaseId author { login } body createdAt url } }
      }
    }
  }
}
"""


def extract_issues(
    owner: str,
    repo: str,
    token: str,
    since: Optional[datetime] = None,
    max_count: Optional[int] = None,
) -> Iterator[dict]:
    """
    Fetch issues via GitHub's GraphQL v4 API — one request per page of 50
    issues (labels/comments nested in the same response), instead of REST's
    one-request-per-comment-thread-per-issue. `repository.issues` only ever
    returns real issues (GraphQL has separate Issue/PullRequest types), so
    unlike the old REST-based fetch there's no need to filter out PRs
    reported as issues. `filterBy: {since}` does the date-window filtering
    server-side, no client-side cutoff needed.
    """
    filter_by = {"since": since.isoformat()} if since is not None else None
    cursor = None
    count = 0

    while True:
        data = graphql_request(
            _ISSUE_QUERY, {"owner": owner, "name": repo, "cursor": cursor, "filterBy": filter_by}, token
        )
        connection = data["repository"]["issues"]

        for issue in connection["nodes"]:
            yield {
                "number": issue["number"],
                "title": issue.get("title") or "",
                "body": issue.get("body") or "",
                "state": (issue.get("state") or "").lower(),
                "user_login": (issue.get("author") or {}).get("login"),
                "created_at": issue.get("createdAt"),
                "updated_at": issue.get("updatedAt"),
                "closed_at": issue.get("closedAt"),
                "url": issue.get("url"),
                "labels": [label["name"] for label in issue["labels"]["nodes"] if label.get("name")],
                "comments": [
                    {
                        "id": c.get("databaseId"),
                        "author": (c.get("author") or {}).get("login"),
                        "body": c.get("body") or "",
                        "created_at": c.get("createdAt"),
                        "url": c.get("url"),
                    }
                    for c in issue["comments"]["nodes"]
                ],
            }

            count += 1
            if max_count is not None and count >= max_count:
                return

        if not connection["pageInfo"]["hasNextPage"]:
            return
        cursor = connection["pageInfo"]["endCursor"]
