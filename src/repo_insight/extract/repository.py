from extract.github_graphql import graphql_request

_REPO_QUERY = """
query($owner: String!, $name: String!) {
  repository(owner: $owner, name: $name) {
    name
    description
    primaryLanguage { name }
    createdAt
    url
    stargazerCount
    forkCount
  }
}
"""


def extract_repository_metadata(owner: str, repo: str, token: str) -> dict:
    """
    Fetch repo-level metadata (description, language, stars, forks...) via
    GitHub's GraphQL v4 API — a single request, cost 1 point, not paginated
    per record like the PR/issue fetches, so this is one extra API call per
    repo (not per item).
    """
    data = graphql_request(_REPO_QUERY, {"owner": owner, "name": repo}, token)
    repository = data["repository"]
    return {
        "name": repository.get("name") or repo,
        "description": repository.get("description") or "",
        "language": (repository.get("primaryLanguage") or {}).get("name") or "",
        "created_at": repository.get("createdAt"),
        "url": repository.get("url"),
        "stars": repository.get("stargazerCount", 0),
        "forks": repository.get("forkCount", 0),
    }
