from collections import Counter


def _get_profile(profiles: dict, key: str, name=None, login=None, email=None) -> dict:
    if key not in profiles:
        profiles[key] = {
            "id": key,
            "name": name,
            "github_login": login,
            "email": email,
            "commit_count": 0,
            "insertions": 0,
            "deletions": 0,
            "first_seen": None,
            "last_seen": None,
            "files_touched": Counter(),
            "prs_opened": 0,
            "prs_merged": 0,
            "issues_opened": 0,
        }
    return profiles[key]


def build_contributor_profiles(
    commits: list[dict],
    pull_requests: list[dict],
    issues: list[dict],
    identity_map: dict[str, str],
) -> list[dict]:
    """
    Aggregate commits (PyDriller), pull requests + issues (Perceval) and the
    email -> GitHub-login map into one profile per contributor.

    Identity key priority: resolved GitHub login > commit author email >
    commit author name. This is an approximation, not exact identity
    resolution: contributors who never committed code but opened PRs/issues
    are keyed by their GitHub login directly.
    """
    profiles: dict[str, dict] = {}

    for commit in commits:
        email = (commit["author_email"] or "").lower()
        login = identity_map.get(email)
        key = login or email or commit["author_name"]
        profile = _get_profile(profiles, key, name=commit["author_name"], login=login, email=email)

        profile["commit_count"] += 1
        profile["insertions"] += commit["insertions"]
        profile["deletions"] += commit["deletions"]

        date = commit["date"]
        if profile["first_seen"] is None or date < profile["first_seen"]:
            profile["first_seen"] = date
        if profile["last_seen"] is None or date > profile["last_seen"]:
            profile["last_seen"] = date

        for mod in commit["modifications"]:
            if mod["path"]:
                profile["files_touched"][mod["path"]] += 1

    for pr in pull_requests:
        login = pr["user_login"]
        if not login:
            continue
        profile = _get_profile(profiles, login, login=login)
        profile["prs_opened"] += 1
        if pr["merged_at"]:
            profile["prs_merged"] += 1

    for issue in issues:
        login = issue["user_login"]
        if not login:
            continue
        profile = _get_profile(profiles, login, login=login)
        profile["issues_opened"] += 1

    result = []
    for profile in profiles.values():
        result.append({
            **profile,
            "top_files": [f for f, _ in profile["files_touched"].most_common(5)],
        })
    return result
