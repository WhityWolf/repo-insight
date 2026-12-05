"""
Single extraction pass per repo, shared by the vector pipeline (ingest.py)
and the graph pipeline (ingest_graph.py) so both RAG approaches are built
from the identical corpus — see ingest_all.py, the recommended entry point
that guarantees this by running both stores off one extraction pass instead
of two independent (and potentially time-drifted) ones.
"""
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import config
from extract.bug_links import extract_bug_links
from extract.commits import extract_commits
from extract.contributors import build_contributor_profiles
from extract.identity import build_email_login_map
from extract.issues import extract_issues
from extract.pull_requests import extract_pull_requests, fetch_closing_issue_refs
from extract.repository import extract_repository_metadata
from repo_sync import extract_tags, parse_owner_repo, sync_repo

# Bumped when the links derived from repo_data change shape, so the web app
# can tell a loaded repo needs an update to get them (repo_store.check_updates).
# 2 (2026-11-09): commit REFERENCES/PART_OF links (extract/commit_links.py)
# and GitHub's own PR->issue links in closes_issues.
LINKS_VERSION = 2


def extract_repo_data(
    repo_url: str,
    repos_dir: Optional[Path] = None,
    since: Optional[datetime] = None,
    max_commits: Optional[int] = None,
    max_prs: Optional[int] = None,
    max_issues: Optional[int] = None,
) -> dict:
    """
    since/max_commits/max_prs/max_issues override the config.py globals when
    given (same optional-override pattern as repos_dir) — the web app lets
    each user pick their own extraction window/size instead of the fixed
    values CLI scripts use. `to` stays config.TO only; it's always None in
    practice and isn't exposed anywhere, so there was no reason to plumb it.
    """
    extracted_at = datetime.now(timezone.utc)
    since = since if since is not None else config.SINCE
    max_commits = max_commits if max_commits is not None else config.MAX_COMMITS
    max_prs = max_prs if max_prs is not None else config.MAX_PRS
    max_issues = max_issues if max_issues is not None else config.MAX_ISSUES

    local_path = sync_repo(repo_url, repos_dir) if repos_dir is not None else sync_repo(repo_url)
    owner, repo = parse_owner_repo(repo_url)

    print(f"\n⛏️  Mining commits (PyDriller) for {owner}/{repo}...")
    commits = list(extract_commits(local_path, since=since, to=config.TO, max_count=max_commits))
    print(f"   ✅ {len(commits)} commits")

    print(f"\n🔗 Resolving git email -> GitHub login map...")
    identity_map = build_email_login_map(
        owner, repo, config.GITHUB_TOKEN, since=since, to=config.TO, max_count=max_commits
    )
    print(f"   ✅ {len(identity_map)} emails resolved")

    print(f"\n🔀 Fetching pull requests (GraphQL)...")
    pull_requests = list(
        extract_pull_requests(owner, repo, config.GITHUB_TOKEN, since=since, max_count=max_prs)
    )
    print(f"   ✅ {len(pull_requests)} pull requests")

    print(f"\n🐛 Fetching issues (GraphQL)...")
    issues = list(extract_issues(owner, repo, config.GITHUB_TOKEN, since=since, max_count=max_issues))
    print(f"   ✅ {len(issues)} issues")

    print(f"\n👥 Building contributor profiles...")
    contributors = build_contributor_profiles(commits, pull_requests, issues, identity_map)
    print(f"   ✅ {len(contributors)} contributors")

    print(f"\n📦 Fetching repository metadata...")
    repository = extract_repository_metadata(owner, repo, config.GITHUB_TOKEN)
    print(f"   ✅ {repository['name']}")

    print(f"\n🏷️  Reading local tags...")
    tags = extract_tags(local_path)
    print(f"   ✅ {len(tags)} tags")

    print(f"\n🐞 Deriving bug-fix/bug-introducing links (simplified SZZ)...")
    bug_links = extract_bug_links(local_path, commits, {i["number"] for i in issues})
    print(f"   ✅ {len(bug_links)} links")

    return {
        "owner": owner,
        "repo": repo,
        "commits": commits,
        "pull_requests": pull_requests,
        "issues": issues,
        "contributors": contributors,
        "identity_map": identity_map,
        "repository": repository,
        "tags": tags,
        "bug_links": bug_links,
        "links_version": LINKS_VERSION,
        # Watermark for update_repo_data(): taken before any fetch, so nothing
        # updated mid-extraction can fall between this pass and the next one.
        "extracted_at": extracted_at,
    }


def update_repo_data(
    repo_url: str,
    previous: dict,
    repos_dir: Optional[Path] = None,
    max_commits: Optional[int] = None,
    max_prs: Optional[int] = None,
    max_issues: Optional[int] = None,
) -> dict:
    """
    Incremental counterpart of extract_repo_data(): fetches only commits newer
    than `previous`'s newest commit and PRs/issues updated since its
    extraction, then merges them into `previous` — new commits are added, an
    updated PR/issue (new comment, merged, closed) replaces its old version.
    The max_* caps bound the *delta*, so the corpus grows with each update
    instead of sliding the window. Everything derived from the whole corpus
    (contributor profiles, tags, bug links, repo metadata) is recomputed from
    the merged lists; bug links need the full local history, hence the clone.

    Known gap: a commit whose committer date is older than the newest loaded
    commit (e.g. a long-lived branch merged without rebasing) is missed —
    PyDriller's `since` filters by date, not by reachability.
    """
    extracted_at = datetime.now(timezone.utc)
    max_commits = max_commits if max_commits is not None else config.MAX_COMMITS
    max_prs = max_prs if max_prs is not None else config.MAX_PRS
    max_issues = max_issues if max_issues is not None else config.MAX_ISSUES

    local_path = sync_repo(repo_url, repos_dir) if repos_dir is not None else sync_repo(repo_url)
    owner, repo = parse_owner_repo(repo_url)
    old_commits = previous["commits"]
    commits_since = max((c["date"] for c in old_commits), default=None)
    items_since = previous["extracted_at"]

    print(f"\n⛏️  Mining new commits since {commits_since} for {owner}/{repo}...")
    known = {c["hash"] for c in old_commits}
    new_commits = [
        c for c in extract_commits(local_path, since=commits_since, to=config.TO, max_count=max_commits)
        if c["hash"] not in known
    ]
    commits = new_commits + old_commits  # both newest-first
    print(f"   ✅ {len(new_commits)} new commits ({len(commits)} total)")

    print(f"\n🔗 Resolving new git emails -> GitHub logins...")
    identity_map = {
        **previous["identity_map"],
        **build_email_login_map(owner, repo, config.GITHUB_TOKEN, since=commits_since, to=config.TO,
                                max_count=max_commits),
    }

    print(f"\n🔀 Fetching pull requests updated since {items_since} (GraphQL)...")
    pr_delta = list(extract_pull_requests(owner, repo, config.GITHUB_TOKEN, since=items_since, max_count=max_prs))
    pull_requests = _merge_by_number(pr_delta, previous["pull_requests"])
    print(f"   ✅ {len(pr_delta)} new/updated ({len(pull_requests)} total)")
    if previous.get("links_version") != LINKS_VERSION:
        # Loaded before closes_issues included GitHub's own links: fetch them for the whole corpus.
        oldest = min((pr["updated_at"] for pr in pull_requests if pr.get("updated_at")), default=None)
        since = datetime.fromisoformat(oldest.replace("Z", "+00:00")) if oldest else None
        linked = fetch_closing_issue_refs(owner, repo, config.GITHUB_TOKEN, since=since)
        pull_requests = [
            {**pr, "closes_issues": sorted(set(pr["closes_issues"]) | set(linked.get(pr["number"], [])))}
            for pr in pull_requests
        ]

    print(f"\n🐛 Fetching issues updated since {items_since} (GraphQL)...")
    issue_delta = list(extract_issues(owner, repo, config.GITHUB_TOKEN, since=items_since, max_count=max_issues))
    issues = _merge_by_number(issue_delta, previous["issues"])
    print(f"   ✅ {len(issue_delta)} new/updated ({len(issues)} total)")

    contributors = build_contributor_profiles(commits, pull_requests, issues, identity_map)
    repository = extract_repository_metadata(owner, repo, config.GITHUB_TOKEN)
    tags = extract_tags(local_path)
    print(f"\n🐞 Re-deriving bug-fix/bug-introducing links over {len(commits)} commits...")
    bug_links = extract_bug_links(local_path, commits, {i["number"] for i in issues})

    return {
        "owner": owner,
        "repo": repo,
        "commits": commits,
        "pull_requests": pull_requests,
        "issues": issues,
        "contributors": contributors,
        "identity_map": identity_map,
        "repository": repository,
        "tags": tags,
        "bug_links": bug_links,
        "links_version": LINKS_VERSION,
        "extracted_at": extracted_at,
        "new_counts": {"commits": len(new_commits), "pull_requests": len(pr_delta), "issues": len(issue_delta)},
    }


def _merge_by_number(delta: list[dict], old: list[dict]) -> list[dict]:
    """Newer versions win; kept newest-updated first, like a fresh fetch."""
    merged = {item["number"]: item for item in old}
    merged.update({item["number"]: item for item in delta})
    return sorted(merged.values(), key=lambda item: item.get("updated_at") or "", reverse=True)
