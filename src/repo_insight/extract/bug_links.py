"""
Derives Commit-[:FIXED]->Issue and Commit-[:INTRODUCED]->Issue links
heuristically from the local git history — a simplified SZZ (Sliwerski et
al. 2005) with a refactoring filter in the spirit of RA-SZZ (Neto et al.
2018). Not R-SZZ: R-SZZ (Davies et al. 2014, the variant Abedu et al. use) is
"Recent" — it keeps only the most recent blamed commit; this keeps every
blamed candidate, like the original SZZ (recall over precision). Zero extra GitHub API calls: "Fixed" comes from
parsing commit messages (same closing-keyword convention already used for
PR bodies in extract/pull_requests.py), "Introduced" comes from `git blame`
against the local clone repo_sync.py already produced.

**This is an approximation, not a real RA-SZZ/RefactoringMiner implementation**
— the same bounded-cost-over-exactness tradeoff already accepted for identity
resolution in extract/identity.py. Two known gaps, worth keeping in mind when
reading FIXED/INTRODUCED edges in the graph:
- "Introduced" candidates come only from blaming the exact lines a fixing
  commit removed/changed. A bug caused by a *missing* line (nothing to
  blame) is invisible to this heuristic.
- The refactoring-aware filter below is a commit-message keyword regex, not
  a real refactoring-operation detector (no RefactoringMiner integration) —
  it catches messages like "refactor: ..." but not undocumented refactors.
"""
import re
from pathlib import Path
from typing import Optional

import git

import config

# Same closing-keyword convention as extract/pull_requests.py's _CLOSES_RE,
# applied to commit messages instead of PR bodies — many commits reference an
# issue directly without going through a PR body at all.
_FIXES_RE = re.compile(
    r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s*:?\s*#(\d+)",
    re.IGNORECASE,
)

# RA-SZZ's refactoring-aware filter, approximated as a message-keyword check
# (see module docstring) rather than a real refactoring-operation detector.
_REFACTOR_RE = re.compile(r"\b(refactor(?:ing)?|rename[sd]?|reformat(?:ted)?|formatting|whitespace|typo|lint)\b", re.IGNORECASE)


def _find_fixed_issues(commits: list[dict], issue_numbers: set[int]) -> list[dict]:
    links = []
    for c in commits:
        for issue_number in sorted({int(n) for n in _FIXES_RE.findall(c["msg"] or "")}):
            if issue_number in issue_numbers:
                links.append({"commit_hash": c["hash"], "issue_number": issue_number, "link_type": "fixed"})
    return links


def _blame_line(repo: git.Repo, revision: str, file_path: str, line: int) -> Optional[str]:
    """Full commit hash that last touched `line` of `file_path` as of
    `revision` (the fixing commit's parent — i.e. the buggy state), or None
    if blame can't resolve it (renamed/deleted/binary file, line moved past
    the file's current length, or the revision predates the repo's history)."""
    try:
        output = repo.git.blame("--porcelain", "-L", f"{line},{line}", revision, "--", file_path)
    except git.GitCommandError:
        return None
    first_line = output.splitlines()[0] if output else ""
    parts = first_line.split()
    return parts[0] if parts else None


def _commit_message(repo: git.Repo, commit_hash: str) -> str:
    try:
        return repo.commit(commit_hash).message
    except (ValueError, git.BadName):
        return ""


def _find_introduced_commits(
    repo: git.Repo, fixing_links: list[dict], commits_by_hash: dict[str, dict],
) -> list[dict]:
    links = []
    fixing_by_hash: dict[str, list[int]] = {}
    for link in fixing_links:
        fixing_by_hash.setdefault(link["commit_hash"], []).append(link["issue_number"])

    for commit_hash, issue_numbers in fixing_by_hash.items():
        commit = commits_by_hash.get(commit_hash)
        if commit is None or not commit.get("parents"):
            continue
        parent_hash = commit["parents"][0]

        blamed_hashes: set[str] = set()
        lines_checked = 0
        for mod in commit["modifications"]:
            if lines_checked >= config.MAX_BLAME_LINES_PER_COMMIT:
                break
            if not mod["old_path"]:
                continue
            for line_num in mod.get("deleted_line_numbers") or []:
                if lines_checked >= config.MAX_BLAME_LINES_PER_COMMIT:
                    break
                lines_checked += 1
                introducing_hash = _blame_line(repo, parent_hash, mod["old_path"], line_num)
                if introducing_hash and introducing_hash != commit_hash:
                    blamed_hashes.add(introducing_hash)

        for introducing_hash in blamed_hashes:
            if _REFACTOR_RE.search(_commit_message(repo, introducing_hash)):
                continue  # R- filter: skip refactor/rename/format-only commits
            for issue_number in issue_numbers:
                links.append({
                    "commit_hash": introducing_hash,
                    "issue_number": issue_number,
                    "link_type": "introduced",
                })

    return links


def extract_bug_links(local_path: Path, commits: list[dict], issue_numbers: set[int]) -> list[dict]:
    """
    Returns a list of {"commit_hash", "issue_number", "link_type"} dicts,
    link_type one of "fixed" | "introduced". Both endpoints may reference
    commits/issues outside the ingested window — graph_model.load_bug_links()
    already guards against dangling edges, same convention as CLOSES/
    TAGS_COMMIT, so no filtering is needed here.
    """
    fixing_links = _find_fixed_issues(commits, issue_numbers)
    if not fixing_links:
        return []

    repo = git.Repo(local_path)
    commits_by_hash = {c["hash"]: c for c in commits}
    introduced_links = _find_introduced_commits(repo, fixing_links, commits_by_hash)

    return fixing_links + introduced_links
