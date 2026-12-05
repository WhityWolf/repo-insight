import re
from datetime import datetime, timezone
from pathlib import Path

import git  # GitPython

from config import REPOS_DIR


def sync_repo(repo_url: str, repos_dir: Path = REPOS_DIR) -> Path:
    """
    Clone the repo if not present locally, or pull latest changes if it is.
    Returns the local path to the repo.

    repo_url format: any valid git URL, e.g.:
      "https://github.com/owner/repo"
      "git@github.com:owner/repo.git"
      "/absolute/path/to/local/repo"   ← also works for purely local repos

    repos_dir defaults to the global config.REPOS_DIR (CLI scripts' behavior,
    unchanged) but can be overridden — the web app passes a per-session
    directory so concurrent sessions ingesting different repos don't collide.
    """
    cleaned_url = repo_url.rstrip("/")
    if cleaned_url.endswith(".git"):
        cleaned_url = cleaned_url[: -len(".git")]
    repo_name = cleaned_url.split("/")[-1]
    repos_dir = Path(repos_dir)
    repos_dir.mkdir(parents=True, exist_ok=True)
    local_path = repos_dir / repo_name

    if local_path.exists():
        print(f"🔄 Updating existing repo: {repo_name}")
        try:
            repo = git.Repo(local_path)
            repo.remotes.origin.pull()
            print(f"   ✅ Pulled latest changes")
        except git.GitCommandError as e:
            print(f"   ⚠️  Pull failed ({e}), using cached version")
    else:
        print(f"📥 Cloning: {repo_url}")
        git.Repo.clone_from(repo_url, local_path)
        print(f"   ✅ Cloned to {local_path}")

    return local_path


def extract_tags(local_path: Path) -> list[dict]:
    """
    Local git tags (annotated or lightweight) via GitPython — no GitHub API
    call, no rate limit. `.commit` dereferences annotated tags automatically,
    so `commit_hash` always points at the tagged commit either way.
    """
    repo = git.Repo(local_path)
    tags = []
    for t in repo.tags:
        try:
            commit_hash = t.commit.hexsha
        except (ValueError, git.BadName):
            continue  # tag object exists but points at nothing resolvable (corrupt/dangling ref)

        annotated = t.tag is not None
        epoch = t.tag.tagged_date if annotated else t.commit.committed_date
        tags.append({
            "name": t.name,
            "commit_hash": commit_hash,
            "message": (t.tag.message if annotated else "") or "",
            # ISO 8601, matching the format of every other date field in the
            # graph (Commit.date, Issue/PR created_at...) — GitPython gives
            # tagged_date/committed_date as a raw Unix epoch int otherwise,
            # which is inconsistent and harder for the LLM to reason about
            # when generating Cypher date comparisons.
            "date": datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat(),
        })
    return tags


def parse_owner_repo(repo_url: str) -> tuple[str, str]:
    """
    Extract (owner, repo) from a GitHub URL, e.g.:
      "https://github.com/tiangolo/fastapi" -> ("tiangolo", "fastapi")
      "git@github.com:tiangolo/fastapi.git" -> ("tiangolo", "fastapi")
    """
    cleaned = repo_url.rstrip("/")
    if cleaned.endswith(".git"):
        cleaned = cleaned[: -len(".git")]

    match = re.search(r"github\.com[/:]([^/]+)/([^/]+)$", cleaned)
    if not match:
        raise ValueError(f"Could not parse owner/repo from URL: {repo_url}")

    return match.group(1), match.group(2)
