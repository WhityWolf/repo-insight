"""Repo slug naming, kept free of heavy imports so app/users.py's CLI can use it."""
import re

from repo_sync import parse_owner_repo


def slug_for(repo_url: str) -> str:
    """'https://github.com/ES2-UFPI/Ouvi.AI' (or 'ES2-UFPI/Ouvi.AI') -> 'es2_ufpi__ouvi_ai'."""
    if "github.com" not in repo_url:
        repo_url = f"https://github.com/{repo_url.strip().strip('/')}"
    owner, repo = parse_owner_repo(repo_url)
    clean = lambda part: re.sub(r"[^a-z0-9]+", "_", part.lower()).strip("_")
    # "__" only ever separates owner from repo, so "a-b/c" and "a/b-c" can't collide.
    return f"{clean(owner)}__{clean(repo)}"[:50]  # "repo_<slug>" must fit Postgres' 63-char limit
