import itertools
from datetime import datetime
from typing import Iterator, Optional

from pydriller import Repository


def extract_commits(
    local_path: str,
    since: Optional[datetime] = None,
    to: Optional[datetime] = None,
    max_count: Optional[int] = None,
) -> Iterator[dict]:
    """
    Traverse the local git history with PyDriller and yield one dict per commit.
    Pure local git mining — no GitHub API calls, no rate limiting.

    order="reverse" is required to actually get newest-first: PyDriller's own
    default (order=None) returns commits oldest-to-newest ("PyDriller returns
    the commits from the oldest to the newest" — see its Repository docstring).
    Without this, `max_count` on a very active repo would silently keep the
    OLDEST commits within the `since` window instead of the newest ones.
    """
    commits_iter = Repository(str(local_path), since=since, to=to, order="reverse").traverse_commits()
    if max_count is not None:
        commits_iter = itertools.islice(commits_iter, max_count)
    for commit in commits_iter:
        yield {
            "hash": commit.hash,
            "author_name": commit.author.name,
            "author_email": commit.author.email,
            "committer_name": commit.committer.name,
            "committer_email": commit.committer.email,
            "date": commit.committer_date,
            "msg": commit.msg,
            "merge": commit.merge,
            "parents": commit.parents,
            "insertions": commit.insertions,
            "deletions": commit.deletions,
            "modifications": [
                {
                    # Full repo-relative path (new_path, or old_path for deletions) — not
                    # m.filename, which is just the basename and collapses e.g. every
                    # __init__.py / translated docs/*/index.md into one File node.
                    "path": m.new_path or m.old_path,
                    # Path in the parent revision (differs on renames) — what
                    # extract/bug_links.py must blame against.
                    "old_path": m.old_path,
                    "change_type": str(m.change_type),
                    "added_lines": m.added_lines,
                    "deleted_lines": m.deleted_lines,
                    "diff": m.diff,
                    # Line numbers in the PARENT version of the file that this
                    # commit removed/changed — added specifically for
                    # extract/bug_links.py's SZZ-style blame target selection
                    # (which parent-revision line(s) to blame to find a
                    # bug-introducing commit); the vector pipeline ignores it.
                    "deleted_line_numbers": [n for n, _ in m.diff_parsed.get("deleted", [])],
                }
                for m in commit.modified_files
            ],
        }
