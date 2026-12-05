"""
Text-to-SQL baseline: builds a relational schema in Postgres from the same
raw extraction dicts repo_data.py produces, mirroring the same 11-entity
model graph_model.py builds as a property graph (plus the bug_links junction
from extract/bug_links.py) — see research.md's rationale for keeping the two
structural approaches comparable, isolating the specific value of graph
modeling (multi-hop traversal, relationship expressivity) from the more
general value of "structuring the data at all" that SQL already captures.

Many-to-one relationships that were separate edge tables in the graph
(AUTHORED_PR, AUTHORED_ISSUE, MERGED_BY, WROTE_COMMENT_*, WROTE_REVIEW) are
plain foreign-key columns here instead — SQL's natural representation for
"exactly one author" — and only genuine many-to-many relationships
(labels, CLOSES, FIXED/INTRODUCED) or self-referencing chains
(commit parents) get their own junction table.

**Batching**: every loader below collects rows into Python lists first and
writes them via a multi-row `INSERT INTO t (...) VALUES (...), (...), ...`
per chunk (`_bulk_insert`), instead of one `cur.execute()` per row. The first
version of this pipeline did one INSERT per row and measured ~203s to load
100 commits/100 PRs/50 issues against a real Supabase instance — the same
per-statement-round-trip bottleneck `graph_model.py` had against Neo4j Aura,
fixed the same way. `_BATCH_SIZE` chunks large tables so one INSERT/
transaction doesn't grow unbounded (also keeps well under Postgres's 65535
query-parameter limit: 500 rows × <=14 columns is nowhere close).
"""
import psycopg

from extract.commit_links import commit_links

_BATCH_SIZE = 500

# Creation order matters (foreign keys reference earlier tables). DROP order
# doesn't (CASCADE), but this same list is reused for that too.
TABLE_NAMES = [
    "projects", "contributors", "files", "commits", "commit_files", "commit_parents",
    "labels", "issues", "issue_labels", "issue_comments",
    "pull_requests", "pr_labels", "pr_comments", "pr_reviews", "pr_closes_issues",
    "tags", "commit_issue_links", "commit_pull_requests",
]

TABLE_DDL = {
    "projects": """
        CREATE TABLE projects (
            id TEXT PRIMARY KEY, repo TEXT, name TEXT, description TEXT, language TEXT,
            created_at TEXT, url TEXT, stars BIGINT, forks BIGINT
        )""",
    "contributors": """
        CREATE TABLE contributors (
            id TEXT PRIMARY KEY, repo TEXT, name TEXT, github_login TEXT, email TEXT,
            commit_count BIGINT, insertions BIGINT, deletions BIGINT,
            prs_opened BIGINT, prs_merged BIGINT, issues_opened BIGINT
        )""",
    "files": """
        CREATE TABLE files (
            id TEXT PRIMARY KEY, repo TEXT, path TEXT
        )""",
    "commits": """
        CREATE TABLE commits (
            id TEXT PRIMARY KEY, repo TEXT, hash TEXT, short_hash TEXT,
            author_contributor_id TEXT REFERENCES contributors(id),
            committer_contributor_id TEXT REFERENCES contributors(id),
            author_name TEXT, committer_name TEXT, date TEXT, msg TEXT,
            insertions BIGINT, deletions BIGINT, url TEXT,
            project_id TEXT REFERENCES projects(id)
        )""",
    "commit_files": """
        CREATE TABLE commit_files (
            commit_id TEXT REFERENCES commits(id), file_id TEXT REFERENCES files(id),
            PRIMARY KEY (commit_id, file_id)
        )""",
    "commit_parents": """
        CREATE TABLE commit_parents (
            commit_id TEXT REFERENCES commits(id), parent_id TEXT REFERENCES commits(id),
            PRIMARY KEY (commit_id, parent_id)
        )""",
    "labels": """
        CREATE TABLE labels (
            id TEXT PRIMARY KEY, repo TEXT, name TEXT
        )""",
    "issues": """
        CREATE TABLE issues (
            id TEXT PRIMARY KEY, repo TEXT, number BIGINT, title TEXT, state TEXT,
            author_contributor_id TEXT REFERENCES contributors(id),
            url TEXT, project_id TEXT REFERENCES projects(id),
            created_at TEXT, updated_at TEXT, closed_at TEXT
        )""",
    "issue_labels": """
        CREATE TABLE issue_labels (
            issue_id TEXT REFERENCES issues(id), label_id TEXT REFERENCES labels(id),
            PRIMARY KEY (issue_id, label_id)
        )""",
    "issue_comments": """
        CREATE TABLE issue_comments (
            id TEXT PRIMARY KEY, repo TEXT, issue_id TEXT REFERENCES issues(id),
            author_contributor_id TEXT REFERENCES contributors(id),
            body TEXT, created_at TEXT, url TEXT
        )""",
    "pull_requests": """
        CREATE TABLE pull_requests (
            id TEXT PRIMARY KEY, repo TEXT, number BIGINT, title TEXT, state TEXT,
            author_contributor_id TEXT REFERENCES contributors(id),
            merged_by_contributor_id TEXT REFERENCES contributors(id),
            merged BOOLEAN, url TEXT, project_id TEXT REFERENCES projects(id),
            created_at TEXT, updated_at TEXT, closed_at TEXT, merged_at TEXT
        )""",
    "pr_labels": """
        CREATE TABLE pr_labels (
            pr_id TEXT REFERENCES pull_requests(id), label_id TEXT REFERENCES labels(id),
            PRIMARY KEY (pr_id, label_id)
        )""",
    "pr_comments": """
        CREATE TABLE pr_comments (
            id TEXT PRIMARY KEY, repo TEXT, pr_id TEXT REFERENCES pull_requests(id),
            author_contributor_id TEXT REFERENCES contributors(id),
            body TEXT, created_at TEXT, url TEXT
        )""",
    "pr_reviews": """
        CREATE TABLE pr_reviews (
            id TEXT PRIMARY KEY, repo TEXT, pr_id TEXT REFERENCES pull_requests(id),
            author_contributor_id TEXT REFERENCES contributors(id),
            state TEXT, submitted_at TEXT, body TEXT
        )""",
    "pr_closes_issues": """
        CREATE TABLE pr_closes_issues (
            pr_id TEXT REFERENCES pull_requests(id), issue_id TEXT REFERENCES issues(id),
            PRIMARY KEY (pr_id, issue_id)
        )""",
    "tags": """
        CREATE TABLE tags (
            id TEXT PRIMARY KEY, repo TEXT, name TEXT, message TEXT, date TEXT,
            commit_id TEXT REFERENCES commits(id)
        )""",
    "commit_issue_links": """
        CREATE TABLE commit_issue_links (
            commit_id TEXT REFERENCES commits(id), issue_id TEXT REFERENCES issues(id),
            link_type TEXT,
            PRIMARY KEY (commit_id, issue_id, link_type)
        )""",
    "commit_pull_requests": """
        CREATE TABLE commit_pull_requests (
            commit_id TEXT REFERENCES commits(id), pr_id TEXT REFERENCES pull_requests(id),
            PRIMARY KEY (commit_id, pr_id)
        )""",
}


def use_schema(conn: psycopg.Connection, schema: str) -> None:
    """Points every unqualified table name on this connection at `schema`
    (and only it), refusing to continue if Postgres didn't switch — the
    callers then DROP/CREATE unqualified tables, so silently staying on
    `public` would hit the CLI's corpus."""
    with conn.cursor() as cur:
        cur.execute(f'SET search_path TO "{schema}"')
        cur.execute("SELECT current_schema()")
        current = cur.fetchone()[0]
    if current != schema:
        raise RuntimeError(f"search_path did not switch to schema {schema!r} (got {current!r})")


def create_schema(cur: psycopg.Cursor) -> None:
    for name in TABLE_NAMES:
        cur.execute(TABLE_DDL[name])


def _bulk_insert(cur: psycopg.Cursor, table: str, columns: list[str], rows: list[dict], conflict_clause: str) -> None:
    """Single-round-trip-per-chunk bulk insert via a multi-row VALUES clause.
    table/columns/conflict_clause always come from this module's own static
    schema, never from extracted repo content, so building the query text
    with an f-string carries no injection risk — only the row values
    themselves (untrusted repo content) are parameterized."""
    if not rows:
        return
    col_list = ", ".join(columns)
    row_placeholder = "(" + ", ".join(["%s"] * len(columns)) + ")"
    for i in range(0, len(rows), _BATCH_SIZE):
        chunk = rows[i : i + _BATCH_SIZE]
        values_sql = ", ".join([row_placeholder] * len(chunk))
        params = [row[col] for row in chunk for col in columns]
        cur.execute(f"INSERT INTO {table} ({col_list}) VALUES {values_sql} {conflict_clause}", params)


def _ensure_contributor_placeholders(cur: psycopg.Cursor, repo: str, logins: set[str]) -> None:
    """Mirrors graph_model._merge_contributor_placeholders: PR/issue commenters,
    reviewers and mergers who never open a PR/issue or commit themselves are
    absent from build_contributor_profiles(), but issues/pull_requests/*
    columns below need a valid contributors.id to satisfy their FK. ON
    CONFLICT DO NOTHING means this never overwrites a fuller profile
    load_contributors() already loaded, whichever order the two run in."""
    if not logins:
        return
    rows = [{"id": f"{repo}:{login}", "repo": repo, "github_login": login} for login in logins]
    _bulk_insert(cur, "contributors", ["id", "repo", "github_login"], rows, "ON CONFLICT (id) DO NOTHING")


def _merge_labels(cur: psycopg.Cursor, repo: str, names: set[str]) -> None:
    if not names:
        return
    rows = [{"id": f"{repo}:Label:{name}", "repo": repo, "name": name} for name in names]
    _bulk_insert(cur, "labels", ["id", "repo", "name"], rows, "ON CONFLICT (id) DO NOTHING")


def _commit_contributor_key(identity_map: dict, email: str, name: str) -> str:
    """Same identity-key priority as graph_model._commit_contributor_key."""
    login = identity_map.get((email or "").lower())
    return login or (email or "").lower() or name


def load_contributors(cur: psycopg.Cursor, repo: str, contributors: list[dict]) -> None:
    rows = [
        {
            "id": f"{repo}:{c['id']}", "repo": repo, "name": c["name"] or "",
            "github_login": c["github_login"] or "", "email": c["email"] or "",
            "commit_count": c["commit_count"], "insertions": c["insertions"], "deletions": c["deletions"],
            "prs_opened": c["prs_opened"], "prs_merged": c["prs_merged"], "issues_opened": c["issues_opened"],
        }
        for c in contributors
    ]
    _bulk_insert(
        cur, "contributors",
        ["id", "repo", "name", "github_login", "email", "commit_count", "insertions", "deletions",
         "prs_opened", "prs_merged", "issues_opened"],
        rows, "ON CONFLICT (id) DO NOTHING",
    )


def load_project(cur: psycopg.Cursor, repo: str, repository: dict) -> None:
    cur.execute(
        """INSERT INTO projects (id, repo, name, description, language, created_at, url, stars, forks)
           VALUES (%(id)s, %(repo)s, %(name)s, %(description)s, %(language)s, %(created_at)s,
                   %(url)s, %(stars)s, %(forks)s)
           ON CONFLICT (id) DO NOTHING""",
        {
            "id": repo, "repo": repo, "name": repository["name"] or "",
            "description": repository["description"] or "", "language": repository["language"] or "",
            "created_at": str(repository["created_at"] or ""), "url": repository["url"] or "",
            "stars": repository["stars"], "forks": repository["forks"],
        },
    )


def load_commits(cur: psycopg.Cursor, repo: str, commits: list[dict], identity_map: dict) -> None:
    if not commits:
        return
    commit_hashes = {c["hash"] for c in commits}

    commit_rows = []
    placeholder_logins: set[str] = set()
    file_rows_by_id: dict[str, dict] = {}
    commit_file_rows = []
    commit_parent_rows = []

    for c in commits:
        commit_id = f"{repo}:{c['hash']}"
        author_key = _commit_contributor_key(identity_map, c["author_email"], c["author_name"])
        placeholder_logins.add(author_key)

        committer_key = _commit_contributor_key(identity_map, c["committer_email"], c["committer_name"])
        committer_id = None
        if committer_key != author_key:
            placeholder_logins.add(committer_key)
            committer_id = f"{repo}:{committer_key}"

        commit_rows.append({
            "id": commit_id, "repo": repo, "hash": c["hash"], "short_hash": c["hash"][:8],
            "author_contributor_id": f"{repo}:{author_key}", "committer_contributor_id": committer_id,
            "author_name": c["author_name"] or "", "committer_name": c["committer_name"] or "",
            "date": str(c["date"]), "msg": c["msg"] or "",
            "insertions": c["insertions"], "deletions": c["deletions"],
            "url": f"https://github.com/{repo}/commit/{c['hash']}", "project_id": repo,
        })

        for mod in c["modifications"]:
            if not mod["path"]:
                continue
            file_id = f"{repo}:{mod['path']}"
            file_rows_by_id[file_id] = {"id": file_id, "repo": repo, "path": mod["path"]}
            commit_file_rows.append({"commit_id": commit_id, "file_id": file_id})

        for parent_hash in c.get("parents") or []:
            if parent_hash not in commit_hashes:
                continue  # parent falls outside the ingested window — don't create a dangling FK
            commit_parent_rows.append({"commit_id": commit_id, "parent_id": f"{repo}:{parent_hash}"})

    # Placeholders and commits must land before commit_files/commit_parents —
    # Postgres enforces FKs immediately (unlike Cypher's MATCH, which just
    # silently skips a missing node), so ordering here is a correctness
    # requirement, not just style.
    _ensure_contributor_placeholders(cur, repo, placeholder_logins)

    _bulk_insert(
        cur, "commits",
        ["id", "repo", "hash", "short_hash", "author_contributor_id", "committer_contributor_id",
         "author_name", "committer_name", "date", "msg", "insertions", "deletions", "url", "project_id"],
        commit_rows, "ON CONFLICT (id) DO NOTHING",
    )

    _bulk_insert(cur, "files", ["id", "repo", "path"], list(file_rows_by_id.values()), "ON CONFLICT (id) DO NOTHING")
    _bulk_insert(cur, "commit_files", ["commit_id", "file_id"], commit_file_rows, "ON CONFLICT DO NOTHING")
    _bulk_insert(cur, "commit_parents", ["commit_id", "parent_id"], commit_parent_rows, "ON CONFLICT DO NOTHING")


def load_issues(cur: psycopg.Cursor, repo: str, issues: list[dict]) -> None:
    if not issues:
        return

    issue_rows = []
    placeholder_logins: set[str] = set()
    label_names: set[str] = set()
    issue_label_rows = []
    comment_rows = []

    for issue in issues:
        issue_id = f"{repo}:Issue#{issue['number']}"
        author_id = None
        if issue["user_login"]:
            placeholder_logins.add(issue["user_login"])
            author_id = f"{repo}:{issue['user_login']}"

        issue_rows.append({
            "id": issue_id, "repo": repo, "number": issue["number"], "title": issue["title"] or "",
            "state": issue["state"] or "", "author_contributor_id": author_id, "url": issue["url"] or "",
            "project_id": repo, "created_at": issue.get("created_at") or "",
            "updated_at": issue.get("updated_at") or "", "closed_at": issue.get("closed_at") or "",
        })

        for label_name in issue.get("labels") or []:
            label_names.add(label_name)
            issue_label_rows.append({"issue_id": issue_id, "label_id": f"{repo}:Label:{label_name}"})

        for comment in issue["comments"]:
            if comment.get("id") is None:
                continue
            comment_id = f"{repo}:IssueComment:{comment['id']}"
            comment_author_id = None
            if comment.get("author"):
                placeholder_logins.add(comment["author"])
                comment_author_id = f"{repo}:{comment['author']}"
            comment_rows.append({
                "id": comment_id, "repo": repo, "issue_id": issue_id, "author_contributor_id": comment_author_id,
                "body": comment.get("body") or "", "created_at": comment.get("created_at") or "",
                "url": comment.get("url") or "",
            })

    _ensure_contributor_placeholders(cur, repo, placeholder_logins)
    _merge_labels(cur, repo, label_names)

    _bulk_insert(
        cur, "issues",
        ["id", "repo", "number", "title", "state", "author_contributor_id", "url", "project_id",
         "created_at", "updated_at", "closed_at"],
        issue_rows, "ON CONFLICT (id) DO NOTHING",
    )
    _bulk_insert(cur, "issue_labels", ["issue_id", "label_id"], issue_label_rows, "ON CONFLICT DO NOTHING")
    _bulk_insert(
        cur, "issue_comments",
        ["id", "repo", "issue_id", "author_contributor_id", "body", "created_at", "url"],
        comment_rows, "ON CONFLICT (id) DO NOTHING",
    )


def load_pull_requests(cur: psycopg.Cursor, repo: str, pull_requests: list[dict], issue_numbers: set) -> None:
    if not pull_requests:
        return

    pr_rows = []
    placeholder_logins: set[str] = set()
    label_names: set[str] = set()
    pr_label_rows = []
    comment_rows = []
    review_rows = []
    closes_rows = []

    for pr in pull_requests:
        pr_id = f"{repo}:PR#{pr['number']}"
        author_id = None
        if pr["user_login"]:
            placeholder_logins.add(pr["user_login"])
            author_id = f"{repo}:{pr['user_login']}"
        merger_id = None
        if pr["merged_by_login"]:
            placeholder_logins.add(pr["merged_by_login"])
            merger_id = f"{repo}:{pr['merged_by_login']}"

        pr_rows.append({
            "id": pr_id, "repo": repo, "number": pr["number"], "title": pr["title"] or "",
            "state": pr["state"] or "", "author_contributor_id": author_id,
            "merged_by_contributor_id": merger_id, "merged": bool(pr["merged_at"]),
            "url": pr["url"] or "", "project_id": repo,
            "created_at": pr.get("created_at") or "", "updated_at": pr.get("updated_at") or "",
            "closed_at": pr.get("closed_at") or "", "merged_at": pr.get("merged_at") or "",
        })

        for label_name in pr.get("labels") or []:
            label_names.add(label_name)
            pr_label_rows.append({"pr_id": pr_id, "label_id": f"{repo}:Label:{label_name}"})

        for comment in pr["comments"]:
            if comment.get("id") is None:
                continue
            comment_id = f"{repo}:PRComment:{comment['id']}"
            comment_author_id = None
            if comment.get("author"):
                placeholder_logins.add(comment["author"])
                comment_author_id = f"{repo}:{comment['author']}"
            comment_rows.append({
                "id": comment_id, "repo": repo, "pr_id": pr_id, "author_contributor_id": comment_author_id,
                "body": comment.get("body") or "", "created_at": comment.get("created_at") or "",
                "url": comment.get("url") or "",
            })

        for review in pr.get("reviews") or []:
            if review.get("id") is None:
                continue
            review_id = f"{repo}:Review:{review['id']}"
            review_author_id = None
            if review.get("author"):
                placeholder_logins.add(review["author"])
                review_author_id = f"{repo}:{review['author']}"
            review_rows.append({
                "id": review_id, "repo": repo, "pr_id": pr_id, "author_contributor_id": review_author_id,
                "state": review.get("state") or "", "submitted_at": review.get("submitted_at") or "",
                "body": review.get("body") or "",
            })

        for issue_number in pr.get("closes_issues") or []:
            if issue_number not in issue_numbers:
                continue  # referenced issue fell outside the ingested window
            closes_rows.append({"pr_id": pr_id, "issue_id": f"{repo}:Issue#{issue_number}"})

    _ensure_contributor_placeholders(cur, repo, placeholder_logins)
    _merge_labels(cur, repo, label_names)

    _bulk_insert(
        cur, "pull_requests",
        ["id", "repo", "number", "title", "state", "author_contributor_id", "merged_by_contributor_id",
         "merged", "url", "project_id", "created_at", "updated_at", "closed_at", "merged_at"],
        pr_rows, "ON CONFLICT (id) DO NOTHING",
    )
    _bulk_insert(cur, "pr_labels", ["pr_id", "label_id"], pr_label_rows, "ON CONFLICT DO NOTHING")
    _bulk_insert(
        cur, "pr_comments",
        ["id", "repo", "pr_id", "author_contributor_id", "body", "created_at", "url"],
        comment_rows, "ON CONFLICT (id) DO NOTHING",
    )
    _bulk_insert(
        cur, "pr_reviews",
        ["id", "repo", "pr_id", "author_contributor_id", "state", "submitted_at", "body"],
        review_rows, "ON CONFLICT (id) DO NOTHING",
    )
    _bulk_insert(cur, "pr_closes_issues", ["pr_id", "issue_id"], closes_rows, "ON CONFLICT DO NOTHING")


def load_tags(cur: psycopg.Cursor, repo: str, tags: list[dict], commit_hashes: set) -> None:
    if not tags:
        return
    rows = [
        {
            "id": f"{repo}:Tag:{t['name']}", "repo": repo, "name": t["name"], "message": t["message"],
            "date": t["date"],
            "commit_id": f"{repo}:{t['commit_hash']}" if t["commit_hash"] in commit_hashes else None,
        }
        for t in tags
    ]
    _bulk_insert(
        cur, "tags", ["id", "repo", "name", "message", "date", "commit_id"], rows, "ON CONFLICT (id) DO NOTHING",
    )


def load_bug_links(cur: psycopg.Cursor, repo: str, bug_links: list[dict], commit_hashes: set, issue_numbers: set) -> None:
    rows = [
        {
            "commit_id": f"{repo}:{link['commit_hash']}", "issue_id": f"{repo}:Issue#{link['issue_number']}",
            "link_type": link["link_type"],
        }
        for link in bug_links
        if link["commit_hash"] in commit_hashes and link["issue_number"] in issue_numbers
    ]
    _bulk_insert(cur, "commit_issue_links", ["commit_id", "issue_id", "link_type"], rows, "ON CONFLICT DO NOTHING")


def load_commit_links(cur: psycopg.Cursor, repo: str, commits: list[dict], pull_requests: list[dict], issues: list[dict]) -> None:
    """extract/commit_links.py's references go into commit_issue_links as
    link_type 'referenced' (next to bug_links' 'fixed'/'introduced'); the
    commit a PR was squashed/merged into goes into commit_pull_requests."""
    references, part_of = commit_links(
        commits, {i["number"] for i in issues}, {p["number"] for p in pull_requests}
    )
    _bulk_insert(cur, "commit_issue_links", ["commit_id", "issue_id", "link_type"], [
        {"commit_id": f"{repo}:{r['commit_hash']}", "issue_id": f"{repo}:Issue#{r['issue_number']}", "link_type": "referenced"}
        for r in references
    ], "ON CONFLICT DO NOTHING")
    _bulk_insert(cur, "commit_pull_requests", ["commit_id", "pr_id"], [
        {"commit_id": f"{repo}:{p['commit_hash']}", "pr_id": f"{repo}:PR#{p['pr_number']}"} for p in part_of
    ], "ON CONFLICT DO NOTHING")


def build_sql(
    cur: psycopg.Cursor,
    repo: str,
    commits: list[dict],
    pull_requests: list[dict],
    issues: list[dict],
    contributors: list[dict],
    identity_map: dict,
    repository: dict,
    tags: list[dict],
    bug_links: list[dict] | None = None,
) -> None:
    load_project(cur, repo, repository)
    load_contributors(cur, repo, contributors)
    load_commits(cur, repo, commits, identity_map)
    load_issues(cur, repo, issues)
    load_pull_requests(cur, repo, pull_requests, {i["number"] for i in issues})
    load_tags(cur, repo, tags, {c["hash"] for c in commits})
    if bug_links:
        load_bug_links(cur, repo, bug_links, {c["hash"] for c in commits}, {i["number"] for i in issues})
    load_commit_links(cur, repo, commits, pull_requests, issues)


def get_schema_text(cur: psycopg.Cursor) -> str:
    """Human-readable schema description for the text-to-SQL prompt in
    query_sql.py, via Postgres's own information_schema — no plugin needed
    (unlike the Neo4j side, standard SQL catalog introspection is always
    available), so this stays live instead of the hand-maintained Python
    schema graph_model.py needed for Neo4j."""
    lines = []
    for table in TABLE_NAMES:
        cur.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_name = %(t)s AND table_schema = current_schema() ORDER BY ordinal_position",
            {"t": table},
        )
        lines.append(f"{table}:")
        for column_name, data_type in cur.fetchall():
            lines.append(f"  - {column_name}: {data_type}")

    cur.execute(
        """SELECT tc.table_name, kcu.column_name, ccu.table_name AS foreign_table, ccu.column_name AS foreign_column
           FROM information_schema.table_constraints tc
           JOIN information_schema.key_column_usage kcu ON tc.constraint_name = kcu.constraint_name
           JOIN information_schema.constraint_column_usage ccu ON tc.constraint_name = ccu.constraint_name
           WHERE tc.constraint_type = 'FOREIGN KEY' AND tc.table_schema = current_schema()
           ORDER BY tc.table_name"""
    )
    lines.append("\nForeign keys:")
    for table_name, column_name, foreign_table, foreign_column in cur.fetchall():
        lines.append(f"  {table_name}.{column_name} -> {foreign_table}.{foreign_column}")

    return "\n".join(lines)
