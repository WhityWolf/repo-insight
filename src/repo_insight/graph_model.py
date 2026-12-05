"""
Builds the property graph (nodes + edges) from the same raw extraction dicts
used by the vector pipeline (extract/commits.py, extract/pull_requests.py,
extract/issues.py, extract/contributors.py, extract/repository.py,
extract/bug_links.py) and loads it into Neo4j (Aura).

Node/edge scope covers everything extract/*.py produces "for free" (already
fetched by the GraphQL PR/issue queries, or read locally via PyDriller/
GitPython) plus one cheap per-repo call (Project) and one local heuristic
(FIXED/INTRODUCED, from extract/bug_links.py's simplified SZZ) — see
CLAUDE.md's GraphRAG section for the full rationale and what was deliberately
left out as genuinely expensive (followers, per-item commit comments,
PR<->commit linking, issue/PR event timelines).

NODE_SCHEMA/REL_SCHEMA are plain Python data (not DDL strings) — the single
source of truth for both create_schema()'s Neo4j uniqueness constraints and
get_schema_text()'s prompt text. This replaced Kùzu's CREATE NODE/REL TABLE
DDL + live SHOW_TABLES()/TABLE_INFO() introspection: Neo4j is schema-optional
(no table DDL to run), and a live-introspection equivalent would need APOC,
which isn't guaranteed on Aura Free. A static, hand-maintained schema is also
exactly what Abedu et al. recommend for the Cypher-generation prompt: kept
small and explicit rather than the LLM inferring structure at query time.

**Batching**: every loader below collects rows into Python lists first and
writes them via `UNWIND $rows AS row ...` batch queries (`_run_batched`/
`_batch_edges`), instead of one `session.run()` per node/edge. Neo4j Aura is
a remote, unbatched-per-statement round trip was the documented bottleneck
(~130s to load just 15 commits/10 PRs/10 issues, measured) — batching cuts
the number of round trips per repo from several hundred/thousand down to
roughly one per node-type/edge-type table (~25-35 total), regardless of how
many commits/PRs/issues are in the window. `_BATCH_SIZE` further chunks any
single table's rows so one UNWIND call/transaction doesn't grow unbounded on
a very large repo.
"""
from neo4j import Session

from extract.commit_links import commit_links

NODE_SCHEMA: dict[str, dict[str, str]] = {
    "Contributor": {
        "id": "STRING", "repo": "STRING", "name": "STRING", "github_login": "STRING", "email": "STRING",
        "commit_count": "INT64", "insertions": "INT64", "deletions": "INT64",
        "prs_opened": "INT64", "prs_merged": "INT64", "issues_opened": "INT64",
    },
    "Commit": {
        "id": "STRING", "repo": "STRING", "hash": "STRING", "short_hash": "STRING", "author_name": "STRING",
        "committer_name": "STRING", "date": "STRING", "msg": "STRING", "insertions": "INT64",
        "deletions": "INT64", "url": "STRING",
    },
    "PullRequest": {
        "id": "STRING", "repo": "STRING", "number": "INT64", "title": "STRING", "state": "STRING",
        "author_login": "STRING", "merged": "BOOLEAN", "url": "STRING",
        "created_at": "STRING", "updated_at": "STRING", "closed_at": "STRING", "merged_at": "STRING",
    },
    "Issue": {
        "id": "STRING", "repo": "STRING", "number": "INT64", "title": "STRING", "state": "STRING",
        "author_login": "STRING", "url": "STRING",
        "created_at": "STRING", "updated_at": "STRING", "closed_at": "STRING",
    },
    "File": {
        "id": "STRING", "repo": "STRING", "path": "STRING",
    },
    "Project": {
        "id": "STRING", "repo": "STRING", "name": "STRING", "description": "STRING", "language": "STRING",
        "created_at": "STRING", "url": "STRING", "stars": "INT64", "forks": "INT64",
    },
    "IssueComment": {
        "id": "STRING", "repo": "STRING", "body": "STRING", "author_login": "STRING",
        "created_at": "STRING", "url": "STRING",
    },
    "PullRequestComment": {
        "id": "STRING", "repo": "STRING", "body": "STRING", "author_login": "STRING",
        "created_at": "STRING", "url": "STRING",
    },
    "PullRequestReview": {
        "id": "STRING", "repo": "STRING", "state": "STRING", "submitted_at": "STRING", "body": "STRING",
    },
    "Label": {
        "id": "STRING", "repo": "STRING", "name": "STRING",
    },
    "Tag": {
        "id": "STRING", "repo": "STRING", "name": "STRING", "message": "STRING", "date": "STRING",
    },
}

# Structural edges only (who/what/when) — the *content* (diffs, discussion text)
# stays the vector RAG's job, so the two systems complement rather than
# duplicate each other. Exception: IssueComment/PullRequestComment/
# PullRequestReview carry their own text (`body`) — that content was already
# being fetched anyway (see extract/issues.py, extract/pull_requests.py), it
# just wasn't modeled here before; keeping it lets the graph answer "what did
# @user say" questions the old author-only COMMENTED_ON_* edge couldn't.
REL_SCHEMA: list[tuple[str, str, str]] = [
    ("AUTHORED_COMMIT", "Contributor", "Commit"),
    ("AUTHORED_PR", "Contributor", "PullRequest"),
    ("AUTHORED_ISSUE", "Contributor", "Issue"),
    # Committer differs from author on rebases/cherry-picks/merges — only
    # created in that case, so the common case (committer == author) doesn't
    # get a redundant edge on top of AUTHORED_COMMIT.
    ("COMMITTED", "Contributor", "Commit"),
    ("WROTE_COMMENT_ISSUE", "Contributor", "IssueComment"),
    ("COMMENT_ON_ISSUE", "IssueComment", "Issue"),
    ("WROTE_COMMENT_PR", "Contributor", "PullRequestComment"),
    ("COMMENT_ON_PR", "PullRequestComment", "PullRequest"),
    ("WROTE_REVIEW", "Contributor", "PullRequestReview"),
    ("REVIEWS", "PullRequestReview", "PullRequest"),
    ("MERGED_BY", "PullRequest", "Contributor"),
    ("MODIFIES", "Commit", "File"),
    ("PARENT_OF", "Commit", "Commit"),
    ("CLOSES", "PullRequest", "Issue"),
    ("HAS_LABEL_ISSUE", "Issue", "Label"),
    ("HAS_LABEL_PR", "PullRequest", "Label"),
    ("COMMIT_IN_PROJECT", "Commit", "Project"),
    ("PR_IN_PROJECT", "PullRequest", "Project"),
    ("ISSUE_IN_PROJECT", "Issue", "Project"),
    ("TAGS_COMMIT", "Tag", "Commit"),
    # Derived by extract/bug_links.py's simplified SZZ (see its module
    # docstring for the heuristic and its limitations) — not structural API
    # data like the edges above.
    ("FIXED", "Commit", "Issue"),
    ("INTRODUCED", "Commit", "Issue"),
    # Read from commit messages by extract/commit_links.py: an issue the
    # message cites (#N) and the PR a squash/merge commit came from.
    ("REFERENCES", "Commit", "Issue"),
    ("PART_OF", "Commit", "PullRequest"),
]

# Caps how many rows go into a single UNWIND batch/transaction — keeps one
# huge table (e.g. thousands of MODIFIES edges on a very active repo) from
# becoming one unbounded transaction against Aura.
_BATCH_SIZE = 500


def create_schema(session: Session) -> None:
    """Neo4j is schema-optional — this only adds uniqueness constraints (which
    also creates a backing index), replacing Kùzu's CREATE NODE/REL TABLE DDL.
    IF NOT EXISTS makes this safe to call before every ingest run."""
    for label in NODE_SCHEMA:
        session.run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.id IS UNIQUE")


def _run_batched(session: Session, query: str, rows: list[dict]) -> None:
    if not rows:
        return
    for i in range(0, len(rows), _BATCH_SIZE):
        session.run(query, {"rows": rows[i : i + _BATCH_SIZE]})


def _batch_edges(session: Session, rel: str, from_label: str, to_label: str, edges: list[dict]) -> None:
    """edges: list of {"aid": <from id>, "bid": <to id>}. Relationship type
    can't be parameterized in Cypher, so `rel`/labels are interpolated into
    the query text — always from this module's own REL_SCHEMA-derived
    constants, never from extracted/user data, so this isn't an injection
    risk the way building a query from repo content would be."""
    _run_batched(
        session,
        f"""UNWIND $rows AS row
            MATCH (a:{from_label} {{id: row.aid}}), (b:{to_label} {{id: row.bid}})
            CREATE (a)-[:{rel}]->(b)""",
        edges,
    )


def _merge_contributor_placeholders(session: Session, repo: str, logins: set[str]) -> None:
    """Some PR/issue commenters, reviewers and PR mergers never open a PR/issue
    or commit themselves, so they're absent from build_contributor_profiles().
    Batch-creates minimal nodes for them on first reference; ON CREATE SET
    means this never overwrites a fuller profile load_contributors() already
    loaded (order between the two doesn't matter — see module notes)."""
    if not logins:
        return
    rows = [{"id": f"{repo}:{login}", "repo": repo, "login": login} for login in logins]
    _run_batched(
        session,
        """UNWIND $rows AS row
           MERGE (c:Contributor {id: row.id})
           ON CREATE SET c.repo = row.repo, c.github_login = row.login""",
        rows,
    )


def _merge_labels(session: Session, repo: str, names: set[str]) -> None:
    if not names:
        return
    rows = [{"id": f"{repo}:Label:{name}", "repo": repo, "name": name} for name in names]
    _run_batched(
        session,
        "UNWIND $rows AS row MERGE (n:Label {id: row.id}) SET n.repo = row.repo, n.name = row.name",
        rows,
    )


def _commit_contributor_key(identity_map: dict, email: str, name: str) -> str:
    """Mirrors extract/contributors.py's identity-key priority (resolved GitHub
    login > commit author email > commit author name) so commit->Contributor
    edges line up with the nodes built from build_contributor_profiles()."""
    login = identity_map.get((email or "").lower())
    return login or (email or "").lower() or name


def load_contributors(session: Session, repo: str, contributors: list[dict]) -> None:
    rows = [
        {
            "id": f"{repo}:{c['id']}", "repo": repo, "name": c["name"] or "",
            "login": c["github_login"] or "", "email": c["email"] or "",
            "commit_count": c["commit_count"], "insertions": c["insertions"], "deletions": c["deletions"],
            "prs_opened": c["prs_opened"], "prs_merged": c["prs_merged"], "issues_opened": c["issues_opened"],
        }
        for c in contributors
    ]
    _run_batched(
        session,
        """UNWIND $rows AS row
           MERGE (n:Contributor {id: row.id})
           SET n.repo = row.repo, n.name = row.name, n.github_login = row.login, n.email = row.email,
               n.commit_count = row.commit_count, n.insertions = row.insertions, n.deletions = row.deletions,
               n.prs_opened = row.prs_opened, n.prs_merged = row.prs_merged, n.issues_opened = row.issues_opened""",
        rows,
    )


def load_project(session: Session, repo: str, repository: dict) -> None:
    session.run(
        """MERGE (n:Project {id: $id})
           SET n.repo = $repo, n.name = $name, n.description = $description, n.language = $language,
               n.created_at = $created_at, n.url = $url, n.stars = $stars, n.forks = $forks""",
        {
            "id": repo,
            "repo": repo,
            "name": repository["name"] or "",
            "description": repository["description"] or "",
            "language": repository["language"] or "",
            "created_at": str(repository["created_at"] or ""),
            "url": repository["url"] or "",
            "stars": repository["stars"],
            "forks": repository["forks"],
        },
    )


def load_commits(session: Session, repo: str, commits: list[dict], identity_map: dict) -> None:
    if not commits:
        return
    commit_hashes = {c["hash"] for c in commits}

    commit_rows = []
    placeholder_logins: set[str] = set()
    authored_edges = []
    committed_edges = []
    file_rows_by_id: dict[str, dict] = {}
    modifies_edges = []
    parent_edges = []

    for c in commits:
        commit_id = f"{repo}:{c['hash']}"
        commit_rows.append({
            "id": commit_id, "repo": repo, "hash": c["hash"], "short_hash": c["hash"][:8],
            "author_name": c["author_name"] or "", "committer_name": c["committer_name"] or "",
            "date": str(c["date"]), "msg": c["msg"] or "",
            "insertions": c["insertions"], "deletions": c["deletions"],
            "url": f"https://github.com/{repo}/commit/{c['hash']}", "project_id": repo,
        })

        author_key = _commit_contributor_key(identity_map, c["author_email"], c["author_name"])
        placeholder_logins.add(author_key)
        authored_edges.append({"aid": f"{repo}:{author_key}", "bid": commit_id})

        committer_key = _commit_contributor_key(identity_map, c["committer_email"], c["committer_name"])
        if committer_key != author_key:
            placeholder_logins.add(committer_key)
            committed_edges.append({"aid": f"{repo}:{committer_key}", "bid": commit_id})

        for mod in c["modifications"]:
            if not mod["path"]:
                continue
            file_id = f"{repo}:{mod['path']}"
            file_rows_by_id[file_id] = {"id": file_id, "repo": repo, "path": mod["path"]}
            modifies_edges.append({"aid": commit_id, "bid": file_id})

        for parent_hash in c.get("parents") or []:
            if parent_hash not in commit_hashes:
                continue  # parent falls outside the ingested window — don't create a dangling edge
            parent_edges.append({"aid": f"{repo}:{parent_hash}", "bid": commit_id})

    _merge_contributor_placeholders(session, repo, placeholder_logins)

    _run_batched(
        session,
        """UNWIND $rows AS row
           MERGE (n:Commit {id: row.id})
           SET n.repo = row.repo, n.hash = row.hash, n.short_hash = row.short_hash,
               n.author_name = row.author_name, n.committer_name = row.committer_name, n.date = row.date,
               n.msg = row.msg, n.insertions = row.insertions, n.deletions = row.deletions, n.url = row.url
           WITH n, row
           MATCH (p:Project {id: row.project_id})
           CREATE (n)-[:COMMIT_IN_PROJECT]->(p)""",
        commit_rows,
    )

    _run_batched(
        session,
        "UNWIND $rows AS row MERGE (f:File {id: row.id}) SET f.repo = row.repo, f.path = row.path",
        list(file_rows_by_id.values()),
    )

    _batch_edges(session, "AUTHORED_COMMIT", "Contributor", "Commit", authored_edges)
    _batch_edges(session, "COMMITTED", "Contributor", "Commit", committed_edges)
    _batch_edges(session, "MODIFIES", "Commit", "File", modifies_edges)
    _batch_edges(session, "PARENT_OF", "Commit", "Commit", parent_edges)


def load_issues(session: Session, repo: str, issues: list[dict]) -> None:
    if not issues:
        return

    issue_rows = []
    placeholder_logins: set[str] = set()
    authored_edges = []
    label_names: set[str] = set()
    label_edges = []
    comment_rows = []
    comment_on_edges = []
    comment_author_edges = []

    for issue in issues:
        issue_id = f"{repo}:Issue#{issue['number']}"
        issue_rows.append({
            "id": issue_id, "repo": repo, "number": issue["number"], "title": issue["title"] or "",
            "state": issue["state"] or "", "author_login": issue["user_login"] or "",
            "url": issue["url"] or "", "project_id": repo,
            "created_at": issue.get("created_at") or "", "updated_at": issue.get("updated_at") or "",
            "closed_at": issue.get("closed_at") or "",
        })

        if issue["user_login"]:
            placeholder_logins.add(issue["user_login"])
            authored_edges.append({"aid": f"{repo}:{issue['user_login']}", "bid": issue_id})

        for label_name in issue.get("labels") or []:
            label_names.add(label_name)
            label_edges.append({"aid": issue_id, "bid": f"{repo}:Label:{label_name}"})

        for comment in issue["comments"]:
            if comment.get("id") is None:
                continue
            comment_id = f"{repo}:IssueComment:{comment['id']}"
            comment_rows.append({
                "id": comment_id, "repo": repo, "body": comment.get("body") or "",
                "author_login": comment.get("author") or "", "created_at": comment.get("created_at") or "",
                "url": comment.get("url") or "",
            })
            comment_on_edges.append({"aid": comment_id, "bid": issue_id})
            if comment.get("author"):
                placeholder_logins.add(comment["author"])
                comment_author_edges.append({"aid": f"{repo}:{comment['author']}", "bid": comment_id})

    _merge_contributor_placeholders(session, repo, placeholder_logins)
    _merge_labels(session, repo, label_names)

    _run_batched(
        session,
        """UNWIND $rows AS row
           MERGE (n:Issue {id: row.id})
           SET n.repo = row.repo, n.number = row.number, n.title = row.title, n.state = row.state,
               n.author_login = row.author_login, n.url = row.url, n.created_at = row.created_at,
               n.updated_at = row.updated_at, n.closed_at = row.closed_at
           WITH n, row
           MATCH (p:Project {id: row.project_id})
           CREATE (n)-[:ISSUE_IN_PROJECT]->(p)""",
        issue_rows,
    )

    _run_batched(
        session,
        """UNWIND $rows AS row
           MERGE (n:IssueComment {id: row.id})
           SET n.repo = row.repo, n.body = row.body, n.author_login = row.author_login,
               n.created_at = row.created_at, n.url = row.url""",
        comment_rows,
    )

    _batch_edges(session, "AUTHORED_ISSUE", "Contributor", "Issue", authored_edges)
    _batch_edges(session, "HAS_LABEL_ISSUE", "Issue", "Label", label_edges)
    _batch_edges(session, "COMMENT_ON_ISSUE", "IssueComment", "Issue", comment_on_edges)
    _batch_edges(session, "WROTE_COMMENT_ISSUE", "Contributor", "IssueComment", comment_author_edges)


def load_pull_requests(session: Session, repo: str, pull_requests: list[dict], issue_numbers: set) -> None:
    if not pull_requests:
        return

    pr_rows = []
    placeholder_logins: set[str] = set()
    authored_edges = []
    merged_by_edges = []
    label_names: set[str] = set()
    label_edges = []
    comment_rows = []
    comment_on_edges = []
    comment_author_edges = []
    review_rows = []
    review_edges = []
    review_author_edges = []
    closes_edges = []

    for pr in pull_requests:
        pr_id = f"{repo}:PR#{pr['number']}"
        pr_rows.append({
            "id": pr_id, "repo": repo, "number": pr["number"], "title": pr["title"] or "",
            "state": pr["state"] or "", "author_login": pr["user_login"] or "",
            "merged": bool(pr["merged_at"]), "url": pr["url"] or "", "project_id": repo,
            "created_at": pr.get("created_at") or "", "updated_at": pr.get("updated_at") or "",
            "closed_at": pr.get("closed_at") or "", "merged_at": pr.get("merged_at") or "",
        })

        if pr["user_login"]:
            placeholder_logins.add(pr["user_login"])
            authored_edges.append({"aid": f"{repo}:{pr['user_login']}", "bid": pr_id})

        if pr["merged_by_login"]:
            placeholder_logins.add(pr["merged_by_login"])
            merged_by_edges.append({"aid": pr_id, "bid": f"{repo}:{pr['merged_by_login']}"})

        for label_name in pr.get("labels") or []:
            label_names.add(label_name)
            label_edges.append({"aid": pr_id, "bid": f"{repo}:Label:{label_name}"})

        for comment in pr["comments"]:
            if comment.get("id") is None:
                continue
            comment_id = f"{repo}:PRComment:{comment['id']}"
            comment_rows.append({
                "id": comment_id, "repo": repo, "body": comment.get("body") or "",
                "author_login": comment.get("author") or "", "created_at": comment.get("created_at") or "",
                "url": comment.get("url") or "",
            })
            comment_on_edges.append({"aid": comment_id, "bid": pr_id})
            if comment.get("author"):
                placeholder_logins.add(comment["author"])
                comment_author_edges.append({"aid": f"{repo}:{comment['author']}", "bid": comment_id})

        for review in pr.get("reviews") or []:
            if review.get("id") is None:
                continue
            review_id = f"{repo}:Review:{review['id']}"
            review_rows.append({
                "id": review_id, "repo": repo, "state": review.get("state") or "",
                "submitted_at": review.get("submitted_at") or "", "body": review.get("body") or "",
            })
            review_edges.append({"aid": review_id, "bid": pr_id})
            if review.get("author"):
                placeholder_logins.add(review["author"])
                review_author_edges.append({"aid": f"{repo}:{review['author']}", "bid": review_id})

        for issue_number in pr.get("closes_issues") or []:
            if issue_number not in issue_numbers:
                continue  # referenced issue fell outside the ingested window
            closes_edges.append({"aid": pr_id, "bid": f"{repo}:Issue#{issue_number}"})

    _merge_contributor_placeholders(session, repo, placeholder_logins)
    _merge_labels(session, repo, label_names)

    _run_batched(
        session,
        """UNWIND $rows AS row
           MERGE (n:PullRequest {id: row.id})
           SET n.repo = row.repo, n.number = row.number, n.title = row.title, n.state = row.state,
               n.author_login = row.author_login, n.merged = row.merged, n.url = row.url,
               n.created_at = row.created_at, n.updated_at = row.updated_at,
               n.closed_at = row.closed_at, n.merged_at = row.merged_at
           WITH n, row
           MATCH (p:Project {id: row.project_id})
           CREATE (n)-[:PR_IN_PROJECT]->(p)""",
        pr_rows,
    )

    _run_batched(
        session,
        """UNWIND $rows AS row
           MERGE (n:PullRequestComment {id: row.id})
           SET n.repo = row.repo, n.body = row.body, n.author_login = row.author_login,
               n.created_at = row.created_at, n.url = row.url""",
        comment_rows,
    )

    _run_batched(
        session,
        """UNWIND $rows AS row
           MERGE (n:PullRequestReview {id: row.id})
           SET n.repo = row.repo, n.state = row.state, n.submitted_at = row.submitted_at, n.body = row.body""",
        review_rows,
    )

    _batch_edges(session, "AUTHORED_PR", "Contributor", "PullRequest", authored_edges)
    _batch_edges(session, "MERGED_BY", "PullRequest", "Contributor", merged_by_edges)
    _batch_edges(session, "HAS_LABEL_PR", "PullRequest", "Label", label_edges)
    _batch_edges(session, "COMMENT_ON_PR", "PullRequestComment", "PullRequest", comment_on_edges)
    _batch_edges(session, "WROTE_COMMENT_PR", "Contributor", "PullRequestComment", comment_author_edges)
    _batch_edges(session, "REVIEWS", "PullRequestReview", "PullRequest", review_edges)
    _batch_edges(session, "WROTE_REVIEW", "Contributor", "PullRequestReview", review_author_edges)
    _batch_edges(session, "CLOSES", "PullRequest", "Issue", closes_edges)


def load_tags(session: Session, repo: str, tags: list[dict], commit_hashes: set) -> None:
    if not tags:
        return

    tag_rows = [
        {"id": f"{repo}:Tag:{t['name']}", "repo": repo, "name": t["name"], "message": t["message"], "date": t["date"]}
        for t in tags
    ]
    _run_batched(
        session,
        """UNWIND $rows AS row
           MERGE (n:Tag {id: row.id}) SET n.repo = row.repo, n.name = row.name, n.message = row.message, n.date = row.date""",
        tag_rows,
    )

    tag_edges = [
        {"aid": f"{repo}:Tag:{t['name']}", "bid": f"{repo}:{t['commit_hash']}"}
        for t in tags
        if t["commit_hash"] in commit_hashes  # tagged commit falls outside the window otherwise — no dangling edge
    ]
    _batch_edges(session, "TAGS_COMMIT", "Tag", "Commit", tag_edges)


def load_bug_links(session: Session, repo: str, bug_links: list[dict], commit_hashes: set, issue_numbers: set) -> None:
    """bug_links items come from extract/bug_links.py's simplified SZZ:
    {"commit_hash": ..., "issue_number": ..., "link_type": "fixed" | "introduced"}.
    Both endpoints must already be in the ingested window, same dangling-edge
    guard used by load_tags/load_pull_requests above. Grouped by link_type
    since a Cypher relationship type can't be parameterized — one batch per
    type instead of one row at a time."""
    rel_by_type = {"fixed": "FIXED", "introduced": "INTRODUCED"}
    edges_by_rel: dict[str, list[dict]] = {}

    for link in bug_links:
        if link["commit_hash"] not in commit_hashes or link["issue_number"] not in issue_numbers:
            continue
        rel = rel_by_type.get(link["link_type"])
        if rel is None:
            continue
        edges_by_rel.setdefault(rel, []).append({
            "aid": f"{repo}:{link['commit_hash']}", "bid": f"{repo}:Issue#{link['issue_number']}",
        })

    for rel, edges in edges_by_rel.items():
        _batch_edges(session, rel, "Commit", "Issue", edges)


def load_commit_links(session: Session, repo: str, commits: list[dict], pull_requests: list[dict], issues: list[dict]) -> None:
    references, part_of = commit_links(
        commits, {i["number"] for i in issues}, {p["number"] for p in pull_requests}
    )
    _batch_edges(session, "REFERENCES", "Commit", "Issue", [
        {"aid": f"{repo}:{r['commit_hash']}", "bid": f"{repo}:Issue#{r['issue_number']}"} for r in references
    ])
    _batch_edges(session, "PART_OF", "Commit", "PullRequest", [
        {"aid": f"{repo}:{p['commit_hash']}", "bid": f"{repo}:PR#{p['pr_number']}"} for p in part_of
    ])


def build_graph(
    session: Session,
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
    load_project(session, repo, repository)
    load_contributors(session, repo, contributors)
    load_commits(session, repo, commits, identity_map)
    load_issues(session, repo, issues)
    load_pull_requests(session, repo, pull_requests, {i["number"] for i in issues})
    load_tags(session, repo, tags, {c["hash"] for c in commits})
    if bug_links:
        load_bug_links(session, repo, bug_links, {c["hash"] for c in commits}, {i["number"] for i in issues})
    load_commit_links(session, repo, commits, pull_requests, issues)


def get_schema_text() -> str:
    """Human-readable schema description for the text-to-Cypher prompt in
    query_graph.py, generated straight from NODE_SCHEMA/REL_SCHEMA (see this
    module's docstring for why that replaced Kùzu's live SHOW_TABLES()/
    TABLE_INFO() introspection)."""
    lines = ["Relationship directions:"]
    for rel, src, dst in REL_SCHEMA:
        lines.append(f"(:{src})-[:{rel}]->(:{dst})")

    lines.append("\nNode properties:")
    for label, props in NODE_SCHEMA.items():
        lines.append(f"  {label}:")
        for prop, prop_type in props.items():
            lines.append(f"    - {prop}: {prop_type}")

    return "\n".join(lines)
