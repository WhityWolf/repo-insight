import re
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import COMMIT_CHUNK_OVERLAP, COMMIT_CHUNK_SIZE, TEXT_CHUNK_OVERLAP, TEXT_CHUNK_SIZE
from extract.commit_links import commit_links

_MAX_LINKED_COMMITS = 15

# Files whose diff says nothing about the project's history but can be huge:
# lockfiles, minified/compiled assets, source maps, vector images.
_NOISY_DIFF_PATH = re.compile(
    r"(^|/)(package-lock\.json|npm-shrinkwrap\.json|yarn\.lock|pnpm-lock\.yaml|poetry\.lock|Pipfile\.lock"
    r"|uv\.lock|Cargo\.lock|composer\.lock|Gemfile\.lock|go\.sum)$"
    r"|\.(min\.js|min\.css|map|svg)$",
    re.IGNORECASE,
)


@dataclass
class DiffLimits:
    """Caps commit diffs in the vector corpus. The CLI corpus (the one RAGAS
    evaluated) keeps full diffs; the web app passes limits because a single
    commit that adds a whole project (common in new repos) otherwise turns
    into tens of thousands of chunks — hours of CPU embedding."""
    per_file: int
    per_commit: int


def _commit_diffs(modifications: list[dict], limits: DiffLimits | None) -> str:
    if limits is None:
        return "\n\n".join(f"--- {m['path']} ---\n{m['diff']}" for m in modifications if m["diff"])
    parts, total, skipped = [], 0, 0
    for m in modifications:
        if not m["diff"] or _NOISY_DIFF_PATH.search(m["path"]):
            continue
        if total >= limits.per_commit:
            skipped += 1
            continue
        diff = m["diff"]
        if len(diff) > limits.per_file:
            diff = diff[: limits.per_file] + f"\n[... diff truncated, {len(m['diff']) - limits.per_file} more characters]"
        parts.append(f"--- {m['path']} ---\n{diff}")
        total += len(diff)
    if skipped:
        parts.append(f"[... diffs of {skipped} more files omitted]")
    return "\n\n".join(parts)


def link_notes(commits: list[dict], pull_requests: list[dict], issues: list[dict]) -> tuple[dict, dict]:
    """The same commit/PR/issue links the graph and SQL stores get, as lines of
    text: {commit hash: line} and {issue number: lines}. A commit's text only
    says "#94"; with these it also carries the issue's title, and the issue
    lists the commits and PRs tied to it, so the vector side can answer
    "what was done for issue X" too."""
    issue_titles = {i["number"]: i["title"] for i in issues}
    pr_titles = {p["number"]: p["title"] for p in pull_requests}
    references, part_of = commit_links(commits, set(issue_titles), set(pr_titles))
    commit_parts: dict[str, list[str]] = {}
    for r in references:
        commit_parts.setdefault(r["commit_hash"], []).append(f'Issue #{r["issue_number"]} "{issue_titles[r["issue_number"]]}"')
    for p in part_of:
        commit_parts.setdefault(p["commit_hash"], []).append(f'part of PR #{p["pr_number"]} "{pr_titles[p["pr_number"]]}"')
    commit_notes = {h: "Linked to: " + "; ".join(parts) for h, parts in commit_parts.items()}

    first_lines = {c["hash"]: (c["msg"] or "").split("\n", 1)[0] for c in commits}
    citing: dict[int, list[str]] = {}
    for r in references:
        citing.setdefault(r["issue_number"], []).append(r["commit_hash"])
    closing: dict[int, list[int]] = {}
    for pr in pull_requests:
        for n in pr.get("closes_issues") or []:
            if n in issue_titles:
                closing.setdefault(n, []).append(pr["number"])
    issue_notes = {}
    for n in issue_titles:
        lines = []
        if citing.get(n):
            shown = citing[n][:_MAX_LINKED_COMMITS]
            more = len(citing[n]) - len(shown)
            lines.append("Commits citing this issue: " + "; ".join(f'{h[:8]} "{first_lines[h]}"' for h in shown)
                         + (f"; and {more} more" if more else ""))
        if closing.get(n):
            lines.append("Pull requests closing it: " + "; ".join(f'#{p} "{pr_titles[p]}"' for p in closing[n]))
        if lines:
            issue_notes[n] = "\n".join(lines)
    return commit_notes, issue_notes


def commits_to_documents(
    commits: list[dict], owner: str, repo: str, diff_limits: DiffLimits | None = None,
    notes: dict | None = None,
) -> list[Document]:
    documents = []
    for commit in commits:
        files_summary = "\n".join(
            f"- {m['change_type']} {m['path']} (+{m['added_lines']}/-{m['deleted_lines']})"
            for m in commit["modifications"]
        )
        diffs = _commit_diffs(commit["modifications"], diff_limits)
        header = f"Commit {commit['hash'][:8]} by {commit['author_name']} on {commit['date']}"
        if commit.get("committer_name") and commit["committer_name"] != commit["author_name"]:
            header += f" (committed by {commit['committer_name']})"
        note = (notes or {}).get(commit["hash"])
        content = (
            f"{header}\n\n"
            f"{commit['msg']}\n\n"
            + (f"{note}\n\n" if note else "")
            + f"Files changed:\n{files_summary}\n\n"
            f"Diff:\n{diffs}"
        )
        documents.append(Document(
            page_content=content,
            metadata={
                "type": "commit",
                "repo": repo,
                "id": commit["hash"][:8],
                "author": commit["author_name"],
                "date": str(commit["date"]),
                "url": f"https://github.com/{owner}/{repo}/commit/{commit['hash']}",
            },
        ))
    return documents


def pull_requests_to_documents(pull_requests: list[dict], owner: str, repo: str) -> list[Document]:
    documents = []
    for pr in pull_requests:
        labels_line = f"Labels: {', '.join(pr['labels'])}\n" if pr.get("labels") else ""
        comments_text = "\n\n".join(f"@{c['author']}: {c['body']}" for c in pr["comments"])
        reviews_text = "\n\n".join(
            f"@{r['author']} ({r['state']}): {r['body']}" if r.get("body") else f"@{r['author']}: {r['state']}"
            for r in pr.get("reviews") or []
            if r.get("author")
        )
        content = (
            f"Pull Request #{pr['number']}: {pr['title']}\n"
            f"State: {pr['state']} | Author: @{pr['user_login']} | Merged: {bool(pr['merged_at'])}\n"
            f"{labels_line}\n"
            f"{pr['body']}\n\n"
            f"--- Comments ---\n{comments_text}\n\n"
            f"--- Reviews ---\n{reviews_text}"
        )
        documents.append(Document(
            page_content=content,
            metadata={
                "type": "pull_request",
                "repo": repo,
                "id": f"PR#{pr['number']}",
                "author": pr["user_login"] or "",
                "date": str(pr["created_at"]),
                "url": pr["url"] or "",
            },
        ))
    return documents


def issues_to_documents(issues: list[dict], owner: str, repo: str, notes: dict | None = None) -> list[Document]:
    documents = []
    for issue in issues:
        labels_line = f"Labels: {', '.join(issue['labels'])}\n" if issue.get("labels") else ""
        note = (notes or {}).get(issue["number"])
        if note:
            labels_line += f"{note}\n"
        comments_text = "\n\n".join(f"@{c['author']}: {c['body']}" for c in issue["comments"])
        content = (
            f"Issue #{issue['number']}: {issue['title']}\n"
            f"State: {issue['state']} | Author: @{issue['user_login']}\n"
            f"{labels_line}\n"
            f"{issue['body']}\n\n"
            f"--- Comments ---\n{comments_text}"
        )
        documents.append(Document(
            page_content=content,
            metadata={
                "type": "issue",
                "repo": repo,
                "id": f"Issue#{issue['number']}",
                "author": issue["user_login"] or "",
                "date": str(issue["created_at"]),
                "url": issue["url"] or "",
            },
        ))
    return documents


def contributors_to_documents(contributors: list[dict], owner: str, repo: str) -> list[Document]:
    documents = []
    for contributor in contributors:
        display_name = contributor["name"] or contributor["github_login"] or contributor["id"]
        login_part = f" (@{contributor['github_login']})" if contributor["github_login"] else ""
        content = (
            f"Contributor: {display_name}{login_part}\n"
            f"Commits: {contributor['commit_count']} (+{contributor['insertions']}/-{contributor['deletions']})\n"
            f"Active from {contributor['first_seen']} to {contributor['last_seen']}\n"
            f"Pull requests opened: {contributor['prs_opened']} (merged: {contributor['prs_merged']})\n"
            f"Issues opened: {contributor['issues_opened']}\n"
            f"Most frequently modified files: {', '.join(contributor['top_files']) or 'n/a'}"
        )
        documents.append(Document(
            page_content=content,
            metadata={
                "type": "contributor",
                "repo": repo,
                "id": contributor["id"],
                "author": display_name,
                "date": str(contributor["last_seen"]),
                "url": f"https://github.com/{contributor['github_login']}" if contributor["github_login"] else "",
            },
        ))
    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    """Type-aware chunking: commits/PRs/issues can be long, contributor profiles are short and kept whole."""
    commit_splitter = RecursiveCharacterTextSplitter(
        chunk_size=COMMIT_CHUNK_SIZE, chunk_overlap=COMMIT_CHUNK_OVERLAP,
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=TEXT_CHUNK_SIZE, chunk_overlap=TEXT_CHUNK_OVERLAP,
    )

    chunks = []
    for doc in documents:
        doc_type = doc.metadata["type"]
        if doc_type == "contributor":
            chunks.append(doc)
        elif doc_type == "commit":
            chunks.extend(commit_splitter.split_documents([doc]))
        else:
            chunks.extend(text_splitter.split_documents([doc]))
    return chunks
