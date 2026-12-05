"""
Commit -> issue and commit -> pull request links read from commit messages, in
the forms people actually write them: "feat: login (#58)", "conforme #89",
"feat(#20): ...", "Merge pull request #140 from org/usuario#112". Before this,
only "fixes/closes/resolves #N" became a link (extract/bug_links.py's FIXED),
which covered 18 of the 331 commits citing an issue in the five web-app study
repos (measured 2026-11-09). Free: no API calls, only numbers already loaded.

- references (Commit-[:REFERENCES]->Issue): any #N in the message that is a
  loaded issue. Every FIXED link is also a reference.
- part_of (Commit-[:PART_OF]->PullRequest): the "(#N)" GitHub appends to a
  squash-merge title, or "Merge pull request #N". Other mentions of a PR in
  the text are only mentions.

GitHub numbers issues and PRs from one sequence, so #N is never both.
"Merge branch 'x' into y" messages are skipped: merging dev into a branch
named after an issue is not work on that issue.
"""
import re

_REF_RE = re.compile(r"(?<!&)#(\d+)\b")  # (?<!&): not an HTML entity like &#39;
_MERGE_BRANCH_RE = re.compile(r"Merge (?:remote-tracking )?branch\b", re.IGNORECASE)
_MERGE_PR_RE = re.compile(r"Merge pull request #(\d+)\b", re.IGNORECASE)
_SQUASH_RE = re.compile(r"\(#(\d+)\)\s*$")


def commit_links(commits: list[dict], issue_numbers: set, pr_numbers: set) -> tuple[list[dict], list[dict]]:
    """Returns (references, part_of): [{"commit_hash", "issue_number"}] and
    [{"commit_hash", "pr_number"}], only between items present in this corpus."""
    references, part_of = [], []
    for commit in commits:
        msg = commit["msg"] or ""
        if _MERGE_BRANCH_RE.match(msg):
            continue
        for number in sorted({int(n) for n in _REF_RE.findall(msg)} & issue_numbers):
            references.append({"commit_hash": commit["hash"], "issue_number": number})
        title = msg.split("\n", 1)[0]
        match = _MERGE_PR_RE.match(title) or _SQUASH_RE.search(title)
        if match and int(match.group(1)) in pr_numbers:
            part_of.append({"commit_hash": commit["hash"], "pr_number": int(match.group(1))})
    return references, part_of
