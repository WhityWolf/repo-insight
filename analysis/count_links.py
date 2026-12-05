"""Recounts, per library repository, the commit <-> issue numbers reported in
the thesis (failure 7): in the six participant repositories, considering
commits up to 2026-11-09, 425 of 626 commits cite a #N, only 18 use closing
keywords such as "fixes #N", and 324 reach an issue (directly or through a
PR) once the reference links are added.

It reads the repo_data.pkl snapshots that Repo Insight stores for each loaded
repository. Those snapshots contain the participants' repositories and are NOT
part of this package, so this script documents how the numbers were obtained
rather than being re-runnable from the package alone.

Usage (inside the deployed app container):
    docker cp count_links.py app:/tmp/count_links.py
    docker exec -it app python /tmp/count_links.py 2026-11-09

The optional date keeps only commits up to that day (committer date).
Read-only: it only unpickles the snapshots and prints counts.
"""
import pickle
import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, "/app/src/repo_insight")
from extract.commit_links import commit_links  # noqa: E402
from extract.bug_links import _FIXES_RE  # noqa: E402

REPOS_DIR = Path("/app/data/web/repos")
ANY_REF_RE = re.compile(r"(?<!&)#(\d+)\b")

cutoff = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else None
cols = ["commits", "cites_#N", "cites_issue", "closes(fixes)", "reaches_issue"]
print(f"cutoff: {cutoff or 'none'}\n")
print(f"{'repo':40}" + "".join(f"{c:>14}" for c in cols) + "   extracted_at")
totals = dict.fromkeys(cols, 0)

for pkl in sorted(REPOS_DIR.glob("*/repo_data.pkl")):
    with open(pkl, "rb") as f:
        data = pickle.load(f)
    commits = data["commits"]
    if cutoff:
        commits = [c for c in commits if c["date"].date() <= cutoff]
    issues = {i["number"] for i in data["issues"]}
    prs = {p["number"]: p for p in data["pull_requests"]}

    references, part_of = commit_links(commits, issues, set(prs))
    reach = {r["commit_hash"] for r in references}
    for link in part_of:
        if set(prs[link["pr_number"]].get("closes_issues") or []) & issues:
            reach.add(link["commit_hash"])

    row = {
        "commits": len(commits),
        "cites_#N": sum(1 for c in commits if ANY_REF_RE.search(c["msg"] or "")),
        "cites_issue": len({r["commit_hash"] for r in references}),
        "closes(fixes)": sum(1 for c in commits if _FIXES_RE.search(c["msg"] or "")),
        "reaches_issue": len(reach),
    }
    for c in cols:
        totals[c] += row[c]
    name = f"{data.get('owner')}/{data.get('repo')}"
    print(f"{name:40}" + "".join(f"{row[c]:>14}" for c in cols) + f"   {data.get('extracted_at', '?')}")

print(f"{'TOTAL':40}" + "".join(f"{totals[c]:>14}" for c in cols))
