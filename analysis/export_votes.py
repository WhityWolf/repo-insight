"""Builds the TEXT-FREE vote table published in this replication package.

Input: the CSV exported by Repo Insight's votes page ("Baixar CSV"), with the
columns created_at, participant, from_admin, test_mode, session_id, turn,
repo, repo_commit, question, pipeline_a, answer_a, pipeline_b, answer_b,
verdict, chosen_pipeline, reason.

Output: human_data/votes.csv, with real votes only (no admin or test-mode
votes) cast during the two analysed periods:
  P1 (pilot): November 5-9, 2026
  P2 (main):  November 10-17, 2026
(dates in Brasília time, UTC-3). Votes outside those days are dropped.

What is removed, and why:
  - question, answer_a, answer_b, reason: they name team members;
  - created_at and repo_commit: they would allow re-identifying the team
    through its public history;
  - participant, session_id and repo: replaced by sequential codes (P01, C01,
    R1, ...) that only group votes by the same person, conversation or
    repository.

Usage (from the package root):
    python analysis/export_votes.py path/to/exported_votes.csv
The input CSV must NOT be added to the package.
"""
import csv
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

BRT = timezone(timedelta(hours=-3))
P1 = (datetime(2026, 11, 5).date(), datetime(2026, 11, 9).date())
P2 = (datetime(2026, 11, 10).date(), datetime(2026, 11, 17).date())
OUTPUT = Path("human_data/votes.csv")
COLUMNS = ["period", "participant", "conversation", "turn", "repository",
           "pipeline_a", "pipeline_b", "verdict", "chosen_pipeline"]


def period(created_at: str) -> str | None:
    day = datetime.fromisoformat(created_at).astimezone(BRT).date()
    if P1[0] <= day <= P1[1]:
        return "P1"
    if P2[0] <= day <= P2[1]:
        return "P2"
    return None


def encoder(prefix: str, width: int):
    seen: dict[str, str] = {}

    def code(value: str) -> str:
        if value not in seen:
            seen[value] = f"{prefix}{len(seen) + 1:0{width}d}"
        return seen[value]
    return code


def main(input_path: str) -> None:
    with open(input_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    real = [r for r in rows if r["from_admin"] == "False" and r["test_mode"] == "False"]
    real.sort(key=lambda r: r["created_at"])

    participant = encoder("P", 2)
    conversation = encoder("C", 2)
    repository = encoder("R", 1)
    out = []
    for r in real:
        p = period(r["created_at"])
        if p is None:
            continue
        out.append({
            "period": p,
            "participant": participant(r["participant"]),
            "conversation": conversation(r["session_id"]),
            "turn": r["turn"],
            "repository": repository(r["repo"]),
            "pipeline_a": r["pipeline_a"],
            "pipeline_b": r["pipeline_b"],
            "verdict": r["verdict"],
            "chosen_pipeline": r["chosen_pipeline"] or "",
        })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(out)

    per_period = {p: sum(1 for o in out if o["period"] == p) for p in ("P1", "P2")}
    print(f"{len(out)} votes written to {OUTPUT} "
          f"(P1: {per_period['P1']}, P2: {per_period['P2']}; "
          f"{len(real) - len(out)} real votes outside the periods dropped)")
    print("Expected (thesis): 56 votes (P1: 18, P2: 38).")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
