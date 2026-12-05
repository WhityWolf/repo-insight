"""
Records preference votes — the actual research data this web app exists to
collect. One row per vote, written twice:
- Postgres `webapp.votes` (same DATABASE_URL as the stores, own `webapp`
  schema so Text-to-SQL's DROP pass and schema prompt never touch it) — the
  copy that survives redeploys, with plain columns so it reads directly in
  the Supabase table editor;
- appended to results/votes.jsonl (outside data/ and .gitignore) as a backup.
Either write failing only logs a warning — losing one copy must not block the
participant.

Participants stay anonymous: a vote carries the account's random
`participant` code (app/users.py's participant_id, e.g. "p-3fa2c1d0"), never
the login, name or matrícula. Only webapp.users links a code to a person.

Columns: participant, from_admin (votes cast by admin accounts, to exclude
from analysis), test_mode (admin's non-blind "Modo de teste": the pipeline
names were shown, so these are NOT preference data), session_id (one per conversation; "Encerrar sessão" starts a
new one), turn (1-based question number within the session), repo,
repo_commit (newest loaded commit the answers came from), question,
pipeline_a/answer_a and pipeline_b/answer_b (as shown, left/right),
verdict ("a" | "b" | "tie" | "both_bad") and chosen_pipeline (null on
tie/both_bad), reason (optional free-text justification the participant
typed before voting; null when left empty).

Before 2026-11-04 votes were one JSONB `record` column (no participant code);
such a table is renamed to webapp.votes_legacy on first use, not deleted.
"""
import csv
import io
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import psycopg
from psycopg.rows import dict_row

import config

VOTES_PATH = Path("./results/votes.jsonl")

COLUMNS = [
    "created_at", "participant", "from_admin", "test_mode", "session_id", "turn", "repo", "repo_commit", "question",
    "pipeline_a", "answer_a", "pipeline_b", "answer_b", "verdict", "chosen_pipeline", "reason",
]

_DDL = """
CREATE SCHEMA IF NOT EXISTS webapp;
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM information_schema.columns
               WHERE table_schema = 'webapp' AND table_name = 'votes' AND column_name = 'record') THEN
        ALTER TABLE webapp.votes RENAME TO votes_legacy;
    END IF;
END $$;
CREATE TABLE IF NOT EXISTS webapp.votes (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    participant TEXT NOT NULL,
    from_admin BOOLEAN NOT NULL DEFAULT false,
    test_mode BOOLEAN NOT NULL DEFAULT false,
    session_id TEXT NOT NULL,
    turn INTEGER NOT NULL,
    repo TEXT,
    repo_commit TEXT,
    question TEXT NOT NULL,
    pipeline_a TEXT NOT NULL,
    answer_a TEXT NOT NULL,
    pipeline_b TEXT NOT NULL,
    answer_b TEXT NOT NULL,
    verdict TEXT NOT NULL,
    chosen_pipeline TEXT,
    reason TEXT
);
ALTER TABLE webapp.votes ADD COLUMN IF NOT EXISTS test_mode BOOLEAN NOT NULL DEFAULT false;
ALTER TABLE webapp.votes ADD COLUMN IF NOT EXISTS reason TEXT;
CREATE INDEX IF NOT EXISTS votes_participant_idx ON webapp.votes (participant, created_at);
"""

_lock = threading.Lock()
_schema_ready = False


def _db():
    global _schema_ready
    conn = psycopg.connect(config.DATABASE_URL, autocommit=True)
    if not _schema_ready:
        conn.execute(_DDL)
        _schema_ready = True
    return conn


def append_vote(*, participant: str, from_admin: bool, test_mode: bool, session_id: str, turn: int, repo: str,
                repo_commit: Optional[str], question: str, pipeline_a: str, answer_a: str,
                pipeline_b: str, answer_b: str, verdict: str, chosen_pipeline: Optional[str],
                reason: Optional[str] = None) -> None:
    record = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "participant": participant, "from_admin": from_admin, "test_mode": test_mode, "session_id": session_id, "turn": turn,
        "repo": repo, "repo_commit": repo_commit, "question": question,
        "pipeline_a": pipeline_a, "answer_a": answer_a, "pipeline_b": pipeline_b, "answer_b": answer_b,
        "verdict": verdict, "chosen_pipeline": chosen_pipeline, "reason": reason,
    }
    try:
        VOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _lock, open(VOTES_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"⚠️  Could not append vote to {VOTES_PATH}: {e}")
    try:
        cols = COLUMNS[1:]
        with _db() as conn:
            conn.execute(
                f"INSERT INTO webapp.votes ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))})",
                [record[c] for c in cols],
            )
    except Exception as e:
        print(f"⚠️  Could not store vote in Postgres: {e}")


def load_votes() -> list[dict]:
    """All votes, oldest first — Postgres first (the copy that survives
    redeploys), falling back to the local JSONL file if it is unreachable."""
    try:
        with _db() as conn, conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(f"SELECT {', '.join(COLUMNS)} FROM webapp.votes ORDER BY id").fetchall()
        for row in rows:
            row["created_at"] = row["created_at"].isoformat()
        return rows
    except Exception as e:
        print(f"⚠️  Could not read votes from Postgres, falling back to file: {e}")
    if not VOTES_PATH.exists():
        return []
    votes = [json.loads(line) for line in VOTES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [v for v in votes if "pipeline_a" in v]  # skip lines in the pre-2026-11-04 shape


def votes_csv(votes: list[dict]) -> str:
    out = io.StringIO()
    out.write("\ufeff")  # BOM, so Excel opens the UTF-8 accents correctly
    writer = csv.DictWriter(out, fieldnames=COLUMNS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(votes)
    return out.getvalue()
