"""
The web app's library of loaded repositories. Each repo gets its own, fully
isolated stores, so any number of repos can stay loaded side by side and
several participants can chat about different repos at the same time:
- vector: pgvector collection `repo_<slug>` (+ chunks/parent-doc caches on disk)
- relational: Postgres schema `repo_<slug>` (sql_model's tables, unchanged)
- graph: a local Neo4j server with its own data dir (app/graph_server.py),
  started on demand and stopped after config.REPO_IDLE_TIMEOUT_MIN idle.
Metadata (latest commit, counts, extraction window) lives in Postgres
`webapp.repos`; files live under config.WEB_REPOS_DIR/<slug>/.

Ingest runs as a cancellable IngestJob: cancellation is cooperative — checked
between stages and after every embedding batch — and a cancelled or failed
job purges whatever it already wrote. An update (kind="update") is the same
job run incrementally against a loaded repo — see _run_update().
"""
import pickle
import shutil
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

import psycopg
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector
from psycopg.types.json import Jsonb

import config
from documents import DiffLimits, split_documents
from hybrid import save_chunks
from ingest import build_repo_documents, build_vector_store, sync_vector_store
from ingest_graph import build_graph_store, build_repo_graph
from ingest_sql import build_repo_sql, build_sql_store
from parents import save_parent_docs
from rerank import build_reranker
from repo_data import LINKS_VERSION, extract_repo_data, update_repo_data
from extract.github_graphql import graphql_request
from repo_sync import parse_owner_repo
from sql_model import use_schema

from app.graph_server import DriverSession, GraphServer
from app.slugs import slug_for  # noqa: F401 — re-exported, main.py uses repo_store.slug_for
from app.pipelines import build_chat_pipelines

STAGES = ["extract", "vector", "graph", "sql", "pipelines"]
_EMBED_BATCH = 32  # small batches = fine-grained progress and quick cancellation

_DDL = """
CREATE SCHEMA IF NOT EXISTS webapp;
CREATE TABLE IF NOT EXISTS webapp.repos (
    slug TEXT PRIMARY KEY,
    repo_url TEXT NOT NULL,
    meta JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""


class Cancelled(Exception):
    pass


class RepoBusy(Exception):
    """Refused because of what other sessions are doing — message is shown to the user."""


# ---------------------------------------------------------------------------
# Shared models: loaded once per process, not once per repo/session.

_models_lock = threading.Lock()
_embeddings = None
_reranker = None


class _FifoSlots:
    """Semaphore served in arrival order. threading.Semaphore lets a newcomer
    take a freed slot ahead of whoever is waiting, which left some retrievals
    waiting out a whole burst (measured)."""

    def __init__(self, slots: int):
        self._lock = threading.Lock()
        self._free = slots
        self._waiters: deque[threading.Event] = deque()

    def __enter__(self):
        with self._lock:
            if self._free:
                self._free -= 1
                return self
            turn = threading.Event()
            self._waiters.append(turn)
        turn.wait()
        return self

    def __exit__(self, *exc):
        with self._lock:
            if self._waiters:
                self._waiters.popleft().set()  # the slot passes straight to the next in line
            else:
                self._free += 1


class _ThrottledReranker:
    """Reranking is ~90% of a retrieval's local CPU. A burst queues for it
    instead of every question slowing down together."""

    def __init__(self, reranker, slots: _FifoSlots):
        self._reranker = reranker
        self._slots = slots

    def predict(self, *args, **kwargs):
        with self._slots:
            return self._reranker.predict(*args, **kwargs)


def shared_embeddings():
    global _embeddings
    with _models_lock:
        if _embeddings is None:
            _embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
            _embeddings._client.max_seq_length = config.WEB_EMBED_MAX_TOKENS
        return _embeddings


def shared_reranker():
    global _reranker
    with _models_lock:
        if _reranker is None:
            _reranker = _ThrottledReranker(build_reranker(), _FifoSlots(config.LOCAL_INFERENCE_SLOTS))
        return _reranker


# ---------------------------------------------------------------------------
# Naming / paths / metadata


@dataclass
class RepoPaths:
    slug: str

    @property
    def root(self) -> Path:
        return config.WEB_REPOS_DIR / self.slug

    @property
    def clone_dir(self) -> Path:
        return self.root / "clone"

    @property
    def chunks(self) -> str:
        return str(self.root / "chunks.json")

    @property
    def parent_docs(self) -> str:
        return str(self.root / "parent_docs.json")

    @property
    def snapshot(self) -> Path:
        # The raw extraction (repo_data dict), so an update can merge into it
        # instead of re-extracting everything. Pickle: server-written, never user input.
        return self.root / "repo_data.pkl"

    @property
    def graph_dir(self) -> Path:
        return self.root / "neo4j"

    @property
    def collection(self) -> str:
        return f"repo_{self.slug}"

    @property
    def schema(self) -> str:
        return f"repo_{self.slug}"


def _db():
    conn = psycopg.connect(config.DATABASE_URL, autocommit=True)
    conn.execute(_DDL)
    return conn


def _save_meta(slug: str, repo_url: str, meta: dict) -> None:
    with _db() as conn:
        conn.execute(
            "INSERT INTO webapp.repos (slug, repo_url, meta) VALUES (%s, %s, %s) "
            "ON CONFLICT (slug) DO UPDATE SET repo_url = EXCLUDED.repo_url, meta = EXCLUDED.meta, updated_at = now()",
            (slug, repo_url, Jsonb(meta)),
        )


def _delete_meta(slug: str) -> None:
    with _db() as conn:
        conn.execute("DELETE FROM webapp.repos WHERE slug = %s", (slug,))


def _build_meta(repo_data: dict, params: dict, loaded_at: str, updated_at: Optional[str] = None) -> dict:
    latest = repo_data["commits"][0] if repo_data["commits"] else None
    return {
        "full_name": f"{repo_data['owner']}/{repo_data['repo']}",
        "latest_commit": None if latest is None else {
            "hash": latest["hash"],
            "date": latest["date"].isoformat() if hasattr(latest["date"], "isoformat") else str(latest["date"]),
            "message": latest["msg"].splitlines()[0][:200] if latest["msg"] else "",
            "author": latest.get("author_name", ""),
        },
        "counts": {
            "commits": len(repo_data["commits"]),
            "pull_requests": len(repo_data["pull_requests"]),
            "issues": len(repo_data["issues"]),
        },
        "params": params,
        "loaded_at": loaded_at,
        "updated_at": updated_at,
        # What the next update fetches PRs/issues from — see check_updates().
        "extracted_at": repo_data["extracted_at"].isoformat() if repo_data.get("extracted_at") else None,
        "links_version": repo_data.get("links_version"),
    }


def get_meta(slug: str) -> Optional[dict]:
    with _db() as conn:
        row = conn.execute("SELECT repo_url, meta FROM webapp.repos WHERE slug = %s", (slug,)).fetchone()
    if row is None or not Path(RepoPaths(slug).chunks).exists():
        return None
    return {"slug": slug, "repo_url": row[0], **row[1]}


# ---------------------------------------------------------------------------
# Loaded repos in use: graph server + connections + chat pipelines


class SqlSession:
    """Stand-in for the psycopg.Connection that query_sql's retriever expects:
    a repo's connection lives as long as its handle (hours), so one dropped by
    the pooler is reopened, schema included, on the next query. Checked with a
    ping first, like pool_pre_ping on the pgvector engine: a connection lost
    in the middle of a query still fails that one query."""

    def __init__(self, schema: str):
        self.schema = schema
        self._lock = threading.Lock()
        self._closed = False
        self._conn = self._connect()

    def _connect(self) -> psycopg.Connection:
        conn = psycopg.connect(config.DATABASE_URL, autocommit=True)
        try:
            use_schema(conn, self.schema)
        except BaseException:
            conn.close()
            raise
        return conn

    def cursor(self, **kwargs):
        with self._lock:
            if self._closed:  # a turn still running on a handle that was replaced
                raise psycopg.OperationalError("SQL session is closed")
            try:
                self._conn.execute("SELECT 1")
            except psycopg.OperationalError:
                print(f"⚠️  [{self.schema}] SQL connection lost, reconnecting")
                self._conn.close()
                self._conn = self._connect()
            return self._conn.cursor(**kwargs)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._conn.close()


@dataclass
class RepoHandle:
    slug: str
    paths: RepoPaths
    graph: DriverSession
    sql_conn: SqlSession
    ask: dict
    users: dict = field(default_factory=dict)  # session_id -> last activity (epoch seconds)

    def touch(self, session_id: str) -> None:
        self.users[session_id] = time.time()

    def active_users(self, exclude: str = "") -> list[str]:
        cutoff = time.time() - config.REPO_IDLE_TIMEOUT_MIN * 60
        return [sid for sid, ts in self.users.items() if ts >= cutoff and sid != exclude]

    def last_used(self) -> float:
        return max(self.users.values(), default=0.0)


_lock = threading.RLock()
_servers: dict[str, GraphServer] = {}
_handles: dict[str, RepoHandle] = {}
_jobs: dict[str, "IngestJob"] = {}
# Repos whose server acquire() is starting/building pipelines for: they have no
# handle yet, so the reaper and _make_room() would otherwise see them as idle.
_starting: set[str] = set()
# One per repo, held while its handle is built (seconds, so not under _lock).
_open_locks: dict[str, threading.Lock] = {}


def _server(slug: str) -> GraphServer:
    with _lock:
        if slug not in _servers:
            _servers[slug] = GraphServer(RepoPaths(slug).graph_dir)
        return _servers[slug]


def _running_servers() -> list[str]:
    return [slug for slug, s in _servers.items() if s.running()]


def _make_room(for_slug: str) -> None:
    """Keeps at most MAX_ACTIVE_REPOS graph servers running, stopping the
    least recently used repo nobody is actively using."""
    running = [s for s in _running_servers() if s != for_slug]
    while len(running) >= config.MAX_ACTIVE_REPOS:
        idle = [
            s for s in running
            if s not in _jobs and s not in _starting and not (_handles.get(s) and _handles[s].active_users())
        ]
        if not idle:
            raise RepoBusy(
                f"O servidor já está com {config.MAX_ACTIVE_REPOS} repositórios em uso. Tente novamente em alguns minutos."
            )
        victim = min(idle, key=lambda s: _handles[s].last_used() if s in _handles else 0)
        _close_handle(victim)
        _servers[victim].stop()
        running.remove(victim)


def _open_handle(slug: str, session_id: str) -> Optional[RepoHandle]:
    with _lock:
        job = _jobs.get(slug)
        if job is not None and job.session_id != session_id:
            raise RepoBusy("Este repositório está sendo atualizado agora. Tente novamente em alguns minutos.")
        handle = _handles.get(slug)
        if handle is not None and _server(slug).running():
            handle.touch(session_id)
            return handle
    return None


def acquire(slug: str, session_id: str) -> RepoHandle:
    """Returns the repo's ready-to-chat handle, starting its graph server and
    building its pipelines if needed (first call can take ~20s). Concurrent
    callers for one repo wait for a single build: a second build would close
    the first handle's connections under whoever was already using it."""
    handle = _open_handle(slug, session_id)
    if handle is not None:
        return handle
    with _lock:
        open_lock = _open_locks.setdefault(slug, threading.Lock())
    with open_lock:
        return _open_handle(slug, session_id) or _build_handle(slug, session_id)


def _build_handle(slug: str, session_id: str) -> RepoHandle:
    with _lock:
        if get_meta(slug) is None:
            raise RepoBusy("Este repositório não está mais disponível. Escolha outro ou analise de novo.")
        _make_room(slug)
        server = _server(slug)
        _starting.add(slug)

    try:
        uri = server.start()
        paths = RepoPaths(slug)
        graph = DriverSession(uri)
        sql_conn = SqlSession(paths.schema)
        vector_store = PGVector(
            embeddings=shared_embeddings(),
            collection_name=paths.collection,
            connection=config.pgvector_engine(),
            use_jsonb=True,
        )
        ask = build_chat_pipelines(
            vector_store, graph, sql_conn, paths.chunks, parent_docs_path=paths.parent_docs, reranker=shared_reranker()
        )
    except BaseException:
        with _lock:
            _starting.discard(slug)
        raise
    with _lock:
        _starting.discard(slug)
        handle = RepoHandle(slug=slug, paths=paths, graph=graph, sql_conn=sql_conn, ask=ask)
        old = _handles.pop(slug, None)
        if old is not None:
            handle.users.update(old.users)
            _close_conns(old)
        _handles[slug] = handle
        handle.touch(session_id)
        return handle


def release(slug: str, session_id: str) -> None:
    with _lock:
        handle = _handles.get(slug)
        if handle is not None:
            handle.users.pop(session_id, None)


def in_use_by_others(slug: str, session_id: str) -> bool:
    with _lock:
        handle = _handles.get(slug)
        return bool(handle and handle.active_users(exclude=session_id))


def _close_conns(handle: RepoHandle) -> None:
    for closer in (handle.graph.close, handle.sql_conn.close):
        try:
            closer()
        except Exception:
            pass


def _close_handle(slug: str) -> None:
    handle = _handles.pop(slug, None)
    if handle is not None:
        _close_conns(handle)


def _reaper() -> None:
    while True:
        time.sleep(60)
        cutoff = time.time() - config.REPO_IDLE_TIMEOUT_MIN * 60
        with _lock:
            for slug in _running_servers():
                handle = _handles.get(slug)
                if slug in _jobs or slug in _starting or (handle and handle.last_used() >= cutoff):
                    continue
                _close_handle(slug)
                _servers[slug].stop()


def start_reaper() -> None:
    threading.Thread(target=_reaper, daemon=True).start()


def stop_all() -> None:
    """Graph servers run in their own process group, so they'd outlive the app."""
    with _lock:
        for slug in list(_handles):
            _close_handle(slug)
        servers = list(_servers.values())
    for server in servers:
        server.stop()


# ---------------------------------------------------------------------------
# Library listing / deletion


def list_repos() -> list[dict]:
    with _db() as conn:
        rows = conn.execute("SELECT slug, repo_url, meta FROM webapp.repos ORDER BY updated_at DESC").fetchall()
    repos = []
    for slug, repo_url, meta in rows:
        job = _jobs.get(slug)
        if (job and job.kind == "ingest") or not Path(RepoPaths(slug).chunks).exists():
            continue
        repos.append({"slug": slug, "repo_url": repo_url, **meta, "in_use": in_use_by_others(slug, ""),
                      "updating": job is not None})
    return repos


def _purge(slug: str) -> None:
    """Deletes every trace of a repo: graph server + data, schema, collection, files, metadata."""
    paths = RepoPaths(slug)
    with _lock:
        _close_handle(slug)
        server = _servers.pop(slug, None)
    if server is not None:
        server.stop()
    try:
        PGVector(
            embeddings=shared_embeddings(),
            collection_name=paths.collection,
            connection=config.pgvector_engine(),
            use_jsonb=True,
        ).delete_collection()
    except Exception as e:
        print(f"⚠️  [{slug}] could not delete pgvector collection: {e}")
    try:
        with psycopg.connect(config.DATABASE_URL, autocommit=True) as conn:
            conn.execute(f'DROP SCHEMA IF EXISTS "{paths.schema}" CASCADE')
    except Exception as e:
        print(f"⚠️  [{slug}] could not drop schema: {e}")
    shutil.rmtree(paths.root, ignore_errors=True)
    try:
        _delete_meta(slug)
    except Exception as e:
        print(f"⚠️  [{slug}] could not delete metadata: {e}")


def delete_repo(slug: str, session_id: str) -> None:
    with _lock:
        if slug in _jobs:
            raise RepoBusy("Este repositório está sendo analisado agora e não pode ser excluído.")
        if in_use_by_others(slug, session_id):
            raise RepoBusy("Outro participante está usando este repositório agora. Tente excluir mais tarde.")
    _purge(slug)


# ---------------------------------------------------------------------------
# Ingest


@dataclass
class IngestJob:
    slug: str
    repo_url: str
    session_id: str
    params: dict
    on_ready: Callable[[RepoHandle], None]
    on_end: Callable[["IngestJob"], None]
    kind: str = "ingest"  # ingest | update
    stage: str = STAGES[0]
    progress: str = ""
    status: str = "running"  # running | cancelling | cancelled | error | done
    error: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def check(self) -> None:
        if self.cancel_event.is_set():
            raise Cancelled()

    def cancel(self) -> None:
        if self.status == "running":
            self.status = "cancelling"
            self.cancel_event.set()


def running_jobs() -> int:
    with _lock:
        return len(_jobs)


def start_ingest(repo_url: str, session_id: str, params: dict, on_ready, on_end, replace: bool) -> IngestJob:
    slug = slug_for(repo_url)
    with _lock:
        if len(_jobs) >= config.MAX_CONCURRENT_INGESTS:
            raise RepoBusy(
                "Outra análise de repositório está em andamento no servidor. Você pode usar um repositório já "
                "carregado agora, ou tentar analisar este em alguns minutos."
            )
        if slug in _jobs:
            raise RepoBusy("Este repositório já está sendo analisado.")
        if replace and in_use_by_others(slug, session_id):
            raise RepoBusy("Outro participante está usando este repositório agora; não é possível recarregá-lo.")
        job = IngestJob(slug=slug, repo_url=repo_url, session_id=session_id, params=params,
                        on_ready=on_ready, on_end=on_end)
        _jobs[slug] = job
    threading.Thread(target=_run_ingest, args=(job,), daemon=True).start()
    return job


def _run_ingest(job: IngestJob) -> None:
    slug, paths, p = job.slug, RepoPaths(job.slug), job.params
    try:
        # Clean slate: replaces an earlier load (main.py only gets here for an existing
        # repo when the user confirmed replacing it) and clears leftovers of a crash.
        _purge(slug)
        paths.root.mkdir(parents=True, exist_ok=True)

        job.stage = "extract"
        since = datetime.now() - timedelta(days=p["lookback_days"]) if p.get("lookback_days") else None
        repo_data = extract_repo_data(
            job.repo_url, repos_dir=paths.clone_dir, since=since,
            max_commits=p.get("max_commits"), max_prs=p.get("max_prs"), max_issues=p.get("max_issues"),
        )
        job.check()

        job.stage = "vector"
        documents = build_repo_documents(
            repo_data, DiffLimits(config.WEB_DIFF_CHARS_PER_FILE, config.WEB_DIFF_CHARS_PER_COMMIT)
        )
        save_parent_docs(documents, paths.parent_docs)
        chunks = split_documents(documents)

        def on_batch(done: int, total: int) -> None:
            job.progress = f"{done}/{total}"
            job.check()

        build_vector_store(chunks, collection_name=paths.collection, embeddings=shared_embeddings(),
                           batch_size=_EMBED_BATCH, on_batch=on_batch)
        job.progress = ""
        job.check()

        job.stage = "graph"
        with _lock:
            _make_room(slug)
        uri = _server(slug).start()
        graph_session = build_graph_store(uri=uri, auth=None)
        try:
            build_repo_graph(graph_session, repo_data)
        finally:
            graph_session.close()
        job.check()

        job.stage = "sql"
        sql_conn = build_sql_store(schema=paths.schema)
        try:
            build_repo_sql(sql_conn, repo_data)
        finally:
            sql_conn.close()
        job.check()

        job.stage = "pipelines"
        _save_meta(slug, job.repo_url, _build_meta(repo_data, p, datetime.now(timezone.utc).isoformat()))
        _save_snapshot(paths, repo_data)
        # Written last: get_meta()/list_repos() treat a repo without its chunk cache as not loaded.
        save_chunks(chunks, paths.chunks)
        shutil.rmtree(paths.clone_dir, ignore_errors=True)  # only needed during extraction
        job.check()

        handle = acquire(slug, job.session_id)
        job.status = "done"
        job.on_ready(handle)
    except Cancelled:
        _purge(slug)
        job.status = "cancelled"
    except Exception as e:
        print(f"⚠️  [{slug}] ingest failed: {e!r}")
        _purge(slug)
        job.status = "error"
        job.error = str(e)
    finally:
        with _lock:
            _jobs.pop(slug, None)
        job.on_end(job)


# ---------------------------------------------------------------------------
# Update: incremental re-ingest of a loaded repo


def _save_snapshot(paths: RepoPaths, repo_data: dict) -> None:
    tmp = paths.snapshot.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(repo_data, f)
    tmp.replace(paths.snapshot)


def _load_snapshot(paths: RepoPaths) -> Optional[dict]:
    if not paths.snapshot.exists():
        return None
    with open(paths.snapshot, "rb") as f:
        return pickle.load(f)


_CHECK_QUERY = """
query($owner: String!, $repo: String!, $since: GitTimestamp, $prs: String!, $issues: String!) {
  repository(owner: $owner, name: $repo) {
    defaultBranchRef { target { ... on Commit { history(first: 100, since: $since) { nodes { oid } } } } }
  }
  prs: search(query: $prs, type: ISSUE) { issueCount }
  issues: search(query: $issues, type: ISSUE) { issueCount }
}
"""


def _utc_z(value) -> str:
    dt = datetime.fromisoformat(value) if isinstance(value, str) else value
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def check_updates(slug: str) -> dict:
    """One cheap GitHub GraphQL call: how many commits on the default branch
    are newer than the newest loaded one, and how many PRs/issues were
    updated since the last extraction — i.e. whether an update would find
    anything. Counts are approximate (commits capped at 100; a PR/issue
    touched during the last ingest may be counted again). A repo built before
    the current repo_data.LINKS_VERSION also needs an update, to get the new
    commit/PR/issue links, even with nothing new on GitHub."""
    meta = get_meta(slug)
    if meta is None:
        raise RepoBusy("Este repositório não está mais disponível.")
    items_since = meta.get("extracted_at")
    if not items_since:  # repos loaded before meta carried it
        snapshot = _load_snapshot(RepoPaths(slug))
        items_since = snapshot["extracted_at"] if snapshot else (meta.get("updated_at") or meta["loaded_at"])
    latest = meta.get("latest_commit")
    owner, repo = parse_owner_repo(meta["repo_url"])
    since_q = _utc_z(items_since)
    data = graphql_request(_CHECK_QUERY, {
        "owner": owner, "repo": repo,
        "since": _utc_z(latest["date"]) if latest else since_q,
        "prs": f"repo:{owner}/{repo} is:pr updated:>{since_q}",
        "issues": f"repo:{owner}/{repo} is:issue updated:>{since_q}",
    }, config.GITHUB_TOKEN)
    branch = (data["repository"] or {}).get("defaultBranchRef") or {}
    nodes = ((branch.get("target") or {}).get("history") or {}).get("nodes") or []
    commits = sum(1 for n in nodes if not latest or n["oid"] != latest["hash"])
    result = {"commits": commits, "commits_capped": len(nodes) >= 100,
              "pull_requests": data["prs"]["issueCount"], "issues": data["issues"]["issueCount"]}
    result["links_outdated"] = meta.get("links_version") != LINKS_VERSION
    result["has_updates"] = result["links_outdated"] or any(result[k] for k in ("commits", "pull_requests", "issues"))
    return result


def start_update(slug: str, session_id: str, on_ready, on_end) -> IngestJob:
    with _lock:
        meta = get_meta(slug)
        if meta is None:
            raise RepoBusy("Este repositório não está mais disponível.")
        if len(_jobs) >= config.MAX_CONCURRENT_INGESTS:
            raise RepoBusy(
                "Outra análise de repositório está em andamento no servidor. Tente atualizar em alguns minutos."
            )
        if slug in _jobs:
            raise RepoBusy("Este repositório já está sendo analisado.")
        if slug in _starting or in_use_by_others(slug, session_id):
            raise RepoBusy("Outro participante está usando este repositório agora; não é possível atualizá-lo.")
        job = IngestJob(slug=slug, repo_url=meta["repo_url"], session_id=session_id, params=meta.get("params") or {},
                        on_ready=on_ready, on_end=on_end, kind="update")
        _jobs[slug] = job
        # Its pipelines hold the old BM25 corpus/parent docs in memory; rebuilt by acquire() at the end.
        _close_handle(slug)
    threading.Thread(target=_run_update, args=(job, meta), daemon=True).start()
    return job


def _rebuild_graph_and_sql(slug: str, paths: RepoPaths, repo_data: dict, job: Optional[IngestJob] = None) -> None:
    with _lock:
        _make_room(slug)
    graph_session = build_graph_store(uri=_server(slug).start(), auth=None)
    try:
        build_repo_graph(graph_session, repo_data)
    finally:
        graph_session.close()
    if job is not None:
        job.stage = "sql"
    sql_conn = build_sql_store(schema=paths.schema)
    try:
        build_repo_sql(sql_conn, repo_data)
    finally:
        sql_conn.close()


def _run_update(job: IngestJob, meta: dict) -> None:
    """Same stages as _run_ingest(), but only new/changed chunks are embedded
    (the slow part) and nothing is purged on failure: the repo stays usable as
    it was. Graph and SQL are rebuilt from the merged data — seconds, and
    simpler than patching contributor aggregates/bug links in place.

    Cancellation is only honoured during extract/vector, before the old graph
    and tables are touched; until then, rolling back = deleting the chunks
    this run added. A repo loaded before snapshots existed has nothing to
    merge into, so its first update re-extracts with the original parameters
    (embeddings are still reused)."""
    slug, paths, p = job.slug, RepoPaths(job.slug), job.params
    previous = None
    added_ids: list[str] = []
    vector_store = None
    touched_graph = False
    try:
        previous = _load_snapshot(paths)

        job.stage = "extract"
        if previous is not None:
            repo_data = update_repo_data(
                job.repo_url, previous, repos_dir=paths.clone_dir,
                max_commits=p.get("max_commits"), max_prs=p.get("max_prs"), max_issues=p.get("max_issues"),
            )
        else:
            since = datetime.now() - timedelta(days=p["lookback_days"]) if p.get("lookback_days") else None
            repo_data = extract_repo_data(
                job.repo_url, repos_dir=paths.clone_dir, since=since,
                max_commits=p.get("max_commits"), max_prs=p.get("max_prs"), max_issues=p.get("max_issues"),
            )
        job.check()

        job.stage = "vector"
        documents = build_repo_documents(
            repo_data, DiffLimits(config.WEB_DIFF_CHARS_PER_FILE, config.WEB_DIFF_CHARS_PER_COMMIT)
        )
        chunks = split_documents(documents)

        def on_batch(done: int, total: int) -> None:
            job.progress = f"{done}/{total}"
            job.check()

        vector_store, added_ids, stale_ids = sync_vector_store(
            chunks, collection_name=paths.collection, embeddings=shared_embeddings(),
            batch_size=_EMBED_BATCH, on_batch=on_batch,
        )
        job.progress = ""
        job.check()

        # Before touched_graph: with every server slot in use this raises, and
        # the rollback below would hit the same error and purge an intact repo.
        with _lock:
            _make_room(slug)

        # No cancellation from here on: the old graph/tables get replaced.
        touched_graph = True
        job.stage = "graph"
        _rebuild_graph_and_sql(slug, paths, repo_data, job)

        job.stage = "pipelines"
        if stale_ids:
            vector_store.delete(ids=stale_ids)
        added_ids = []  # committed
        save_parent_docs(documents, paths.parent_docs)
        _save_snapshot(paths, repo_data)
        save_chunks(chunks, paths.chunks)
        _save_meta(slug, job.repo_url, _build_meta(
            repo_data, p, meta.get("loaded_at") or "", datetime.now(timezone.utc).isoformat()
        ))
        shutil.rmtree(paths.clone_dir, ignore_errors=True)

        handle = acquire(slug, job.session_id)
        job.status = "done"
        job.on_ready(handle)
    except Exception as e:
        cancelled = isinstance(e, Cancelled)
        if not cancelled:
            print(f"⚠️  [{slug}] update failed: {e!r}")
        try:
            if added_ids and vector_store is not None:
                vector_store.delete(ids=added_ids)
            if touched_graph:
                if previous is None:
                    raise RuntimeError("no snapshot to restore the graph/tables from")
                _rebuild_graph_and_sql(slug, paths, previous)
        except Exception as rollback_error:
            # Stores no longer match each other; better gone than silently inconsistent.
            print(f"⚠️  [{slug}] rollback failed ({rollback_error!r}); removing the repo")
            _purge(slug)
        shutil.rmtree(paths.clone_dir, ignore_errors=True)
        job.status = "cancelled" if cancelled else "error"
        job.error = "" if cancelled else str(e)
    finally:
        with _lock:
            _jobs.pop(slug, None)
        job.on_end(job)
