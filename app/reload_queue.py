"""
Admin-triggered reload of the whole library (or some repos): each repo is
re-ingested from scratch, one after another, with the parameters it was
originally loaded with — e.g. to give repos loaded before snapshots existed
(see repo_store._run_update) a snapshot. Runs inside the web app process on
purpose: only this process knows which graph servers are running, which
repos are in use and how many ingests are going, so a separate script would
race it for the same Neo4j data dirs.

A repo that's in use, or blocked by another ingest, is waited for, not
skipped. Like "Analisar novamente", a reload purges the old load first, so a
repo whose re-ingest fails twice is gone from the library (its URL and
params stay in the status for a manual retry). State is in memory only: a
restart stops the queue; repos already reloaded stay reloaded.
"""
import threading
import time
from datetime import datetime, timezone
from typing import Optional

from app import repo_store
from app.repo_store import RepoBusy

_SESSION_ID = "admin-reload"
_WAIT_S = 30
_ATTEMPTS = 2

_lock = threading.Lock()
_state: dict = {"running": False, "items": []}


def status() -> dict:
    with _lock:
        return {"running": _state["running"], "items": [dict(item) for item in _state["items"]]}


def start(slugs: Optional[list[str]] = None, params: Optional[dict] = None,
          overrides: Optional[dict[str, dict]] = None) -> dict:
    """params/overrides: changes to the repos' original extraction params,
    for all of them / per slug (per slug wins)."""
    params, overrides = params or {}, overrides or {}
    with _lock:
        if _state["running"]:
            raise RepoBusy("Uma recarga da biblioteca já está em andamento.")
        repos = repo_store.list_repos()
        missing = (set(slugs or []) | set(overrides)) - {r["slug"] for r in repos}
        if missing:
            raise ValueError(f"Repositórios não encontrados: {', '.join(sorted(missing))}")
        if slugs:
            repos = [r for r in repos if r["slug"] in slugs]
        # Captured now: the purge at the start of each re-ingest deletes the metadata.
        _state["items"] = [
            {"slug": r["slug"], "repo_url": r["repo_url"],
             "params": {**(r.get("params") or {}), **params, **overrides.get(r["slug"], {})},
             "status": "queued", "error": "", "counts_before": r.get("counts"), "counts_after": None,
             "started_at": None, "finished_at": None}
            for r in repos
        ]
        _state["running"] = True
    threading.Thread(target=_run, daemon=True).start()
    return status()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ingest_once(item: dict) -> "repo_store.IngestJob":
    """Starts the re-ingest as soon as the repo/server allow it, then waits for it to end."""
    ended = threading.Event()
    while True:
        try:
            job = repo_store.start_ingest(
                item["repo_url"], _SESSION_ID, item["params"],
                # Not a participant: don't keep the repo marked as in use afterwards.
                on_ready=lambda handle: repo_store.release(handle.slug, _SESSION_ID),
                on_end=lambda job: ended.set(),
                replace=True,
            )
            break
        except RepoBusy as e:
            item["status"] = f"waiting: {e}"
            time.sleep(_WAIT_S)
    item["status"] = "running"
    while not ended.wait(5):
        item["stage"] = job.stage
        item["progress"] = job.progress
    return job


def _run() -> None:
    try:
        for item in _state["items"]:
            item["started_at"] = _now()
            for attempt in range(1, _ATTEMPTS + 1):
                print(f"🔁 [{item['slug']}] reload, attempt {attempt}/{_ATTEMPTS}")
                job = _ingest_once(item)
                if job.status == "done":
                    break
                item["error"] = job.error or job.status
                print(f"⚠️  [{item['slug']}] reload attempt {attempt} ended as {job.status}: {job.error}")
            item.pop("stage", None)
            item.pop("progress", None)
            item["finished_at"] = _now()
            if job.status == "done":
                item["status"], item["error"] = "done", ""
                item["counts_after"] = (repo_store.get_meta(item["slug"]) or {}).get("counts")
            else:
                item["status"] = "failed"
    finally:
        with _lock:
            _state["running"] = False
