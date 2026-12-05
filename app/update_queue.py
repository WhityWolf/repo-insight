"""
Admin button "Atualizar todos": incremental update of every library repo, one
after another (see repo_store._run_update). Repos with nothing new on GitHub
are not touched. A repo someone used within REPO_IDLE_TIMEOUT_MIN is skipped
and reported, so the button can't pull a repo out from under a participant;
press it again later to catch those. Waits, rather than skips, when another
ingest holds the slot. A failed update leaves its repo as it was and the queue
moves on. State is in memory only: a restart stops the queue.
"""
import threading
import time

from app import reload_queue, repo_store
from app.repo_store import RepoBusy

_SESSION_ID = "admin-update-all"
_WAIT_S = 10

_lock = threading.Lock()
_state: dict = {"running": False, "items": []}


def status() -> dict:
    with _lock:
        return {"running": _state["running"], "items": [dict(item) for item in _state["items"]]}


def start() -> dict:
    if reload_queue.status()["running"]:
        raise RepoBusy("Uma recarga da biblioteca está em andamento. Tente de novo quando ela terminar.")
    with _lock:
        if _state["running"]:
            raise RepoBusy("A atualização de todos os repositórios já está em andamento.")
        _state["items"] = [
            {"slug": r["slug"], "full_name": r["full_name"], "status": "queued", "stage": "", "progress": "", "error": ""}
            for r in repo_store.list_repos()
        ]
        _state["running"] = True
    threading.Thread(target=_run, daemon=True).start()
    return status()


def _has_updates(slug: str) -> bool:
    try:
        return repo_store.check_updates(slug)["has_updates"]
    except RepoBusy:
        raise
    except Exception as e:
        # Same choice as the single-repo button: a failed check doesn't block the update.
        print(f"⚠️  [{slug}] update check failed, updating anyway: {e!r}")
        return True


def _update(item: dict) -> None:
    slug = item["slug"]
    item["status"] = "checking"
    if not _has_updates(slug):
        item["status"] = "up_to_date"
        return

    ended = threading.Event()
    while True:
        if repo_store.get_meta(slug) is None:
            raise RepoBusy("Este repositório não está mais disponível.")
        if repo_store.in_use_by_others(slug, _SESSION_ID):
            item["status"] = "in_use"
            return
        try:
            job = repo_store.start_update(
                slug, _SESSION_ID,
                # Not a participant: don't keep the repo marked as in use afterwards.
                on_ready=lambda handle: repo_store.release(handle.slug, _SESSION_ID),
                on_end=lambda job: ended.set(),
            )
            break
        except RepoBusy:
            item["status"] = "waiting"
            time.sleep(_WAIT_S)

    item["status"] = "running"
    while not ended.wait(2):
        item["stage"], item["progress"] = job.stage, job.progress
    item["stage"], item["progress"] = "", ""
    if job.status == "done":
        item["status"] = "done"
    else:
        item["status"], item["error"] = "failed", job.error or job.status


def _run() -> None:
    try:
        for item in _state["items"]:
            print(f"🔁 [{item['slug']}] update-all")
            try:
                _update(item)
            except Exception as e:
                print(f"⚠️  [{item['slug']}] update-all failed: {e!r}")
                item["status"], item["error"] = "failed", str(e)
    finally:
        with _lock:
            _state["running"] = False
