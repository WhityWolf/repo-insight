"""
FastAPI backend for the blind pairwise RAG comparison chat: each question is
answered by two pipelines drawn from config.ARENA_PIPELINES (balanced across
pairs), shown unlabeled as "A" and "B", and the participant votes A / B /
tie / both bad. Participants log in (app/users.py) and pick one of the repos
assigned to their account; admins can also analyse new repos (cancellable
ingest), update and delete them (app/repo_store.py).
See CLAUDE.md's "Web app" section for the full design rationale and
sugestoes_tcc.md (suggestion 16) for why pairs instead of all five answers.
"""
import os
import sys
from pathlib import Path

# repo_insight's modules use flat imports (import config, from query import ...)
# — this must happen before any import that transitively pulls them in
# (app.repo_store, app.pipelines), matching this project's existing convention.
_SRC_DIR = Path(__file__).resolve().parent.parent / "src" / "repo_insight"
sys.path.insert(0, str(_SRC_DIR))

import itertools
import json
import random
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Literal, Optional

import torch

# PyTorch defaults to one thread per *physical* core, which on a 2-vCPU cloud VM
# (1 core + hyperthread) means a single thread for bge-m3 embedding — the
# slowest ingest step — and it ignored OMP_NUM_THREADS in the Docker image.
# Use every logical CPU unless TORCH_NUM_THREADS says otherwise.
torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS") or os.cpu_count() or 1))

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
from app import reload_queue, repo_store, update_queue, users
from app.repo_store import STAGES, RepoBusy
from app.sessions import SessionState, drop_session, get_or_create_session, new_session_id
from app.votes import append_vote, load_votes, votes_csv

STATIC_DIR = Path(__file__).resolve().parent / "static"
SESSION_COOKIE = "session_id"
ALL_PIPELINES = ["vector", "graph", "sql", "hybrid", "adaptive"]

_unknown = set(config.ARENA_PIPELINES) - set(ALL_PIPELINES)
if _unknown or len(set(config.ARENA_PIPELINES)) < 2:
    raise RuntimeError(f"ARENA_PIPELINES needs at least two of {ALL_PIPELINES}; got {config.ARENA_PIPELINES}")

# Fed into the answer prompts' conversation history when the participant rated both answers bad.
_BOTH_BAD_NOTE = "(The user rated both candidate answers to this question as inadequate.)"

app = FastAPI(title="Repo Insight")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class _Denied(Exception):
    def __init__(self, message: str, status_code: int, code: str):
        self.message, self.status_code, self.code = message, status_code, code


@app.exception_handler(_Denied)
def _denied_handler(_request: Request, exc: _Denied) -> JSONResponse:
    return JSONResponse({"error": exc.message, "code": exc.code}, status_code=exc.status_code)

_executor = ThreadPoolExecutor(max_workers=config.CHAT_MAX_WORKERS)


@app.on_event("startup")
def _startup() -> None:
    repo_store.start_reaper()


@app.on_event("shutdown")
def _shutdown() -> None:
    repo_store.stop_all()


class _PairScheduler:
    """Picks the least-shown pipeline pair (ties broken at random), so every
    pair accumulates comparisons at the same rate — what a Bradley-Terry/Elo
    ranking over pairwise votes needs. Counts are seeded from the votes
    already recorded, so balance survives server restarts."""

    def __init__(self, pipelines: list[str]):
        self._counts = {frozenset(p): 0 for p in itertools.combinations(pipelines, 2)}
        self._lock = threading.Lock()
        self._seeded = False

    def _seed(self) -> None:
        for vote in load_votes():
            if vote.get("test_mode"):
                continue
            key = frozenset((vote["pipeline_a"], vote["pipeline_b"]))
            if key in self._counts:
                self._counts[key] += 1
        self._seeded = True

    def next_pair(self, count: bool = True) -> list[str]:
        """`count=False` (test mode) picks a pair without affecting the balance."""
        with self._lock:
            if not self._seeded:
                self._seed()
            fewest = min(self._counts.values())
            key = random.choice([k for k, n in self._counts.items() if n == fewest])
            if count:
                self._counts[key] += 1
        # Fixed ARENA_PIPELINES order here; /api/chat shuffles left/right.
        return [p for p in config.ARENA_PIPELINES if p in key]


_pairs = _PairScheduler(config.ARENA_PIPELINES)


def _session_from_request(request: Request, response: Response) -> SessionState:
    session_id = request.cookies.get(SESSION_COOKIE)
    if not session_id:
        session_id = new_session_id()
        response.set_cookie(SESSION_COOKIE, session_id, httponly=True, samesite="lax")
    return get_or_create_session(session_id)


def _require_user(request: Request, response: Response, admin: bool = False,
                  allow_pending_password: bool = False) -> SessionState:
    """The caller's session, if logged in (and an admin, when `admin`). An
    account still on its initial/reset password can only change it."""
    session = _session_from_request(request, response)
    if session.user is None:
        raise _Denied("Faça login para continuar.", 401, "auth")
    if session.user.must_change_password and not allow_pending_password:
        raise _Denied("Troque sua senha para continuar.", 403, "must_change_password")
    if admin and not session.user.is_admin:
        raise _Denied("Apenas administradores podem fazer isso.", 403, "forbidden")
    return session


def _refresh_user(session: SessionState) -> None:
    """Re-reads the account, so repo assignments changed via the CLI apply
    without a new login (and a deleted account is logged out)."""
    try:
        user = users.get_user(session.user.username)
    except Exception as e:
        print(f"⚠️  could not refresh user {session.user.username}: {e}")
        return
    if user is None:
        session.user = None
        raise _Denied("Sua conta não existe mais. Fale com o responsável pela pesquisa.", 401, "auth")
    session.user = user


class _LoginThrottle:
    """Slows down password guessing: after MAX failures for a login within
    WINDOW seconds, that login is refused until the window passes."""

    MAX, WINDOW = 8, 600

    def __init__(self):
        self._fails: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, key: str) -> list[float]:
        now = time.time()
        fails = [t for t in self._fails.get(key, []) if now - t < self.WINDOW]
        self._fails[key] = fails
        return fails

    def blocked(self, key: str) -> bool:
        with self._lock:
            return len(self._recent(key)) >= self.MAX

    def fail(self, key: str) -> None:
        with self._lock:
            self._recent(key).append(time.time())

    def clear(self, key: str) -> None:
        with self._lock:
            self._fails.pop(key, None)


_throttle = _LoginThrottle()


def _error(message: str, status_code: int, code: str = "", **extra) -> JSONResponse:
    return JSONResponse({"error": message, "code": code, **extra}, status_code=status_code)


class IngestParams(BaseModel):
    lookback_days: Optional[int] = Field(default=None, ge=1, le=3650)
    max_commits: Optional[int] = Field(default=None, ge=1, le=5000)
    max_prs: Optional[int] = Field(default=None, ge=1, le=5000)
    max_issues: Optional[int] = Field(default=None, ge=1, le=2000)


class IngestRequest(IngestParams):
    repo_url: str
    # Re-analyse a repo that is already in the library (replacing it).
    replace: bool = False


class SelectRequest(BaseModel):
    slug: str


class TestModeRequest(BaseModel):
    enabled: bool


class PasswordRequest(BaseModel):
    current: str = Field(max_length=200)
    new: str = Field(max_length=200)


class LoginRequest(BaseModel):
    login: str = Field(max_length=100)
    password: str = Field(max_length=200)


class ReloadRequest(BaseModel):
    slugs: Optional[list[str]] = None  # default: the whole library
    # Override the repos' original params — `params` for all of them, `overrides` per slug
    # (wins over `params`). Only the fields given change; an explicit null = config.py default.
    params: Optional[IngestParams] = None
    overrides: dict[str, IngestParams] = {}


class ChatRequest(BaseModel):
    message: str = Field(max_length=2000)


class VoteRequest(BaseModel):
    turn_id: str
    verdict: Literal["a", "b", "tie", "both_bad"]
    reason: Optional[str] = Field(default=None, max_length=2000)  # optional "why", free text


class EndRequest(BaseModel):
    delete_repo: bool = False


def _answer_cards(pending: dict) -> list[dict]:
    # The pipeline name is only ever sent for an admin's test-mode question; otherwise the comparison is blind.
    test = pending.get("test_mode", False)
    return [
        {"id": display_id, "text": pending["answers"][pipeline], "pipeline": pipeline if test else None}
        for display_id, pipeline in pending["mapping"].items()
    ]


def _repo_info(slug: str) -> Optional[dict]:
    if not slug:
        return None
    try:
        return repo_store.get_meta(slug)
    except Exception as e:
        print(f"⚠️  could not read repo metadata for {slug}: {e}")
        return None


def _select_in_background(session: SessionState, slug: str) -> None:
    def run():
        try:
            repo_store.acquire(slug, session.session_id)
            session.status = "ready"
        except RepoBusy as e:
            session.status = "error"
            session.error_message = str(e)
        except Exception as e:
            print(f"⚠️  [{slug}] could not open repo: {e!r}")
            session.status = "error"
            session.error_message = f"Não foi possível abrir o repositório ({type(e).__name__})."

    threading.Thread(target=run, daemon=True).start()


@app.get("/")
def index(request: Request, response: Response):
    _session_from_request(request, response)  # ensures the cookie gets set on first load
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/api/login")
def login(body: LoginRequest, request: Request, response: Response):
    key = body.login.strip().lower()
    if _throttle.blocked(key):
        return _error("Muitas tentativas. Aguarde alguns minutos e tente de novo.", 429)
    try:
        user = users.authenticate(body.login, body.password)
    except Exception as e:
        print(f"⚠️  login failed (database): {e!r}")
        return _error("Não foi possível verificar o login agora. Tente novamente em instantes.", 503)
    if user is None:
        _throttle.fail(key)
        return _error("Usuário ou senha incorretos.", 401, "bad_credentials")
    _throttle.clear(key)
    # A fresh session id on every login (no reuse of a pre-login cookie).
    old_id = request.cookies.get(SESSION_COOKIE)
    if old_id:
        old = drop_session(old_id)
        if old and old.repo_slug:
            repo_store.release(old.repo_slug, old.session_id)
    session_id = new_session_id()
    response.set_cookie(SESSION_COOKIE, session_id, httponly=True, samesite="lax")
    get_or_create_session(session_id).user = user
    return {"ok": True, "user": user.public()}


@app.post("/api/password")
def change_password(body: PasswordRequest, request: Request, response: Response):
    session = _require_user(request, response, allow_pending_password=True)
    key = "pw:" + session.user.username
    if _throttle.blocked(key):
        return _error("Muitas tentativas. Aguarde alguns minutos e tente de novo.", 429)
    try:
        problem = users.change_password(session.user.username, body.current, body.new)
    except Exception as e:
        print(f"⚠️  password change failed (database): {e!r}")
        return _error("Não foi possível trocar a senha agora. Tente novamente em instantes.", 503)
    if problem:
        if problem.startswith("A senha atual"):
            _throttle.fail(key)
        return _error(problem, 400)
    session.user.must_change_password = False
    return {"ok": True, "user": session.user.public()}


@app.post("/api/logout")
def logout(request: Request, response: Response):
    session_id = request.cookies.get(SESSION_COOKIE)
    session = drop_session(session_id) if session_id else None
    if session and session.repo_slug:
        repo_store.release(session.repo_slug, session.session_id)
    response.delete_cookie(SESSION_COOKIE)
    return {"ok": True}


@app.get("/api/session")
def get_session(request: Request, response: Response):
    session = _session_from_request(request, response)
    if session.user is None:
        return {"status": "anonymous", "user": None, "contact_email": config.CONTACT_EMAIL}
    pending_turn = None
    if session.pending:
        # Only one turn can be pending at a time (chat is blocked while pending) — restoring
        # it here lets the frontend re-render the answer cards after a page reload instead of
        # being stuck with a disabled input and no cards to vote on.
        turn_id, pending = next(iter(session.pending.items()))
        pending_turn = {"turn_id": turn_id, "question": pending["question"], "answers": _answer_cards(pending)}
    job = session.job
    return {
        "status": session.status,
        "stage": job.stage if job else "",
        "progress": job.progress if job else "",
        "cancelling": bool(job and job.status == "cancelling"),
        "stages": STAGES,
        "error_message": session.error_message,
        "ingesting_repo": job.repo_url if job else "",
        "job_kind": job.kind if job else "",
        "repo": _repo_info(session.repo_slug) if session.status == "ready" else None,
        "user": session.user.public(),
        "test_mode": session.test_mode,
        "contact_email": config.CONTACT_EMAIL,
        "ingest_busy": session.status != "ingesting" and repo_store.running_jobs() >= config.MAX_CONCURRENT_INGESTS,
        "history": session.history,
        "pending_turn": pending_turn,
    }


@app.get("/api/repos")
def list_repos(request: Request, response: Response):
    session = _require_user(request, response)
    _refresh_user(session)
    return {"repos": [r for r in repo_store.list_repos() if session.user.can_use(r["slug"])]}


@app.post("/api/ingest")
def ingest(body: IngestRequest, request: Request, response: Response):
    session = _require_user(request, response, admin=True)
    repo_url = body.repo_url.strip()
    try:
        slug = repo_store.slug_for(repo_url)
    except ValueError as e:
        return _error(str(e), 400)
    if session.status in ("ingesting", "loading"):
        return _error("Esta sessão já está carregando um repositório.", 409)

    existing = repo_store.get_meta(slug)
    if existing and not body.replace:
        return _error("Este repositório já está carregado.", 409, code="exists", repo=existing)

    params = {
        "lookback_days": body.lookback_days,
        "max_commits": body.max_commits,
        "max_prs": body.max_prs,
        "max_issues": body.max_issues,
    }
    return _start_job(
        session,
        lambda on_ready, on_end: repo_store.start_ingest(
            repo_url, session.session_id, params, on_ready, on_end, body.replace
        ),
    )


def _require_repo_access(session: SessionState, slug: str) -> None:
    _refresh_user(session)
    if not session.user.can_use(slug):
        raise _Denied("Você não tem acesso a este repositório.", 403, "forbidden")


@app.get("/api/repos/{slug}/check")
def check_repo_updates(slug: str, request: Request, response: Response):
    """Whether GitHub has anything newer than what is loaded (see repo_store.check_updates)."""
    session = _require_user(request, response)
    _require_repo_access(session, slug)
    try:
        return repo_store.check_updates(slug)
    except RepoBusy as e:
        return _error(str(e), 404)
    except Exception as e:
        print(f"⚠️  [{slug}] update check failed: {e!r}")
        return _error("Não foi possível consultar o GitHub agora.", 502, "check_failed")


@app.post("/api/repos/{slug}/update")
def update_repo(slug: str, request: Request, response: Response):
    """Adds the repo's new commits and new/updated PRs and issues to what is
    already loaded, embedding only the chunks that changed. Students may
    update the repos assigned to them."""
    session = _require_user(request, response)
    _require_repo_access(session, slug)
    if session.status in ("ingesting", "loading"):
        return _error("Esta sessão já está carregando um repositório.", 409)
    if repo_store.get_meta(slug) is None:
        return _error("Este repositório não está mais disponível.", 404)
    return _start_job(
        session,
        lambda on_ready, on_end: repo_store.start_update(slug, session.session_id, on_ready, on_end),
    )


def _start_job(session: SessionState, start) -> dict:
    """Shared by ingest and update: the session follows the job and lands in the chat when it's done."""

    def on_ready(handle) -> None:
        session.repo_slug = handle.slug
        session.status = "ready"
        session.touch()

    def on_end(job) -> None:
        # The job can finish before start() even returns (e.g. instant failure).
        if session.job not in (None, job):
            return
        session.job = None
        if job.status == "cancelled":
            session.status = "idle"
        elif job.status == "error":
            session.status = "error"
            session.error_message = job.error or (
                "Falha ao atualizar o repositório." if job.kind == "update" else "Falha ao analisar o repositório."
            )

    if session.repo_slug:
        repo_store.release(session.repo_slug, session.session_id)
    session.reset()
    session.status = "ingesting"
    session.touch()
    try:
        job = start(on_ready, on_end)
    except RepoBusy as e:
        session.status = "idle"
        return _error(str(e), 409, code="busy")
    if job.status in ("running", "cancelling"):
        session.job = job
    return {"status": "started"}


@app.post("/api/ingest/cancel")
def cancel_ingest(request: Request, response: Response):
    session = _require_user(request, response)
    if session.status != "ingesting" or session.job is None:
        return _error("Nenhuma análise em andamento nesta sessão.", 409)
    session.job.cancel()
    return {"ok": True}


@app.post("/api/select")
def select(body: SelectRequest, request: Request, response: Response):
    session = _require_user(request, response)
    _require_repo_access(session, body.slug)
    if session.status in ("ingesting", "loading"):
        return _error("Esta sessão já está carregando um repositório.", 409)
    if repo_store.get_meta(body.slug) is None:
        return _error("Este repositório não está mais disponível.", 404)
    if session.repo_slug:
        repo_store.release(session.repo_slug, session.session_id)
    session.reset()
    session.repo_slug = body.slug
    session.status = "loading"
    session.touch()
    _select_in_background(session, body.slug)
    return {"status": "loading"}


@app.post("/api/chat")
def chat(body: ChatRequest, request: Request, response: Response):
    session = _require_user(request, response)

    if session.status != "ready":
        return _error("A sessão ainda não está pronta para conversar.", 409)
    if session.pending:
        return _error("Avalie as respostas da pergunta anterior antes de continuar.", 409)

    question = body.message.strip()
    if not question:
        return _error("Mensagem vazia.", 400)

    try:
        # Cheap when the repo is open; restarts its graph server if it was stopped while idle.
        handle = repo_store.acquire(session.repo_slug, session.session_id)
    except RepoBusy as e:
        return _error(str(e), 409, code="busy")
    except Exception as e:
        # Graph server / Postgres unavailable — say so instead of a bare 500.
        print(f"⚠️  [{session.repo_slug}] could not open repo: {e!r}")
        return _error("Não foi possível abrir o repositório agora (falha de conexão com o banco). Tente novamente em instantes.", 503)

    session.touch()
    history = session.history
    test = session.test_mode and session.user.is_admin
    pair = _pairs.next_pair(count=not test)
    futures = {pipeline: _executor.submit(handle.ask[pipeline], question, history) for pipeline in pair}
    answers = {}
    for pipeline, future in futures.items():
        try:
            answers[pipeline] = future.result()
        except Exception as e:
            # Shown to the participant like any other answer — a pipeline failing is a
            # legitimate (bad) outcome to vote on, not a reason to drop the turn.
            print(f"⚠️  [{pipeline}] failed: {e!r}")
            answers[pipeline] = f"Não foi possível gerar esta resposta (erro interno: {type(e).__name__})."

    # Randomize left/right; which pipeline is which is never revealed (except in an admin's test mode).
    if not test:
        random.shuffle(pair)
    mapping = dict(zip(["a", "b"], pair))

    turn_id = uuid.uuid4().hex
    pending = {"question": question, "mapping": mapping, "answers": answers, "test_mode": test}
    with session.lock:
        session.pending[turn_id] = pending
    session.touch()
    handle.touch(session.session_id)

    return {"turn_id": turn_id, "answers": _answer_cards(pending)}


@app.post("/api/vote")
def vote(body: VoteRequest, request: Request, response: Response):
    session = _require_user(request, response)

    with session.lock:
        pending = session.pending.pop(body.turn_id, None)
    if pending is None:
        return _error("Rodada não encontrada (já avaliada ou expirada).", 404)

    mapping = pending["mapping"]
    chosen = mapping.get(body.verdict)  # None for tie / both_bad
    repo = _repo_info(session.repo_slug) or {}
    append_vote(
        participant=session.user.participant_id or "unknown",
        from_admin=session.user.is_admin,
        test_mode=pending.get("test_mode", False),
        session_id=session.session_id,
        turn=len(session.history) + 1,
        repo=repo.get("full_name", ""),
        repo_commit=(repo.get("latest_commit") or {}).get("hash"),
        question=pending["question"],
        pipeline_a=mapping["a"],
        answer_a=pending["answers"][mapping["a"]],
        pipeline_b=mapping["b"],
        answer_b=pending["answers"][mapping["b"]],
        verdict=body.verdict,
        chosen_pipeline=chosen,
        reason=(body.reason or "").strip() or None,
    )

    # The conversation continues from the preferred answer; on a tie, from answer A.
    if body.verdict == "both_bad":
        answer = _BOTH_BAD_NOTE
    else:
        answer = pending["answers"][chosen or mapping["a"]]
    session.history.append({"question": pending["question"], "answer": answer, "verdict": body.verdict})
    session.touch()
    return {"ok": True, "answer": answer}


@app.delete("/api/repos/{slug}")
def delete_repo(slug: str, request: Request, response: Response):
    session = _require_user(request, response, admin=True)
    try:
        repo_store.delete_repo(slug, session.session_id)
    except RepoBusy as e:
        return _error(str(e), 409, code="busy")
    if session.repo_slug == slug:
        session.reset()
    return {"ok": True}


@app.post("/api/end")
def end(body: EndRequest, request: Request, response: Response):
    """Participant finished: drops the conversation (votes are kept) and,
    if an admin asked, deletes the repo they used from the library. The user
    stays logged in, under a new session id, so the next conversation is
    recorded as a separate session."""
    session = _require_user(request, response)
    if session.status == "ingesting":
        return _error("Cancele a análise em andamento antes de encerrar a sessão.", 409)
    slug = session.repo_slug
    warning = ""
    if slug:
        repo_store.release(slug, session.session_id)
        if body.delete_repo and session.user.is_admin:
            try:
                repo_store.delete_repo(slug, session.session_id)
            except RepoBusy as e:
                warning = str(e)
    drop_session(session.session_id)
    session_id = new_session_id()
    response.set_cookie(SESSION_COOKIE, session_id, httponly=True, samesite="lax")
    new = get_or_create_session(session_id)
    new.user, new.test_mode = session.user, session.test_mode
    return {"ok": True, "warning": warning}


@app.post("/api/test-mode")
def set_test_mode(body: TestModeRequest, request: Request, response: Response):
    session = _require_user(request, response, admin=True)
    session.test_mode = body.enabled
    return {"test_mode": session.test_mode}


@app.get("/api/admin/votes-data")
def admin_votes_data(request: Request, response: Response):
    """All votes for the admin page (logged-in admin session instead of ADMIN_TOKEN)."""
    _require_user(request, response, admin=True)
    return {"votes": load_votes(), "pipelines": config.ARENA_PIPELINES}


@app.get("/api/admin/votes.csv")
def admin_votes_csv_download(request: Request, response: Response):
    _require_user(request, response, admin=True)
    return PlainTextResponse(votes_csv(load_votes()), media_type="text/csv; charset=utf-8",
                             headers={"Content-Disposition": 'attachment; filename="votos.csv"'})


@app.post("/api/admin/update-all")
def admin_update_all(request: Request, response: Response):
    """Incremental update of every library repo, one after another — see app/update_queue.py."""
    _require_user(request, response, admin=True)
    try:
        return update_queue.start()
    except RepoBusy as e:
        return _error(str(e), 409, code="busy")


@app.get("/api/admin/update-all")
def admin_update_all_status(request: Request, response: Response):
    _require_user(request, response, admin=True)
    return update_queue.status()


def _is_admin(token: str) -> bool:
    admin_token = os.getenv("ADMIN_TOKEN")
    return bool(admin_token) and token == admin_token


@app.post("/api/admin/reload")
def admin_reload(token: str = "", body: Optional[ReloadRequest] = None):
    """Re-ingests the library (or body.slugs) from scratch, one repo after
    another, with each repo's original parameters — see app/reload_queue.py."""
    if not _is_admin(token):
        return _error("Not authorized.", 403)
    try:
        body = body or ReloadRequest()
        return reload_queue.start(
            body.slugs,
            body.params.model_dump(exclude_unset=True) if body.params else {},
            {slug: p.model_dump(exclude_unset=True) for slug, p in body.overrides.items()},
        )
    except RepoBusy as e:
        return _error(str(e), 409, code="busy")
    except ValueError as e:
        return _error(str(e), 404)


@app.get("/api/admin/reload")
def admin_reload_status(token: str = ""):
    if not _is_admin(token):
        return _error("Not authorized.", 403)
    return reload_queue.status()


@app.get("/api/admin/votes")
def admin_votes(token: str = "", format: Literal["ndjson", "csv"] = "ndjson"):
    if not _is_admin(token):
        return _error("Not authorized.", 403)
    votes = load_votes()
    if format == "csv":
        return PlainTextResponse(votes_csv(votes), media_type="text/csv; charset=utf-8",
                                 headers={"Content-Disposition": 'attachment; filename="votos.csv"'})
    lines = "".join(json.dumps(v, ensure_ascii=False) + "\n" for v in votes)
    return PlainTextResponse(lines, media_type="application/x-ndjson")
