"""
Per-browser session state for the web app (opaque cookie, see main.py): which
loaded repo the participant is chatting about, the conversation, and the
pending blind comparison, and the logged-in account. The repos themselves — stores, graph servers, chat
pipelines — live in app/repo_store.py and are shared by every session using
the same repo, so sessions are cheap and several can be active at once.

In-memory only (a server restart loses conversations, not loaded repos) —
acceptable for the expected usage; see CLAUDE.md's "Web app" section.
"""
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class SessionState:
    session_id: str
    status: str = "idle"  # idle | ingesting | loading | ready | error
    error_message: str = ""
    repo_slug: str = ""
    job: Any = None  # repo_store.IngestJob while this session's ingest runs
    last_activity: float = field(default_factory=time.time)
    user: Any = None  # app.users.User once logged in (see main.py's /api/login)
    # Admin-only, non-blind "Modo de teste": answers keep a fixed order and show
    # their pipeline name; such votes are flagged test_mode and excluded from the
    # pair balancing. Toggled any time from the top bar; applies per question.
    test_mode: bool = False
    history: list = field(default_factory=list)  # [{"question", "answer", "verdict"}, ...]
    pending: dict = field(default_factory=dict)  # turn_id -> {"question", "mapping", "answers"}
    lock: threading.Lock = field(default_factory=threading.Lock)

    def touch(self) -> None:
        self.last_activity = time.time()

    def reset(self) -> None:
        self.status = "idle"
        self.error_message = ""
        self.repo_slug = ""
        self.job = None
        self.history = []
        self.pending = {}


_sessions: dict[str, SessionState] = {}
_registry_lock = threading.Lock()


def get_or_create_session(session_id: str) -> SessionState:
    with _registry_lock:
        session = _sessions.get(session_id)
        if session is None:
            session = SessionState(session_id=session_id)
            _sessions[session_id] = session
        return session


def drop_session(session_id: str) -> Optional[SessionState]:
    with _registry_lock:
        return _sessions.pop(session_id, None)


def new_session_id() -> str:
    return uuid.uuid4().hex
