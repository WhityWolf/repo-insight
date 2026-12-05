"""
One local Neo4j Community server per loaded repository, each with its own
data directory and Bolt port, started on demand and stopped when idle.

Neo4j Community supports a single user database per server, so this is how
the web app keeps several repos' graphs side by side with real isolation —
an LLM-generated Cypher query can only ever see the graph of the repo its
server holds, no filtering needed. Servers listen on 127.0.0.1 only, with
auth disabled. Needs Java 21 and a Neo4j 5.x distribution at
config.NEO4J_HOME (the Dockerfile installs both).
"""
import socket
import subprocess
import threading
import time
from pathlib import Path

from neo4j import GraphDatabase

import config

_CONF_TEMPLATE = """\
server.directories.data={root}/data
server.directories.logs={root}/logs
server.directories.run={root}/run
server.directories.import={root}/import
server.default_listen_address=127.0.0.1
server.bolt.listen_address=127.0.0.1:{port}
server.bolt.advertised_address=127.0.0.1:{port}
server.http.enabled=false
server.https.enabled=false
dbms.security.auth_enabled=false
server.memory.heap.initial_size=128m
server.memory.heap.max_size={heap}
server.memory.pagecache.size={pagecache}
db.tx_log.preallocate=false
db.tx_log.rotation.size=16M
db.tx_log.rotation.retention_policy=1 files
dbms.usage_report.enabled=false
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class GraphServer:
    def __init__(self, root: Path):
        self.root = root
        self.port: int | None = None
        self.process: subprocess.Popen | None = None
        self.lock = threading.Lock()

    @property
    def uri(self) -> str:
        return f"bolt://127.0.0.1:{self.port}"

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self, timeout: float = 180) -> str:
        """Starts the server if needed and blocks until Bolt answers."""
        with self.lock:
            if self.running():
                return self.uri
            self.port = _free_port()
            conf_dir = self.root / "conf"
            for sub in ("conf", "data", "logs", "run", "import"):
                (self.root / sub).mkdir(parents=True, exist_ok=True)
            (conf_dir / "neo4j.conf").write_text(
                _CONF_TEMPLATE.format(
                    root=self.root.resolve(),
                    port=self.port,
                    heap=config.NEO4J_HEAP_MAX,
                    pagecache=config.NEO4J_PAGECACHE,
                )
            )
            env = {
                "NEO4J_HOME": config.NEO4J_HOME,
                "NEO4J_CONF": str(conf_dir.resolve()),
                "PATH": "/usr/bin:/bin:/usr/local/bin",
            }
            if config.NEO4J_JAVA_HOME:
                env["JAVA_HOME"] = config.NEO4J_JAVA_HOME
            log = open(self.root / "logs" / "console.log", "ab")
            self.process = subprocess.Popen(
                [str(Path(config.NEO4J_HOME) / "bin" / "neo4j"), "console"],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

            deadline = time.time() + timeout
            while time.time() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(f"Neo4j exited during startup — see {self.root / 'logs' / 'console.log'}")
                try:
                    with GraphDatabase.driver(self.uri, auth=None) as driver:
                        driver.verify_connectivity()
                    return self.uri
                except Exception:
                    time.sleep(1)
            self._stop_locked()
            raise RuntimeError(f"Neo4j did not become ready within {timeout:.0f}s")

    def stop(self) -> None:
        with self.lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process = None


class DriverSession:
    """Thread-safe stand-in for the neo4j.Session that query_graph's retriever
    expects: each run() borrows a short-lived session from the (thread-safe)
    driver and returns the fully consumed records. One web turn runs several
    pipelines in parallel against the same repo, and a neo4j.Session must not
    be shared across threads."""

    def __init__(self, uri: str):
        self.driver = GraphDatabase.driver(uri, auth=None)

    def run(self, query: str, **params):
        with self.driver.session() as session:
            return list(session.run(query, **params))

    def close(self) -> None:
        self.driver.close()
