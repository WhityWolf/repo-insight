import os
import re
from datetime import datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def redact_dsn(url: str) -> str:
    """Masks the password in a DSN for safe printing/logging — never print
    config.DATABASE_URL (or PGVECTOR_CONNECTION) directly, it carries a
    plaintext credential."""
    return re.sub(r"(://[^:/@]+:)[^@]+(@)", r"\1***\2", url)

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

REPOS_DIR = Path("./data/repos")
REPOS_DIR.mkdir(parents=True, exist_ok=True)

# Vector store: pgvector, in the same Postgres instance the Text-to-SQL
# pipeline uses (one shared DB service instead of two). PARENT_DOCS_PATH stays
# a local JSON cache, independent of the vector store backend.
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/repo_insight")
# langchain-postgres/SQLAlchemy need the "+psycopg" dialect suffix to pick the
# psycopg3 driver; raw psycopg.connect() calls (ingest_sql.py/query_sql.py) use
# DATABASE_URL as-is instead.
PGVECTOR_CONNECTION = DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1)

_pgvector_engine = None


def pgvector_engine():
    """One small SQLAlchemy engine shared by every PGVector in the process —
    pass it as connection= instead of PGVECTOR_CONNECTION. Given a URL string,
    each PGVector builds its own engine (pool of up to 5+10 connections) that is
    never disposed; the web app creates one per acquire/ingest/update/purge, and
    the idle connections piled up until Supabase's session pooler refused new
    clients (EMAXCONNSESSION, pool_size 15) and /api/chat returned 500 (2026-10-29)."""
    global _pgvector_engine
    if _pgvector_engine is None:
        from sqlalchemy import create_engine

        _pgvector_engine = create_engine(
            PGVECTOR_CONNECTION,
            pool_size=int(os.getenv("PGVECTOR_POOL_SIZE", "3")),
            max_overflow=int(os.getenv("PGVECTOR_MAX_OVERFLOW", "2")),
            pool_pre_ping=True,
            pool_recycle=300,
        )
    return _pgvector_engine
PGVECTOR_COLLECTION = "repo_insight"
PARENT_DOCS_PATH = "./data/parent_docs.json"
# The post-chunking corpus, cached locally so hybrid.py's BM25 index can be
# rebuilt at query time without depending on PGVector's internal table schema
# (unlike Chroma, it exposes no .get()-all-documents call).
CHUNKS_CACHE_PATH = "./data/chunks.json"
PARENT_DOC_MAX_CHARS = 3000  # caps tokens sent to the LLM per parent doc (cost control)

# Graph store: Neo4j Aura (cloud), text-to-Cypher RAG. NEO4J_URL is read as a
# fallback for any .env that still has the pre-migration leftover var name.
NEO4J_URI = os.getenv("NEO4J_URI") or os.getenv("NEO4J_URL")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

EMBEDDING_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL = "gpt-4o-mini"

# Which backend llm.build_llm() uses: "anthropic" (Claude, default) or "openai".
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic").strip().lower()
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5")
# output_config.effort for Claude (low|medium|high|xhigh|max). Opus 5.5's own
# default is "medium"; set explicitly so it's visible/reproducible.
LLM_EFFORT = os.getenv("LLM_EFFORT", "medium")

# RAGAS evaluation (eval_ragas.py). The judge LLM is separate from the
# pipelines' own LLM so a cheaper model can grade (RAGAS makes several judge
# calls per question per metric); it defaults to the same model as the
# pipelines. Same provider as LLM_PROVIDER either way.
EVAL_GOLDEN_PATH = "./eval/golden.jsonl"
EVAL_RESULTS_DIR = "./results/ragas"
EVAL_JUDGE_MODEL = os.getenv(
    "EVAL_JUDGE_MODEL", ANTHROPIC_MODEL if LLM_PROVIDER == "anthropic" else LLM_MODEL
)

# Bounds git-blame cost in extract/bug_links.py's simplified SZZ: only the
# first N changed lines of a "fixing" commit's diff are blamed to find
# bug-introducing commits, so a single huge-diff commit can't blow up ingest
# time.
MAX_BLAME_LINES_PER_COMMIT = 40

# Retrieval: cast a wide net with dense+BM25 (RETRIEVAL_K), then rerank down to
# the final context size (FINAL_K) with the cross-encoder.
RETRIEVAL_K = 20
FINAL_K = 6

# Chunking
COMMIT_CHUNK_SIZE = 1200
COMMIT_CHUNK_OVERLAP = 150
TEXT_CHUNK_SIZE = 1000
TEXT_CHUNK_OVERLAP = 100

# Repos to ingest. Both the vector store (ingest.py) and the graph store
# (ingest_graph.py) are built from the same extraction pass over this list,
# so the two RAG approaches are always comparable against identical corpora.
REPOS = [
    "https://github.com/tiangolo/fastapi",
]

# Time window. SINCE guarantees recency (Perceval fetches oldest-first, so
# without it you'd get the N oldest items instead of the N most recent).
# MAX_* caps the count within that window so run time stays bounded even on
# very active repos. Widen LOOKBACK_DAYS or raise MAX_* for more history.
LOOKBACK_DAYS = 180
SINCE = datetime.now() - timedelta(days=LOOKBACK_DAYS)
TO = None

MAX_COMMITS = 500
MAX_PRS = 500
MAX_ISSUES = 100

# --- Web app (app/) ---
# Pipelines the blind pairwise comparison draws its two answers from (one
# balanced-random pair per question). See sugestoes_tcc.md, suggestion 16, for
# why the default is these three; any subset of vector/graph/sql/hybrid/adaptive works.
ARENA_PIPELINES = [
    p.strip() for p in os.getenv("ARENA_PIPELINES", "vector,graph,adaptive").split(",") if p.strip()
]
# Loaded repositories ("library"): each gets its own pgvector collection,
# Postgres schema and local Neo4j server (app/repo_store.py, app/graph_server.py),
# with files under WEB_REPOS_DIR — mount it as a volume so the library survives
# container rebuilds.
WEB_REPOS_DIR = Path(os.getenv("WEB_REPOS_DIR", "./data/web/repos"))
NEO4J_HOME = os.getenv("NEO4J_HOME", "/opt/neo4j")
NEO4J_JAVA_HOME = os.getenv("NEO4J_JAVA_HOME", "")  # empty = whatever java is on PATH / JAVA_HOME
NEO4J_HEAP_MAX = os.getenv("NEO4J_HEAP_MAX", "384m")
NEO4J_PAGECACHE = os.getenv("NEO4J_PAGECACHE", "64m")
# Commit diffs in the web app's vector corpus are capped (documents.DiffLimits);
# the CLI/RAGAS corpus keeps full diffs.
WEB_DIFF_CHARS_PER_FILE = int(os.getenv("WEB_DIFF_CHARS_PER_FILE", "3000"))
WEB_DIFF_CHARS_PER_COMMIT = int(os.getenv("WEB_DIFF_CHARS_PER_COMMIT", "10000"))
# bge-m3 accepts 8192 tokens; normal chunks (<=1200 chars) are far below this cap,
# which only bounds the cost of pathological dense-text chunks on CPU.
WEB_EMBED_MAX_TOKENS = int(os.getenv("WEB_EMBED_MAX_TOKENS", "512"))
# Ingest is CPU-bound (bge-m3 on CPU), so concurrent ingests just slow each other down.
MAX_CONCURRENT_INGESTS = int(os.getenv("MAX_CONCURRENT_INGESTS", "1"))
# Shown to participants in the web app's top bar as who to write to for help.
CONTACT_EMAIL = os.getenv("CONTACT_EMAIL", "")
# Threads answering chat turns (2 per question, mostly waiting on the LLM).
CHAT_MAX_WORKERS = int(os.getenv("CHAT_MAX_WORKERS", "40"))
# Chat retrievals allowed to rerank at once; the rest wait in arrival order
# instead of all slowing down together on a 2-vCPU machine.
LOCAL_INFERENCE_SLOTS = int(os.getenv("LOCAL_INFERENCE_SLOTS", "2"))
# Each repo in use keeps a Neo4j server (~0.5 GB) running.
MAX_ACTIVE_REPOS = int(os.getenv("MAX_ACTIVE_REPOS", "4"))
# A repo's Neo4j server is stopped once no session has used it for this long.
REPO_IDLE_TIMEOUT_MIN = int(os.getenv("REPO_IDLE_TIMEOUT_MIN", "30"))
