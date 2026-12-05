# Generic image for the web app (see CLAUDE.md's "Web app" section) — meant for a
# plain VM (Azure, Oracle Cloud, ...): runs as uid 1000 and listens on $PORT
# (default 7860). Secrets (ANTHROPIC_API_KEY, GITHUB_TOKEN, DATABASE_URL,
# ADMIN_TOKEN) are runtime environment variables set by the host, never baked
# into the image. The web app runs its own Neo4j servers, so NEO4J_* is unused here.
#
# Votes and the repo library's metadata are written to Postgres (webapp.votes,
# webapp.repos). Mount volumes at /app/data/web (loaded repos: per-repo Neo4j data,
# chunk/parent-doc caches) and /app/results (votes.jsonl copy) so they survive
# rebuilds; a library entry whose files are gone is simply not listed.

# Pinned to Debian trixie: its default JRE (21) is one Neo4j 5.26 supports.
FROM python:3.12-slim-trixie

# GitPython shells out to the real `git` binary; Java runs the per-repo Neo4j
# servers (app/graph_server.py) — Neo4j 5.26 supports Java 17 and 21, whichever
# is the base image's default.
RUN apt-get update && apt-get install -y --no-install-recommends git default-jre-headless \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 app

# Every file is created with its final owner (download + extract + chown in one
# RUN, models fetched as `app`, COPY --chown): a separate `chown -R` step would
# copy every file it touches — the ~2.5GB of models included — into a new layer.
ARG NEO4J_VERSION=5.26.0
RUN python -c "import urllib.request; urllib.request.urlretrieve('https://dist.neo4j.org/neo4j-community-${NEO4J_VERSION}-unix.tar.gz', '/tmp/neo4j.tgz')" \
    && tar -xzf /tmp/neo4j.tgz -C /opt && mv /opt/neo4j-community-${NEO4J_VERSION} /opt/neo4j \
    && rm /tmp/neo4j.tgz && chown -R app:app /opt/neo4j
ENV NEO4J_HOME=/opt/neo4j

WORKDIR /app
RUN chown app:app /app

# CPU-only torch first: the default PyPI wheel bundles CUDA (several GB) that no
# free host can use.
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

ENV HF_HOME=/app/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    PORT=7860

USER app

# Bake the embedding + rerank models into the image so a cold start doesn't
# re-download ~2.3GB every time the host restarts the container.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-m3'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY --chown=app:app . .
RUN mkdir -p data/web results

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
