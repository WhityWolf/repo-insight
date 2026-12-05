from neo4j import GraphDatabase, Session

import config
from graph_model import build_graph, create_schema
from repo_data import extract_repo_data


def build_repo_graph(session: Session, repo_data: dict) -> None:
    print(f"\n🕸️  Building graph ({repo_data['repo']})...")
    build_graph(
        session,
        repo_data["repo"],
        repo_data["commits"],
        repo_data["pull_requests"],
        repo_data["issues"],
        repo_data["contributors"],
        repo_data["identity_map"],
        repo_data["repository"],
        repo_data["tags"],
        repo_data.get("bug_links"),
    )


_DEFAULT_AUTH = object()


def build_graph_store(uri: str | None = None, auth=_DEFAULT_AUTH) -> Session:
    """Opens (and keeps open, matching the previous embedded kuzu.Connection
    lifecycle — a script-lifetime handle threaded through every loader call)
    a session against the single shared Neo4j Aura instance, wiping and
    rebuilding it from scratch — same "full re-ingest only" philosophy as the
    Chroma/pgvector and Kùzu stores. Unlike the old per-directory Kùzu store,
    this is one shared remote graph: see app/sessions.py for the resulting
    session-isolation regression in the web app. uri/auth override config's
    NEO4J_* (the web app passes each loaded repo's own local Neo4j, auth=None)."""
    if auth is _DEFAULT_AUTH:
        auth = (config.NEO4J_USERNAME, config.NEO4J_PASSWORD)
    driver = GraphDatabase.driver(uri or config.NEO4J_URI, auth=auth)
    session = driver.session()

    print("\n🧹 Clearing previous graph store (full re-ingest)...")
    session.run("MATCH (n) DETACH DELETE n")

    create_schema(session)
    return session


if __name__ == "__main__":
    session = build_graph_store()

    for repo_url in config.REPOS:
        build_repo_graph(session, extract_repo_data(repo_url))

    print(f"\n🎉 Graph ingestion complete — stored in Neo4j Aura ({config.NEO4J_URI})")
