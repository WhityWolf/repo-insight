import psycopg

import config
from repo_data import extract_repo_data
from sql_model import TABLE_NAMES, build_sql, create_schema, use_schema


def build_repo_sql(conn: psycopg.Connection, repo_data: dict) -> None:
    print(f"\n🗄️  Building relational tables ({repo_data['repo']})...")
    with conn.cursor() as cur:
        build_sql(
            cur,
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
    conn.commit()


def build_sql_store(schema: str | None = None) -> psycopg.Connection:
    """Wipes and rebuilds every table from scratch — same "full re-ingest
    only" philosophy as the pgvector and Neo4j stores. With `schema`, the
    tables live in that Postgres schema instead of `public` (the web app keeps
    one schema per loaded repo); drops are schema-qualified either way."""
    conn = psycopg.connect(config.DATABASE_URL, autocommit=False)
    if schema:
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
        use_schema(conn, schema)
    target = schema or "public"

    print("\n🧹 Clearing previous relational tables (full re-ingest)...")
    with conn.cursor() as cur:
        for name in TABLE_NAMES:
            cur.execute(f'DROP TABLE IF EXISTS "{target}".{name} CASCADE')
        create_schema(cur)
    conn.commit()

    return conn


if __name__ == "__main__":
    conn = build_sql_store()

    for repo_url in config.REPOS:
        build_repo_sql(conn, extract_repo_data(repo_url))

    print(f"\n🎉 SQL ingestion complete — stored in Postgres ({config.redact_dsn(config.DATABASE_URL)})")
