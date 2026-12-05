"""
Recommended entry point when Vector RAG, GraphRAG and Text-to-SQL need to be
compared on the exact same corpus: extracts each repo in config.REPOS ONCE
and feeds the same in-memory data into the pgvector store, the Neo4j graph
and the Postgres relational tables, instead of running ingest.py/
ingest_graph.py/ingest_sql.py as separate extraction passes that could drift
apart (different SINCE window if run on different days, new commits landing
between runs, doubled GitHub API usage).

Running ingest.py / ingest_graph.py / ingest_sql.py standalone is still
supported for iterating on just one store, at the cost of that parity
guarantee.
"""
from langchain_core.documents import Document

import config
from documents import split_documents
from hybrid import save_chunks
from ingest import build_repo_documents, build_vector_store
from ingest_graph import build_graph_store, build_repo_graph
from ingest_sql import build_repo_sql, build_sql_store
from parents import save_parent_docs
from repo_data import extract_repo_data

if __name__ == "__main__":
    graph_session = build_graph_store()
    sql_conn = build_sql_store()

    all_documents: list[Document] = []
    for repo_url in config.REPOS:
        repo_data = extract_repo_data(repo_url)
        all_documents.extend(build_repo_documents(repo_data))
        build_repo_graph(graph_session, repo_data)
        build_repo_sql(sql_conn, repo_data)

    by_type: dict[str, int] = {}
    for doc in all_documents:
        by_type[doc.metadata["type"]] = by_type.get(doc.metadata["type"], 0) + 1
    print(f"\n📊 Documents by type: {by_type}")

    save_parent_docs(all_documents, config.PARENT_DOCS_PATH)
    print(f"💾 Saved {len(all_documents)} parent docs to '{config.PARENT_DOCS_PATH}'")

    chunks = split_documents(all_documents)
    print(f"✂️  Split {len(all_documents)} documents → {len(chunks)} chunks")

    save_chunks(chunks, config.CHUNKS_CACHE_PATH)
    build_vector_store(chunks)

    print(
        f"\n🎉 Ingestion complete — {len(chunks)} chunks indexed in pgvector, "
        f"graph stored in Neo4j Aura, relational tables stored in Postgres ({config.redact_dsn(config.DATABASE_URL)})"
    )
