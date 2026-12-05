import hashlib
import json
import uuid
from collections import defaultdict

import psycopg
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector

import config
from documents import (
    commits_to_documents,
    contributors_to_documents,
    issues_to_documents,
    link_notes,
    pull_requests_to_documents,
    split_documents,
)
from hybrid import save_chunks
from parents import save_parent_docs
from repo_data import extract_repo_data

_BATCH_SIZE = 500


def build_repo_documents(repo_data: dict, diff_limits=None) -> list[Document]:
    owner, repo = repo_data["owner"], repo_data["repo"]
    commit_notes, issue_notes = link_notes(repo_data["commits"], repo_data["pull_requests"], repo_data["issues"])
    documents = []
    documents += commits_to_documents(repo_data["commits"], owner, repo, diff_limits, commit_notes)
    documents += pull_requests_to_documents(repo_data["pull_requests"], owner, repo)
    documents += issues_to_documents(repo_data["issues"], owner, repo, issue_notes)
    documents += contributors_to_documents(repo_data["contributors"], owner, repo)
    return documents


def build_vector_store(
    chunks: list[Document],
    collection_name: str = config.PGVECTOR_COLLECTION,
    embeddings=None,
    batch_size: int = _BATCH_SIZE,
    on_batch=None,
) -> PGVector:
    """embeddings lets a long-running caller (the web app) share one loaded
    model; on_batch(done, total) is called after each batch — the web app uses
    it for progress and to cancel (by raising) between batches."""
    embeddings = embeddings or HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)

    print(f"\n🔢 Embedding {len(chunks)} chunks and storing in pgvector (collection '{collection_name}')...")
    # pre_delete_collection=True keeps the same "full re-ingest only" philosophy
    # the Chroma-backed version had: every ingest run wipes and rebuilds.
    vector_store = PGVector(
        embeddings=embeddings,
        collection_name=collection_name,
        connection=config.pgvector_engine(),
        use_jsonb=True,
        pre_delete_collection=True,
    )
    # PGVector.from_documents() writes every chunk in ONE INSERT statement; at
    # ~10k chunks x 1024-dim vectors that hit Supabase's statement_timeout
    # (2026-10-24). Chunked, same idea as graph_model/sql_model's _BATCH_SIZE.
    for i in range(0, len(chunks), batch_size):
        vector_store.add_documents(chunks[i : i + batch_size])
        if on_batch:
            on_batch(min(i + batch_size, len(chunks)), len(chunks))
    print(f"   ✅ Vector store saved to Postgres ({config.redact_dsn(config.DATABASE_URL)})")
    return vector_store


def _chunk_key(text: str, metadata: dict) -> str:
    # metadata round-trips through JSONB (key order lost) — sort_keys makes both sides agree.
    return hashlib.sha256(json.dumps([text, metadata], sort_keys=True, default=str).encode()).hexdigest()


def sync_vector_store(
    chunks: list[Document],
    collection_name: str,
    embeddings=None,
    batch_size: int = _BATCH_SIZE,
    on_batch=None,
) -> tuple[PGVector, list[str], list[str]]:
    """Incremental counterpart of build_vector_store(): embeds only the chunks
    whose (text, metadata) isn't already in the collection, reusing every
    unchanged chunk's stored embedding. Nothing is deleted here — returns
    (store, added_ids, stale_ids) so the caller deletes stale_ids once the rest
    of its update succeeded, or added_ids to roll back. Embedding is the slow
    part of an ingest, so an update that touches few chunks takes minutes,
    not hours."""
    embeddings = embeddings or HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    vector_store = PGVector(
        embeddings=embeddings,
        collection_name=collection_name,
        connection=config.pgvector_engine(),
        use_jsonb=True,
    )
    existing: dict[str, list[str]] = defaultdict(list)  # key -> row ids (identical chunks can repeat)
    with psycopg.connect(config.DATABASE_URL) as conn:
        rows = conn.execute(
            "SELECT e.id, e.document, e.cmetadata FROM langchain_pg_embedding e "
            "JOIN langchain_pg_collection c ON e.collection_id = c.uuid WHERE c.name = %s",
            (collection_name,),
        ).fetchall()
    for row_id, text, metadata in rows:
        existing[_chunk_key(text or "", metadata or {})].append(row_id)

    new_chunks = []
    for chunk in chunks:
        ids = existing.get(_chunk_key(chunk.page_content, json.loads(json.dumps(chunk.metadata, default=str))))
        if ids:
            ids.pop()  # reused as is
        else:
            new_chunks.append(chunk)
    stale_ids = [row_id for ids in existing.values() for row_id in ids]

    print(f"\n🔢 {len(chunks) - len(new_chunks)} chunks unchanged, embedding {len(new_chunks)} new, "
          f"{len(stale_ids)} stale (collection '{collection_name}')...")
    added_ids: list[str] = []
    for i in range(0, len(new_chunks), batch_size):
        batch = new_chunks[i : i + batch_size]
        ids = [str(uuid.uuid4()) for _ in batch]
        vector_store.add_documents(batch, ids=ids)
        added_ids += ids
        if on_batch:
            on_batch(min(i + batch_size, len(new_chunks)), len(new_chunks))
    return vector_store, added_ids, stale_ids


if __name__ == "__main__":
    all_documents: list[Document] = []
    for repo_url in config.REPOS:
        all_documents.extend(build_repo_documents(extract_repo_data(repo_url)))

    by_type: dict[str, int] = {}
    for doc in all_documents:
        by_type[doc.metadata["type"]] = by_type.get(doc.metadata["type"], 0) + 1
    print(f"\n📊 Documents by type: {by_type}")

    save_parent_docs(all_documents, config.PARENT_DOCS_PATH)
    print(f"💾 Saved {len(all_documents)} parent docs to '{config.PARENT_DOCS_PATH}'")

    chunks = split_documents(all_documents)
    print(f"✂️  Split {len(all_documents)} documents → {len(chunks)} chunks")

    save_chunks(chunks, config.CHUNKS_CACHE_PATH)
    print(f"💾 Saved {len(chunks)} chunks to '{config.CHUNKS_CACHE_PATH}' (for BM25 index rebuilding)")

    build_vector_store(chunks)
    print(f"\n🎉 Ingestion complete — {len(chunks)} chunks indexed")
