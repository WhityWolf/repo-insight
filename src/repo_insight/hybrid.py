import json
import re
from collections import defaultdict
from pathlib import Path

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

RRF_K = 60  # standard constant from the reciprocal rank fusion literature (Cormack et al., 2009)

_TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    """
    BM25Retriever's default preprocessing is a bare `text.split()` — no
    lowercasing, no punctuation stripping. That breaks exact-match lookups on
    identifiers like "PR#123" vs. the stored "Pull Request #123:", or
    "kooqooo" vs. the stored "(@kooqooo)", since the glued punctuation makes
    them different tokens. Splitting on word boundaries and lowercasing fixes
    this while keeping numbers/hashes/usernames intact as their own tokens.
    """
    return _TOKEN_RE.findall(text.lower())


def save_chunks(chunks: list[Document], path: str) -> None:
    """
    Persists the exact post-chunking corpus to a local JSON cache so
    build_bm25_retrievers() can rebuild its lexical index at query time.
    Needed because, unlike Chroma (the predecessor), langchain-postgres's
    PGVector exposes no "dump every stored document+metadata back out" call —
    same local-cache pattern already used for parent-doc expansion, see
    parents.py's save_parent_docs.
    """
    data = [{"content": doc.page_content, "metadata": doc.metadata} for doc in chunks]
    Path(path).write_text(json.dumps(data))


def load_chunks(path: str) -> list[Document]:
    if not Path(path).exists():
        print(f"   ⚠️  No chunk cache at '{path}' — run ingest.py to generate it. BM25 index will be empty.")
        return []
    data = json.loads(Path(path).read_text())
    return [Document(page_content=item["content"], metadata=item["metadata"]) for item in data]


def build_bm25_retrievers(chunks: list[Document], k: int = 6) -> dict[str, BM25Retriever]:
    """
    One lexical (BM25) index per document type, built from the same chunks
    stored in the vector store (loaded from the local cache — see
    save_chunks/load_chunks above). Kept per-type so hybrid search stays
    scoped to whatever type(s) the query router selected, instead of mixing
    in unrelated types again.
    """
    docs_by_type: dict[str, list[Document]] = defaultdict(list)
    for doc in chunks:
        docs_by_type[doc.metadata.get("type", "unknown")].append(doc)

    retrievers = {}
    for doc_type, docs in docs_by_type.items():
        retriever = BM25Retriever.from_documents(docs, preprocess_func=_tokenize)
        retriever.k = k
        retrievers[doc_type] = retriever
    return retrievers


def reciprocal_rank_fusion(ranked_lists: list[list[Document]], k: int = RRF_K) -> list[Document]:
    """
    Merges multiple ranked document lists (e.g. dense similarity + BM25) into one
    ranking. Each document's fused score is the sum of 1/(k + rank + 1) across the
    lists it appears in, so items found by both retrievers naturally rank higher
    than items found by only one.
    """
    scores: dict[tuple, float] = {}
    by_key: dict[tuple, Document] = {}

    for docs in ranked_lists:
        for rank, doc in enumerate(docs):
            key = (doc.metadata.get("type"), doc.metadata.get("id"), doc.page_content[:80])
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
            by_key[key] = doc

    return [by_key[key] for key in sorted(scores, key=scores.get, reverse=True)]
