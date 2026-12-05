from sentence_transformers import CrossEncoder

from langchain_core.documents import Document

import config


def build_reranker() -> CrossEncoder:
    """
    Local cross-encoder (sentence-transformers, same dependency already used for
    embeddings) — scores a (question, document) pair jointly instead of comparing
    independently-computed vectors, which is more precise but too slow to run
    against the full corpus. Used only to re-score the small candidate pool
    already narrowed down by routing (router.py) + hybrid search (hybrid.py).

    Runs entirely locally: no API key, no rate limit, no per-request cost — which
    matters if this ends up serving multiple concurrent users on a public site,
    unlike a hosted rerank API (Cohere, Jina, etc.) shared across all visitors.
    """
    return CrossEncoder(config.RERANK_MODEL)


def rerank(reranker: CrossEncoder, question: str, docs: list[Document], top_n: int) -> list[Document]:
    if not docs:
        return docs

    pairs = [(question, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)

    ranked = [doc for doc, _ in sorted(zip(docs, scores), key=lambda pair: pair[1], reverse=True)]
    return ranked[:top_n]
