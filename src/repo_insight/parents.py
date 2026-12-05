import json
from pathlib import Path

from langchain_core.documents import Document


def _parent_key(metadata: dict) -> str:
    return f"{metadata.get('repo')}:{metadata.get('type')}:{metadata.get('id')}"


def save_parent_docs(documents: list[Document], path: str) -> None:
    """
    Persists the pre-chunking documents (one per commit/PR/issue/contributor) so
    query-time retrieval can expand a matched chunk back to its full parent —
    small chunks are best for embedding/BM25 matching precision, but the LLM
    should see the complete item, not an arbitrary fragment of it.
    """
    data = {
        _parent_key(doc.metadata): {"content": doc.page_content, "metadata": doc.metadata}
        for doc in documents
    }
    Path(path).write_text(json.dumps(data))


def load_parent_docs(path: str) -> dict:
    if not Path(path).exists():
        print(f"   ⚠️  No parent doc store at '{path}' — run ingest.py to generate it. Falling back to raw chunks.")
        return {}
    return json.loads(Path(path).read_text())


def resolve_parents(
    ranked_chunks: list[Document],
    parent_docs: dict,
    max_chars: int,
    final_k: int,
) -> list[Document]:
    """
    Walks a fully ranked chunk list and expands each to its full parent document,
    deduplicating by parent id along the way — this is also what fixes the
    "multiple chunks of the same large commit/PR crowd the top-k together" issue,
    since chunks sharing a parent now collapse into a single context entry
    instead of each counting separately toward final_k.
    """
    seen: set[str] = set()
    resolved: list[Document] = []

    for chunk in ranked_chunks:
        if len(resolved) >= final_k:
            break

        key = _parent_key(chunk.metadata)
        if key in seen:
            continue
        seen.add(key)

        parent = parent_docs.get(key)
        if parent is None:
            resolved.append(chunk)  # no parent on record — fall back to the chunk itself
            continue

        content = parent["content"]
        if len(content) > max_chars:
            content = content[:max_chars] + "\n... [truncated]"
        resolved.append(Document(page_content=content, metadata=parent["metadata"]))

    return resolved
