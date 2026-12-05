from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector

import config
from hybrid import build_bm25_retrievers, load_chunks, reciprocal_rank_fusion
from llm import build_llm
from parents import load_parent_docs, resolve_parents
from rerank import build_reranker, rerank
from router import build_type_router, classify_types, to_metadata_filter

# ---------------------------------------------------------------------------
# Load the persisted vector store
# ---------------------------------------------------------------------------

def load_vector_store(collection_name: str = config.PGVECTOR_COLLECTION) -> PGVector:
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    return PGVector(
        embeddings=embeddings,
        collection_name=collection_name,
        connection=config.pgvector_engine(),
        use_jsonb=True,
    )

# ---------------------------------------------------------------------------
# Build the RAG chain
# ---------------------------------------------------------------------------

def _format_doc(doc) -> str:
    return f"[{doc.metadata.get('type', 'unknown')} | {doc.metadata.get('id', 'unknown')} | {doc.metadata.get('url', '')}]\n{doc.page_content}"


def _format_context(docs) -> str:
    return "\n\n---\n\n".join(_format_doc(doc) for doc in docs)


def build_vector_retriever(
    vector_store: PGVector,
    chunks_cache_path: str = config.CHUNKS_CACHE_PATH,
    as_list: bool = False,
    parent_docs_path: str = config.PARENT_DOCS_PATH,
    reranker=None,
):
    """
    Returns retrieve(question, entity_hint="") -> formatted context string.
    Standalone (no answer-generation LLM call) so query_hybrid.py can reuse the
    exact same router -> hybrid search -> rerank -> parent-expansion pipeline
    without going through build_rag_chain()'s final ChatOpenAI answer step.
    as_list=True returns one formatted string per retrieved document instead of
    one joined string — eval_ragas.py needs the documents separately, since
    RAGAS's context metrics score each retrieved context on its own.
    parent_docs_path must match the corpus in vector_store (the web app keeps
    one per loaded repo); reranker lets callers share one loaded CrossEncoder.
    """
    llm = build_llm()

    # Classifies the question into the relevant doc type(s) (commit/pull_request/
    # issue/contributor) before searching, instead of letting all 4 types compete
    # in one similarity search — see router.py.
    type_router = build_type_router(llm)

    # Hybrid search: combine dense (embedding) similarity with lexical (BM25) search,
    # both scoped to the routed type(s), then fuse the two rankings — see hybrid.py.
    # BM25 catches exact-match terms (PR/issue numbers, usernames, hashes) that the
    # dense embedding model represents poorly.
    bm25_retrievers = build_bm25_retrievers(load_chunks(chunks_cache_path), k=config.RETRIEVAL_K)

    # Cross-encoder reranker: re-scores the wider candidate pool (RETRIEVAL_K) with
    # a joint (question, document) model, far more precise than the independently
    # computed dense/lexical scores above — see rerank.py. Runs locally, no extra
    # API calls. Re-scores the *whole* fused pool (no cut to FINAL_K yet) because
    # resolve_parents() below still needs to dedup by parent id afterwards.
    reranker = reranker or build_reranker()

    # Parent-document expansion: chunks are great for matching, but the LLM should
    # see the full commit/PR/issue, not an arbitrary fragment — and expanding +
    # deduplicating by parent id here is also what stops multiple chunks of the
    # same large item from crowding out other relevant results in the final
    # context. Each parent is capped at PARENT_DOC_MAX_CHARS to bound token cost.
    parent_docs = load_parent_docs(parent_docs_path)

    def retrieve(question: str, entity_hint: str = "") -> str:
        # entity_hint (see router.extract_entity_hints) is appended to the search
        # query text only — it never changes the type routing — so an explicit
        # "#123"/"@user"/hash mentioned in the question gives BM25's exact-match
        # matching a cleaner literal signal, without hard-filtering results.
        search_query = f"{question} {entity_hint}".strip() if entity_hint else question

        types = classify_types(type_router, question)
        search_filter = to_metadata_filter(types)
        print(f"   🔎 Routed to types: {types}")

        dense_docs = vector_store.similarity_search(search_query, k=config.RETRIEVAL_K, filter=search_filter)
        bm25_docs = []
        for doc_type in types:
            retriever = bm25_retrievers.get(doc_type)
            if retriever:
                bm25_docs.extend(retriever.invoke(search_query))

        fused_docs = reciprocal_rank_fusion([dense_docs, bm25_docs])[:config.RETRIEVAL_K]
        ranked_docs = rerank(reranker, question, fused_docs, top_n=len(fused_docs))
        final_docs = resolve_parents(ranked_docs, parent_docs, config.PARENT_DOC_MAX_CHARS, config.FINAL_K)
        if as_list:
            return [_format_doc(doc) for doc in final_docs]
        return _format_context(final_docs)

    return retrieve


ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an expert software engineering analyst helping people understand a project's \
history, development activity and community. Answer using ONLY the context provided below, which \
may contain commits, pull requests, issues and contributor profiles.
If the context doesn't contain enough information to answer, say so clearly.

When referencing something from the context, cite its type and id (e.g. "Commit a1b2c3d4", \
"PR #123", "Issue #45", "@username") and include its URL when available.

Context:
{context}""",
    ),
    ("human", "{question}"),
])


def build_rag_chain(vector_store: PGVector):
    llm = build_llm()
    retrieve = build_vector_retriever(vector_store)

    chain = (
        {"context": RunnableLambda(retrieve), "question": RunnablePassthrough()}
        | ANSWER_PROMPT
        | llm
        | StrOutputParser()
    )

    return chain


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    vector_store = load_vector_store()
    chain = build_rag_chain(vector_store)

    print("\n🤖 Ready. Type your question (or 'exit' to quit)\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        print("\nAssistant: ", end="", flush=True)
        for chunk in chain.stream(question):
            print(chunk, end="", flush=True)
        print("\n")
